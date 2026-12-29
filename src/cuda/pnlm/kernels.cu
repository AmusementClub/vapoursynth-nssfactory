// SPDX-License-Identifier: GPL-2.0-only
// PNLM model version 1 on the device (include/nss/params/pnlm.hpp). Built
// without contraction (NSS_CUDA_EXACT_SOURCES): the arithmetic is the CPU
// kernel's (src/cpu/pnlm/pnlm.cpp), operation for operation, so the output has
// the same bits.
//
// Matching is the square matcher of Davy and Ehret (JRTIP 18, 2021, section
// 4.1.4) for patches of 2q at step q: each block covers a rectangle of
// lattice positions at step q; each thread computes the distance of
// its own q x q quarter for each displacement (its quarter in registers, the
// compared quarter a ring of q rows in registers, one new row a
// displacement), and references except the final row and column total four
// quarters from shared memory. A reference keeps its best keys sorted in
// registers (insertion only when a key beats the last one). Grids whose last
// column or row is clamped (not on the lattice) take extra passes on a
// lattice shifted to put them on it, all in one launch.
//
// Weighting: L lanes of a warp take a reference, lane l the
// patch pixels l, l + L, ... The matcher either weights its own list,
// passes the list to a separate kernel, or stages positions and weights
// inside the future estimate. The gather forms each output pixel from
// the estimates that cover it, in reference order (no atomics).
#include "cuda/pnlm/kernels.hpp"
#include "cuda/runtime/error.hpp"

#include <algorithm>
#include <type_traits>

namespace nss_cuda {
namespace {

using nss::PnlmScale;

// The last row and column supply neighboring quarters. Only the
// separate matcher uses rectangular tiles. At Q=3 the longer lists
// lose throughput with 320 threads, so keep them on the square tile.
template <int Q, int K, int MODE>
struct MatchTile {
    static constexpr bool medium4 = MODE == 1 && Q == 2 && K == 23;
    static constexpr bool long4 = MODE == 1 && Q == 2 && K == 27;
    static constexpr bool medium6 = MODE == 1 && Q == 3 && K == 23;
    static constexpr int width = medium6 ? 32 : 16;
    static constexpr int height = medium4 ? 12 : ((long4 || medium6) ? 10 : 16);
    static constexpr int threads = width * height;
    static_assert(threads % 32 == 0);
};

constexpr unsigned kInfinity = 0x7f800000u;
constexpr unsigned long long kEmpty = ~0ull;

struct Pass {
    int ox, oy, blocks_x, by_first, first_block;
};
struct Passes {
    Pass pass[4];
    int count;
};

template <int K>
__device__ __forceinline__ void insert_sorted(unsigned long long (&t)[K], unsigned long long key) {
    // Visit the largest keys first. On long lists reject the remaining
    // prefix eight slots at a time, keeping both distance and position.
    constexpr int span = K <= 15 ? K : 8;
#pragma unroll
    for (int end = K; end > 0; end -= span) {
        if (end != K && key >= t[end - 1]) break;
#pragma unroll
        for (int j = 0; j < span; ++j) {
            const int i = end - 1 - j;
            if (i > 0) t[i] = key >= t[i] ? t[i] : (key < t[i - 1] ? t[i - 1] : key);
            else if (i == 0) t[0] = key < t[0] ? key : t[0];
        }
    }
}

// Grid index of the reference at v along an axis, or -1 when none is there.
template <int Q>
__device__ __forceinline__ int grid_index(int v, int max_v, int count) {
    if (v < 0 || v > max_v) return -1;
    if (v == max_v) return count - 1;
    return v % Q == 0 ? v / Q : -1;
}

__device__ __forceinline__ const float* patch_base(const PnlmPlane& pl, unsigned pos) {
    return pl.frames[nss::pnlm_pos_t(pos)] + static_cast<long long>(nss::pnlm_pos_y(pos)) * pl.pitch +
           nss::pnlm_pos_x(pos);
}

// The estimate of one reference (k matches: positions xy, weights w) by the L
// lanes of its group; lane ll. Every lane of the warp calls it (the butterfly
// shuffles span the warp); dst null: nothing is stored.
template <int Q, int Batch, int L = nss::pnlm_lanes(4 * Q * Q), class Position>
__device__ __forceinline__ void weigh(int k, const Position* xy, const float* w, const PnlmPlane& pl, float* dst,
                                      int ll) {
    constexpr int P = 2 * Q, A = P * P, PPL = (A + L - 1) / L;
    constexpr int sums = nss::pnlm_lanes(A) / L;
    static_assert(sums == 1 || (Q == 2 && sums == PPL));
    float acc[PPL], s1[sums]{}, s2[sums]{}, wsum = 0.f;
    int offset[PPL];
    bool on[PPL];
#pragma unroll
    for (int j = 0; j < PPL; ++j) {
        const int p = ll + j * L;
        on[j] = p < A;
        offset[j] = (p / P) * pl.pitch + p % P;
        acc[j] = 0.f;
    }
#pragma unroll Batch
    for (int i = 0; i < k; ++i) {
        const float wt = w[i];
        wsum = wsum + wt;
        const float* at;
        if constexpr (std::is_pointer_v<Position>) at = xy[i];
        else at = patch_base(pl, xy[i]);
#pragma unroll
        for (int j = 0; j < PPL; ++j) {
            if (!on[j]) continue;
            const float v = __ldg(at + offset[j]);
            acc[j] = fmaf(wt, v, acc[j]);
            const int t = sums == 1 ? 0 : j;
            s1[t] = s1[t] + v;
            s2[t] = fmaf(v, v, s2[t]);
        }
    }
    // With four lanes per 4x4 patch, each lane owns a column. Keep
    // the sixteen pixel sums independent until after the last match.
    // Do the XOR 8 and 4 steps locally, then 2 and 1 across lanes.
#pragma unroll
    for (int d = sums / 2; d > 0; d >>= 1) {
#pragma unroll
        for (int j = 0; j < d; ++j) {
            s1[j] += s1[j + d];
            s2[j] += s2[j + d];
        }
    }
    __syncwarp();
#pragma unroll
    for (int o = L / 2; o > 0; o >>= 1) {
        s1[0] += __shfl_xor_sync(0xffffffffu, s1[0], o);
        s2[0] += __shfl_xor_sync(0xffffffffu, s2[0], o);
    }
    if (k == 0 || !dst) return;
    const nss::PnlmFlat flat = nss::pnlm_flat(s1[0], s2[0], static_cast<float>(k * A), pl.scale);
#pragma unroll
    for (int j = 0; j < PPL; ++j) {
        if (on[j]) dst[ll + j * L] = nss::pnlm_mix(acc[j] / wsum, flat);
    }
}

// MODE 1: keys and counts out. MODE 2: fused weighting into est.
// MODE 3: a short list staged in est for the next kernel.
template <int Q, int K, int MODE, int MINB>
__global__ void __launch_bounds__((MatchTile<Q, K, MODE>::threads), MINB)
    match_kernel(PnlmPlane pl, int nx, int ny, Passes passes, unsigned long long* keys, int* counts, float* est) {
    constexpr int P = 2 * Q, A = P * P;
    using Tile = MatchTile<Q, K, MODE>;
    constexpr int kSide = Tile::width, kRows = Tile::height, kThreads = Tile::threads;
    constexpr int kRefs = kSide - 1, kBands = kRows - 1, kSlots = kRefs * kBands;
    constexpr int FS = MODE == 2 ? kSlots : 1;
    // Short and fused lists keep the single-displacement schedule.
    // On large B4/B6 lists, publish Q displacements in one barrier.
    constexpr bool grouped = MODE == 1 && K > 15 && Q < 4;
    // At Q=2 only the longest list benefits from amortizing a barrier
    // over three full turns of the row ring. Short lists keep one turn.
    constexpr int banks = grouped ? (Q == 2 && K == 31 ? 3 * Q : Q) : 1;
    __shared__ float part[2][banks][kRows][kSide + (grouped ? 1 : 0)];
    __shared__ unsigned sxy[FS][K + 1];
    __shared__ float sw[FS][K + 1];
    __shared__ int sk[FS], sref[FS];
    const int tid = threadIdx.x, tx = tid % kSide, ty = tid / kSide;
    int which = 0;
    for (int i = 1; i < passes.count; ++i) {
        if (static_cast<int>(blockIdx.x) >= passes.pass[i].first_block) which = i;
    }
    const Pass& pass = passes.pass[which];
    const int local = static_cast<int>(blockIdx.x) - pass.first_block;
    const int bx = local % pass.blocks_x;
    const int by = pass.by_first + local / pass.blocks_x;
    const int x0 = pass.ox + Q * (kRefs * bx + tx);
    const int y0 = pass.oy + Q * (kBands * by + ty);
    const int max_x = pl.width - P, max_y = pl.height - P, last_row = pl.height - 1;
    const int col = grid_index<Q>(x0, max_x, nx), row = grid_index<Q>(y0, max_y, ny);
    const int ref = row * nx + col;
    const bool live = tx < kRefs && ty < kBands && col >= 0 && row >= 0;
    const int a = pl.a;
    const long long pitch = pl.pitch;
    const float* const center = pl.frames[pl.center];
    // Every tile contributing to a valid patch lies fully in bounds.
    // Clamp the tile origin once for the other lanes, whose loads must
    // still be safe while they participate in the shared-memory barriers.
    const int ref_x = min(max(x0, 0), pl.width - Q);
    float rq[Q][Q];
#pragma unroll
    for (int r = 0; r < Q; ++r) {
        const long long at = min(max(y0 + r, 0), last_row) * pitch;
#pragma unroll
        for (int c = 0; c < Q; ++c) rq[r][c] = center[at + ref_x + c];
    }
    unsigned long long best[K];
#pragma unroll
    for (int i = 0; i < K; ++i) best[i] = kEmpty;
    int buf = 0;
    // A key contains (t, y, x) after the SSD, so the visit order
    // can tighten the rejection threshold without changing tie breaks.
    for (int ti = 0; ti < pl.count; ++ti) {
        const int t = K <= 15 ? ti : ti == 0 ? pl.center : ti <= pl.center ? ti - 1 : ti;
        const float* const plane = pl.frames[t];
        const bool other = t != pl.center;
        for (int dx = -a; dx <= a; ++dx) {
            const int candidate_x = min(max(x0 + dx, 0), pl.width - Q);
            // v[slot][column]: before phase s, row y0 + dy + k is in slot (s + 1 + k) % Q for k < Q - 1.
            float v[Q][Q];
#pragma unroll
            for (int k = 0; k < Q - 1; ++k) {
                const long long at = min(max(y0 - a + k, 0), last_row) * pitch;
#pragma unroll
                for (int c = 0; c < Q; ++c) v[k + 1][c] = plane[at + candidate_x + c];
            }
            const int xc = x0 + dx;
            const bool col_ok = live && xc >= 0 && xc <= max_x;
            if constexpr (grouped) {
                for (int first = -a; first <= a; first += banks) {
#pragma unroll
                    for (int s = 0; s < banks; ++s) {
                        const int dy = first + s;
                        if (dy > a) break;  // uniform over the block
                        const long long at = min(max(y0 + dy + Q - 1, 0), last_row) * pitch;
#pragma unroll
                        for (int c = 0; c < Q; ++c) v[s % Q][c] = plane[at + candidate_x + c];
                        float cs[Q];
#pragma unroll
                        for (int c = 0; c < Q; ++c) {
                            float sum = 0.f;
#pragma unroll
                            for (int r = 0; r < Q; ++r) {
                                const float d = rq[r][c] - v[(s + 1 + r) % Q][c];
                                sum = fmaf(d, d, sum);
                            }
                            cs[c] = sum;
                        }
                        part[buf][s][ty][tx] = nss::pnlm_columns<Q>(cs);
                    }
                    __syncthreads();
#pragma unroll
                    for (int s = 0; s < banks; ++s) {
                        const int dy = first + s;
                        if (dy > a) break;
                        const int yc = y0 + dy;
                        if (col_ok && yc >= 0 && yc <= max_y && ((dx | dy) != 0 || other)) {
                            const float sum = (part[buf][s][ty][tx] + part[buf][s][ty][tx + 1]) +
                                              (part[buf][s][ty + 1][tx] + part[buf][s][ty + 1][tx + 1]);
                            const unsigned long long key =
                                static_cast<unsigned long long>(min(__float_as_uint(sum), kInfinity)) << 32 |
                                nss::pnlm_pos(t, yc, xc);
                            if (key < best[K - 1]) insert_sorted<K>(best, key);
                        }
                    }
                    buf ^= 1;
                }
            } else {
                int dy = -a;
                while (dy <= a) {
#pragma unroll
                    for (int s = 0; s < Q; ++s) {
                        if (dy > a) break;  // uniform over the block
                        const long long at = min(max(y0 + dy + Q - 1, 0), last_row) * pitch;
#pragma unroll
                        for (int c = 0; c < Q; ++c) v[s][c] = plane[at + candidate_x + c];
                        float cs[Q];
#pragma unroll
                        for (int c = 0; c < Q; ++c) {
                            float sum = 0.f;
#pragma unroll
                            for (int r = 0; r < Q; ++r) {
                                const float d = rq[r][c] - v[(s + 1 + r) % Q][c];
                                sum = fmaf(d, d, sum);
                            }
                            cs[c] = sum;
                        }
                        // One lattice row is one half warp. Form the two
                        // horizontal sums in the original order, publishing
                        // only the sum needed by the preceding row. Even the
                        // halo lanes participate before the validity test.
                        const float quarter = nss::pnlm_columns<Q>(cs);
                        const float horizontal = quarter + __shfl_down_sync(0xffffffffu, quarter, 1, kSide);
                        part[buf][0][ty][tx] = horizontal;
                        __syncthreads();
                        const int yc = y0 + dy;
                        if (col_ok && yc >= 0 && yc <= max_y && ((dx | dy) != 0 || other)) {
                            const float sum = horizontal + part[buf][0][ty + 1][tx];
                            const unsigned long long key =
                                static_cast<unsigned long long>(min(__float_as_uint(sum), kInfinity)) << 32 |
                                nss::pnlm_pos(t, yc, xc);
                            if (key < best[K - 1]) insert_sorted<K>(best, key);
                        }
                        // The other buffer is written next: the barrier above
                        // ordered every read of it (two displacements ago) before.
                        buf ^= 1;
                        ++dy;
                    }
                }
            }
        }
    }
    const int group = pl.group;
    if constexpr (MODE == 3) {
        // One position/weight pair per entry. The self weight is
        // always one, so its slot can hold the exact integer count.
        // A position is a bit pattern; never convert it numerically.
        static_assert(K <= 15 && 2 * (K + 1) <= A);
        if (!live) return;
        float* list = est + static_cast<long long>(ref) * A;
        list[0] = __uint_as_float(nss::pnlm_pos(pl.center, y0, x0));
        int filled = 1;
#pragma unroll
        for (int i = 0; i < K; ++i) {
            if (i < group - 1 && best[i] != kEmpty) {
                list[2 * i + 2] = __uint_as_float(static_cast<unsigned>(best[i]));
                const float distance = __uint_as_float(static_cast<unsigned>(best[i] >> 32));
                list[2 * i + 3] = nss::pnlm_weight(distance, pl.scale);
                ++filled;
            }
        }
        list[1] = static_cast<float>(filled);
    } else if constexpr (MODE == 1) {
        if (!live) return;
        const long long base = static_cast<long long>(ref) * group;
        keys[base] = nss::pnlm_pos(pl.center, y0, x0);
        int filled = 0;
#pragma unroll
        for (int i = 0; i < K; ++i) {
            if (i < group - 1 && best[i] != kEmpty) {  // K covers group - 1 entries
                keys[base + 1 + i] = best[i];
                ++filled;
            }
        }
        counts[ref] = 1 + filled;
    } else {
        if (tx < kRefs && ty < kBands) {
            const int slot = ty * kRefs + tx;
            // A vectorized load in weigh() can span the unused tail of
            // the last quad. Initialize that storage even for inactive
            // references. Sorted nonempty keys form a contiguous prefix.
            sref[slot] = live ? ref : 0;
            sxy[slot][0] = live ? nss::pnlm_pos(pl.center, y0, x0) : 0u;
            sw[slot][0] = live ? 1.f : 0.f;
            int n = live ? 1 : 0;
#pragma unroll
            for (int i = 0; i < K; ++i) {
                const bool take = live && i < group - 1 && best[i] != kEmpty;
                sxy[slot][i + 1] = take ? static_cast<unsigned>(best[i]) : 0u;
                sw[slot][i + 1] =
                    take ? nss::pnlm_weight(__uint_as_float(static_cast<unsigned>(best[i] >> 32)), pl.scale) : 0.f;
                n += int(take);
            }
            sk[slot] = n;
        }
        __syncthreads();
        constexpr bool columns = Q == 2 && K > 7;
        constexpr int L = columns ? 4 : nss::pnlm_lanes(A), SPW = 32 / L;
        const int warp = tid >> 5, lane = tid & 31, ll = lane % L;
        for (int b = warp * SPW; b < kSlots; b += (kThreads / 32) * SPW) {
            const int slot = min(b + lane / L, kSlots - 1);
            const int k = b + lane / L < kSlots ? sk[slot] : 0;
            // The 8x8 short list loses throughput with eight-way unrolling at 4K.
            constexpr int batch = columns || (Q == 4 && K == 7) ? 4 : 8;
            weigh<Q, batch, L>(k, sxy[slot], sw[slot], pl,
                               k ? est + static_cast<long long>(sref[slot]) * A : nullptr, ll);
        }
    }
}

// One block owns all reads and writes of 256 / L estimates.
template <int Q, bool Staged = false>
__global__ void __launch_bounds__(256) weight_kernel(PnlmPlane pl, int refs, const unsigned long long* keys,
                                                     const int* counts, float* est) {
    constexpr int P = 2 * Q, A = P * P, L = nss::pnlm_lanes(A), R = 256 / L;
    constexpr int stride = Staged ? (Q == 2 ? 8 : 16) : nss::kPnlmMaxGroup;
    static_assert(!Staged || 2 * stride <= A);
    // A staged list is short enough to publish resolved pointers.
    constexpr bool resolve = Q == 4 || Staged;
    using Position = std::conditional_t<resolve, const float*, unsigned>;
    __shared__ Position sxy[R][stride];
    __shared__ float sw[R][stride];
    __shared__ int sk[R];
    const int tid = threadIdx.x, r0 = blockIdx.x * R, group = pl.group;
    // Publish full rows here as well. Never fetch unfilled global
    // keys, even when the last warp owns only a few references.
    for (int j = tid; j < R * stride; j += 256) {
        const int s = j / stride, i = j % stride, ref = r0 + s;
        const long long first = static_cast<long long>(ref) * A;
        const int k = ref < refs ? (Staged ? static_cast<int>(est[first + 1]) : counts[ref]) : 0;
        if (i == 0) sk[s] = k;
        if (i < k) {
            if constexpr (Staged) {
                sxy[s][i] = patch_base(pl, __float_as_uint(est[first + 2 * i]));
                sw[s][i] = i == 0 ? 1.f : est[first + 2 * i + 1];
            } else {
                const unsigned long long key = keys[static_cast<long long>(ref) * group + i];
                if constexpr (resolve) sxy[s][i] = patch_base(pl, static_cast<unsigned>(key));
                else sxy[s][i] = static_cast<unsigned>(key);
                sw[s][i] = i == 0 ? 1.f : nss::pnlm_weight(__uint_as_float(static_cast<unsigned>(key >> 32)), pl.scale);
            }
        } else {
            if constexpr (resolve) sxy[s][i] = pl.frames[0];
            else sxy[s][i] = 0u;
            sw[s][i] = 0.f;
        }
    }
    // The staged list and destination alias. Finish reading the
    // entire list before any warp overwrites its estimate.
    __syncthreads();
    const int s = tid / L, ll = tid % L, k = sk[s];
    weigh<Q, !Staged && Q == 4 ? 4 : 8>(k, sxy[s], sw[s], pl, k ? est + static_cast<long long>(r0 + s) * A : nullptr, ll);
}

// Grid entries covering v along an axis (see the CPU kernel's cover()).
struct Cover {
    int lo, hi, last;
};
__device__ __forceinline__ Cover cover(int v, int n, int count, int p) {
    const int q = p / 2;
    Cover c;
    c.lo = v - p + 1 <= 0 ? 0 : (v - p + 1 + q - 1) / q;
    c.hi = min(count - 1, v / q);
    const int last = n - p;
    c.last = (c.hi < count - 1 && last <= v && v < last + p) ? count - 1 : -1;
    return c;
}

// Every output pixel: the tent-weighted mean of the estimates covering it.
template <int Q>
__global__ void gather_kernel(const float* est, int nx, int ny, int width, int height, int pitch, float* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    constexpr int p = 2 * Q, area = p * p;
    // Away from the first and clamped last references, exactly two patches
    // cover each axis. Keep the same row-major weights and FMA order.
    if (x >= Q && y >= Q && x < width - p && y < height - p) {
        const int ix = x / Q - 1, iy = y / Q - 1;
        const int px = x % Q + Q, py = y % Q + Q;
        float total = 0.0f, norm = 0.0f;

#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int dy = py - j * Q;
            const float wy = nss::pnlm_tent(dy, p);

#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int dx = px - i * Q;
                const float w = wy * nss::pnlm_tent(dx, p);
                norm = norm + w;
                total = fmaf(w, est[((iy + j) * nx + ix + i) * area + dy * p + dx], total);
            }
        }
        out[static_cast<long long>(y) * pitch + x] = total / norm;
        return;
    }
    const Cover cx = cover(x, width, nx, p), cy = cover(y, height, ny, p);
    float n = 0.f, d = 0.f;
    for (int ia = 0; ia <= cy.hi - cy.lo + (cy.last >= 0); ++ia) {
        const int iy = cy.lo + ia <= cy.hi ? cy.lo + ia : cy.last;
        const int gy = nss::pnlm_grid_pos(iy, height, p);
        if (gy > y || y >= gy + p) continue;
        const float wy = nss::pnlm_tent(y - gy, p);
        for (int ib = 0; ib <= cx.hi - cx.lo + (cx.last >= 0); ++ib) {
            const int ix = cx.lo + ib <= cx.hi ? cx.lo + ib : cx.last;
            const int gx = nss::pnlm_grid_pos(ix, width, p);
            if (gx > x || x >= gx + p) continue;
            const float wxy = wy * nss::pnlm_tent(x - gx, p);
            d = d + wxy;
            n = fmaf(wxy, est[(static_cast<long long>(iy) * nx + ix) * area + (y - gy) * p + (x - gx)], n);
        }
    }
    out[static_cast<long long>(y) * pitch + x] = n / d;
}

template <int Q, int K, int MODE>
void launch_match(const PnlmPlane& pl, int nx, int ny, unsigned long long* keys, int* counts, float* est,
                  cudaStream_t stream) {
    using Tile = MatchTile<Q, K, MODE>;
    // Keep the tighter residency target local to the 192-thread tile.
    // Longer lists can spill under the same constraint.
    constexpr int MINB = [] {
        if constexpr (Tile::medium4) return 3;
        if constexpr (MODE == 1 && K > 15 && Q < 4) return 1;
        if constexpr (Q == 3) return 3;
        return Q == 2 && MODE == 1 ? 4 : 1;
    }();
    const int max_x = pl.width - 2 * Q, max_y = pl.height - 2 * Q;
    const bool clamp_x = max_x % Q != 0, clamp_y = max_y % Q != 0;
    const int lattice_cols = clamp_x ? nx - 1 : nx;
    const int lattice_rows = clamp_y ? ny - 1 : ny;
    constexpr int kRefs = Tile::width - 1, kBands = Tile::height - 1;
    const int blocks_x = (lattice_cols + kRefs - 1) / kRefs;
    const int bands = (lattice_rows + kBands - 1) / kBands;
    // Align each clamped reference with the last position that can
    // read its neighbor on the shifted lattice.
    const int shift_x = max_x - Q * (kRefs - 1), shift_y = max_y - Q * (kBands - 1);
    Passes passes{};
    int blocks = 0;
    const auto add = [&](int ox, int oy, int bx, int by_first, int nbands) {
        if (bx <= 0 || nbands <= 0) return;
        passes.pass[passes.count++] = Pass{ox, oy, bx, by_first, blocks};
        blocks += bx * nbands;
    };
    if (blocks_x > 0) add(0, 0, blocks_x, 0, bands);
    if (clamp_x) add(shift_x, 0, 1, 0, bands);
    if (clamp_y) {
        if (blocks_x > 0) add(0, shift_y, blocks_x, 0, 1);
        if (clamp_x) add(shift_x, shift_y, 1, 0, 1);
    }
    if (blocks == 0) return;
    match_kernel<Q, K, MODE, MINB><<<blocks, Tile::threads, 0, stream>>>(pl, nx, ny, passes, keys, counts, est);
    NSS_CUDA_CHECK_LAUNCH();
}

template <int Q>
void run_q(const PnlmPlane& pl, float* est, void* scratch, float* out, cudaStream_t stream) {
    const int nx = nss::pnlm_grid_count(pl.width, 2 * Q), ny = nss::pnlm_grid_count(pl.height, 2 * Q);
    const int refs = nx * ny;
    constexpr int R = 256 / nss::pnlm_lanes(4 * Q * Q);
    auto* keys = static_cast<unsigned long long*>(scratch);
    int* counts = keys ? reinterpret_cast<int*>(keys + static_cast<std::size_t>(refs) * pl.group) : nullptr;
    if (!keys) {
        // A 4x4 estimate holds eight pairs. The extra pass is worthwhile
        // there only for temporal searches, and at a=2 only for short groups.
        const bool stage = Q == 2
                               ? pl.group <= 8 && pl.count > 1 && (pl.a >= 3 || (pl.a == 2 && pl.group <= 4))
                               : pl.a >= 2 && (pl.count > 1 || pl.a == 4);
        if (stage) {
            if (pl.group <= 8) {
                launch_match<Q, 7, 3>(pl, nx, ny, nullptr, nullptr, est, stream);
            } else if constexpr (Q >= 3) {
                if (pl.group <= 12) launch_match<Q, 11, 3>(pl, nx, ny, nullptr, nullptr, est, stream);
                else launch_match<Q, 15, 3>(pl, nx, ny, nullptr, nullptr, est, stream);
            }
            weight_kernel<Q, true><<<(refs + R - 1) / R, 256, 0, stream>>>(pl, refs, nullptr, nullptr, est);
            NSS_CUDA_CHECK_LAUNCH();
        } else if (pl.group <= 8) {
            launch_match<Q, 7, 2>(pl, nx, ny, nullptr, nullptr, est, stream);
        } else if (pl.group <= 12) {
            launch_match<Q, 11, 2>(pl, nx, ny, nullptr, nullptr, est, stream);
        } else {
            launch_match<Q, 15, 2>(pl, nx, ny, nullptr, nullptr, est, stream);
        }
    } else {
        if (pl.group <= 8) launch_match<Q, 7, 1>(pl, nx, ny, keys, counts, nullptr, stream);
        else if (pl.group <= 12) launch_match<Q, 11, 1>(pl, nx, ny, keys, counts, nullptr, stream);
        else if (pl.group <= 16) launch_match<Q, 15, 1>(pl, nx, ny, keys, counts, nullptr, stream);
        else if (pl.group <= 20) launch_match<Q, 19, 1>(pl, nx, ny, keys, counts, nullptr, stream);
        else if (pl.group <= 24) launch_match<Q, 23, 1>(pl, nx, ny, keys, counts, nullptr, stream);
        else if (pl.group <= 28) launch_match<Q, 27, 1>(pl, nx, ny, keys, counts, nullptr, stream);
        else launch_match<Q, 31, 1>(pl, nx, ny, keys, counts, nullptr, stream);
        weight_kernel<Q><<<(refs + R - 1) / R, 256, 0, stream>>>(pl, refs, keys, counts, est);
        NSS_CUDA_CHECK_LAUNCH();
    }
    const dim3 t(32, 8), b((pl.width + 31) / 32, (pl.height + 7) / 8);
    gather_kernel<Q><<<b, t, 0, stream>>>(est, nx, ny, pl.width, pl.height, pl.pitch, out);
    NSS_CUDA_CHECK_LAUNCH();
}

}  // namespace

std::size_t pnlm_est_bytes(int width, int height, int block) {
    return static_cast<std::size_t>(nss::pnlm_grid_count(width, block)) * nss::pnlm_grid_count(height, block) * block *
           block * sizeof(float);
}

std::size_t pnlm_keys_bytes(int width, int height, int block, int group) {
    const std::size_t refs =
        static_cast<std::size_t>(nss::pnlm_grid_count(width, block)) * nss::pnlm_grid_count(height, block);
    return refs * group * sizeof(unsigned long long) + refs * sizeof(int);
}

bool pnlm_can_fuse(int a, int group) { return a <= 4 && group <= 16; }

void pnlm_run(const PnlmPlane& plane, float* est, void* keys, float* out, cudaStream_t stream) {
    switch (plane.block) {
    case 4: run_q<2>(plane, est, keys, out, stream); break;
    case 6: run_q<3>(plane, est, keys, out, stream); break;
    case 8: run_q<4>(plane, est, keys, out, stream); break;
    default: return;
    }
}

}  // namespace nss_cuda
