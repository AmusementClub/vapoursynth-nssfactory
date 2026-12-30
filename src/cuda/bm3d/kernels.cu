// SPDX-License-Identifier: GPL-2.0-only
#include "cuda/bm3d/kernels.hpp"
#include "cuda/bm3d/schedule.hpp"
#include "cuda/common/predictive.cuh"
#include "cuda/bm3d/dct_codelets.cuh"
#include "cuda/common/fixed_accumulate.cuh"
#include "cuda/runtime/error.hpp"

#include <cstddef>
#include <stdexcept>

namespace nss_cuda {
namespace {

constexpr float kHardLambda = 2.7f;  // nss::kBmHardLambda

// 8-point DCT-II / DCT-III butterflies (FFTW e10_8 / e01_8, the arithmetic of
// the CPU's bm3d_filter8). Each is 4x the orthonormal transform, so the 2-D
// forward scales coefficients by 16 and the round trip by 256 (the group axis
// is the orthonormal Haar): exact powers of two, applied to the threshold and
// to the result.
constexpr float kDctP414 = 0.414213562373095048801688724209698078569671875f;
constexpr float kDctP1847 = 1.847759065022573512256366378793576573644833252f;
constexpr float kDctP198 = 0.198912367379658006911597622644676228597850501f;
constexpr float kDctP1961 = 1.961570560806460898252364472268478073947867462f;
constexpr float kDctP1414 = 1.414213562373095048801688724209698078569671875f;
constexpr float kDctP668 = 0.668178637919298919997757686523080761552472251f;
constexpr float kDctP1662 = 1.662939224605090474157576755235811513477121624f;
constexpr float kDctP707 = 0.707106781186547524400844362104849039284835938f;

__device__ __forceinline__ void dct8_forward(float* b, int s) {
    const float t1 = b[0], t2 = b[7 * s];
    const float t3 = t1 - t2, tj = t1 + t2;
    const float tc = b[4 * s], td = b[3 * s];
    const float te = tc - td, tk = tc + td;
    const float t4 = b[2 * s], t5 = b[5 * s];
    const float t6 = t4 - t5;
    const float t7 = b[s], t8 = b[6 * s];
    const float t9 = t7 - t8;
    const float ta = t6 + t9, tn = t7 + t8, tf = t6 - t9, tm = t4 + t5;
    const float tb = fmaf(-kDctP707, ta, t3);
    const float tg = fmaf(-kDctP707, tf, te);
    b[3 * s] = kDctP1662 * fmaf(kDctP668, tg, tb);
    b[5 * s] = -(kDctP1662 * fmaf(-kDctP668, tb, tg));
    const float tp = tj + tk, tq = tm + tn;
    b[4 * s] = kDctP1414 * (tp - tq);
    b[0] = kDctP1414 * (tp + tq);
    const float th = fmaf(kDctP707, ta, t3);
    const float ti = fmaf(kDctP707, tf, te);
    b[s] = kDctP1961 * fmaf(-kDctP198, ti, th);
    b[7 * s] = kDctP1961 * fmaf(kDctP198, th, ti);
    const float tl = tj - tk, to = tm - tn;
    b[2 * s] = kDctP1847 * fmaf(-kDctP414, to, tl);
    b[6 * s] = kDctP1847 * fmaf(kDctP414, tl, to);
}

__device__ __forceinline__ void dct8_inverse(float* b, int s) {
    const float t1 = kDctP1414 * b[0];
    const float t2 = b[4 * s];
    const float t3 = fmaf(kDctP1414, t2, t1);
    const float tj = fmaf(-kDctP1414, t2, t1);
    const float t4 = b[2 * s], t5 = b[6 * s];
    const float t6 = fmaf(kDctP414, t5, t4);
    const float tk = kDctP414 * t4 - t5;
    const float t8 = b[s], td = b[7 * s], t9 = b[5 * s], ta = b[3 * s];
    const float tb = t9 + ta, te = ta - t9;
    const float tc = fmaf(kDctP707, tb, t8);
    const float tn = fmaf(-kDctP707, te, td);
    const float tf = fmaf(kDctP707, te, td);
    const float tm = fmaf(-kDctP707, tb, t8);
    const float t7 = fmaf(kDctP1847, t6, t3);
    const float tg = fmaf(kDctP198, tf, tc);
    b[7 * s] = fmaf(-kDctP1961, tg, t7);
    b[0] = fmaf(kDctP1961, tg, t7);
    const float tp = fmaf(-kDctP1847, tk, tj);
    const float tq = fmaf(kDctP668, tm, tn);
    b[5 * s] = fmaf(-kDctP1662, tq, tp);
    b[2 * s] = fmaf(kDctP1662, tq, tp);
    const float th = fmaf(-kDctP1847, t6, t3);
    const float ti = fmaf(-kDctP198, tc, tf);
    b[3 * s] = fmaf(-kDctP1961, ti, th);
    b[4 * s] = fmaf(kDctP1961, ti, th);
    const float tl = fmaf(kDctP1847, tk, tj);
    const float to = fmaf(-kDctP668, tn, tm);
    b[6 * s] = fmaf(-kDctP1662, to, tl);
    b[s] = fmaf(kDctP1662, to, tl);
}

// --- Every other shape: one block per group, sizes known at compile time ----
//
// The cube lives in shared memory when it fits (it is written to `values`
// once at the end), the block has as many threads as a transform pass has
// lines, and the line transforms are butterflies wherever one exists.

// Orthonormal 2- and 4-point DCT-II / DCT-III as the matrix product the CPU
// uses for these sizes (same terms in the same order).
constexpr float kDct4A = 0.653281482438188263928322f;  // cos(pi / 8) / sqrt(2)
constexpr float kDct4B = 0.270598050073098492199862f;  // sin(pi / 8) / sqrt(2)

template <int N>
__device__ __forceinline__ constexpr float dct_small_term(int k, int j) {
    if constexpr (N == 2) {
        constexpr float t[2][2] = {{kDctP707, kDctP707}, {kDctP707, -kDctP707}};
        return t[k][j];
    } else {
        constexpr float t[4][4] = {{0.5f, 0.5f, 0.5f, 0.5f},
                                   {kDct4A, kDct4B, -kDct4B, -kDct4A},
                                   {0.5f, -0.5f, -0.5f, 0.5f},
                                   {kDct4B, -kDct4A, kDct4A, -kDct4B}};
        return t[k][j];
    }
}

template <int N>
__device__ __forceinline__ void dct_small(float* base, int stride, bool inverse) {
    float in[N];
#pragma unroll
    for (int j = 0; j < N; ++j) in[j] = base[j * stride];
#pragma unroll
    for (int k = 0; k < N; ++k) {
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            acc = fmaf(inverse ? dct_small_term<N>(j, k) : dct_small_term<N>(k, j), in[j], acc);
        }
        base[k * stride] = acc;
    }
}

// Scale of dct_line_fixed<N> against the orthonormal transform.
template <int N>
constexpr float kLineScale = N == 8 ? 4.f : 1.f;

template <int N>
__device__ __forceinline__ void dct_line_fixed(float* base, int stride, bool inverse) {
    if constexpr (N == 1) {
        return;
    } else if constexpr (N == 8) {
        if (inverse) {
            dct8_inverse(base, stride);
        } else {
            dct8_forward(base, stride);
        }
    } else if constexpr (N == 12 || N == 16 || N == 32 || N == 64) {
        float in[8 * N], out[8 * N];
#pragma unroll
        for (int k = 0; k < N; ++k) in[8 * k] = base[k * stride];
        if constexpr (N == 12) {
            inverse ? codelet::nss_dct12_inv_is8(0, in, out) : codelet::nss_dct12_fwd_is8(0, in, out);
        } else if constexpr (N == 16) {
            inverse ? codelet::nss_dct16_inv_is8(0, in, out) : codelet::nss_dct16_fwd_is8(0, in, out);
        } else if constexpr (N == 32) {
            inverse ? codelet::nss_dct32_inv_is8(0, in, out) : codelet::nss_dct32_fwd_is8(0, in, out);
        } else {
            inverse ? codelet::nss_dct64_inv_is8(0, in, out) : codelet::nss_dct64_fwd_is8(0, in, out);
        }
#pragma unroll
        for (int k = 0; k < N; ++k) base[k * stride] = out[8 * k];
    } else {
        dct_small<N>(base, stride, inverse);  // 2 and 4
    }
}

// The group-axis transform (noise profile 1, semantic version 3): the
// orthonormal Haar transform of N samples (a power of two) at `stride`, in
// the CPU's in-place layout (HaarLines): level h pairs the samples h apart
// (sum to the lower, difference to the upper), the DC stays at sample 0; the
// forward transform scales last, the inverse first.
__host__ __device__ constexpr float haar_scale(int n, int j) {
    int e = 0;
    if (j == 0) {
        while ((1 << e) < n) ++e;
    } else {
        while (((j >> e) & 1) == 0) ++e;
        ++e;
    }
    float f = 1.f;
    for (int i = 0; i < e / 2; ++i) f *= 0.5f;
    return e % 2 ? f * 0.707106781186547524400844362104849039f : f;
}

template <int N>
__device__ __forceinline__ void haar_line(float* base, int stride, bool inverse) {
    if constexpr (N > 1) {
        float x[N];
#pragma unroll
        for (int j = 0; j < N; ++j) x[j] = inverse ? base[j * stride] * haar_scale(N, j) : base[j * stride];
        if (inverse) {
#pragma unroll
            for (int h = N / 2; h >= 1; h >>= 1) {
#pragma unroll
                for (int i = 0; i < N; i += 2 * h) {
                    const float a = x[i], b = x[i + h];
                    x[i] = a + b;
                    x[i + h] = a - b;
                }
            }
        } else {
#pragma unroll
            for (int h = 1; h < N; h <<= 1) {
#pragma unroll
                for (int i = 0; i < N; i += 2 * h) {
                    const float a = x[i], b = x[i + h];
                    x[i] = a + b;
                    x[i + h] = a - b;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < N; ++j) base[j * stride] = inverse ? x[j] : x[j] * haar_scale(N, j);
    }
}

// Sum over the block of one value per thread: lanes by shuffles, then the
// warps in order. Fixed shape for a fixed block size. blockDim is a multiple
// of 32.
template <class T>
__device__ __forceinline__ T block_total(T value, T* per_warp) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(0xffffffffu, value, offset);
    if ((threadIdx.x & 31) == 0) per_warp[threadIdx.x >> 5] = value;
    __syncthreads();
    T total = 0;
    for (int w = 0; w < static_cast<int>(blockDim.x >> 5); ++w) total += per_warp[w];
    __syncthreads();
    return total;
}

template <int B, int G>
__device__ __forceinline__ void transform_cube(float* cube, bool inverse) {
    constexpr int kArea = B * B;
    const int tid = threadIdx.x, threads = blockDim.x;
    if (inverse) {
        for (int f = tid; f < kArea; f += threads) haar_line<G>(cube + f, kArea, true);
        __syncthreads();
    }
    for (int i = tid; i < G * B; i += threads) dct_line_fixed<B>(cube + i * B, 1, inverse);
    __syncthreads();
    for (int i = tid; i < G * B; i += threads) dct_line_fixed<B>(cube + (i / B) * kArea + i % B, B, inverse);
    __syncthreads();
    if (!inverse) {
        for (int f = tid; f < kArea; f += threads) haar_line<G>(cube + f, kArea, false);
        __syncthreads();
    }
}

constexpr int kMaxWarps = 8;  // blocks of the shape kernels have at most 256 threads

template <int B, int G>
__global__ void __launch_bounds__(256) group_shape_kernel(Bm3dGroupArgs a, bool in_shared) {
    extern __shared__ float staged[];  // cube, then the reference cube; empty when !in_shared
    __shared__ float fsum[kMaxWarps];
    __shared__ int isum[kMaxWarps];
    constexpr int kArea = B * B, kCube = G * kArea;
    constexpr float kScale = kLineScale<B> * kLineScale<B>;  // the group-axis Haar is orthonormal
    const int r = blockIdx.x, tid = threadIdx.x, threads = blockDim.x;
    float* const out = a.fused.num ? nullptr : a.values + static_cast<long long>(r) * kCube;
    float* const cube = in_shared ? staged : out;
    float* const refc = !a.ref ? nullptr : in_shared ? staged + kCube : a.ref_cube + static_cast<long long>(r) * kCube;
    const DeviceMatch* m = a.matches + static_cast<long long>(r) * G;
    const int kk = min(a.counts[r], G);

    for (int i = tid; i < kCube; i += threads) {
        const int g = i / kArea, p = i % kArea;
        float v = 0.f, rv = 0.f;
        if (g < kk) {
            const long long offset =
                a.plane_offset + static_cast<long long>(m[g].y + p / B) * a.pitch + m[g].x + p % B;
            v = a.src[m[g].t][offset];
            if (refc) rv = a.ref[m[g].t][offset];
        }
        cube[i] = v;
        if (refc) refc[i] = rv;
    }
    __syncthreads();
    transform_cube<B, G>(cube, false);
    if (refc) transform_cube<B, G>(refc, false);

    float weight;
    if (refc) {
        const float sig2 = kScale * kScale * a.sigma * a.sigma;
        float w2 = 0.f;
        for (int i = tid; i < kCube; i += threads) {
            float w = 1.f;
            if (i != 0) {
                const float q = refc[i] * refc[i];
                w = q + sig2 > 0.f ? q / (q + sig2) : 0.f;
            }
            cube[i] *= w;
            w2 = fmaf(w, w, w2);
        }
        weight = 1.f / fmaxf(block_total(w2, fsum), 1e-12f);
    } else {
        const float thr = kScale * kHardLambda * a.sigma;
        int kept = 0;
        for (int i = tid; i < kCube; i += threads) {
            if (i != 0 && fabsf(cube[i]) < thr) {
                cube[i] = 0.f;
            } else {
                ++kept;
            }
        }
        weight = 1.f / static_cast<float>(max(block_total(kept, isum), 1));
    }
    transform_cube<B, G>(cube, true);
    constexpr float kUnscale = 1.f / (kScale * kScale);
    if (a.fused.num) {  // the cube is in shared memory (launch_shape)
        for (int i = tid; i < kCube; i += threads) {
            const int g = i / kArea, p = i % kArea;
            if (g >= kk) continue;
            const int slice = fixed_slice(a.fused, m[g].t);
            if (slice < 0) continue;
            const long long at = slice * static_cast<long long>(a.fused.slice_step) +
                                 static_cast<long long>(m[g].y + p / B) * a.fused.pitch + m[g].x + p % B;
            fixed_add(a.fused.num, at, weight * (cube[i] * kUnscale));
            if (p == 0) fixed_add(a.fused.den, at, weight);
        }
        return;
    }
    if (in_shared) {
        for (int i = tid; i < kCube; i += threads) out[i] = cube[i] * kUnscale;
    } else if (kUnscale != 1.f) {
        for (int i = tid; i < kCube; i += threads) out[i] *= kUnscale;
    }
    for (int g = tid; g < G; g += threads) {
        a.patches[static_cast<long long>(r) * G + g] =
            g < kk ? AggregatePatch{m[g].x, m[g].y, m[g].t, weight} : AggregatePatch{0, 0, -1, 0.f};
    }
}

constexpr std::size_t kCubeSharedBytes = 24 * 1024;  // per block; larger cubes stay in `values`

std::size_t cube_bytes(int block, int group, bool wiener) {
    return static_cast<std::size_t>(group) * block * block * sizeof(float) * (wiener ? 2 : 1);
}

// The cooperative Wiener reduction must reproduce these virtual threads.
__host__ __device__ constexpr int group_shape_threads(int block, int group) {
    const int lines = group * block > block * block ? group * block : block * block;
    return lines >= 256 ? 256 : (lines + 31) / 32 * 32;
}

template <int B, int G>
void launch_shape(const Bm3dGroupArgs& args, cudaStream_t stream) {
    const std::size_t bytes = cube_bytes(B, G, args.ref != nullptr);
    const bool in_shared = bytes <= kCubeSharedBytes;
    if (args.fused.num && !in_shared) throw std::logic_error("nss_cuda: BM3D shape cannot aggregate in the kernel");
    constexpr int threads = group_shape_threads(B, G);
    group_shape_kernel<B, G><<<args.batch, threads, in_shared ? bytes : 0, stream>>>(args, in_shared);
}

template <int B>
bool launch_block(const Bm3dGroupArgs& args, cudaStream_t stream) {
    switch (args.group) {
    case 1: launch_shape<B, 1>(args, stream); return true;
    case 2: launch_shape<B, 2>(args, stream); return true;
    case 4: launch_shape<B, 4>(args, stream); return true;
    case 8: launch_shape<B, 8>(args, stream); return true;
    case 16: launch_shape<B, 16>(args, stream); return true;
    case 32: launch_shape<B, 32>(args, stream); return true;
    case 64: launch_shape<B, 64>(args, stream); return true;
    default: return false;
    }
}

bool launch_shapes(const Bm3dGroupArgs& args, cudaStream_t stream) {
    switch (args.block) {
    case 1: return launch_block<1>(args, stream);
    case 2: return launch_block<2>(args, stream);
    case 4: return launch_block<4>(args, stream);
    case 8: return launch_block<8>(args, stream);
    case 12: return launch_block<12>(args, stream);
    case 16: return launch_block<16>(args, stream);
    case 32: return launch_block<32>(args, stream);
    default: return false;
    }
}

// Step four: seven adjacent references share eight four-column sums.
// The eighth quartet supplies the right half of the seventh reference.
// Keep the FMA sequence and the three levels of the original XOR reduction.
__global__ void first_columns(TemporalWindow tw, RasterGrid grid, int W, int H, int begin, int count,
                              unsigned long long* out) {
    using U = unsigned long long;
    constexpr int R = 7, L = 4;
    const int t = tw.t0 + (blockIdx.y ? 1 : -1);
    if (t < tw.valid_begin || t >= tw.valid_end) return;
    const float* a = tw.frames[tw.t0];
    const float* b = tw.frames[t];
    const int nx = grid.nx;
    const int row = begin / nx + blockIdx.z;
    const int r = (blockIdx.x * 4 + threadIdx.x / 32) * R + threadIdx.x % 32 / L;
    const int rr = row * nx + r - begin;
    const int x = r * 4, y = grid.y(row * nx);
    const int sub = threadIdx.x % L;
    const bool live = threadIdx.x % 32 < R * L && r < nx && rr >= 0 && rr < count;
    out += blockIdx.y * 2LL * count;
    float ref[8];
#pragma unroll
    for (int i = 0; i < 8; i++) ref[i] = a[(y + i) * static_cast<long long>(W) + min(x + sub, W - 1)];
    U best = ~0ull, next = ~0ull;
    for (int dx = -4; dx <= 4; dx++) {
        int sx = min(max(x + sub + dx, 0), W - 1);
        float v[16];
#pragma unroll
        for (int k = 0; k < 16; k++) v[k] = b[min(max(y - 4 + k, 0), H - 1) * static_cast<long long>(W) + sx];
        float t[9];
#pragma unroll
        for (int j = 0; j < 9; j++) {
            float q = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                float d = ref[k] - v[k + j];
                q = fmaf(d, d, q);
            }
            t[j] = q;
        }
#pragma unroll
        for (int bit = 1; bit < L; bit *= 2) {
#pragma unroll
            for (int j = 0; j < 8; j += 2 * bit) {
                float lo = t[j], hi = t[j + bit];
                t[j] = ((sub & bit) ? hi : lo) + __shfl_xor_sync(kAllLanes, (sub & bit) ? lo : hi, bit);
            }
            t[8] += __shfl_xor_sync(kAllLanes, t[8], bit);
        }
#pragma unroll
        for (int j = 0; j <= 8; j += L) {
            float sum = t[j];
            sum += __shfl_down_sync(kAllLanes, t[j], 4);
            int xx = x + dx, yy = y - 4 + j + sub;
            if (j + sub < 9 && xx >= 0 && xx <= W - 8 && yy >= 0 && yy <= H - 8) {
                U key = U(min(__float_as_uint(sum), kLaneInfinity)) << 32 | lane_position(xx, yy);
                next = min(next, max(key, best));
                best = min(best, key);
            }
        }
    }
#pragma unroll
    for (int bit = 1; bit < L; bit *= 2) {
        U p = __shfl_xor_sync(kAllLanes, best, bit), q = __shfl_xor_sync(kAllLanes, next, bit);
        next = min(min(next, q), max(best, p));
        best = min(best, p);
    }
    if (live && sub < 2) out[rr * 2LL + sub] = sub ? next : best;
}

// --- Shapes whose cube fits registers: one warp filters 32 / B groups -------
//
// Lane l serves group l / B with sub-lane j = l % B and holds G * B samples
// v[p * B + r]: patch p, row r, column j. The transforms along r and p run in
// registers; the one along the columns runs after a B x B transposition
// across the group's lanes through a small shared buffer.
constexpr int kWarpStride = 33;  // one more than the warp: conflict-free banks both ways

// Transposes, for every p, the B x B matrix whose columns are the lanes of a
// group: v[p * B + i] of sub-lane j <-> v[p * B + j] of sub-lane i.
template <int B, int G>
__device__ __forceinline__ void transpose_lanes(float* v, float* buffer, int lane) {
    const int sub = lane % B, base = lane - sub;
#pragma unroll
    for (int p = 0; p < G; ++p) {
#pragma unroll
        for (int i = 0; i < B; ++i) buffer[i * kWarpStride + lane] = v[p * B + i];
        __syncwarp();
#pragma unroll
        for (int i = 0; i < B; ++i) v[p * B + i] = buffer[sub * kWarpStride + base + i];
        __syncwarp();
    }
}

// Loads the lane's column of the group's patches from `planes` (zero for the
// slots beyond the group's count) and applies the forward transform. On
// return the lane is the row frequency and the index within a patch the
// column frequency: the DC coefficient is v[0] of sub-lane 0.
template <int B, int G>
__device__ __forceinline__ void forward_lanes(float* v, const float* const* planes, long long plane_offset,
                                              const DeviceMatch* m, int kk, int pitch, float* buffer, int lane) {
    const int sub = lane % B;
#pragma unroll
    for (int p = 0; p < G; ++p) {
        const DeviceMatch& mp = m[p < kk ? p : 0];
        const float* at = planes[mp.t] + plane_offset + static_cast<long long>(mp.y) * pitch + mp.x + sub;
#pragma unroll
        for (int row = 0; row < B; ++row) v[p * B + row] = p < kk ? at[row * pitch] : 0.f;
    }
#pragma unroll
    for (int p = 0; p < G; ++p) dct_line_fixed<B>(v + p * B, 1, false);  // down the lane's column
#pragma unroll
    for (int row = 0; row < B; ++row) haar_line<G>(v + row, B, false);  // group axis
    transpose_lanes<B, G>(v, buffer, lane);
#pragma unroll
    for (int p = 0; p < G; ++p) dct_line_fixed<B>(v + p * B, 1, false);  // along the row the lane now holds
}

// Sum over the B lanes of a group (B a power of two).
template <int B, class T>
__device__ __forceinline__ T group_total(T value) {
#pragma unroll
    for (int offset = 1; offset < B; offset <<= 1) value += __shfl_xor_sync(0xffffffffu, value, offset);
    return value;
}

// Fused: the kernel adds its weighted patches to a.fused instead of storing
// them. A separate instantiation, so that the storing kernel's register
// allocation is not disturbed.
template <int B, int G, bool Wiener, bool Fused>
__device__ __forceinline__ void filter_warp(Bm3dGroupArgs a, const DeviceMatch* m, int kk) {
    __shared__ float buffer[B * kWarpStride];
    constexpr int kLane = G * B, kCube = G * B * B, kPerWarp = 32 / B;
    constexpr float kScale = kLineScale<B> * kLineScale<B>;  // the group-axis Haar is orthonormal
    const int lane = threadIdx.x, sub = lane % B;
    const int r = blockIdx.x * kPerWarp + lane / B;
    const bool live = r < a.batch;
    float v[kLane];
    float weight;
    if constexpr (Wiener) {
        // Gains from the reference cube, parked in shared memory while the
        // registers transform the noisy cube.
        __shared__ float gains[32 * kLane];
        // For B8/G8 and B8/G16 a warp accesses one coefficient at a time. Give
        // each lane its own bank for both the store and the reload.
        constexpr bool interleave = B == 8 && (G == 8 || G == 16);
        constexpr int gain_stride = interleave ? 32 : 1;
        float* gain = gains + (interleave ? lane : lane * kLane);
        forward_lanes<B, G>(v, a.ref, a.plane_offset, m, kk, a.pitch, buffer, lane);
        const float sig2 = kScale * kScale * a.sigma * a.sigma;
        float w2 = 0.f;
#pragma unroll
        for (int i = 0; i < kLane; ++i) {
            const float q = v[i] * v[i];
            const float w = (i == 0 && sub == 0) ? 1.f : q + sig2 > 0.f ? q / (q + sig2) : 0.f;
            gain[i * gain_stride] = w;
            w2 = fmaf(w, w, w2);
        }
        weight = 1.f / fmaxf(group_total<B>(w2), 1e-12f);
        forward_lanes<B, G>(v, a.src, a.plane_offset, m, kk, a.pitch, buffer, lane);
#pragma unroll
        for (int i = 0; i < kLane; ++i) v[i] *= gain[i * gain_stride];
    } else {
        forward_lanes<B, G>(v, a.src, a.plane_offset, m, kk, a.pitch, buffer, lane);
        const float thr = kScale * kHardLambda * a.sigma;
        int kept = 0;
#pragma unroll
        for (int i = 0; i < kLane; ++i) {
            const bool keep = (i == 0 && sub == 0) || !(fabsf(v[i]) < thr);
            v[i] = keep ? v[i] : 0.f;
            kept += keep;
        }
        weight = 1.f / static_cast<float>(max(group_total<B>(kept), 1));
    }
#pragma unroll
    for (int p = 0; p < G; ++p) dct_line_fixed<B>(v + p * B, 1, true);
    transpose_lanes<B, G>(v, buffer, lane);
#pragma unroll
    for (int row = 0; row < B; ++row) haar_line<G>(v + row, B, true);
#pragma unroll
    for (int p = 0; p < G; ++p) dct_line_fixed<B>(v + p * B, 1, true);
    if (!live) return;
    constexpr float kUnscale = 1.f / (kScale * kScale);
    if constexpr (Fused) {
#pragma unroll
        for (int p = 0; p < G; ++p) {
            if (p >= kk) continue;
            const int slice = fixed_slice(a.fused, m[p].t);
            if (slice < 0) continue;
            const long long at = slice * static_cast<long long>(a.fused.slice_step) +
                                 static_cast<long long>(m[p].y) * a.fused.pitch + m[p].x + sub;
#pragma unroll
            for (int row = 0; row < B; ++row) {
                fixed_add(a.fused.num, at + row * a.fused.pitch, weight * (v[p * B + row] * kUnscale));
            }
            if (sub == 0) fixed_add(a.fused.den, at, weight);
        }
        return;
    }
    float* cube = a.values + static_cast<long long>(r) * kCube + sub;
#pragma unroll
    for (int p = 0; p < G; ++p) {
#pragma unroll
        for (int row = 0; row < B; ++row) cube[p * B * B + row * B] = v[p * B + row] * kUnscale;
    }
    for (int g = sub; g < G; g += B) {
        a.patches[static_cast<long long>(r) * G + g] =
            g < kk ? AggregatePatch{m[g].x, m[g].y, m[g].t, weight} : AggregatePatch{0, 0, -1, 0.f};
    }
}

template <int B, int G, bool Wiener, bool Fused>
__global__ void __launch_bounds__(32) group_warp_kernel(Bm3dGroupArgs a) {
    const int r = blockIdx.x * (32 / B) + threadIdx.x / B;
    const int rr = r < a.batch ? r : a.batch - 1;  // idle lanes mirror the last group and store nothing
    const DeviceMatch* m = a.matches + static_cast<long long>(rr) * G;
    const int kk = min(a.counts[rr], G);
    filter_warp<B, G, Wiener, Fused>(a, m, kk);
}

__global__ void __launch_bounds__(32) predict_groups(Bm3dGroupArgs a, MatchGeometry g, TemporalWindow tw,
                                                   RasterGrid grid, int begin, const unsigned long long* pairs) {
    // Four disjoint groups per warp. Even the tail participates in all shuffles.
    __shared__ DeviceMatch list[32];
    DeviceMatch* dst = list + 8 * (threadIdx.x / 8);
    const int n = predictive_lanes<8, 8, 1, true, true, 1>(g, tw, grid, begin, a.batch, a.matches, a.counts,
                                                           true, dst, pairs);
    __syncwarp();
    filter_warp<8, 8, false, true>(a, dst, n);
}

template <int B, int G, bool Wiener>
void launch_warp_stage(const Bm3dGroupArgs& args, cudaStream_t stream) {
    const unsigned blocks = static_cast<unsigned>((args.batch + 32 / B - 1) / (32 / B));
    if (args.fused.num) {
        group_warp_kernel<B, G, Wiener, true><<<blocks, 32, 0, stream>>>(args);
    } else {
        group_warp_kernel<B, G, Wiener, false><<<blocks, 32, 0, stream>>>(args);
    }
}

template <int B, int G>
void launch_warp(const Bm3dGroupArgs& args, cudaStream_t stream) {
    if (args.ref) {
        launch_warp_stage<B, G, true>(args, stream);
    } else {
        launch_warp_stage<B, G, false>(args, stream);
    }
}

// Original warp class. Cooperative dispatch also uses this to preserve
// transform order and the aggregation policy, even when it replaces a warp.
constexpr bool warp_serves(int block, int group, bool wiener) {
    switch (block * 100 + group) {
    case 402: case 404: case 408: case 416: case 432:
    case 802: case 804: case 808: case 816:
    case 1602: case 1604: case 1608: case 1616:
        return true;
    case 464: case 832: case 1632:
        return !wiener;
    default:
        return false;
    }
}

// Cooperative filtering for register-heavy groups. Geometry and storage are
// template constants; all group layouts retain the original transform order.
constexpr int coop_min(int a, int b) { return a < b ? a : b; }
constexpr int coop_max(int a, int b) { return a > b ? a : b; }
constexpr int coop_floor_power2(int n) {
    int result = 1;
    while (result * 2 <= n) result *= 2;
    return result;
}
constexpr int coop_ceil_power2(int n) {
    int result = 1;
    while (result < n) result *= 2;
    return result;
}

template <int B, int G, bool Wiener, bool WarpOrder>
struct CooperativeLayout {
    static constexpr int kPitch = B <= 4 ? 4 : B <= 8 ? 8 : B <= 16 ? 16 : 32;
    static constexpr int kArea = B * B;
    static constexpr int kCube = G * kArea;
    static constexpr int kPhysical = G * B * kPitch;
    // Use only the workspace already provided by the original planner.
    static constexpr bool kLocalGains = Wiener && (B == 8 || B == 16) && G == 32;
    static constexpr bool kSharedGains =
        Wiener && !kLocalGains && (WarpOrder || 2 * kCube * sizeof(float) <= kCubeSharedBytes);
    static constexpr int kStorage = kPhysical + (kSharedGains ? kCube : 0);
    static constexpr int kCapacity = 8192 / kStorage;
    static constexpr int kDesiredGroups = coop_max(1, (128 + kArea - 1) / kArea);
    static constexpr int kGroups = coop_max(1, coop_floor_power2(coop_min(8, coop_min(kCapacity, kDesiredGroups))) / 2);
    static constexpr int kThreads =
        kLocalGains ? kArea : coop_min(256, coop_max(128, coop_ceil_power2(kGroups * coop_min(kArea, B * G))));
};

template <int B, class Layout>
__device__ __forceinline__ int cooperative_index(int slot, int patch, int row, int column) {
    // The patch bits supply the bank bits missing from a short row. The
    // physical pitch also covers B12's unused columns, so this is bijective
    // over every logical sample without requiring B itself to be a power of two.
    const int index = patch * B * Layout::kPitch + row * Layout::kPitch + column;
    const int swizzle = (patch & (32 / Layout::kPitch - 1)) * Layout::kPitch + row;
    return slot * Layout::kStorage + (index ^ swizzle);
}

template <int G>
__device__ __forceinline__ void cooperative_haar_after_pairs(float* values) {
#pragma unroll
    for (int half = 2; half < G; half <<= 1) {
#pragma unroll
        for (int i = 0; i < G; i += 2 * half) {
            const float a = values[i], b = values[i + half];
            values[i] = a + b;
            values[i + half] = a - b;
        }
    }
#pragma unroll
    for (int i = 0; i < G; ++i) values[i] *= haar_scale(G, i);
}

// Avoid keeping a second private N-element array live across the Haar
// stages. Pairing, normalization factors and operation order are unchanged.
template <int N, bool Inverse>
__device__ __forceinline__ void cooperative_haar_inplace(float* values) {
    if constexpr (Inverse) {
#pragma unroll
        for (int i = 0; i < N; ++i) values[i] *= haar_scale(N, i);
#pragma unroll
        for (int half = N / 2; half >= 1; half >>= 1) {
#pragma unroll
            for (int i = 0; i < N; i += 2 * half) {
                const float a = values[i], b = values[i + half];
                values[i] = a + b;
                values[i + half] = a - b;
            }
        }
    } else {
#pragma unroll
        for (int half = 1; half < N; half <<= 1) {
#pragma unroll
            for (int i = 0; i < N; i += 2 * half) {
                const float a = values[i], b = values[i + half];
                values[i] = a + b;
                values[i + half] = a - b;
            }
        }
#pragma unroll
        for (int i = 0; i < N; ++i) values[i] *= haar_scale(N, i);
    }
}

// Axis 0 is x, 1 is y, 2 is the group axis. Each phase redistributes its
// lines over the whole CTA, including all packed groups.
template <int B, int G, class Layout, int Axis, bool Inverse, bool FirstPairDone = false>
__device__ __forceinline__ void cooperative_axis(float* tile) {
    constexpr int kLines = Axis == 2 ? B * B : G * B;
    constexpr int kLength = Axis == 2 ? G : B;
    for (int work = threadIdx.x; work < Layout::kGroups * kLines; work += Layout::kThreads) {
        const int slot = work / kLines, line = work % kLines;
        float values[kLength];
#pragma unroll
        for (int i = 0; i < kLength; ++i) {
            const int patch = Axis == 2 ? i : line / B;
            const int row = Axis == 0 ? line % B : Axis == 1 ? i : line / B;
            const int column = Axis == 0 ? i : line % B;
            values[i] = tile[cooperative_index<B, Layout>(slot, patch, row, column)];
        }
        if constexpr (Axis == 2) {
            if constexpr (FirstPairDone && !Inverse)
                cooperative_haar_after_pairs<G>(values);
            else
                cooperative_haar_inplace<G, Inverse>(values);
        } else {
            dct_line_fixed<B>(values, 1, Inverse);
        }
#pragma unroll
        for (int i = 0; i < kLength; ++i) {
            const int patch = Axis == 2 ? i : line / B;
            const int row = Axis == 0 ? line % B : Axis == 1 ? i : line / B;
            const int column = Axis == 0 ? i : line % B;
            tile[cooperative_index<B, Layout>(slot, patch, row, column)] = values[i];
        }
    }
    __syncthreads();
}

template <int B, int G, class Layout, bool Reference, bool WarpOrder>
__device__ __forceinline__ void cooperative_load(float* tile, Bm3dGroupArgs args) {
    constexpr int kPairs = WarpOrder ? 2 : 1;
    constexpr int kLines = G / kPairs * B;
    const float* const* planes = Reference ? args.ref : args.src;
    for (int work = threadIdx.x; work < Layout::kGroups * kLines; work += Layout::kThreads) {
        const int slot = work / kLines, line = work % kLines;
        const int group = blockIdx.x * Layout::kGroups + slot;
        const int count = group < args.batch ? min(args.counts[group], G) : 0;
        const int first_patch = line / B * kPairs, coordinate = line % B;
        float values[kPairs][B];
#pragma unroll
        for (int pair = 0; pair < kPairs; ++pair) {
            const int patch = first_patch + pair;
            const float* source = nullptr;
            if (patch < count) {
                const DeviceMatch match = args.matches[static_cast<long long>(group) * G + patch];
                source = planes[match.t] + args.plane_offset + static_cast<long long>(match.y) * args.pitch + match.x;
            }
#pragma unroll
            for (int i = 0; i < B; ++i) {
                const int offset = WarpOrder ? i * args.pitch + coordinate : coordinate * args.pitch + i;
                values[pair][i] = patch < count ? source[offset] : 0.f;
            }
            dct_line_fixed<B>(values[pair], 1, false);
        }
#pragma unroll
        for (int i = 0; i < B; ++i) {
            if constexpr (WarpOrder) {
                tile[cooperative_index<B, Layout>(slot, first_patch, i, coordinate)] = values[0][i] + values[1][i];
                tile[cooperative_index<B, Layout>(slot, first_patch + 1, i, coordinate)] = values[0][i] - values[1][i];
            } else {
                tile[cooperative_index<B, Layout>(slot, first_patch, coordinate, i)] = values[0][i];
            }
        }
    }
    __syncthreads();
}

template <class Layout>
__device__ __forceinline__ int cooperative_gain_index(int slot, int index) {
    if constexpr (Layout::kPhysical == Layout::kCube) {
        const int patch = index / Layout::kArea;
        // With no padding the pitch equals the logical block width.
        constexpr int b = Layout::kPitch;
        const int row = index / b % b;
        return index ^ ((patch & (32 / b - 1)) * b + row) ^ ((slot * b) & 31);
    }
    return index;
}

template <class Layout>
__device__ __forceinline__ void cooperative_store_gain(float* tile, Bm3dGroupArgs args, int slot, int index,
                                                       float value) {
    if constexpr (Layout::kSharedGains)
        tile[slot * Layout::kStorage + Layout::kPhysical + cooperative_gain_index<Layout>(slot, index)] = value;
    else {
        const int group = blockIdx.x * Layout::kGroups + slot;
        if (group < args.batch) args.ref_cube[static_cast<long long>(group) * Layout::kCube + index] = value;
    }
}

template <class Layout>
__device__ __forceinline__ float cooperative_gain(const float* tile, Bm3dGroupArgs args, int slot, int index) {
    if constexpr (Layout::kSharedGains)
        return tile[slot * Layout::kStorage + Layout::kPhysical + cooperative_gain_index<Layout>(slot, index)];
    else {
        const int group = blockIdx.x * Layout::kGroups + slot;
        return group < args.batch ? args.ref_cube[static_cast<long long>(group) * Layout::kCube + index] : 0.f;
    }
}

template <int B, class Layout>
__device__ __forceinline__ void cooperative_reference(float* tile, Bm3dGroupArgs args) {
    constexpr float kScale = kLineScale<B> * kLineScale<B>;
    // Preserve the baseline rounded sigma squared before adding reference energy.
    const float sigma2 = __fmul_rn(kScale * kScale * args.sigma, args.sigma);
#pragma unroll
    for (int slot = 0; slot < Layout::kGroups; ++slot) {
        for (int index = threadIdx.x; index < Layout::kCube; index += Layout::kThreads) {
            const int patch = index / (B * B), pixel = index % (B * B);
            const float reference = tile[cooperative_index<B, Layout>(slot, patch, pixel / B, pixel % B)];
            const float square = reference * reference;
            const float gain = index == 0 ? 1.f : square + sigma2 > 0.f ? square / (square + sigma2) : 0.f;
            cooperative_store_gain<Layout>(tile, args, slot, index, gain);
        }
    }
    __syncthreads();
}

template <int B, int G, class Layout>
__device__ __forceinline__ void cooperative_wiener_weights(float* tile, Bm3dGroupArgs args, float* weights) {
    const int thread = threadIdx.x;
    // Virtual original threads retain each FMA chain and warp-reduction
    // tree even when this CTA uses a different number of physical threads.
    constexpr int kOriginal = group_shape_threads(B, G);
    for (int work = thread; work < Layout::kGroups * kOriginal; work += Layout::kThreads) {
        const int slot = work / kOriginal, original = work % kOriginal;
        float sum = 0.f;
        for (int index = original; index < Layout::kCube; index += kOriginal) {
            const float gain = cooperative_gain<Layout>(tile, args, slot, index);
            sum = fmaf(gain, gain, sum);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        if ((original & 31) == 0) tile[slot * Layout::kStorage + original / 32] = sum;
    }
    __syncthreads();
#pragma unroll
    for (int slot = 0; slot < Layout::kGroups; ++slot) {
        float sum = 0.f;
#pragma unroll
        for (int warp = 0; warp < kOriginal / 32; ++warp) sum += tile[slot * Layout::kStorage + warp];
        weights[slot] = 1.f / fmaxf(sum, 1e-12f);
    }
    __syncthreads();
}

template <int B, int G, class Layout>
__device__ __forceinline__ void cooperative_basic_weights(float* tile, const int* kept, float* weights) {
    // Reuse the first few cube cells for warp totals, restoring their values
    // before inverse transforms. No extra shared allocation crosses 32 KiB.
    constexpr int kWarps = Layout::kThreads / 32;
    const int thread = threadIdx.x;
    float saved[Layout::kGroups];
#pragma unroll
    for (int slot = 0; slot < Layout::kGroups; ++slot) {
        if (thread < kWarps) saved[slot] = tile[cooperative_index<B, Layout>(slot, 0, thread / B, thread % B)];
    }
    __syncthreads();
#pragma unroll
    for (int slot = 0; slot < Layout::kGroups; ++slot) {
        int sum = kept[slot];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        const int warp = thread / 32;
        if ((thread & 31) == 0)
            tile[cooperative_index<B, Layout>(slot, 0, warp / B, warp % B)] = static_cast<float>(sum);
    }
    __syncthreads();
#pragma unroll
    for (int slot = 0; slot < Layout::kGroups; ++slot) {
        int sum = 0;
#pragma unroll
        for (int warp = 0; warp < kWarps; ++warp)
            sum += static_cast<int>(tile[cooperative_index<B, Layout>(slot, 0, warp / B, warp % B)]);
        weights[slot] = 1.f / static_cast<float>(max(sum, 1));
    }
    __syncthreads();
#pragma unroll
    for (int slot = 0; slot < Layout::kGroups; ++slot) {
        if (thread < kWarps) tile[cooperative_index<B, Layout>(slot, 0, thread / B, thread % B)] = saved[slot];
    }
    __syncthreads();
}

// One gain vector per lane. This applies to both stores and every search,
// stride and temporal mode using the 64-thread local-gain Wiener layout.
// Its 8 KiB tile caps Turing at eight blocks. On larger SMs try ten to
// relieve register pressure without dropping all the way to eight.
#if defined(__CUDA_ARCH__) && defined(NSS_CUDA_TUNE_SPILLS) && NSS_CUDA_TUNE_SPILLS
constexpr int kWienerMinBlocks = __CUDA_ARCH__ == 750 ? 8 : 10;
#else
constexpr int kWienerMinBlocks = 12;
#endif

// Even a minimum of one can change allocation for unrelated layouts.
template <class Layout, bool DenseTuring>
constexpr int kCooperativeMinBlocks =
    Layout::kLocalGains && Layout::kThreads == 64 ? (DenseTuring ? 8 : kWienerMinBlocks) : 0;

template <int B, int G, bool Wiener, bool Fused, bool WarpOrder, bool DenseTuring = false>
__global__ void __launch_bounds__(CooperativeLayout<B, G, Wiener, WarpOrder>::kThreads,
                                  (kCooperativeMinBlocks<CooperativeLayout<B, G, Wiener, WarpOrder>, DenseTuring>))
    cooperative_groups_kernel(Bm3dGroupArgs args) {
    static_assert(!Wiener || !WarpOrder, "warp Wiener keeps its original contraction boundaries");
    using Layout = CooperativeLayout<B, G, Wiener, WarpOrder>;
    static_assert(!DenseTuring || (B == 8 && G == 32 && Wiener && Fused && !WarpOrder && Layout::kLocalGains &&
                                   Layout::kThreads == 64 && Layout::kGroups == 1));
    __shared__ float tile[Layout::kGroups * Layout::kStorage];
    float weights[Layout::kGroups];
    constexpr bool kGainLane = Layout::kLocalGains;
    float lane_gains[kGainLane ? G : 1];
    cooperative_load<B, G, Layout, Wiener, WarpOrder>(tile, args);
    if constexpr (WarpOrder)
        cooperative_axis<B, G, Layout, 2, false, true>(tile);
    else
        cooperative_axis<B, G, Layout, 1, false>(tile);
    if constexpr (Wiener) {
        if constexpr (kGainLane) {
            // One frequency per thread. Keep all 32 gains local across
            // the source DCT, but retain the original 256 partial sums.
            static_assert(Layout::kGroups == 1 && Layout::kThreads == B * B);
            constexpr int kChains = group_shape_threads(B, G) / (B * B);
            static_assert(kChains == 1 || kChains == 4);
            constexpr float kScale = kLineScale<B> * kLineScale<B>;
            const float sigma2 = __fmul_rn(kScale * kScale * args.sigma, args.sigma);
            const int line = threadIdx.x;
#pragma unroll
            for (int i = 0; i < G; ++i)
                lane_gains[i] = tile[cooperative_index<B, Layout>(0, i, line / B, line % B)];
            cooperative_haar_inplace<G, false>(lane_gains);
            float sum[kChains] = {};
#pragma unroll
            for (int i = 0; i < G; ++i) {
                const float square = lane_gains[i] * lane_gains[i];
                const float gain = i == 0 && line == 0 ? 1.f : square + sigma2 > 0.f ? square / (square + sigma2) : 0.f;
                lane_gains[i] = gain;
                sum[i % kChains] = fmaf(gain, gain, sum[i % kChains]);
            }
            // At B8 the virtual lanes for this frequency are spaced
            // 64 apart. Reduce each warp chain separately and publish
            // in virtual warp order before the final serial sum.
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
                for (int q = 0; q < kChains; ++q) sum[q] += __shfl_xor_sync(0xffffffffu, sum[q], offset);
            }
            __syncthreads();
            if ((line & 31) == 0) {
#pragma unroll
                for (int q = 0; q < kChains; ++q) tile[line / 32 + q * (B * B / 32)] = sum[q];
            }
            __syncthreads();
            float total = 0.f;
#pragma unroll
            for (int warp = 0; warp < group_shape_threads(B, G) / 32; ++warp) total += tile[warp];
            weights[0] = 1.f / fmaxf(total, 1e-12f);
            __syncthreads();
        } else {
            cooperative_axis<B, G, Layout, 2, false>(tile);
            cooperative_reference<B, Layout>(tile, args);
            cooperative_wiener_weights<B, G, Layout>(tile, args, weights);
        }
        cooperative_load<B, G, Layout, false, false>(tile, args);
        cooperative_axis<B, G, Layout, 1, false>(tile);
        if constexpr (!kGainLane) cooperative_axis<B, G, Layout, 2, false>(tile);
    }
    if constexpr (WarpOrder) {
        // The original register kernel keeps the last forward row, shrink,
        // and first inverse row in registers as one sequence.
        int kept[Layout::kGroups] = {};
        constexpr float kScale = kLineScale<B> * kLineScale<B>;
        const float threshold = kScale * kHardLambda * args.sigma;
#pragma unroll
        for (int slot = 0; slot < Layout::kGroups; ++slot) {
            for (int line = threadIdx.x; line < G * B; line += Layout::kThreads) {
                const int patch = line / B, row = line % B;
                float values[B];
#pragma unroll
                for (int x = 0; x < B; ++x) values[x] = tile[cooperative_index<B, Layout>(slot, patch, row, x)];
                dct_line_fixed<B>(values, 1, false);
#pragma unroll
                for (int x = 0; x < B; ++x) {
                    const bool keep = (patch == 0 && row == 0 && x == 0) || !(fabsf(values[x]) < threshold);
                    kept[slot] += keep;
                    values[x] = keep ? values[x] : 0.f;
                }
                dct_line_fixed<B>(values, 1, true);
#pragma unroll
                for (int x = 0; x < B; ++x) tile[cooperative_index<B, Layout>(slot, patch, row, x)] = values[x];
            }
        }
        __syncthreads();
        cooperative_basic_weights<B, G, Layout>(tile, kept, weights);
        cooperative_axis<B, G, Layout, 2, true>(tile);
    } else if constexpr (kGainLane) {
        // One frequency per thread. Keep the forward Haar, Wiener gain
        // and inverse Haar in registers before the two spatial inverses.
        for (int work = threadIdx.x; work < Layout::kGroups * B * B; work += Layout::kThreads) {
            const int slot = work / (B * B), line = work % (B * B);
            float values[G];
#pragma unroll
            for (int i = 0; i < G; ++i)
                values[i] = tile[cooperative_index<B, Layout>(slot, i, line / B, line % B)];
            cooperative_haar_inplace<G, false>(values);
#pragma unroll
            for (int i = 0; i < G; ++i) values[i] *= lane_gains[i];
            cooperative_haar_inplace<G, true>(values);
#pragma unroll
            for (int i = 0; i < G; ++i)
                tile[cooperative_index<B, Layout>(slot, i, line / B, line % B)] = values[i];
        }
        __syncthreads();
        cooperative_axis<B, G, Layout, 0, true>(tile);
    } else {
        if constexpr (!Wiener) cooperative_axis<B, G, Layout, 2, false>(tile);
        int kept[Layout::kGroups] = {};
        constexpr float kScale = kLineScale<B> * kLineScale<B>;
        const float threshold = kScale * kHardLambda * args.sigma;
#pragma unroll
        for (int slot = 0; slot < Layout::kGroups; ++slot) {
            for (int index = threadIdx.x; index < Layout::kCube; index += Layout::kThreads) {
                const int at = cooperative_index<B, Layout>(slot, index / (B * B), index / B % B, index % B);
                if constexpr (Wiener)
                    tile[at] *= cooperative_gain<Layout>(tile, args, slot, index);
                else {
                    const bool keep = index == 0 || !(fabsf(tile[at]) < threshold);
                    kept[slot] += keep;
                    tile[at] = keep ? tile[at] : 0.f;
                }
            }
        }
        __syncthreads();
        if constexpr (!Wiener) cooperative_basic_weights<B, G, Layout>(tile, kept, weights);
        cooperative_axis<B, G, Layout, 2, true>(tile);
        cooperative_axis<B, G, Layout, 0, true>(tile);
    }
    constexpr bool kStoreColumns = B == 16 && G == 32 && !Fused;
    if constexpr (!kStoreColumns) cooperative_axis<B, G, Layout, 1, true>(tile);
    constexpr float kUnscale = 1.f / (kLineScale<B> * kLineScale<B> * kLineScale<B> * kLineScale<B>);
#pragma unroll
    for (int slot = 0; slot < Layout::kGroups; ++slot) {
        const int group = blockIdx.x * Layout::kGroups + slot;
        if (group >= args.batch) continue;
        const int count = min(args.counts[group], G);
        const DeviceMatch* matches = args.matches + static_cast<long long>(group) * G;
        if constexpr (kStoreColumns) {
            // The last inverse writes a whole column directly to the ordered
            // patch buffer. No other lane needs these transformed values.
#pragma unroll 2
            for (int line = threadIdx.x; line < G * B; line += Layout::kThreads) {
                const int patch = line / B, x = line % B;
                float values[B];
#pragma unroll
                for (int y = 0; y < B; ++y)
                    values[y] = tile[cooperative_index<B, Layout>(slot, patch, y, x)];
                dct_line_fixed<B>(values, 1, true);
                float* const dst = args.values + static_cast<long long>(group) * Layout::kCube + patch * B * B + x;
#pragma unroll
                for (int y = 0; y < B; ++y) dst[y * B] = values[y] * kUnscale;
            }
        } else {
            for (int index = threadIdx.x; index < Layout::kCube; index += Layout::kThreads) {
                const int patch = index / (B * B), pixel = index % (B * B);
                const float value = tile[cooperative_index<B, Layout>(slot, patch, pixel / B, pixel % B)] * kUnscale;
                if constexpr (Fused) {
                    if (patch >= count) continue;
                    const DeviceMatch match = matches[patch];
                    const int slice = fixed_slice(args.fused, match.t);
                    if (slice < 0) continue;
                    const long long cell = slice * static_cast<long long>(args.fused.slice_step) +
                                           static_cast<long long>(match.y + pixel / B) * args.fused.pitch + match.x +
                                           pixel % B;
                    fixed_add(args.fused.num, cell, weights[slot] * value);
                    if (pixel == 0) fixed_add(args.fused.den, cell, weights[slot]);
                } else
                    args.values[static_cast<long long>(group) * Layout::kCube + index] = value;
            }
        }
        if constexpr (!Fused) {
            for (int patch = threadIdx.x; patch < G; patch += Layout::kThreads) {
                args.patches[static_cast<long long>(group) * G + patch] =
                    patch < count ? AggregatePatch{matches[patch].x, matches[patch].y, matches[patch].t, weights[slot]}
                                  : AggregatePatch{0, 0, -1, 0.f};
            }
        }
    }
}

#if defined(NSS_CUDA_BM3D_SM120_WIENER) || defined(NSS_CUDA_BM3D_SM75_WIENER)
// Preserve the warp Wiener's column, Haar, row order and the serial
// sum of squared gains in each row. One CTA now handles one group.
template <int B, int G, class Layout, bool Reference>
__device__ __forceinline__ void wiener_forward_rows(float* tile, Bm3dGroupArgs a, float (&v)[B]) {
    cooperative_load<B, G, Layout, Reference, true>(tile, a);
    cooperative_axis<B, G, Layout, 2, false, true>(tile);
    const int patch = threadIdx.x / B, row = threadIdx.x % B;
#pragma unroll
    for (int x = 0; x < B; ++x) v[x] = tile[cooperative_index<B, Layout>(0, patch, row, x)];
    dct_line_fixed<B>(v, 1, false);
}

template <int B, int G>
__global__ void __launch_bounds__(B * G) wiener_coop_kernel(Bm3dGroupArgs a) {
    // Transpose the gains for the reduction. With 16x16 patches reuse
    // the transform tile, with 8x8 keep a separate copy to save barriers.
    constexpr bool kSeparate = B == 8;
    using Layout = CooperativeLayout<B, G, kSeparate, true>;
    static_assert(Layout::kGroups == 1 && Layout::kThreads == B * G);
    __shared__ float tile[Layout::kStorage];
    float* const transposed = tile + (kSeparate ? Layout::kPhysical : 0);
    __shared__ float weight;
    const int tid = threadIdx.x, patch = tid / B, row = tid % B;
    constexpr float kScale = kLineScale<B> * kLineScale<B>;
    const float sig2 = __fmul_rn(kScale * kScale * a.sigma, a.sigma);
    float v[B], gains[B];
    wiener_forward_rows<B, G, Layout, true>(tile, a, v);
    if constexpr (!kSeparate) __syncthreads();
#pragma unroll
    for (int x = 0; x < B; ++x) {
        const float q = __fmul_rn(v[x], v[x]);
        // Only the SM120 B16/G16 warp contracts the first denominator
        // in each row. SM75 rounds the product before every addition.
#if __CUDA_ARCH__ == 750
        const float divisor = __fadd_rn(q, sig2);
#else
        const float divisor = B == 16 && G == 16 && patch == 0 && x == 0 ? fmaf(a.sigma, a.sigma, q) : q + sig2;
#endif
        const float w = tid == 0 && x == 0 ? 1.f : divisor > 0.f ? q / divisor : 0.f;
        gains[x] = w;
        transposed[(patch * B + x) * B + row] = w;
    }
    __syncthreads();
    if (tid < 32) {
        // Keep an entire warp active for group_total's full-mask shuffles.
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < B * G; ++i) {
            const float w = transposed[i * B + row];
            sum = fmaf(w, w, sum);
        }
        const float total = group_total<B>(sum);
        if (tid == 0) weight = 1.f / fmaxf(total, 1e-12f);
    }
    // cooperative_load ends with a CTA barrier. Only the in-place
    // weight reduction must finish before it starts writing the tile.
    if constexpr (!kSeparate) __syncthreads();
    wiener_forward_rows<B, G, Layout, false>(tile, a, v);
#pragma unroll
    for (int x = 0; x < B; ++x) v[x] *= gains[x];
    dct_line_fixed<B>(v, 1, true);
#pragma unroll
    for (int x = 0; x < B; ++x) tile[cooperative_index<B, Layout>(0, patch, row, x)] = v[x];
    __syncthreads();
    cooperative_axis<B, G, Layout, 2, true>(tile);
    const int group = blockIdx.x;
    if (patch >= a.counts[group]) return;
    const DeviceMatch m = a.matches[static_cast<long long>(group) * G + patch];
    const int slice = fixed_slice(a.fused, m.t);
    if (slice < 0) return;
    // The same invocation now owns a column of the output patch.
    const int column = row;
#pragma unroll
    for (int y = 0; y < B; ++y) v[y] = tile[cooperative_index<B, Layout>(0, patch, y, column)];
    dct_line_fixed<B>(v, 1, true);
    constexpr float kUnscale = 1.f / (kScale * kScale);
    const long long cell = slice * static_cast<long long>(a.fused.slice_step) +
                           static_cast<long long>(m.y) * a.fused.pitch + m.x + column;
#pragma unroll
    for (int y = 0; y < B; ++y)
        fixed_add(a.fused.num, cell + y * a.fused.pitch, weight * (v[y] * kUnscale));
    if (column == 0) fixed_add(a.fused.den, cell, weight);
}
#endif

template <int B, int G, bool Wiener>
bool launch_cooperative_stage(Bm3dGroupArgs args, cudaStream_t stream, [[maybe_unused]] bool sm75) {
#if defined(NSS_CUDA_BM3D_SM120_WIENER) || defined(NSS_CUDA_BM3D_SM75_WIENER)
    if constexpr (Wiener && ((B == 16 && (G == 8 || G == 16)) || (B == 8 && G == 16))) {
        if (args.fused.num) {
            // A fat binary can still be running an older cubin or its PTX.
            cudaFuncAttributes image{};
            NSS_CUDA_CHECK(cudaFuncGetAttributes(&image, (wiener_coop_kernel<B, G>)));
            bool admitted = false;
#if defined(NSS_CUDA_BM3D_SM75_WIENER)
            admitted = sm75 && bm3d_sm75_image(image.ptxVersion, image.binaryVersion);
#endif
#if defined(NSS_CUDA_BM3D_SM120_WIENER)
            admitted |= image.ptxVersion == 120 && image.binaryVersion == 120;
#endif
            if (admitted) {
                wiener_coop_kernel<B, G><<<args.batch, B * G, 0, stream>>>(args);
                NSS_CUDA_CHECK_LAUNCH();
                return true;
            }
        }
    }
#endif
    constexpr bool kWarp = warp_serves(B, G, Wiener);
    using Layout = CooperativeLayout<B, G, Wiener, kWarp>;
    // Other warp Wiener images retain their original contraction sites.
    // Shape-order Wiener uses explicit RN.
    // Keep the existing path for small groups and cubes that exceed shared capacity.
    if constexpr (!(Wiener && kWarp) && B >= 4 && B * G >= 128 && Layout::kCapacity >= 1 &&
                  Layout::kCube >= Layout::kThreads) {
        const int blocks = (args.batch + Layout::kGroups - 1) / Layout::kGroups;
        if (args.fused.num)
            cooperative_groups_kernel<B, G, Wiener, true, kWarp><<<blocks, Layout::kThreads, 0, stream>>>(args);
        else
            cooperative_groups_kernel<B, G, Wiener, false, kWarp><<<blocks, Layout::kThreads, 0, stream>>>(args);
        NSS_CUDA_CHECK_LAUNCH();
        return true;
    }
    return false;
}

template <int B>
bool launch_cooperative_group(Bm3dGroupArgs args, cudaStream_t stream, bool sm75) {
    switch (args.group) {
#define NSS_COOPERATIVE_GROUP(G)                                                   \
    case G:                                                                        \
        return args.ref ? launch_cooperative_stage<B, G, true>(args, stream, sm75) \
                        : launch_cooperative_stage<B, G, false>(args, stream, sm75)
        NSS_COOPERATIVE_GROUP(1);
        NSS_COOPERATIVE_GROUP(2);
        NSS_COOPERATIVE_GROUP(4);
        NSS_COOPERATIVE_GROUP(8);
        NSS_COOPERATIVE_GROUP(16);
        NSS_COOPERATIVE_GROUP(32);
        NSS_COOPERATIVE_GROUP(64);
#undef NSS_COOPERATIVE_GROUP
        default:
            return false;
    }
}

bool launch_cooperative(Bm3dGroupArgs args, cudaStream_t stream, bool sm75) {
    switch (args.block) {
        case 4:
            return launch_cooperative_group<4>(args, stream, sm75);
        case 8:
            return launch_cooperative_group<8>(args, stream, sm75);
        case 12:
            return launch_cooperative_group<12>(args, stream, sm75);
        case 16:
            return launch_cooperative_group<16>(args, stream, sm75);
        case 32:
            return launch_cooperative_group<32>(args, stream, sm75);
        default:
            return false;
    }
}

bool launch_warps(const Bm3dGroupArgs& args, cudaStream_t stream) {
    if (!warp_serves(args.block, args.group, args.ref != nullptr)) return false;
    switch (args.block * 100 + args.group) {
#define NSS_WARP(B, G) case B * 100 + G: launch_warp<B, G>(args, stream); return true;
    // Above 128 samples per lane the cooperative Basic kernel always
    // fits. Only Wiener still reaches the warp dispatch for these shapes.
    NSS_WARP(4, 2) NSS_WARP(4, 4) NSS_WARP(4, 8) NSS_WARP(4, 16) NSS_WARP(4, 32)
    NSS_WARP(8, 2) NSS_WARP(8, 4) NSS_WARP(8, 8) NSS_WARP(8, 16)
    NSS_WARP(16, 2) NSS_WARP(16, 4) NSS_WARP(16, 8)
    case 1616:
        launch_warp_stage<16, 16, true>(args, stream);
        return true;
#undef NSS_WARP
    default: return false;
    }
}

}  // namespace

std::size_t bm3d_scratch_floats(int block, int group, bool wiener) {
    // Keep the planning reservation for the B16/G32 register kernel
    // unless the driver has ruled out a change of matcher.
    const bool global = !warp_serves(block, group, wiener) && cube_bytes(block, group, wiener) > kCubeSharedBytes;
    return wiener && global ? static_cast<std::size_t>(group) * block * block : 0;
}

bool bm3d_fuses(int block, int group, bool wiener) {
    // Preserve master's aggregation order for bitwise compatibility.
    // B16/G32 intentionally stays unfused even with cooperative filtering.
    if (!warp_serves(block, group, wiener)) return cube_bytes(block, group, wiener) <= kCubeSharedBytes;
    return block * 100 + group != 1632;
}

void bm3d_predict_groups(const Bm3dGroupArgs& a, TemporalWindow window, RasterGrid grid, int begin, int height,
                         cudaStream_t stream) {
    MatchGeometry geometry{a.pitch, height, a.pitch, 8, 0, 8};
    unsigned long long* pairs = nullptr;
    if (window.radius == 2 && grid.step == 4 && a.pitch % 4 == 0 && a.ref_cube) {
        pairs = reinterpret_cast<unsigned long long*>(a.ref_cube);
        const int rows = (begin + a.batch - 1) / grid.nx - begin / grid.nx + 1;
        first_columns<<<dim3((grid.nx + 27) / 28, 2, rows), 128, 0, stream>>>(window, grid, a.pitch, height,
                                                                               begin, a.batch, pairs);
        NSS_CUDA_CHECK_LAUNCH();
    }
    predict_groups<<<(a.batch + 3) / 4, 32, 0, stream>>>(a, geometry, window, grid, begin, pairs);
    NSS_CUDA_CHECK_LAUNCH();
}

void bm3d_filter_groups(const Bm3dGroupArgs& args, int step, cudaStream_t stream, bool sm75) {
    if (args.batch <= 0) return;
#if defined(NSS_CUDA_BM3D_SM75_WIENER)
    if (sm75 && args.ref && args.fused.num && dense_wiener_8x32(args.block, args.group, step)) {
        cudaFuncAttributes image{};
        NSS_CUDA_CHECK(cudaFuncGetAttributes(&image, (cooperative_groups_kernel<8, 32, true, true, false, true>)));
        if (bm3d_sm75_image(image.ptxVersion, image.binaryVersion)) {
            cooperative_groups_kernel<8, 32, true, true, false, true><<<args.batch, 64, 0, stream>>>(args);
            NSS_CUDA_CHECK_LAUNCH();
            return;
        }
    }
#endif
    // At 128 samples per warp lane, dense Basic grids still favor the
    // warp kernel. Wider steps and larger groups benefit from cooperation.
    const bool dense_basic = !args.ref && args.block * args.group == 128 && step <= 4 &&
                             warp_serves(args.block, args.group, false);
    if (!dense_basic && launch_cooperative(args, stream, sm75)) return;
    if (!launch_warps(args, stream) && !launch_shapes(args, stream)) {
        throw std::logic_error("nss_cuda: unsupported BM3D block or group size");
    }
    NSS_CUDA_CHECK_LAUNCH();
}

}  // namespace nss_cuda
