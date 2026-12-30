// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include "cuda/common/match.hpp"
#include "cuda/common/topk.cuh"

namespace nss_cuda {
namespace {
// Lane-group variants for C channels (one, or three matched jointly) and at
// most L matches. L lanes serve
// one reference, 32 / L references share a warp, and everything stays in
// registers. The lanes hold the reference's best L candidates in ascending
// key order (lane 0 the best); a candidate enters by shifting the entries
// behind it one lane up.
// - L <= B: lane j owns the columns j, j + L, ... of the block and a shuffle
//   tree over the L lanes totals a candidate.
// - L > B: the lanes form parts of W lanes, W the block width rounded up to
//   a power of two. Each part takes a column of its own (lane j the block
//   column j % W), so L / W candidates are summed at once and then entered
//   one after the other.
// A lane whose column lies beyond the block (widths that are not a power of
// two, as 12) adds nothing. With three channels a lane holds its columns of
// each and adds their terms into one sum, channel after channel.
// A window is scanned column by column, so that the next candidate is the
// block one row down: each lane keeps its B rows in registers and reads one
// new row per candidate. The loops are the same for every reference (the
// unclamped window; positions outside the plane never enter), so the warp
// never diverges.
//
// Keys are distance bits << 32 | y << 16 | x. A sum of squares is +0, a
// positive float or not finite, so its bit pattern, capped at +inf's, sorts
// as the CPU's distances do (the non-finite ones equal, after the others).
// Warps per block. One-warp blocks stop at half the device's warps; four
// measured 1.25x one for the spatial kernel and 1.13x for the predictive one.
constexpr int kLaneWarps = 4;
constexpr unsigned kAllLanes = 0xffffffffu;
constexpr int kLaneMaxCoordinate = 0xffff;
constexpr unsigned kLaneInfinity = 0x7f800000u;
constexpr unsigned long long kLaneEmpty = ~0ull;

template <int L>
__device__ __forceinline__ int lanes_set(unsigned ballot, int lane) {
    const unsigned mask = L == 32 ? ~0u : (1u << L) - 1u;
    return __popc((ballot >> (lane - lane % L)) & mask);
}

__device__ __forceinline__ unsigned lane_position(int x, int y) {
    return static_cast<unsigned>(y) << 16 | static_cast<unsigned>(x);
}

__device__ __forceinline__ DeviceMatch lane_match(unsigned long long key, int t) {
    const unsigned at = static_cast<unsigned>(key), bits = static_cast<unsigned>(key >> 32);
    return DeviceMatch{static_cast<int>(at & 0xffffu), static_cast<int>(at >> 16), t, __uint_as_float(bits)};
}

// Lanes that total one candidate, block columns a lane owns, and candidates
// summed at once.
template <int B, int L>
constexpr int kLaneWidth = L <= B ? L : detail::pow2_at_least(B);
template <int B, int L>
constexpr int kLaneCols = L <= B ? (B + L - 1) / L : 1;
template <int B, int L>
constexpr int kLaneParts = L / kLaneWidth<B, L>;
// Column c of the lane at `sub` within its part, and whether the block has it.
template <int B, int L>
__device__ __forceinline__ int lane_column(int sub, int c) {
    return sub % kLaneWidth<B, L> + c * kLaneWidth<B, L>;
}
template <int B, int L>
constexpr bool kLaneEven = B % kLaneWidth<B, L> == 0;

// The lane's terms of the reference block, channel by channel and row-major:
// ref[(ch * B + row) * kLaneCols + c] (the value is not used for a column the
// block does not have).
template <int B, int L, int C>
__device__ __forceinline__ void lane_reference(const float* plane, const MatchGeometry& g, int cx, int cy, int sub,
                                               float* ref) {
    constexpr int kCols = kLaneCols<B, L>;
#pragma unroll
    for (int ch = 0; ch < C; ++ch) {
        const float* at = plane + (C == 1 ? 0 : ch * g.channel_step) + static_cast<long long>(cy) * g.pitch + cx;
#pragma unroll
        for (int row = 0; row < B; ++row) {
#pragma unroll
            for (int c = 0; c < kCols; ++c) {
                ref[(ch * B + row) * kCols + c] = at[row * g.pitch + min(lane_column<B, L>(sub, c), B - 1)];
            }
        }
    }
}

// Candidates of the window [mx - lo, mx + hi] x [my - lo, my + hi] of
// `plane` into the lane-held list `held`. `skip` is a position that never
// enters (the reference itself), `enabled` switches the whole window off.
// With Dedupe a key already held is dropped: a position scanned twice (from
// two overlapping windows) has the same key both times, and when its first
// was not kept the second is not either.
template <int B, int L, int C, bool Dedupe, bool Two = false>
__device__ __forceinline__ void lane_scan(const float* plane, const MatchGeometry& g, int mx, int my, int lo, int hi,
                                          bool enabled, unsigned skip, int lane, const float* ref,
                                          unsigned long long& held, unsigned long long* runner_up = nullptr,
                                          int prior_x = -65536, int prior_y = -65536) {
    const int sub = lane % L;
    constexpr int kCols = kLaneCols<B, L>, kParts = kLaneParts<B, L>, kWidth = kLaneWidth<B, L>;
    // Columns of this lane inside the block, clamped for the reads; `has`
    // says which exist (all of them when the width divides the block).
    int column[kCols];
    bool has[kCols];
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
        has[c] = kLaneEven<B, L> || lane_column<B, L>(sub, c) < B;
        column[c] = min(lane_column<B, L>(sub, c), B - 1);
    }
    const int max_x = g.width - B, max_y = g.height - B, last_row = g.height - 1;
    constexpr bool crop = Two && L == 32;
    // The second window's columns outside the first are visited first. In
    // a batch wholly within the preceding x interval, visit only the new
    // rows. A partial batch may repeat entries; the two minima are distinct.
    for (int j = 0; j <= lo + hi; j += kParts) {
        const int p = j + sub / kWidth;
        const int x = crop && mx > prior_x ? mx + hi - p : mx - lo + p;
        const bool col_ok = enabled && x >= 0 && x <= max_x && p <= lo + hi;
        const bool covered = crop && j >= abs(mx - prior_x);
        const int top = covered && my > prior_y ? max(my - lo, prior_y + hi + 1) : my - lo;
        const int bottom = covered && my <= prior_y ? min(my + hi, prior_y - lo - 1) : my + hi;
        if (crop && top > bottom) continue;
        const float* col = plane + min(max(x, 0), max_x);
        // v[(ch * kCols + c) * B + slot]: the rows of the current block, as a
        // ring. Before phase i, row y + k is in slot (i + 1 + k) % B for
        // k < B - 1.
        float v[C * kCols * B];
#pragma unroll
        for (int k = 0; k < B - 1; ++k) {
            const float* row = col + static_cast<long long>(min(max(top + k, 0), last_row)) * g.pitch;
#pragma unroll
            for (int ch = 0; ch < C; ++ch) {
                const float* plane_row = row + (C == 1 ? 0 : ch * g.channel_step);
#pragma unroll
                for (int c = 0; c < kCols; ++c) v[(ch * kCols + c) * B + k + 1] = plane_row[column[c]];
            }
        }
        int y = top;
        while (y <= bottom) {
#pragma unroll
            for (int i = 0; i < B; ++i) {
                if (y > bottom) break;
                const float* row = col + static_cast<long long>(min(max(y + B - 1, 0), last_row)) * g.pitch;
                float sum = 0.f;
#pragma unroll
                for (int ch = 0; ch < C; ++ch) {
                    const float* plane_row = row + (C == 1 ? 0 : ch * g.channel_step);
#pragma unroll
                    for (int c = 0; c < kCols; ++c) v[(ch * kCols + c) * B + i] = plane_row[column[c]];
#pragma unroll
                    for (int k = 0; k < B; ++k) {
#pragma unroll
                        for (int c = 0; c < kCols; ++c) {
                            const float d =
                                has[c] ? ref[(ch * B + k) * kCols + c] - v[(ch * kCols + c) * B + (i + 1 + k) % B] : 0.f;
                            sum = fmaf(d, d, sum);
                        }
                    }
                }
                // The same value on every lane of the candidate: the tree
                // adds the same pairs on each of them.
#pragma unroll
                for (int offset = 1; offset < kWidth; offset <<= 1) {
                    sum += __shfl_xor_sync(kAllLanes, sum, offset);
                }
                const unsigned at = lane_position(x, y);
                const bool ok = col_ok && y >= 0 && y <= max_y && at != skip;
                const unsigned long long mine =
                    ok ? static_cast<unsigned long long>(min(__float_as_uint(sum), kLaneInfinity)) << 32 | at
                       : kLaneEmpty;
                if constexpr (Two) {
                    // Distinct local minima in each part. Repeated windows can
                    // produce the very same key, but cannot occupy two slots.
                    *runner_up = mine == held ? *runner_up : min(*runner_up, max(held, mine));
                    held = min(held, mine);
                } else {
#pragma unroll
                    for (int part = 0; part < kParts; ++part) {
                        const unsigned long long key =
                            kParts == 1 ? mine : __shfl_sync(kAllLanes, mine, part * kWidth, L);
                        bool enters = key < held;
                        if constexpr (Dedupe) {
                            // Every lane takes part in the ballot: not behind `enters`.
                            const int same = lanes_set<L>(__ballot_sync(kAllLanes, held == key), lane);
                            enters = enters && same == 0;
                        }
                        // Most candidates enter no list: the shift is skipped then.
                        if (__any_sync(kAllLanes, enters)) {
                            const unsigned long long pre = __shfl_up_sync(kAllLanes, held, 1, L);
                            if (enters) held = (sub == 0 || !(key < pre)) ? key : pre;
                        }
                    }
                }
                ++y;
            }
        }
    }
}

// Two 9x9 prediction windows for one 8x8 reference. Each lane
// owns a subset of the vertical offsets and keeps two distinct keys.
// Eight lanes split the rows, and each extra set of eight lanes takes
// another column. Wide cropped searches flatten both windows into
// one run. For the uncropped search each eight-lane part can stay
// on its own seed. All SSDs use the same eight-column XOR tree.
template <bool Crop, int L = 8>
__device__ __forceinline__ unsigned long long scan_pair8(const float* plane, const MatchGeometry& g,
                                                         unsigned centers, int count, int sub, const float* ref,
                                                         const unsigned long long* first = nullptr,
                                                         int windows = 2) {
    const unsigned a = __shfl_sync(kAllLanes, centers, 0, L);
    const unsigned b = __shfl_sync(kAllLanes, centers, 1, L);
    const int ax = int(a & 65535u), ay = int(a >> 16);
    const int bx = int(b & 65535u), by = int(b >> 16);
    const int dx = min(9, abs(bx - ax)), dy = min(9, abs(by - ay));
    unsigned long long best = kLaneEmpty, second = kLaneEmpty;
    const int lane = sub % 8;
    static_assert(L == 8 || L == 16 || L == 32);
    constexpr bool split_seeds = L > 8 && !Crop;
    constexpr int parts = split_seeds ? L / 16 : L / 8;
    constexpr int runs = L == 8 ? 2 : 1;
    const int cols = L == 8 || split_seeds ? 9 : 9 * windows;
#pragma unroll
    for (int run = 0; run < runs; ++run) {
        if (L == 8 && run == 0 && first) {
            if (sub < 2) best = first[sub];
            continue;
        }
        for (int col = 0; col < cols; col += parts) {
            const int p = col + (split_seeds ? sub / 16 : sub / 8);
            const int i = L == 8 ? run : split_seeds ? (sub / 8) & 1 : int(p >= 9);
            const int j = L == 8 || split_seeds ? p : p - i * 9;
            const int mx = i ? bx : ax, my = i ? by : ay;
            // Visit the full columns first, then the exposed rows of the
            // second window. Without clipping, discard equal keys below.
            const int x = Crop && i && bx > ax ? mx + 4 - j : mx - 4 + j;
            const int rows = Crop && i && j >= dx ? dy : 9;
            const int y0 = my - 4 + (Crop && i && by > ay ? 9 - rows : 0);
            const bool valid = i < count && p < cols && x >= 0 && x <= g.width - 8;
            const int sx = min(max(x, 0), g.width - 8) + lane;
            float v[16];
#pragma unroll
            for (int k = 0; k < 16; ++k)
                v[k] = plane[static_cast<long long>(min(max(y0 + k, 0), g.height - 1)) * g.pitch + sx];
            // Reduce several consecutive vertical offsets together. At XOR
            // stage bit, keep the half selected by our lane and exchange
            // the other half with the partner. Both sum the original pairs.
            constexpr int N = 8;
#pragma unroll
            for (int base = 0; base < 9; base += N) {
                if constexpr (L == 8) {
                    if (Crop && i && !__any_sync(kAllLanes, base < rows)) break;
                } else if (Crop && !__any_sync(kAllLanes, valid && base < rows)) {
                    break;
                }
                const int batch = base == 8 ? 1 : N;
                float sums[N];
#pragma unroll
                for (int u = 0; u < N; ++u) {
                    if (u >= batch) break;
                    float sum = 0.f;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float d = ref[k] - v[base + u + k];
                        sum = fmaf(d, d, sum);
                    }
                    sums[u] = sum;
                }
#pragma unroll
                for (int bit = 1; bit < 8; bit *= 2) {
                    if (bit < batch) {
#pragma unroll
                        for (int u = 0; u < N; u += 2 * bit) {
                            const float l = sums[u], h = sums[u + bit];
                            const float send = sub & bit ? l : h;
                            sums[u] = (sub & bit ? h : l) + __shfl_xor_sync(kAllLanes, send, bit);
                        }
                    } else {
                        sums[0] += __shfl_xor_sync(kAllLanes, sums[0], bit);
                    }
                }
                const int u = base + lane;
                const int y = y0 + u;
                const bool ok = valid && lane < batch && u < rows && y >= 0 && y <= g.height - 8;
                const unsigned long long key =
                    ok ? static_cast<unsigned long long>(min(__float_as_uint(sums[0]), kLaneInfinity)) << 32 |
                             lane_position(x, y)
                       : kLaneEmpty;
                const auto next = key < best ? best : key;
                if ((Crop || key != best) && next < second) second = next;
                if (key < best) best = key;
            }
        }
    }
    // Merge sorted pairs. Equal best keys in two lists count only once.
#pragma unroll
    for (int bit = 1; bit < L; bit *= 2) {
        const auto other = __shfl_xor_sync(kAllLanes, best, bit);
        const auto runner = __shfl_xor_sync(kAllLanes, second, bit);
        second = min(second, runner);
        if (best != other) second = min(second, max(best, other));
        best = min(best, other);
    }
    return sub == 0 ? best : sub == 1 ? second : kLaneEmpty;
}

// Predictive search in the same layout, for ps_num <= L. The lanes hold the
// global list under (distance, t, y, x), t beside the key, and per layer the
// layer's best L candidates. `seeded`: the centre frame's matches are already
// in `out` and `counts` (predictive_match_square: the square matcher's, in
// key order) and the lanes take them instead of scanning the centre window.
template <int B, int L, int C, bool Pair8, bool Crop, int Warps>
__device__ __forceinline__ int predictive_lanes(MatchGeometry g, TemporalWindow tw, RasterGrid grid,
                                                int ref_begin, int ref_count, const DeviceMatch* out,
                                                const int* counts, bool seeded, DeviceMatch* dst,
                                                const unsigned long long* pairs = nullptr) {
    const int lane = threadIdx.x % 32, sub = lane % L;
    const int r = (blockIdx.x * Warps + threadIdx.x / 32) * (32 / L) + lane / L;
    const bool live = r < ref_count;
    const int rr = live ? r : ref_count - 1;
    const int cx = grid.x(ref_begin + rr);
    const int cy = grid.y(ref_begin + rr);
    const int t0 = tw.t0;
    const int wanted = g.group - 1;
    float ref[C * B * kLaneCols<B, L>];
    lane_reference<B, L, C>(tw.frames[t0], g, cx, cy, sub, ref);
    unsigned long long held = kLaneEmpty;
    if (seeded) {
        // Lane j takes match j (entry 1 + j, after the reference); only this
        // reference's lanes read or write its entries.
        // A tail group may mirror the source pixels, never another group's
        // in-place seed. Read the count only on its eventual writer lane.
        const int own_count = live && sub == 0 ? counts[r] : 0;
        const int seeds_here = __shfl_sync(kAllLanes, own_count, 0, L);
        if (live && sub < seeds_here - 1 && sub < wanted) {
            const DeviceMatch m = out[static_cast<long long>(r) * g.group + 1 + sub];
            held = static_cast<unsigned long long>(__float_as_uint(m.dist)) << 32 | lane_position(m.x, m.y);
        }
    } else {
        lane_scan<B, L, C, false>(tw.frames[t0], g, cx, cy, g.lo(), g.hi(), true, lane_position(cx, cy), lane, ref, held);
    }
    if (sub >= wanted) held = kLaneEmpty;
    int held_t = t0;

    if (tw.radius > 0 && tw.ntemp > 1) {
        // Seeds: the reference itself followed by the best spatial matches.
        const int spatial = lanes_set<L>(__ballot_sync(kAllLanes, held != kLaneEmpty), lane);
        const int seed_count = min(1 + spatial, tw.ps_num);
        const unsigned shifted = __shfl_up_sync(kAllLanes, static_cast<unsigned>(held), 1, L);
        const unsigned seeds = sub == 0 ? lane_position(cx, cy) : shifted;
        const int first = max(0, tw.valid_begin);
        const int last = tw.valid_end < 0 ? tw.ntemp : min(tw.ntemp, tw.valid_end);
        const int local_k = min(tw.ps_num, g.group);
        for (int sign = -1; sign <= 1; sign += 2) {
            unsigned centers = seeds;
            int nc = seed_count;
            for (int dt = 1; dt <= tw.radius; ++dt) {
                const int t = t0 + sign * dt;
                if (t < first || t >= last) break;
                const float* plane = tw.frames[t];
                unsigned long long local = kLaneEmpty;
                if constexpr (Pair8) {
                    const auto* first_pair = pairs && dt == 1 ? pairs + 2LL * (rr + (sign > 0 ? ref_count : 0)) : nullptr;
                    local = scan_pair8<Crop, L>(plane, g, centers, nc, sub, ref, first_pair, tw.ps_num);
                } else if (tw.ps_num <= 2) {
                    unsigned long long runner_up = kLaneEmpty;
                    const unsigned first_center = __shfl_sync(kAllLanes, centers, 0, L);
                    for (int i = 0; i < tw.ps_num; ++i) {
                        const unsigned c = __shfl_sync(kAllLanes, centers, i, L);
                        lane_scan<B, L, C, false, true>(
                            plane, g, static_cast<int>(c & 0xffffu), static_cast<int>(c >> 16), tw.ps_range,
                            tw.ps_range, i < nc, ~0u, lane, ref, local, &runner_up, i ? int(first_center & 0xffffu) : -65536,
                            i ? int(first_center >> 16) : -65536);
                    }
                    // Every member of a part sees identical SSD bits after the
                    // original XOR tree. Reduce the pair only once per frame.
#pragma unroll
                    for (int mask = kLaneWidth<B, L>; mask < L; mask *= 2) {
                        const auto left = __shfl_xor_sync(kAllLanes, local, mask, L);
                        const auto right = __shfl_xor_sync(kAllLanes, runner_up, mask, L);
                        const auto next = min(runner_up, right);
                        runner_up = local == left ? next : min(next, max(local, left));
                        local = min(local, left);
                    }
                    local = sub == 0 ? local : sub == 1 ? runner_up : kLaneEmpty;
                } else {
                    for (int i = 0; i < tw.ps_num; ++i) {
                        const unsigned c = __shfl_sync(kAllLanes, centers, i, L);
                        lane_scan<B, L, C, true>(plane, g, static_cast<int>(c & 0xffffu), static_cast<int>(c >> 16),
                                              tw.ps_range, tw.ps_range, i < nc, ~0u, lane, ref, local);
                    }
                }
                const int found = lanes_set<L>(__ballot_sync(kAllLanes, sub < local_k && local != kLaneEmpty), lane);
                // The layer's best into the global list, one at a time.
                for (int i = 0; i < tw.ps_num; ++i) {
                    const unsigned long long e = __shfl_sync(kAllLanes, local, i, L);
                    const unsigned long long pre = __shfl_up_sync(kAllLanes, held, 1, L);
                    const int pre_t = __shfl_up_sync(kAllLanes, held_t, 1, L);
                    const unsigned bits = static_cast<unsigned>(e >> 32), at = static_cast<unsigned>(e);
                    const auto before = [&](unsigned long long h, int ht) {
                        const unsigned h_bits = static_cast<unsigned>(h >> 32);
                        return bits < h_bits || (bits == h_bits && (t < ht || (t == ht && at < static_cast<unsigned>(h))));
                    };
                    if (i < found && before(held, held_t)) {
                        const bool head = sub == 0 || !before(pre, pre_t);
                        held = head ? e : pre;
                        held_t = head ? t : pre_t;
                    }
                }
                centers = static_cast<unsigned>(local);
                nc = found;  // none: the later layers of this direction find nothing either
            }
        }
    }
    const bool mine = sub < wanted && held != kLaneEmpty;
    const int filled = lanes_set<L>(__ballot_sync(kAllLanes, mine), lane);
    if (dst && mine) dst[1 + sub] = lane_match(held, held_t);
    if (dst && sub == 0) dst[0] = DeviceMatch{cx, cy, t0, 0.f};
    return 1 + filled;
}
}  // namespace
}  // namespace nss_cuda
