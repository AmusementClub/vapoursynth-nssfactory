// SPDX-License-Identifier: GPL-2.0-only
#include "cuda/nlm/kernels.hpp"
#include "cuda/runtime/error.hpp"
#include "gpuhost/nlm_schedule.hpp"

#include <cuda_fp16.h>

#include <cfloat>
#include <cstddef>

namespace nss_cuda {
namespace {

__device__ __forceinline__ int clampi(int v, int lo, int hi) { return min(max(v, lo), hi); }

template <class Index>
__device__ __forceinline__ float pair_distance(NlmDistance mode, const NlmPlanes& c, Index ci, const NlmPlanes& n,
                                               Index ni) {
    switch (mode) {
    case NlmDistance::Luma: {
        const float t = c.p[0][ci] - n.p[0][ni];
        return 3.0f * t * t;
    }
    case NlmDistance::Chroma: {
        const float e1 = c.p[0][ci] - n.p[0][ni];
        const float e2 = c.p[1][ci] - n.p[1][ni];
        return 1.5f * (e1 * e1 + e2 * e2);
    }
    case NlmDistance::Yuv: {
        const float e0 = c.p[0][ci] - n.p[0][ni];
        const float e1 = c.p[1][ci] - n.p[1][ni];
        const float e2 = c.p[2][ci] - n.p[2][ni];
        return e0 * e0 + e1 * e1 + e2 * e2;
    }
    default: {
        const float u1 = c.p[0][ci], v1 = n.p[0][ni];
        const float u2 = c.p[1][ci], v2 = n.p[1][ni];
        const float u3 = c.p[2][ci], v3 = n.p[2][ni];
        const float m_red = (u1 + v1) / 6.0f;
        return (2.0f / 3.0f + m_red) * (u1 - v1) * (u1 - v1) + (4.0f / 3.0f) * (u2 - v2) * (u2 - v2) +
               (1.0f - m_red) * (u3 - v3) * (u3 - v3);
    }
    }
}

// exp(x) for x <= 0 as the CPU takes it (Highway FastExp without subnormals):
// the same operations in the same order, so the weights agree with the CPU's
// to the rounding of their arguments.
__device__ __forceinline__ float fast_exp(float x) {
    x = fmaxf(x, -88.0f);
    const float offset = __int_as_float(__float_as_int(0.5f) | (__float_as_int(x) & static_cast<int>(0x80000000u)));
    const int q = static_cast<int>(fmaf(x, 1.442695040888963407359924681f, offset));
    const float r = fmaf(static_cast<float>(q), -0.69314718056f, x);
    const float r2 = r * r;
    const float term0 = fmaf(0.99996228117046825901f, r, 1.0000001510806224569f);
    const float term1 = fmaf(0.16792157982876812494f, r, 0.49998365704575670199f);
    const float term2 = fmaf(0.041959439862987071845f, r2, term1);
    return fmaf(term2, r2, term0) * __int_as_float((q + 0x7f) << 23);
}

// The weight of a box sum (NlmWeight) by the CPU's operations in the CPU's
// order: exp(-u), or max(1 - u, 0) as one fma and its powers by squaring.
__device__ __forceinline__ float weight_of(NlmWeight mode, float sum, float h2_inv_norm) {
    if (mode == NlmWeight::Welsch) return fast_exp(-sum * h2_inv_norm);
    const float t = fmaxf(fmaf(sum, -h2_inv_norm, 1.0f), 0.0f);
    if (mode == NlmWeight::BisquareA) return t;
    const float t2 = t * t;
    if (mode == NlmWeight::BisquareB) return t2;
    const float t4 = t2 * t2;
    return t4 * t4;
}

// The same distances with the channel values taken through c(channel) and n(channel).
template <class Center, class Neighbor>
__device__ __forceinline__ float pair_distance_of(NlmDistance mode, Center c, Neighbor n) {
    switch (mode) {
    case NlmDistance::Luma: {
        const float t = c(0) - n(0);
        return 3.0f * t * t;
    }
    case NlmDistance::Chroma: {
        const float e1 = c(0) - n(0);
        const float e2 = c(1) - n(1);
        return 1.5f * (e1 * e1 + e2 * e2);
    }
    case NlmDistance::Yuv: {
        const float e0 = c(0) - n(0);
        const float e1 = c(1) - n(1);
        const float e2 = c(2) - n(2);
        return e0 * e0 + e1 * e1 + e2 * e2;
    }
    default: {
        const float u1 = c(0), v1 = n(0);
        const float u2 = c(1), v2 = n(1);
        const float u3 = c(2), v3 = n(2);
        const float m_red = (u1 + v1) / 6.0f;
        return (2.0f / 3.0f + m_red) * (u1 - v1) * (u1 - v1) + (4.0f / 3.0f) * (u2 - v2) * (u2 - v2) +
               (1.0f - m_red) * (u3 - v3) * (u3 - v3);
    }
    }
}

__global__ void hsum_kernel(NlmPlanes center, NlmPlanes neighbor, NlmDistance mode, int ox, int oy, int s, int width,
                            int height, float* hsum) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const long long row = static_cast<long long>(y) * width;
    const long long nrow = static_cast<long long>(clampi(y + oy, 0, height - 1)) * width;
    float sum = 0.f;
    for (int j = -s; j <= s; ++j) {
        const int xx = clampi(x + j, 0, width - 1);
        sum += pair_distance(mode, center, row + xx, neighbor, nrow + clampi(xx + ox, 0, width - 1));
    }
    hsum[row + x] = sum;
}

__device__ __forceinline__ float column_weight(const float* hsum, int x, int y, int s, NlmWeight mode,
                                               float h2_inv_norm, int width, int height) {
    float sum = 0.f;
    for (int k = -s; k <= s; ++k) sum += hsum[static_cast<long long>(clampi(y + k, 0, height - 1)) * width + x];
    return weight_of(mode, sum, h2_inv_norm);
}

__global__ void accumulate_kernel(NlmAccumArgs a) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= a.width || y >= a.height) return;
    const long long i = static_cast<long long>(y) * a.width + x;
    const int mx = clampi(x - a.ox, 0, a.width - 1);
    const int my = clampi(y - a.oy, 0, a.height - 1);
    const long long mq = static_cast<long long>(my) * a.width + mx;
    const long long pq = static_cast<long long>(clampi(y + a.oy, 0, a.height - 1)) * a.width +
                         clampi(x + a.ox, 0, a.width - 1);
    const float u4 = column_weight(a.hsum_bwd, x, y, a.s, a.weight_mode, a.h2_inv_norm, a.width, a.height);
    const float u4_mq = column_weight(a.hsum_fwd, mx, my, a.s, a.weight_mode, a.h2_inv_norm, a.width, a.height);
    a.weight[i] += u4 + u4_mq;
    a.max_weight[i] = fmaxf(fmaxf(u4, u4_mq), a.max_weight[i]);
    for (int c = 0; c < a.channels; ++c) {
        a.wdst[c][i] += u4 * a.src_bwd.p[c][pq] + u4_mq * a.src_fwd.p[c][mq];
    }
}

__global__ void fill_kernel(float* data, float value, long long count) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) data[i] = value;
}

__global__ void finish_kernel(const float* src, const float* weight, const float* max_weight, const float* wdst,
                              float wref, long long count, float* out) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float mul = wref * max_weight[i];
    out[i] = (mul * src[i] + wdst[i]) / (mul + weight[i]);
}

// Rows of the distance map and of its row sums in shared memory: a multiple of four floats.
__host__ __device__ constexpr int map_pitch(int floats) { return (floats + 3) & ~3; }

// Row of element e in a region `width` wide, with inverse = 1 / width. Exact
// for the element counts of a tile (below 2^16).
__device__ __forceinline__ int element_row(int e, float inverse) {
    return static_cast<int>((static_cast<float>(e) + 0.5f) * inverse);
}

// Sum of 2s + 1 values `stride` apart, in ascending order. S >= 0 fixes s at
// compile time (the loop unrolls); S < 0 takes it at run time.
template <int S>
__device__ __forceinline__ float box_sum(const float* first, int stride, int s) {
    const int taps = S >= 0 ? 2 * S + 1 : 2 * s + 1;
    float sum = 0.f;
    for (int t = 0; t < taps; ++t) sum += first[t * stride];
    return sum;
}

// Weights (weight_of) of the box sums of the distance map
// D(center(x, y), neighbor(clamp(x + ox), clamp(y + oy))) for the pixels
// [rx0, rx1] x [ry0, ry1] (inside the image) into wt, row by row. dm takes the
// distance map of the region with a halo of s, hs its row sums; both are
// indexed by the coordinate before clamping and hold the value at the clamped
// coordinate, so that the sums read them without clamping. The lanes of a
// warp read consecutive words: rows laid out for the sums over rows to read
// consecutive words instead were 1.7 times slower (bank conflicts). Every
// thread of the block calls it; it ends behind a barrier.
// Copies the window [ix0, ix0 + iw) x [iy0, iy0 + ih) of a frame's planes,
// clamped to the image, into dst (plane after plane). No barrier.
template <int NT>
__device__ __forceinline__ void load_window(float* dst, const NlmPlanes& from, int channels, int ix0, int iy0, int iw,
                                            int ih, int width, int height, int tid) {
    const float inv_iw = 1.0f / static_cast<float>(iw);
    for (int e = tid; e < iw * ih; e += NT) {
        const int ey = element_row(e, inv_iw);
        const int at = clampi(iy0 + ey, 0, height - 1) * width + clampi(ix0 + e - ey * iw, 0, width - 1);
        for (int c = 0; c < channels; ++c) dst[c * iw * ih + e] = from.p[c][at];
    }
}

template <NlmTileMode Mode>
__device__ __forceinline__ float2 load_uv(const NlmPlanes& planes, int at) {
    if constexpr (Mode == NlmTileMode::Half2) {
        const ushort2 pair = reinterpret_cast<const ushort2*>(planes.p[0])[at];
        return make_float2(__half2float(__ushort_as_half(pair.x)), __half2float(__ushort_as_half(pair.y)));
    }
    return reinterpret_cast<const float2*>(planes.p[0])[at];
}

template <int NT, int S, bool IMG, NlmTileMode Mode>
__device__ __forceinline__ void tile_weights(float* dm, float* hs, float* wt, const float* center_window,
                                             const float* neighbor_window, const NlmPlanes& center,
                                             const NlmPlanes& neighbor, NlmDistance mode, int ox, int oy, int s,
                                             NlmWeight weight, float h2_inv_norm, int width, int height, int rx0,
                                             int ry0, int rx1, int ry1, int tid, bool interior, int stride,
                                             int origin, int plane, float* save = nullptr) {
    const int rw = rx1 - rx0 + 1, rh = ry1 - ry0 + 1;
    const int dw = rw + 2 * s, dh = rh + 2 * s;
    // Row pitches of the distance map and the row sums (map_pitch): multiples of four floats, so that the
    // row sums below read a row in 16-byte loads.
    const int hp = map_pitch(rw), dp = S >= 0 ? hp + map_pitch(2 * s) : dw;
    const float inv_dw = 1.0f / static_cast<float>(dw);
    const float inv_rw = 1.0f / static_cast<float>(rw);
    // stride and origin index a frame or its window: (x, y) is at y * stride + x - origin.
    auto distance = [&](int at, int nat) {
        if (IMG) {
            return pair_distance_of(mode, [&](int c) { return center_window[c * plane + at]; },
                                    [&](int c) { return neighbor_window[c * plane + nat]; });
        }
        if constexpr (Mode != NlmTileMode::Generic) {
            const float2 l = load_uv<Mode>(center, at), r = load_uv<Mode>(neighbor, nat);
            const float u = l.x - r.x, v = l.y - r.y;
            return 1.5f * (u * u + v * v);
        }
        return pair_distance(mode, center, at, neighbor, nat);
    };
    if (interior) {
        // Nothing of the region and its neighbours is outside the image.
        const int first = (ry0 - s) * stride + rx0 - s - origin, shift = oy * stride + ox, skip = stride - dw;
        for (int e = tid; e < dw * dh; e += NT) {
            const int ey = element_row(e, inv_dw);
            const int at = first + e + ey * skip;
            dm[ey * dp + e - ey * dw] = distance(at, at + shift);
        }
    } else {
        for (int e = tid; e < dw * dh; e += NT) {
            const int ey = element_row(e, inv_dw);
            const int px = clampi(rx0 - s + e - ey * dw, 0, width - 1), py = clampi(ry0 - s + ey, 0, height - 1);
            dm[ey * dp + e - ey * dw] = distance(py * stride + px - origin,
                                                 clampi(py + oy, 0, height - 1) * stride + clampi(px + ox, 0, width - 1) - origin);
        }
    }
    __syncthreads();
    if constexpr (S >= 0) {
        // Row sums four a thread: the 4 + 2S values they read in 16-byte loads, then each sum in ascending
        // order as box_sum (columns past rw are padding, never read below).
        constexpr int kTaps = 2 * S + 1, kVals = 4 + 2 * S, kQuads = (kVals + 3) / 4;
        const int quads = hp / 4;
        const float inv_quads = 1.0f / static_cast<float>(quads);
        for (int e = tid; e < quads * dh; e += NT) {
            const int ey = element_row(e, inv_quads), c4 = e - ey * quads;
            const float4* row = reinterpret_cast<const float4*>(dm + ey * dp) + c4;
            float v[4 * kQuads];
#pragma unroll
            for (int q = 0; q < kQuads; ++q) {
                const float4 f = row[q];
                v[4 * q] = f.x, v[4 * q + 1] = f.y, v[4 * q + 2] = f.z, v[4 * q + 3] = f.w;
            }
            float out[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float sum = 0.f;
#pragma unroll
                for (int t = 0; t < kTaps; ++t) sum += v[k + t];
                out[k] = sum;
            }
            reinterpret_cast<float4*>(hs + ey * hp)[c4] = make_float4(out[0], out[1], out[2], out[3]);
        }
        __syncthreads();
        // Column sums four rows a thread (neighbouring threads take neighbouring columns), each in ascending
        // order as box_sum.
        const int groups = (rh + 3) / 4;
        for (int e = tid; e < rw * groups; e += NT) {
            const int g = element_row(e, inv_rw), x = e - g * rw, ey0 = 4 * g;
            float v[kVals];
#pragma unroll
            for (int t = 0; t < kVals; ++t) v[t] = ey0 + t < dh ? hs[(ey0 + t) * hp + x] : 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (ey0 + k >= rh) break;
                float sum = 0.f;
#pragma unroll
                for (int t = 0; t < kTaps; ++t) sum += v[k + t];
                const float value = weight_of(weight, sum, h2_inv_norm);
                wt[(ey0 + k) * rw + x] = value;
                if (save) save[(ry0 + ey0 + k) * width + rx0 + x] = value;
            }
        }
    } else {
        for (int e = tid; e < rw * dh; e += NT) {
            const int ey = element_row(e, inv_rw);
            hs[ey * hp + e - ey * rw] = box_sum<S>(dm + ey * dp + (e - ey * rw), 1, s);
        }
        __syncthreads();
        for (int e = tid; e < rw * rh; e += NT) {
            const int ey = element_row(e, inv_rw);
            const float value = weight_of(weight, box_sum<S>(hs + ey * hp + e - ey * rw, hp, s), h2_inv_norm);
            wt[e] = value;
            if (save) save[(ry0 + ey) * width + rx0 + e - ey * rw] = value;
        }
    }
    __syncthreads();
}

// The shared memory every supported device grants without asking.
constexpr long long kTileSharedBytes = 48 * 1024;

// Shared floats of a TW x TH tile: the distance map, its row sums and the
// weights of the largest region (the tile and its mirror, |offset| = a); the
// map and the row sums with rows of map_pitch floats (tile_weights).
__host__ __device__ constexpr long long tile_floats(int tw, int th, int a, int s) {
    const long long rw = tw + a, rh = th + a, hp = map_pitch(tw + a), dp = hp + map_pitch(2 * s);
    return dp * (rh + 2LL * s) + hp * (rh + 2LL * s) + rw * rh;
}
// And of the windows of three frames (the centre and one pair) a tile reads:
// its halo of a + s and the neighbours a further.
__host__ __device__ constexpr long long window_floats(int tw, int th, int a, int s, int channels) {
    return 3LL * channels * (tw + 4LL * a + 2 * s) * (th + 4LL * a + 2 * s);
}

// A block of TW * TH / PIX threads owns a TW x TH tile; a thread keeps the
// sums of PIX of its pixels.
// With IMG the block reads the centre frame and the current pair from copies
// of their windows in shared memory. With KEEP it saves and loads weight maps
// (NlmTileArgs::weight_save, weight_load); without, the kernel is the one
// that knows nothing of them.
// Two blocks per SM (__launch_bounds__(threads, 2)) where a 512-thread block
// would otherwise get more than 64 registers and the SM one block. CUDA 12
// gives every instance 70 to 96 registers without a bound (415 against 565 fps
// at the 1080p defaults with it). CUDA 13.3 gives most 48 or 64 but some 66 to
// 127 (cuobjdump --dump-resource-usage, 2026-10-28): those take the bound, by
// their template arguments below, and the others none, because there the bound
// changes code that already fits two blocks for the worse (gray d=1 at 1080p:
// 1.00 against 1.25 ms of kernel time), and a bound of one block lets nvcc take
// up to 128 registers. Kernel time at 1080p, RTX 5080: gray d=0 0.47 -> 0.38 ms,
// RGB d=1 2.40 -> 2.02 ms, the others unchanged or faster; output unchanged.
// Re-check the register counts when the toolkit changes.
template <int S, bool IMG, bool KEEP>
constexpr bool tile_two_blocks() {
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
    return true;
#else
    // Windows: 72 to 127 registers, with weight maps 64 (72 for the generic S).
    // Without: weight maps 66 to 96 (64 at S = 0); neither, 72 to 76 at S >= 5.
    if (IMG) return !KEEP || S < 0;
    return KEEP ? S != 0 : S >= 5;
#endif
}

// For an interior tile, q = p - offset never needs clamping. The forward
// patch at q and the backward patch at p therefore share the centre sample
// at each tap. Form both distance maps together. Four consecutive output
// rows per thread let the vertical sums go directly to registers.
constexpr int kUvSide = 32;
constexpr int kUvHaloSide = kUvSide + 8;
constexpr int kUvDistances = kUvHaloSide * kUvHaloSide;
constexpr int kUvRows = kUvSide * kUvHaloSide;
constexpr int kUvPairFloats = 2 * (kUvDistances + kUvRows);
static_assert(kUvPairFloats >= tile_floats(32, 32, 2, 4));  // shared with the spatial and edge paths

template <NlmTileMode Mode, int Radius>
__device__ __forceinline__ void uv_pair_weights(float* dm, const NlmTileArgs& a, int i, int shift,
                                                 float* backward, float* forward) {
    constexpr int threads = kUvSide * kUvSide / 4;
    const int tid = threadIdx.x;
    const int base = (static_cast<int>(blockIdx.y) * kUvSide - 4) * a.width + static_cast<int>(blockIdx.x) * kUvSide - 4;
    float* const hs = dm + 2 * kUvDistances;
    for (int e = tid; e < kUvDistances; e += threads) {
        const int at = base + (e / kUvHaloSide) * (a.width - kUvHaloSide) + e;
        const float2 center = load_uv<Mode>(a.src[Radius], at);
#pragma unroll
        for (int z = 0; z < 2; ++z) {
            const float2 other = load_uv<Mode>(a.src[z ? Radius - i : Radius + i], at + (z ? -shift : shift));
            const float u = center.x - other.x, v = center.y - other.y;
            dm[z * kUvDistances + e] = 1.5f * (u * u + v * v);
        }
    }
    __syncthreads();
    // Each group of four horizontal sums uses twelve adjacent samples.
    for (int e = tid; e < 2 * kUvRows / 4; e += threads) {
        const int row = e / (kUvSide / 4);
        const float4* src = reinterpret_cast<const float4*>(dm) + row * (kUvHaloSide / 4) + e % (kUvSide / 4);
        float v[12], out[4];
#pragma unroll
        for (int q = 0; q < 3; ++q) {
            const float4 f = src[q];
            v[4 * q] = f.x, v[4 * q + 1] = f.y, v[4 * q + 2] = f.z, v[4 * q + 3] = f.w;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < 9; ++j) sum += v[k + j];
            out[k] = sum;
        }
        reinterpret_cast<float4*>(hs)[e] = make_float4(out[0], out[1], out[2], out[3]);
    }
    __syncthreads();
#pragma unroll
    for (int z = 0; z < 2; ++z) {
        float v[12];
#pragma unroll
        for (int j = 0; j < 12; ++j)
            v[j] = hs[z * kUvRows + (tid / kUvSide * 4 + j) * kUvSide + tid % kUvSide];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < 9; ++j) sum += v[k + j];
            (z ? forward : backward)[k] = weight_of(NlmWeight::Welsch, sum, a.h2_inv_norm);
        }
    }
    __syncthreads();  // the next offset may overwrite either map
}

// Keep initialization out of the hot loop's register allocation. With
// CUDA 13.3, inlining the clear makes SM86/89 spill even on direct S8
// reads. Blackwell already fits the direct path with the inline clear.
template <int NT>
__device__ __forceinline__ void clear_distance(float* dm, int distance_floats) {
    for (int i = threadIdx.x; i < distance_floats / 4; i += NT)
        reinterpret_cast<float4*>(dm)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}

template <int NT>
__device__ __noinline__ void clear_distance_out_of_line(float* dm, int distance_floats) {
    clear_distance<NT>(dm, distance_floats);
}

template <int TW, int TH, int PIX, int S, bool IMG, bool KEEP, NlmTileMode Mode = NlmTileMode::Generic,
          int SpatialChannels = 0, int UvRadius = 2, bool LumaOnly = false, bool Flexible = false>
__device__ __forceinline__ void tile_body(const NlmTileArgs& a) {
    constexpr bool uv = Mode != NlmTileMode::Generic;
    static_assert(!uv || (TW == kUvSide && TH == kUvSide && PIX == 4 && S == 4 && !IMG && !KEEP));
    constexpr bool spatial = SpatialChannels != 0;
    static_assert(!spatial || (!uv && !IMG && !KEEP && S == 4 && (SpatialChannels == 1 || SpatialChannels == 3)));
    const int radius = spatial ? 0 : uv ? UvRadius : a.d;
    const int search = spatial || uv ? 2 : a.a;
    const auto distance = LumaOnly  ? NlmDistance::Luma
                          : spatial ? (SpatialChannels == 1 ? NlmDistance::Luma : NlmDistance::Rgb)
                                    : a.distance;
    const int channels = LumaOnly ? 1 : spatial ? SpatialChannels : uv ? 2 : a.channels;
    const NlmWeight weight_mode = (LumaOnly && !Flexible) || spatial || uv ? NlmWeight::Welsch : a.weight_mode;
    constexpr int NT = TW * TH / PIX;
    extern __shared__ __align__(16) float shared[];
    const int tid = threadIdx.x;
    const int width = a.width, height = a.height, s = spatial || uv ? 4 : a.s;
    const int x0 = blockIdx.x * TW, y0 = blockIdx.y * TH;
    const int x1 = min(x0 + TW, width) - 1, y1 = min(y0 + TH, height) - 1;
    float* const dm = shared;
    const int distance_floats = (map_pitch(TW + search) + map_pitch(2 * s)) * (TH + search + 2 * s);
    float* const hs = dm + distance_floats;
    float* const wt = hs + map_pitch(TW + search) * (TH + search + 2 * s);

    // Fixed-radius row sums load whole float4s, including padding. The
    // active width and pitch can change with each clamped displacement.
    // Initialize the maximum distance map once before the first fill.
    if constexpr (S >= 0) {
        // CUDA 13.3 ptxas: Turing benefits from inlining most window
        // clears, except S5/6 where it doubles the spill traffic.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
        constexpr bool inline_clear = IMG ? (S < 5 || S > 6) : (!KEEP && S == 6);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        constexpr bool inline_clear = !IMG;
#else
        constexpr bool inline_clear = false;
#endif
        if constexpr (inline_clear)
            clear_distance<NT>(dm, distance_floats);
        else
            clear_distance_out_of_line<NT>(dm, distance_floats);
        __syncthreads();
    }

    int x[PIX], y[PIX];
    bool inside[PIX];
    float weight[PIX], max_weight[PIX], sum[PIX][3];
    for (int k = 0; k < PIX; ++k) {
        const int local = uv ? (tid / TW * PIX + k) * TW + tid % TW : tid + k * NT;
        x[k] = x0 + local % TW;
        y[k] = y0 + local / TW;
        inside[k] = x[k] <= x1 && y[k] <= y1;
        weight[k] = 0.f;
        max_weight[k] = FLT_EPSILON;
        for (int c = 0; c < 3; ++c) sum[k][c] = 0.f;
    }
    const int span = 2 * search + 1;
    const float* const weight_load = KEEP ? a.weight_load : nullptr;
    float* const weight_save = KEEP ? a.weight_save : nullptr;
    // Whether every pixel the tile reads (halo a + s, neighbours a further) is inside the image.
    const int reach = 2 * search + s;
    const bool interior = x0 >= reach && y0 >= reach && x0 + TW + reach <= width && y0 + TH + reach <= height;
    const NlmPlanes& center = a.ref[radius];
    const int iw = TW + 4 * search + 2 * s, ih = TH + 4 * search + 2 * s, plane = iw * ih;
    const int ix0 = x0 - 2 * search - s, iy0 = y0 - 2 * search - s;
    const int stride = IMG ? iw : width, origin = IMG ? iy0 * iw + ix0 : 0;
    const float* const img = wt + (TW + search) * (TH + search);
    const bool own_src = IMG && a.src[0].p[0] == a.ref[0].p[0];
    if (IMG) load_window<NT>(wt + (TW + search) * (TH + search), center, channels, ix0, iy0, iw, ih, width, height, tid);
    for (int i = -radius; i <= 0; ++i) {
        const NlmPlanes& bwd = a.ref[radius + i];
        const NlmPlanes& fwd = a.ref[radius - i];
        if (IMG) {
            if (i < 0) {
                float* const pair = wt + (TW + search) * (TH + search) + channels * plane;
                __syncthreads();  // the pair before is no longer read
                load_window<NT>(pair, bwd, channels, ix0, iy0, iw, ih, width, height, tid);
                load_window<NT>(pair + channels * plane, fwd, channels, ix0, iy0, iw, ih, width, height, tid);
            }
            __syncthreads();
        }
        const float* const bwd_img = img + (i < 0 ? channels * plane : 0);
        const float* const fwd_img = img + (i < 0 ? 2 * channels * plane : 0);
        for (int oy = -search; oy <= search; ++oy) {
            for (int ox = -search; ox <= search; ++ox) {
                if (i * span * span + oy * span + ox >= 0) continue;
                // The mirrored pixels of the tile, q = clamp(p - o).
                const int qx0 = clampi(x0 - ox, 0, width - 1), qx1 = clampi(x1 - ox, 0, width - 1);
                const int qy0 = clampi(y0 - oy, 0, height - 1), qy1 = clampi(y1 - oy, 0, height - 1);
                float u4[PIX], u4_mq[PIX];
                if (i == 0) {
                    // One map serves both: the weights of the tile and of its mirror.
                    // Pad to the reserved rectangle for fixed pitches. The interior
                    // test covers the extra halo and edge reads still clamp.
                    const int rx0 = min(x0, qx0), ry0 = min(y0, qy0);
                    const int rx1 = spatial ? rx0 + TW + search - 1 : max(x1, qx1);
                    const int ry1 = spatial ? ry0 + TH + search - 1 : max(y1, qy1);
                    tile_weights<NT, S, IMG, Mode>(dm, hs, wt, img, img, center, center, distance, ox, oy, s,
                                             weight_mode, a.h2_inv_norm, width, height, rx0, ry0, rx1, ry1, tid,
                                             interior, stride, origin, plane);
                    const int rw = rx1 - rx0 + 1;
                    for (int k = 0; k < PIX; ++k) {
                        if (!inside[k]) continue;
                        const int mx = clampi(x[k] - ox, 0, width - 1), my = clampi(y[k] - oy, 0, height - 1);
                        u4[k] = wt[(y[k] - ry0) * rw + x[k] - rx0];
                        u4_mq[k] = wt[(my - ry0) * rw + mx - rx0];
                    }
                } else if (uv && interior) {
                    uv_pair_weights<Mode, UvRadius>(dm, a, i, oy * width + ox, u4, u4_mq);
                } else {
                    const long long maps = static_cast<long long>((oy + search) * span + ox + search) * width * height;
                    // The frame before saved this map wherever p + o is inside the image.
                    if (weight_load && x0 + ox >= 0 && x1 + ox < width && y0 + oy >= 0 && y1 + oy < height) {
                        for (int k = 0; k < PIX; ++k) {
                            if (inside[k]) u4[k] = weight_load[maps + y[k] * width + x[k]];
                        }
                    } else {
                        tile_weights<NT, S, IMG, Mode>(dm, hs, wt, img, bwd_img, center, bwd, distance, ox, oy, s,
                                                       weight_mode, a.h2_inv_norm, width, height, x0, y0, x1, y1, tid,
                                                       interior, stride, origin, plane);
                        for (int k = 0; k < PIX; ++k) {
                            if (inside[k]) u4[k] = wt[(y[k] - y0) * (x1 - x0 + 1) + x[k] - x0];
                        }
                    }
                    // Store only when the translated tile intersects the image.
                    // A fully clamped tile otherwise writes a neighbour's edge.
                    // The current frame still consumes its local clamped weights.
                    const bool owns_map = x1 >= ox && y1 >= oy && x0 - ox < width && y0 - oy < height;
                    tile_weights<NT, S, IMG, Mode>(dm, hs, wt, fwd_img, img, fwd, center, distance, ox, oy, s,
                                                   weight_mode, a.h2_inv_norm, width, height, qx0, qy0, qx1, qy1, tid,
                                                   interior, stride, origin, plane,
                                                   weight_save && owns_map ? weight_save + maps : nullptr);
                    for (int k = 0; k < PIX; ++k) {
                        if (!inside[k]) continue;
                        const int mx = clampi(x[k] - ox, 0, width - 1), my = clampi(y[k] - oy, 0, height - 1);
                        u4_mq[k] = wt[(my - qy0) * (qx1 - qx0 + 1) + mx - qx0];
                    }
                }
                for (int k = 0; k < PIX; ++k) {
                    if (!inside[k]) continue;
                    const int px = clampi(x[k] + ox, 0, width - 1), py = clampi(y[k] + oy, 0, height - 1);
                    const int mx = clampi(x[k] - ox, 0, width - 1), my = clampi(y[k] - oy, 0, height - 1);
                    weight[k] += u4[k] + u4_mq[k];
                    max_weight[k] = fmaxf(fmaxf(u4[k], u4_mq[k]), max_weight[k]);
                    if constexpr (uv) {
                        const float2 l = load_uv<Mode>(a.src[radius + i], py * width + px);
                        const float2 r = load_uv<Mode>(a.src[radius - i], my * width + mx);
                        sum[k][0] += u4[k] * l.x + u4_mq[k] * r.x;
                        sum[k][1] += u4[k] * l.y + u4_mq[k] * r.y;
                    } else if (own_src) {
                        const int pq = py * stride + px - origin, mq = my * stride + mx - origin;
                        for (int c = 0; c < channels; ++c) {
                            sum[k][c] += u4[k] * bwd_img[c * plane + pq] + u4_mq[k] * fwd_img[c * plane + mq];
                        }
                    } else {
                        const int pq = py * width + px, mq = my * width + mx;
                        for (int c = 0; c < channels; ++c) {
                            sum[k][c] += u4[k] * a.src[radius + i].p[c][pq] + u4_mq[k] * a.src[radius - i].p[c][mq];
                        }
                    }
                }
            }
        }
    }
    for (int k = 0; k < PIX; ++k) {
        if (!inside[k]) continue;
        const int at = y[k] * width + x[k];
        const float mul = a.wref * max_weight[k];
        if constexpr (uv) {
            const float2 src = load_uv<Mode>(a.src[radius], at);
            a.out[0][at] = (mul * src.x + sum[k][0]) / (mul + weight[k]);
            a.out[1][at] = (mul * src.y + sum[k][1]) / (mul + weight[k]);
        } else {
            for (int c = 0; c < channels; ++c) {
                a.out[c][at] = (mul * a.src[radius].p[c][at] + sum[k][c]) / (mul + weight[k]);
            }
        }
    }
}

template <NlmTileMode Mode, int Radius>
__global__ void uv_tile_kernel(NlmTileArgs a) {
    tile_body<32, 32, 4, 4, false, false, Mode, 0, Radius>(a);
}

template <int TW, int TH, int PIX, int S, bool IMG, bool KEEP>
__global__ void tile_kernel(NlmTileArgs a) {
    tile_body<TW, TH, PIX, S, IMG, KEEP>(a);
}

// Every legal search has a >= 1. If even one channel and the smallest
// search use more than half of Turing's 64 KiB, a two-block register
// limit cannot buy another resident block. Leave other layouts alone.
template <int TW, int TH, int S, bool IMG, bool KEEP>
__host__ __device__ constexpr int tile_min_blocks() {
#if defined(NSS_CUDA_TUNE_SPILLS) && __CUDA_ARCH__ == 750 && NSS_CUDA_TUNE_SPILLS
    if constexpr (IMG && !KEEP && S >= 0) {
        constexpr auto bytes = (tile_floats(TW, TH, 1, S) + window_floats(TW, TH, 1, S, 1)) * sizeof(float);
        if constexpr (bytes > 32 * 1024 && bytes <= kTileSharedBytes) return 1;
    }
#endif
    return 2;
}

template <int TW, int TH, int PIX, int S, bool IMG, bool KEEP>
__global__ void __launch_bounds__(TW * TH / PIX, (tile_min_blocks<TW, TH, S, IMG, KEEP>())) tile_kernel_two(NlmTileArgs a) {
    tile_body<TW, TH, PIX, S, IMG, KEEP>(a);
}
template <int TW, int TH, int PIX, int S, bool IMG, bool KEEP>
void launch_tile(dim3 grid, unsigned threads, std::size_t shared, const NlmTileArgs& args, cudaStream_t stream) {
    if constexpr (tile_two_blocks<S, IMG, KEEP>()) {
        tile_kernel_two<TW, TH, PIX, S, IMG, KEEP><<<grid, threads, shared, stream>>>(args);
    } else {
        tile_kernel<TW, TH, PIX, S, IMG, KEEP><<<grid, threads, shared, stream>>>(args);
    }
}

// 512 threads with two pixels each: with the defaults at 1080p 408 fps reading
// the frames and 481 with their windows in shared memory, where 1024 threads
// with one pixel gave 380 and 400, 256 threads with four pixels 423, and
// 64 x 32 tiles 408 with the frames (their windows do not fit) (RTX 5080).
constexpr int kTileWidth = 32, kTileHeight = 32, kTilePixels = 2;
// Direct planar reads avoid staging a window for just twelve spatial offsets.
template <int Channels>
__global__ void spatial_kernel(NlmTileArgs a) {
    tile_body<kTileWidth, kTileHeight, kTilePixels, 4, false, false, NlmTileMode::Generic, Channels>(a);
}

// Patch radii with a kernel of their own (the box sums unroll).
constexpr int kTileFixedS = 8;
constexpr int kLumaMaxS = 12;

// The spatial and temporal luma paths use the same FP32 order as tile_weights.
// Adjacent outputs reuse one contiguous run of taps. Both pointers
// start on four-float boundaries. Padding is never included in a sum.
template <int S, int Width>
__device__ __forceinline__ void horizontal_run(const float4* input, float4* output) {
    static_assert(Width == 4 || Width == 8 || Width == 16);
    constexpr int quads = (Width + 2 * S + 3) / 4;
    float vals[4 * quads];
#pragma unroll
    for (int j = 0; j < quads; j++) {
        const float4 b = input[j];
        vals[4 * j] = b.x;
        vals[4 * j + 1] = b.y;
        vals[4 * j + 2] = b.z;
        vals[4 * j + 3] = b.w;
    }
    float sums[Width] = {};
#pragma unroll
    for (int k = 0; k < Width; k++) {
#pragma unroll
        for (int j = 0; j < 2 * S + 1; j++) sums[k] += vals[k + j];
    }
#pragma unroll
    for (int i = 0; i < Width; i += 4)
        output[i / 4] = make_float4(sums[i], sums[i + 1], sums[i + 2], sums[i + 3]);
}

// A uniform strategy across radii. Reserve the smallest four-wide search
// bucket covering a, but visit only actual offsets. Both directions share
// the central plane. Clamp p and then p+o separately at the image edge.
template <int Limit, int S, int TH>
__global__ void __launch_bounds__(32 * TH / 2, 2) spatial_luma_tile(NlmTileArgs a) {
    constexpr int tw = 32, pix = 2, nt = tw * TH / pix;
    constexpr int halo = Limit + S, iw = tw + 2 * halo, ih = TH + 2 * halo;
    constexpr int rw = tw + Limit, rh = TH + Limit, dw = rw + 2 * S, dh = rh + 2 * S;
    constexpr int dp = map_pitch(dw);
    static_assert(rw % 4 == 0 && rh % 4 == 0);
    extern __shared__ __align__(16) float shared[];
    float *const image = shared, *const dm = image + iw * ih, *const hs = dm + dp * dh, *const wt = hs + rw * dh;
    const int tid = threadIdx.x, w = a.width, h = a.height, x0 = int(blockIdx.x) * tw, y0 = int(blockIdx.y) * TH;
    const bool inside = x0 >= halo && y0 >= halo && x0 + tw + halo <= w && y0 + TH + halo <= h;
    for (int e = tid; e < iw * ih; e += nt) {
        int x = clampi(x0 - halo + e % iw, 0, w - 1), y = clampi(y0 - halo + e / iw, 0, h - 1);
        image[e] = a.src[0].p[0][y * w + x];
    }
    if constexpr (dp > dw) {
        if (tid < dh) dm[tid * dp + dw] = dm[tid * dp + dw + 1] = 0.f;
    }
    __syncthreads();
    float acc[pix] = {}, weight[pix] = {}, highest[pix] = {FLT_EPSILON, FLT_EPSILON};
    for (int oy = -a.a; oy <= 0; oy++)
        for (int ox = -a.a; ox <= (oy == 0 ? -1 : a.a); ox++) {
            const int delta = oy * iw + ox, sx = max(ox, 0);
            for (int e = tid; e < dw * dh; e += nt) {
                const int row = e / dw, col = e % dw;
                int at = Limit * (iw + 1) - sx + row * iw + col;
                if (!inside) {
                    const int px = clampi(x0 + col - S - sx, 0, w - 1) - x0;
                    const int py = clampi(y0 + row - S, 0, h - 1) - y0;
                    at = (py + halo) * iw + px + halo;
                }
                const float v = image[at] - image[at + delta];
                dm[row * dp + col] = 3.f * v * v;
            }
            __syncthreads();
            for (int e = tid; e < (rw / 4) * dh; e += nt) {
                const float4* first = reinterpret_cast<const float4*>(dm + (e / (rw / 4)) * dp) + e % (rw / 4);
                horizontal_run<S, 4>(first, reinterpret_cast<float4*>(hs) + e);
            }
            __syncthreads();
            for (int e = tid; e < rw * (rh / 4); e += nt) {
                const int first = (4 * (e / rw)) * rw + e % rw;
                float val[4 + 2 * S];
#pragma unroll
                for (int k = 0; k < 4 + 2 * S; k++) val[k] = hs[first + k * rw];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float sum = 0.f;
#pragma unroll
                    for (int j = 0; j < 2 * S + 1; j++) sum += val[k + j];
                    wt[first + k * rw] = fast_exp(-sum * a.h2_inv_norm);
                }
            }
            __syncthreads();
#pragma unroll
            for (int p = 0; p < pix; p++) {
                const int x = (tid + p * nt) % tw, y = (tid + p * nt) / tw;
                if (x0 + x >= w || y0 + y >= h) continue;
                const int mx = inside ? x - ox : clampi(x0 + x - ox, 0, w - 1) - x0;
                const int my = inside ? y - oy : clampi(y0 + y - oy, 0, h - 1) - y0;
                const float u = wt[y * rw + x + sx], v = wt[my * rw + mx + sx];
                weight[p] += u + v;
                highest[p] = fmaxf(fmaxf(u, v), highest[p]);
                const int here = (y + halo) * iw + x + halo;
                acc[p] += __fmaf_rn(u, image[here + delta], __fmul_rn(v, image[here - delta]));
            }
            // dm, hs and wt do not alias. The next dm barrier protects wt.
        }
#pragma unroll
    for (int p = 0; p < pix; p++) {
        const int x = (tid + p * nt) % tw, y = (tid + p * nt) / tw;
        if (x0 + x >= w || y0 + y >= h) continue;
        const float mul = a.wref * highest[p];
        a.out[0][(y + y0) * w + x + x0] = (mul * image[(y + halo) * iw + x + halo] + acc[p]) / (mul + weight[p]);
    }
}

template <int Limit, int S>
bool launch_spatial_luma(const NlmTileArgs& a, cudaStream_t stream) {
    constexpr auto bytes = [](int th) {
        return (tile_floats(32, th, Limit, S) + (32 + 2 * (Limit + S)) * (th + 2 * (Limit + S))) * sizeof(float);
    };
    constexpr int th = bytes(32) <= kTileSharedBytes ? 32 : bytes(24) <= kTileSharedBytes ? 24 : 16;
    if constexpr (bytes(th) <= kTileSharedBytes) {
        const dim3 grid((a.width + 31) / 32, (a.height + th - 1) / th);
        spatial_luma_tile<Limit, S, th><<<grid, 32 * th / 2, bytes(th), stream>>>(a);
        NSS_CUDA_CHECK_LAUNCH();
        return true;
    }
    return false;
}

// Use an odd number of vectors in wide direct rows to spread concurrent
// row loads across banks. horizontal_run only reads through the vector
// containing the last tap, never the extra vector of stride padding.
template <int S, int PIX>
__host__ __device__ constexpr int paired_pitch() {
    constexpr int pitch = map_pitch(32 + 2 * S);
    return PIX == 8 && S >= 8 && pitch % 8 == 0 ? pitch + 4 : pitch;
}

template <int S, int Width, int Pitch>
__device__ __forceinline__ void paired_horizontal(const float* dm, float* hs, int e) {
    constexpr int runs = 32 / Width, quads = Width / 4, pitch = Pitch / 4;
    const float4* input = reinterpret_cast<const float4*>(dm) + (e / runs) * pitch + (e % runs) * quads;
    horizontal_run<S, Width>(input, reinterpret_cast<float4*>(hs) + e * quads);
}

template <int S, int PIX>
constexpr int kPairedMinBlocks = PIX == 4 ? 2 : S == 9 ? 4 : 3;

// A thread owns its whole row. Each run reads only its starting column
// and those to its right, so the preceding writes cannot change its taps.
template <int S, int Pitch>
__device__ __forceinline__ void paired_wide_row(float* map, int tid) {
    constexpr int side = 32 + 2 * S;
    static_assert(2 * side <= 128);
    if (tid < 2 * side) {
        float4* row = reinterpret_cast<float4*>(map) + tid * (Pitch / 4);
#pragma unroll 1
        for (int x = 0; x < 8; x += 4) {
#if defined(NSS_CUDA_TUNE_SPILLS) && __CUDA_ARCH__ >= 800 && NSS_CUDA_TUNE_SPILLS
            // Four 128-thread blocks leave 128 registers per thread. Stage
            // the original 16 outputs' taps once, then emit two short runs.
            // Reading each half from the map would load the halo twice.
            if constexpr (kPairedMinBlocks<S, 8> >= 4) {
                constexpr int quads = (16 + 2 * S + 3) / 4;
                float4 taps[quads];
#pragma unroll
                for (int j = 0; j < quads; ++j) taps[j] = row[x + j];
#pragma unroll
                for (int j = 0; j < 4; j += 2) horizontal_run<S, 8>(taps + j, row + x + j);
            } else
#endif
            {
                horizontal_run<S, 16>(row + x, row + x);
            }
        }
    }
}

// Border tiles do extra work for every displacement. Give them the low
// block IDs so the last few blocks of a small grid are not all borders.
// This is only a permutation: no block depends on the order of execution.
__device__ __forceinline__ int2 paired_tile(int width, int height, int reach) {
    const int nx = static_cast<int>(gridDim.x), ny = static_cast<int>(gridDim.y);
    const int x = static_cast<int>(blockIdx.x), y = static_cast<int>(blockIdx.y);
    // The paired planner requires reach <= 32 and at least one full
    // interior tile. Each axis has one leading and one or two trailing
    // border tiles. The grid fits in int by the frontend's pixel limit.
    const int inner_x = (width - reach) / 32 - 1, inner_y = (height - reach) / 32 - 1;
    const int rows = ny - inner_y, columns = nx - inner_x;
    if (y < rows) return make_int2(x, y == 0 ? 0 : y + inner_y);
    // Top and bottom own the corners. Pack the remaining side columns,
    // then enumerate the interior in row order.
    int index = (y - rows) * nx + x;
    if (index < columns * inner_y) {
        const int col = index / inner_y;
        return make_int2(col == 0 ? 0 : col + inner_x, 1 + index - col * inner_y);
    }
    index -= columns * inner_y;
    return make_int2(1 + index % inner_x, 1 + index / inner_x);
}

// Translate the forward tile by the displacement, then clamp its
// patch coordinate before the sample offset, just like tile_weights.
template <int S, bool Flexible, int PIX>
__device__ __forceinline__ void paired_border(const NlmTileArgs& a, int2 tile) {
    constexpr int nt = 1024 / PIX, side = 32 + 2 * S, dp = paired_pitch<S, PIX>();
    static_assert(nt >= 2 * side, "one thread per padded row of each map");
    constexpr bool reuse = PIX == 8 && S >= 9;
    constexpr int horizontal = S <= 4 ? 4 : PIX;
    constexpr int stride = reuse ? dp : 32;
    constexpr int taps = 2 * S + 1, area = dp * side, hsize = stride * side;
    extern __shared__ __align__(16) float shared[];
    float* const dm = shared;
    float* const hs = reuse ? dm : shared + 2 * area;
    const int x0 = tile.x * 32, y0 = tile.y * 32;
    const int tid = threadIdx.x, lane = tid % 32, row = (tid / 32) * PIX;
    const int amax = a.a, w = a.width, h = a.height, radius = a.d;
    const float* const center = a.ref[radius].p[0];
    float high[PIX], sum[PIX] = {}, den[PIX] = {};
#pragma unroll
    for (int k = 0; k < PIX; ++k) high[k] = FLT_EPSILON;
    if constexpr (map_pitch(side) > side) {
        if (tid < 2 * side) dm[tid * dp + side] = dm[tid * dp + side + 1] = 0.f;
    }
    for (int i = 0; i <= radius; ++i) {
        const bool spatial = i == radius;
        const float* const prev = a.ref[i].p[0];
        const float* const next = a.ref[2 * radius - i].p[0];
        for (int oy = -amax; oy <= (spatial ? 0 : amax); ++oy) {
            for (int ox = -amax; ox <= (spatial && !oy ? -1 : amax); ++ox) {
                // Every clamp(p - offset) lies in this fixed-size mirror tile.
                const int qx0 = clampi(x0 - ox, 0, w - 32), qy0 = clampi(y0 - oy, 0, h - 32);
                const auto distance = [&](int x, int y) {
                    const int px = clampi(x0 + x - S, 0, w - 1), py = clampi(y0 + y - S, 0, h - 1);
                    const int qx = clampi(qx0 + x - S, 0, w - 1), qy = clampi(qy0 + y - S, 0, h - 1);
                    const int prev_at = clampi(py + oy, 0, h - 1) * w + clampi(px + ox, 0, w - 1);
                    const int ctr_at = clampi(qy + oy, 0, h - 1) * w + clampi(qx + ox, 0, w - 1);
                    const float b = center[py * w + px] - prev[prev_at];
                    const float f = next[qy * w + qx] - center[ctr_at];
                    dm[y * dp + x] = 3.f * b * b;
                    dm[area + y * dp + x] = 3.f * f * f;
                };
                if constexpr (PIX == 8) {
                    // Map half warps along a row. Two successive row visits
                    // share the horizontal coordinates and their clamps.
                    constexpr int cols = 16;
#pragma unroll 2
                    for (int y = tid / cols; y < side; y += nt / cols) {
#pragma unroll
                        for (int x = tid % cols; x < side; x += cols) {
                            distance(x, y);
                        }
                    }
                } else {
#pragma unroll
                    for (int e = tid; e < side * side; e += nt) distance(e % side, e / side);
                }
                __syncthreads();
                if constexpr (reuse) {
                    paired_wide_row<S, dp>(dm, tid);
                } else {
                    for (int e = tid; e < 2 * hsize / horizontal; e += nt)
                        paired_horizontal<S, horizontal, dp>(dm, hs, e);
                }
                __syncthreads();
                const int qx = clampi(x0 + lane - ox, 0, w - 1);
                const int px = clampi(x0 + lane + ox, 0, w - 1);
                float weights[2][PIX];
#pragma unroll
                for (int dir = 0; dir < 2; ++dir) {
                    if (dir == 1) {
                        // Clamping can repeat rows. The requested rows
                        // still fit in one window of PIX consecutive sums.
                        const int begin = clampi(y0 + row - oy - qy0, 0, 32 - PIX);
                        float taps_y[2 * S + PIX], candidates[PIX];
#pragma unroll
                        for (int j = 0; j < 2 * S + PIX; ++j)
                            taps_y[j] = hs[hsize + (begin + j) * stride + qx - qx0];
#pragma unroll
                        for (int k = 0; k < PIX; ++k) {
                            float box = 0.f;
#pragma unroll
                            for (int j = 0; j < taps; ++j) box += taps_y[j + k];
                            candidates[k] = Flexible ? weight_of(a.weight_mode, box, a.h2_inv_norm)
                                                     : fast_exp(-box * a.h2_inv_norm);
                        }
#pragma unroll
                        for (int k = 0; k < PIX; ++k) {
                            const int idx = clampi(y0 + row + k - oy, 0, h - 1) - qy0 - begin;
                            float found = candidates[0];
#pragma unroll
                            for (int j = 1; j < PIX; ++j) if (idx == j) found = candidates[j];
                            weights[dir][k] = found;
                        }
                        continue;
                    }
                    float sum_y[2 * S + PIX];
#pragma unroll
                    for (int j = 0; j < 2 * S + PIX; ++j) sum_y[j] = hs[(row + j) * stride + lane];
#pragma unroll
                    for (int k = 0; k < PIX; ++k) {
                        float box = 0.f;
#pragma unroll
                        for (int j = 0; j < taps; ++j) box += sum_y[k + j];
                        weights[dir][k] = Flexible ? weight_of(a.weight_mode, box, a.h2_inv_norm)
                                                   : fast_exp(-box * a.h2_inv_norm);
                    }
                }
#pragma unroll
                for (int k = 0; k < PIX; ++k) {
                    const int py = clampi(y0 + row + k + oy, 0, h - 1);
                    const int qy = clampi(y0 + row + k - oy, 0, h - 1);
                    const float u = weights[0][k], v = weights[1][k];
                    high[k] = fmaxf(fmaxf(u, v), high[k]);
                    sum[k] += __fmaf_rn(u, a.src[i].p[0][py * w + px],
                                       __fmul_rn(v, a.src[2 * radius - i].p[0][qy * w + qx]));
                    den[k] += u + v;
                }
                if constexpr (reuse) __syncthreads();
            }
        }
    }
#pragma unroll
    for (int k = 0; k < PIX; ++k) {
        if (x0 + lane >= w || y0 + row + k >= h) continue;
        const int at = (y0 + row + k) * w + x0 + lane;
        const float wc = a.wref * high[k];
        a.out[0][at] = (wc * a.src[radius].p[0][at] + sum[k]) / (wc + den[k]);
    }
}

// The two ordered shifts at an interior pixel use the identical set of center taps.
// For a = (ox, oy), p - a remains in the image over the entire patch. Rebase
// D(next(p-a), center(p)) on p, so neither a shifted weight table nor a
// separate pass for the symmetric displacement is needed.
template <int S, bool Stage, bool Flexible, int PIX = 4>
__global__ void __launch_bounds__(1024 / PIX, (kPairedMinBlocks<S, PIX>)) temporal_luma_tile(const NlmTileArgs a) {
    static_assert(PIX == 4 || (PIX == 8 && !Stage && !Flexible));
    const int reach = a.a + S;
    // The SM75 direct four-output variant uses separate maps and reads
    // both the interior and the halo in linear order.
    constexpr bool linear = !Stage && !Flexible && PIX == 4 && (S == 8 || S == 12);
    const int2 tile = linear ? make_int2(blockIdx.x, blockIdx.y) : paired_tile(a.width, a.height, reach);
    // Outside the full interior, both directions must clamp the patch
    // coordinate first, then apply and clamp the displacement.
    if (!tile.x || !tile.y || (tile.x + 1) * 32 + reach > a.width || (tile.y + 1) * 32 + reach > a.height) {
        paired_border<S, Flexible, PIX>(a, tile);
        return;
    }
    constexpr int nt = 1024 / PIX, side = 32 + 2 * S, dp = paired_pitch<S, PIX>();
    constexpr bool reuse = PIX == 8 && S >= 9;
    constexpr int horizontal = S <= 4 ? 4 : PIX;
    constexpr int hstride = reuse ? dp : 32;
    constexpr int taps = 2 * S + 1, area = dp * side, hsize = hstride * side;
    constexpr int count = (side * side + nt - 1) / nt;
    extern __shared__ __align__(16) float shared[];
    float* const dm = shared;
    float* const hs = reuse ? dm : shared + 2 * area;
    float* const images = hs + 2 * hsize;
    const int x0 = tile.x * 32, y0 = tile.y * 32;
    const int lane = threadIdx.x % 32, tid = threadIdx.x, row = (tid / 32) * PIX;
    const int amax = a.a, w = a.width, radius = a.d;
    const int iw = 32 + 2 * reach, len = iw * iw;
    const int base = (y0 - S) * w + x0 - S, first = (y0 - reach) * w + x0 - reach;
    const float* const center = Flexible ? a.ref[radius].p[0] : a.src[radius].p[0];
    // For unguided Welsch, assign the 32 x 32 interior to the threads
    // that will consume those samples in the weighted sum. Pack the halo
    // after it as top/bottom rows, then left/right strips. With a guide
    // the sum needs a separate source read, so keep the linear traversal.
    const auto map_index = [&](int j) {
        if constexpr (Flexible || linear) return tid + j * nt;
        if (j < PIX) return (row + S + j) * side + S + lane;
        const int n = (j - PIX) * nt + tid;
        if (n < 2 * S * side) return n < S * side ? n : n + 32 * side;
        const int edge = n - 2 * S * side;
        const int x = edge % (2 * S);
        return (S + edge / (2 * S)) * side + x + (x < S ? 0 : 32);
    };
    float cached[count];
#pragma unroll
    for (int j = 0; j < count; ++j) {
        const int e = map_index(j);
        cached[j] = tid + j * nt < side * side ? center[base + (e / side) * w + (e % side)] : 0.f;
    }
    float highest[PIX], sum[PIX] = {}, den[PIX] = {};
#pragma unroll
    for (int k = 0; k < PIX; k++) highest[k] = FLT_EPSILON;
    if constexpr (map_pitch(side) > side) {
        if (tid < 2 * side) dm[tid * dp + side] = dm[tid * dp + side + 1] = 0.f;
    }
    // Pair the center frame with itself last. On an interior tile the
    // mirrored weight at p - offset has exactly the same ordered taps as
    // the forward map below. Visit only the negative half of the spatial
    // offsets, excluding zero, as each iteration contributes both signs.
    for (int i = 0; i <= radius; ++i) {
        const bool spatial = i == radius;
        const float* const prev = Flexible ? a.ref[i].p[0] : a.src[i].p[0];
        const float* const next = Flexible ? a.ref[2 * radius - i].p[0] : a.src[2 * radius - i].p[0];
        if constexpr (Stage) {
            for (int e = tid; e < len; e += nt) {
                int y = element_row(e, 1.f / float(iw)), at = first + e + y * (w - iw);
                images[e] = prev[at];
                images[e + len] = next[at];
            }
            __syncthreads();
        }
        const float* const bwd = Stage ? images : prev;
        const float* const fwd = Stage ? images + len : next;
        const int stride = Stage ? iw : w;
        const int top = Stage ? (reach - S) * (stride + 1) : base;
        for (int oy = -amax; oy <= (spatial ? 0 : amax); ++oy) {
            for (int ox = -amax; ox <= (spatial && oy == 0 ? -1 : amax); ++ox) {
                const int shift = oy * stride + ox;
                float left[PIX], right[PIX];
#pragma unroll
                for (int j = 0; j < count; ++j) {
                    if (tid + j * nt < side * side) {
                        const int e = map_index(j);
                        const int y = e / side, x = e % side, idx = top + y * stride + x;
                        const float l = bwd[idx + shift], r = fwd[idx - shift];
                        if (!Flexible && !linear && j < PIX) {
                            left[j] = l;
                            right[j] = r;
                        }
                        const float b = cached[j] - l, f = r - cached[j];
                        dm[y * dp + x] = 3.f * b * b;
                        dm[area + y * dp + x] = 3.f * f * f;
                    }
                }
                __syncthreads();
                if constexpr (reuse) {
                    paired_wide_row<S, dp>(dm, tid);
                } else if constexpr (linear) {
                    // Preserve the four-output loop. Unrolling twice increases
                    // register pressure in the SM75 direct kernel.
                    for (int e = tid; e < 2 * hsize / horizontal; e += nt)
                        paired_horizontal<S, horizontal, dp>(dm, hs, e);
                } else {
#pragma unroll 2
                    for (int e = tid; e < 2 * hsize / horizontal; e += nt)
                        paired_horizontal<S, horizontal, dp>(dm, hs, e);
                }
                __syncthreads();
                float weights[2][PIX];
#pragma unroll
                for (int dir = 0; dir < 2; dir++) {
                    float val[2 * S + PIX];
#pragma unroll
                    for (int j = 0; j < 2 * S + PIX; j++) val[j] = hs[dir * hsize + (row + j) * hstride + lane];
#pragma unroll
                    for (int k = 0; k < PIX; k++) {
                        float box = 0.f;
#pragma unroll
                        for (int j = 0; j < taps; j++) box += val[k + j];
                        weights[dir][k] = Flexible ? weight_of(a.weight_mode, box, a.h2_inv_norm)
                                                   : fast_exp(-box * a.h2_inv_norm);
                    }
                }
#pragma unroll
                for (int k = 0; k < PIX; k++) {
                    const float u = weights[0][k], v = weights[1][k];
                    highest[k] = fmaxf(fmaxf(u, v), highest[k]);
                    if constexpr (linear) {
                        const int here = top + (S + row + k) * stride + S + lane;
                        sum[k] += __fmaf_rn(u, bwd[here + shift], __fmul_rn(v, fwd[here - shift]));
                    } else if constexpr (Flexible) {
                        const int at = (y0 + row + k) * w + x0 + lane;
                        const int offset = oy * w + ox;
                        const float l = a.src[i].p[0][at + offset], r = a.src[2 * radius - i].p[0][at - offset];
                        sum[k] += __fmaf_rn(u, l, __fmul_rn(v, r));
                    } else {
                        sum[k] += __fmaf_rn(u, left[k], __fmul_rn(v, right[k]));
                    }
                    den[k] += u + v;
                }
                // A reused map must be free before the next displacement.
                // Separate maps are protected by the next dm -> hs barrier.
                if constexpr (reuse) __syncthreads();
            }
        }
        // The previous pair is still needed by other warps until here.
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < PIX; k++) {
        int at = (y0 + row + k) * w + x0 + lane;
        float wc = a.wref * highest[k];
        a.out[0][at] = (wc * a.src[radius].p[0][at] + sum[k]) / (wc + den[k]);
    }
}

template <int S, bool Linear = false>
bool try_luma_tile_s(const NlmTileArgs& a, cudaStream_t stream) {
    static_assert(!Linear || nss::gpuhost::nlm_linear_pairs(true, S, 1, true));
    if (a.d == 0) {
        if (a.a <= 4) return launch_spatial_luma<4, S>(a, stream);
        if (a.a <= 8) return launch_spatial_luma<8, S>(a, stream);
        if (a.a <= 12) return launch_spatial_luma<12, S>(a, stream);
        if (a.a <= 16) return launch_spatial_luma<16, S>(a, stream);
        if (a.a <= 20) return launch_spatial_luma<20, S>(a, stream);
        return false;
    }
    if (!nlm_paired_luma(a.width, a.height, a.a, S) || a.weight_load || a.weight_save) return false;
    constexpr int side = 32 + 2 * S;
    constexpr int pair = 2 * side * (map_pitch(side) + 32);
    const int iw = 32 + 2 * (a.a + S);
    const int stage = pair + 2 * iw * iw;
    const long long spatial = tile_floats(32, 32, a.a, S);
    const dim3 grid((a.width + 31) / 32, (a.height + 31) / 32);
    // Keep the unguided Welsch kernel independent. A separate guide
    // supplies distances only. Accumulate the original source samples.
    const bool flexible = a.weight_mode != NlmWeight::Welsch || a.src[0].p[0] != a.ref[0].p[0];
    const auto bytes = [spatial](int size) { return (size > spatial ? size : spatial) * sizeof(float); };
    if (stage * sizeof(float) <= kTileSharedBytes) {
        if (flexible)
            temporal_luma_tile<S, true, true><<<grid, 256, bytes(stage), stream>>>(a);
        else
            temporal_luma_tile<S, true, false><<<grid, 256, bytes(stage), stream>>>(a);
    } else {
        if (flexible)
            temporal_luma_tile<S, false, true><<<grid, 256, bytes(pair), stream>>>(a);
        else {
            // The four-output kernel needs separate horizontal maps even at S=12.
            constexpr int pixels = Linear || S < 4 ? 4 : 8;
            constexpr bool reuse = pixels == 8 && S >= 9;
            constexpr int pitch = paired_pitch<S, pixels>();
            constexpr int storage = 2 * side * (pitch + (reuse ? 0 : 32));
            static_assert(pitch >= side && pitch % 4 == 0 && storage * sizeof(float) <= kTileSharedBytes);
            const auto shared = Linear || reuse ? storage * sizeof(float) : bytes(storage);
            temporal_luma_tile<S, false, false, pixels><<<grid, 1024 / pixels, shared, stream>>>(a);
        }
    }
    NSS_CUDA_CHECK_LAUNCH();
    return true;
}
bool try_luma_tile(const NlmTileArgs& a, cudaStream_t stream, bool sm75) {
    if (a.mode != NlmTileMode::Generic || a.channels != 1 || a.distance != NlmDistance::Luma) return false;
    const bool plain = a.weight_mode == NlmWeight::Welsch && a.src[0].p[0] == a.ref[0].p[0];
    if (a.d == 0 && !plain) return false;
    const bool linear = nss::gpuhost::nlm_linear_pairs(sm75, a.s, a.d, plain);
    switch (a.s) {
        case 1:
            return try_luma_tile_s<1>(a, stream);
        case 2:
            return try_luma_tile_s<2>(a, stream);
        case 3:
            return try_luma_tile_s<3>(a, stream);
        case 4:
            return try_luma_tile_s<4>(a, stream);
        case 5:
            return try_luma_tile_s<5>(a, stream);
        case 6:
            return try_luma_tile_s<6>(a, stream);
        case 7:
            return try_luma_tile_s<7>(a, stream);
        case 8:
            return linear ? try_luma_tile_s<8, true>(a, stream) : try_luma_tile_s<8>(a, stream);
        case 9:
            return try_luma_tile_s<9>(a, stream);
        case 10:
            return try_luma_tile_s<10>(a, stream);
        case 11:
            return try_luma_tile_s<11>(a, stream);
        case 12:
            return linear ? try_luma_tile_s<12, true>(a, stream) : try_luma_tile_s<12>(a, stream);

        default:
            return false;
    }
}

template <int TW, int TH, int PIX, int S>
void launch_shape_s(const NlmTileArgs& args, cudaStream_t stream) {
    const dim3 grid((args.width + TW - 1) / TW, (args.height + TH - 1) / TH);
    const long long maps = tile_floats(TW, TH, args.a, args.s);
    const long long all = maps + window_floats(TW, TH, args.a, args.s, args.channels);
    // The windows only where they fit beside the maps: with more shared memory than every device grants
    // without asking, one block per SM is left and the copies cost more than they save.
    const bool windows = all * static_cast<long long>(sizeof(float)) <= kTileSharedBytes;
    const std::size_t shared = (windows ? all : maps) * sizeof(float);
    const unsigned threads = TW * TH / PIX;
    const bool keep = args.weight_save || args.weight_load;
    if (windows && keep) {
        launch_tile<TW, TH, PIX, S, true, true>(grid, threads, shared, args, stream);
    } else if (windows) {
        launch_tile<TW, TH, PIX, S, true, false>(grid, threads, shared, args, stream);
    } else if (keep) {
        launch_tile<TW, TH, PIX, S, false, true>(grid, threads, shared, args, stream);
    } else {
        launch_tile<TW, TH, PIX, S, false, false>(grid, threads, shared, args, stream);
    }
}

template <int TW, int TH, int PIX>
void launch_shape(const NlmTileArgs& args, cudaStream_t stream) {
    switch (args.s <= kTileFixedS ? args.s : -1) {
    case 0: launch_shape_s<TW, TH, PIX, 0>(args, stream); break;
    case 1: launch_shape_s<TW, TH, PIX, 1>(args, stream); break;
    case 2: launch_shape_s<TW, TH, PIX, 2>(args, stream); break;
    case 3: launch_shape_s<TW, TH, PIX, 3>(args, stream); break;
    case 4: launch_shape_s<TW, TH, PIX, 4>(args, stream); break;
    case 5: launch_shape_s<TW, TH, PIX, 5>(args, stream); break;
    case 6: launch_shape_s<TW, TH, PIX, 6>(args, stream); break;
    case 7: launch_shape_s<TW, TH, PIX, 7>(args, stream); break;
    case 8: launch_shape_s<TW, TH, PIX, 8>(args, stream); break;
    default: launch_shape_s<TW, TH, PIX, -1>(args, stream); break;
    }
}

dim3 grid2d(int width, int height) { return dim3((width + 31) / 32, (height + 7) / 8); }
const dim3 kBlock2d(32, 8);

}  // namespace

void nlm_distance_hsum(const NlmPlanes& center, const NlmPlanes& neighbor, NlmDistance distance, int ox, int oy,
                       int s, int width, int height, float* hsum, cudaStream_t stream) {
    hsum_kernel<<<grid2d(width, height), kBlock2d, 0, stream>>>(center, neighbor, distance, ox, oy, s, width, height,
                                                                hsum);
    NSS_CUDA_CHECK_LAUNCH();
}

void nlm_accumulate(const NlmAccumArgs& args, cudaStream_t stream) {
    accumulate_kernel<<<grid2d(args.width, args.height), kBlock2d, 0, stream>>>(args);
    NSS_CUDA_CHECK_LAUNCH();
}

void nlm_reset(float* weight, float* max_weight, float* const* wdst, int channels, int width, int height,
               cudaStream_t stream) {
    const long long count = static_cast<long long>(width) * height;
    NSS_CUDA_CHECK(cudaMemsetAsync(weight, 0, count * sizeof(float), stream));
    for (int c = 0; c < channels; ++c) NSS_CUDA_CHECK(cudaMemsetAsync(wdst[c], 0, count * sizeof(float), stream));
    fill_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(max_weight, FLT_EPSILON, count);
    NSS_CUDA_CHECK_LAUNCH();
}

void nlm_finish(const float* src, const float* weight, const float* max_weight, const float* wdst, float wref,
                int width, int height, float* out, cudaStream_t stream) {
    const long long count = static_cast<long long>(width) * height;
    finish_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(src, weight, max_weight, wdst, wref,
                                                                                  count, out);
    NSS_CUDA_CHECK_LAUNCH();
}

bool nlm_tile_supported(int d, int a, int s) {
    return 2 * d + 1 <= kNlmTileFrames &&
           tile_floats(kTileWidth, kTileHeight, a, s) * static_cast<long long>(sizeof(float)) <= kTileSharedBytes;
}

bool nlm_paired_luma(int width, int height, int a, int s) {
    // Preserve the tile planner and the 48 KiB admission bound. The
    // paired path needs at least one full interior tile.
    const int reach = a + s;
    return s >= 1 && s <= kLumaMaxS && reach <= 32 && width >= 64 + reach && height >= 64 + reach &&
           nlm_tile_supported(1, a, s);
}

void nlm_tile(const NlmTileArgs& args, cudaStream_t stream, bool sm75) {
    if (try_luma_tile(args, stream, sm75)) return;
    if (args.mode == NlmTileMode::Generic && args.d == 0 && args.a == 2 && args.s == 4 &&
        args.weight_mode == NlmWeight::Welsch &&
        (args.distance == NlmDistance::Luma || args.distance == NlmDistance::Rgb)) {
        const dim3 grid((args.width + kTileWidth - 1) / kTileWidth, (args.height + kTileHeight - 1) / kTileHeight);
        constexpr unsigned threads = kTileWidth * kTileHeight / kTilePixels;
        constexpr auto bytes = tile_floats(kTileWidth, kTileHeight, 2, 4) * sizeof(float);
        if (args.distance == NlmDistance::Luma)
            spatial_kernel<1><<<grid, threads, bytes, stream>>>(args);
        else
            spatial_kernel<3><<<grid, threads, bytes, stream>>>(args);
    } else if (args.mode == NlmTileMode::Generic) {
        launch_shape<kTileWidth, kTileHeight, kTilePixels>(args, stream);
    } else {
        // Four outputs per thread keep the 32x32 footprint with half as many
        // threads participating in the distance and box-sum barriers.
        const dim3 grid((args.width + 31) / 32, (args.height + 31) / 32);
        constexpr auto bytes = kUvPairFloats * sizeof(float);
        if (args.d == 0) {
            if (args.mode == NlmTileMode::Half2)
                uv_tile_kernel<NlmTileMode::Half2, 0><<<grid, 256, bytes, stream>>>(args);
            else
                uv_tile_kernel<NlmTileMode::UV, 0><<<grid, 256, bytes, stream>>>(args);
        } else if (args.d == 1) {
            if (args.mode == NlmTileMode::Half2)
                uv_tile_kernel<NlmTileMode::Half2, 1><<<grid, 256, bytes, stream>>>(args);
            else
                uv_tile_kernel<NlmTileMode::UV, 1><<<grid, 256, bytes, stream>>>(args);
        } else if (args.mode == NlmTileMode::Half2) {
            uv_tile_kernel<NlmTileMode::Half2, 2><<<grid, 256, bytes, stream>>>(args);
        } else {
            uv_tile_kernel<NlmTileMode::UV, 2><<<grid, 256, bytes, stream>>>(args);
        }
    }
    NSS_CUDA_CHECK_LAUNCH();
}

namespace {
__global__ void pack_uv_kernel(const float* u, const float* v, float2* dst, size_t pixels) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < pixels) dst[i] = make_float2(u[i], v[i]);
}
}  // namespace

void nlm_pack_uv(const float* u, const float* v, void* dst, size_t pixels, cudaStream_t stream) {
    pack_uv_kernel<<<(pixels + 255) / 256, 256, 0, stream>>>(u, v, static_cast<float2*>(dst), pixels);
    NSS_CUDA_CHECK_LAUNCH();
}

}  // namespace nss_cuda
