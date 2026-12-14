// SPDX-License-Identifier: GPL-2.0-only
#include "cuda/nlm/kernels.hpp"
#include "cuda/runtime/error.hpp"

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

// Shared floats of a TW x TH tile: the distance map, its row sums and the
// weights of the largest region (the tile and its mirror, |offset| = a); the
// map and the row sums with rows of map_pitch floats (tile_weights).
constexpr long long tile_floats(int tw, int th, int a, int s) {
    const long long rw = tw + a, rh = th + a, hp = map_pitch(tw + a), dp = hp + map_pitch(2 * s);
    return dp * (rh + 2LL * s) + hp * (rh + 2LL * s) + rw * rh;
}
// And of the windows of three frames (the centre and one pair) a tile reads:
// its halo of a + s and the neighbours a further.
constexpr long long window_floats(int tw, int th, int a, int s, int channels) {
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

template <int TW, int TH, int PIX, int S, bool IMG, bool KEEP, NlmTileMode Mode = NlmTileMode::Generic,
          int SpatialChannels = 0, int UvRadius = 2>
__device__ __forceinline__ void tile_body(const NlmTileArgs& a) {
    constexpr bool uv = Mode != NlmTileMode::Generic;
    static_assert(!uv || (TW == kUvSide && TH == kUvSide && PIX == 4 && S == 4 && !IMG && !KEEP));
    constexpr bool spatial = SpatialChannels != 0;
    static_assert(!spatial || (!uv && !IMG && !KEEP && S == 4 && (SpatialChannels == 1 || SpatialChannels == 3)));
    const int radius = spatial ? 0 : uv ? UvRadius : a.d;
    const int search = spatial || uv ? 2 : a.a;
    const auto distance = spatial ? (SpatialChannels == 1 ? NlmDistance::Luma : NlmDistance::Rgb) : a.distance;
    const int channels = spatial ? SpatialChannels : uv ? 2 : a.channels;
    const NlmWeight weight_mode = spatial || uv ? NlmWeight::Welsch : a.weight_mode;
    constexpr int NT = TW * TH / PIX;
    extern __shared__ __align__(16) float shared[];
    const int tid = threadIdx.x;
    const int width = a.width, height = a.height, s = spatial || uv ? 4 : a.s;
    const int x0 = blockIdx.x * TW, y0 = blockIdx.y * TH;
    const int x1 = min(x0 + TW, width) - 1, y1 = min(y0 + TH, height) - 1;
    float* const dm = shared;
    float* const hs = dm + (map_pitch(TW + search) + map_pitch(2 * s)) * (TH + search + 2 * s);
    float* const wt = hs + map_pitch(TW + search) * (TH + search + 2 * s);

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
                        tile_weights<NT, S, IMG, Mode>(dm, hs, wt, img, bwd_img, center, bwd, a.distance, ox, oy, s,
                                                 weight_mode, a.h2_inv_norm, width, height, x0, y0, x1, y1, tid,
                                                 interior, stride, origin, plane);
                        for (int k = 0; k < PIX; ++k) {
                            if (inside[k]) u4[k] = wt[(y[k] - y0) * (x1 - x0 + 1) + x[k] - x0];
                        }
                    }
                    tile_weights<NT, S, IMG, Mode>(dm, hs, wt, fwd_img, img, fwd, center, a.distance, ox, oy, s,
                                             weight_mode, a.h2_inv_norm, width, height, qx0, qy0, qx1, qy1, tid,
                                             interior, stride, origin, plane,
                                             weight_save ? weight_save + maps : nullptr);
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
template <int TW, int TH, int PIX, int S, bool IMG, bool KEEP>
__global__ void __launch_bounds__(TW * TH / PIX, 2) tile_kernel_two(NlmTileArgs a) {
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

// The shared memory every supported device grants without asking.
constexpr long long kTileSharedBytes = 48 * 1024;
// Patch radii with a kernel of their own (the box sums unroll).
constexpr int kTileFixedS = 8;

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

void nlm_tile(const NlmTileArgs& args, cudaStream_t stream) {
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
