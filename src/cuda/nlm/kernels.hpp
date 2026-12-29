// SPDX-License-Identifier: GPL-2.0-only
// Device NLM (the CPU nlm.cpp model): for every offset (frame i, oy, ox) in
// the lower half of the search volume, a clamped distance map between the
// centre frame and the neighbour is box-summed over (2s+1)^2, turned into a
// weight of u = sum * h2_inv_norm (NlmWeight), and accumulated symmetrically: pixel
// p receives the neighbour at p + o with w1(p) and the mirrored neighbour at
// p - o with w2(p - o). Every pixel is owned by one thread, so results are
// run-to-run identical.
#pragma once

#include <cuda_runtime.h>

namespace nss_cuda {

enum class NlmDistance : int { Luma, Chroma, Yuv, Rgb };  // nss::ChannelMode Y / UV / YUV / RGB
// nss::NlmWeight: exp(-u), then max(1 - u, 0) to the power 1, 2 and 8.
enum class NlmWeight : int { Welsch, BisquareA, BisquareB, BisquareC };

struct NlmPlanes {
    const float* p[3];  // used channels, tight pitch (width floats)
};

// hsum(x, y) = sum_{j=-s..s} D(center(clamp(x+j), y), neighbor(clamp(clamp(x+j)+ox), clamp(y+oy))).
void nlm_distance_hsum(const NlmPlanes& center, const NlmPlanes& neighbor, NlmDistance distance, int ox, int oy,
                       int s, int width, int height, float* hsum, cudaStream_t stream);

struct NlmAccumArgs {
    const float* hsum_bwd;  // pair (centre, backward frame at +o)
    const float* hsum_fwd;  // pair (forward frame, centre at +o); == hsum_bwd for the centre frame
    NlmPlanes src_bwd;
    NlmPlanes src_fwd;
    int channels;
    int ox, oy, s;
    NlmWeight weight_mode;
    float h2_inv_norm;
    int width, height;
    float* weight;
    float* max_weight;
    float* wdst[3];
};
void nlm_accumulate(const NlmAccumArgs& args, cudaStream_t stream);

// weight = 0, wdst = 0, max_weight = FLT_EPSILON.
void nlm_reset(float* weight, float* max_weight, float* const* wdst, int channels, int width, int height,
               cudaStream_t stream);

// out = (wref * maxw * src + wdst) / (wref * maxw + weight).
void nlm_finish(const float* src, const float* weight, const float* max_weight, const float* wdst, float wref,
                int width, int height, float* out, cudaStream_t stream);

// The whole frame in one launch. A block owns a tile of the output and keeps
// its pixels' sums in registers through every offset of every frame pair: per
// offset the distance map of the tile with its halo, the row sums and the
// weights go through shared memory, so the frames are read from the device's
// memory once and only the result is written. Where they fit beside the maps
// (one channel, the default radii), the block first copies the windows of the
// centre frame and of each pair into shared memory and reads those: the
// frames' rows of a tile do not stay in the first-level cache otherwise. The sums are taken in the
// order of the kernels above (per pixel: j ascending, then k ascending, then
// the offsets ascending); the distances are stored before they are summed,
// which the kernels above may contract, so the two agree to rounding.
inline constexpr int kNlmTileFrames = 17;

// The UV specialization uses the same offset and box-sum order as the
// generic tile. UV and Half2 store a float2 or ushort2 per pixel in p[0].
void nlm_pack_uv(const float* u, const float* v, void* dst, size_t pixels, cudaStream_t stream);

enum class NlmTileMode { Generic, UV, Half2 };

struct NlmTileArgs {
    NlmTileMode mode = NlmTileMode::Generic;
    NlmPlanes ref[kNlmTileFrames];  // window slot t: the planes the distances are taken on
    NlmPlanes src[kNlmTileFrames];  // window slot t: the planes that are averaged (ref without rclip)
    NlmDistance distance;
    NlmWeight weight_mode;
    int channels;
    int d, a, s;
    float h2_inv_norm, wref;
    int width, height;
    float* out[3];
    // d = 1 only, either may be null. The weight map of (the next frame against this one) at offset o is
    // also the map of (the next frame as the centre against its backward frame): weight_save takes it
    // for every offset ((2a + 1)^2 planes, offset (ox, oy) at (oy + a) * (2a + 1) + ox + a), and
    // weight_load holds what the frame before saved, which tiles away from the border read instead of
    // computing their backward maps.
    float* weight_save;
    const float* weight_load;
};
// Whether the window (2d + 1 frames) and the tile's shared memory fit.
bool nlm_tile_supported(int d, int a, int s);
// Both temporal directions evaluated together. No saved weight maps.
bool nlm_paired_luma(int width, int height, int a, int s);
void nlm_tile(const NlmTileArgs& args, cudaStream_t stream, bool sm75);

}  // namespace nss_cuda
