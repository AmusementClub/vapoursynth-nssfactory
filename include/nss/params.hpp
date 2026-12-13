// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include <cstdint>

namespace nss {

inline constexpr int kNlmDefaultD = 1;
inline constexpr int kNlmDefaultA = 2;
inline constexpr int kNlmDefaultS = 4;
inline constexpr float kNlmDefaultH = 1.2f;
inline constexpr float kNlmDefaultWref = 1.0f;
// Legal-shape caps (failure contract): far beyond any denoise use; they
// bound edge-band work and int arithmetic rather than modeling intent.
inline constexpr int kNlmMaxD = 256;
inline constexpr int kNlmMaxS = 1024;
// kNlmMaxA bounds the quadratic offset-pair count ((2a+1)^2/2 per frame)
// so a pathological search radius cannot hang the host; 64 matches the
// shared kBmMaxRange precedent. kNlmMaxPinnedFrameBytes bounds the
// 2d+1 input frames a request pins (framework-side memory outside the
// admission budget): 4K RGB at d=256 would otherwise pin ~100 GB.
inline constexpr int kNlmMaxA = 64;
// NLM distance channels (shared by every backend).
enum class ChannelMode { Y, UV, YUV, RGB };
// NLM weight of a box-summed distance, u = sum * h2_inv_norm (KNLMeansCL
// wmode 0..3): exp(-u), then max(1 - u, 0) to the power 1, 2 and 8.
enum class NlmWeight { Welsch, BisquareA, BisquareB, BisquareC };
inline constexpr std::int64_t kNlmMaxPinnedFrameBytes = std::int64_t{2} << 30;  // 2 GiB

inline constexpr int kBmBlock = 8;
inline constexpr int kBmGroup = 8;
inline constexpr int kBmMaxBlock = 32;
inline constexpr int kBmMaxGroup = 64;
inline constexpr int kBmDefaultStep = 8;
inline constexpr int kBmDefaultRange = 7;
inline constexpr int kBm3dDefaultRange = 9;  // BM3D's public default (the matcher's SearchConfig keeps 7)
inline constexpr int kBmMaxRange = 64;
inline constexpr int kBmDefaultPsNum = 2;
inline constexpr int kBmDefaultPsRange = 4;
inline constexpr int kBmMaxRadius = 16;
inline constexpr float kBmDefaultSigma = 3.0f;
inline constexpr float kBmHardLambda = 2.7f;

inline bool bm_allowed_block(int v) {
    return v == 1 || v == 2 || v == 4 || v == 8 || v == 12 || v == 16 || v == 32;
}

inline bool lssc_allowed_block(int v) {
    return v == 1 || v == 2 || v == 4 || v == 8 || v == 16;
}

inline bool bm_allowed_group(int v) {
    return v == 1 || v == 2 || v == 4 || v == 8 || v == 16 || v == 32 || v == 64;
}

// Linear NLH calibration against normalized channel sigma. The final selected
// coefficients are shared by the kernel, image defaults and public adapter.
inline constexpr double kNlhHardCoefficient = 2.025;
inline constexpr double kNlhWienerSigmaScale = 0.08;

inline constexpr int kWnnmMaxBlock = 16;
inline constexpr int kWnnmMaxGroup = 32;
inline constexpr int kWnnmDefaultBlock = 8;
inline constexpr int kWnnmDefaultStep = 8;
inline constexpr int kWnnmDefaultGroup = 8;
inline constexpr int kWnnmDefaultRange = 7;
inline constexpr int kWnnmDefaultRadius = 0;
inline constexpr int kWnnmDefaultPsNum = 2;
inline constexpr int kWnnmDefaultPsRange = 4;
inline constexpr int kWnnmDefaultResidual = 0;
// residual=1 demeans rows (Matlab Estimation pipeline). residual=0 keeps DC in
// the ADMM matrix (bare MCWNNM_ADMM.m). Factory default matches Estimation.
inline constexpr int kMcwnnmDefaultResidual = 1;
inline constexpr int kWnnmDefaultAdaptive = 1;
inline constexpr float kWnnmDefaultSigma = 3.0f;

inline constexpr int kSvdMaxM = 256;
inline constexpr int kSvdMaxN = 32;

inline constexpr int kMcwnnmDefaultBlock = 8;
inline constexpr int kMcwnnmDefaultStep = 8;
inline constexpr int kMcwnnmDefaultGroup = 8;
inline constexpr int kMcwnnmDefaultRange = 7;
inline constexpr int kMcwnnmDefaultAdmmIter = 10;
inline constexpr float kMcwnnmDefaultRho = 3.f;
inline constexpr float kMcwnnmDefaultMu = 1.001f;
inline constexpr int kMcwnnmDefaultAdaptive = 0;
inline constexpr float kMcwnnmDefaultSigma = 3.0f;
inline constexpr int kMcwnnmDefaultIters = 2;
inline constexpr float kMcwnnmDefaultDelta = 0.1f;

// TWSC's default is a fast geometry, the same for every noise level (sigma
// sets the strength). The quality geometry of the paper's regime is
// block_step=1, group_size=90 and 12 rounds (4 on the fast color path), at
// thousands of times the cost; callers override the fields independently.
inline constexpr int kTwscDefaultBlock = 8;
inline constexpr int kTwscDefaultStep = 8;
inline constexpr int kTwscDefaultGroup = 8;
inline constexpr int kTwscDefaultIters = 2;

inline constexpr int kNcsrDefaultBlock = 8;
inline constexpr int kNcsrDefaultStep = 8;
inline constexpr int kNcsrDefaultGroup = 8;
inline constexpr int kNcsrDefaultRange = 7;
inline constexpr int kNcsrDefaultIters = 2;
inline constexpr float kNcsrDefaultDelta = 0.1f;
inline constexpr float kNcsrDefaultSigma = 3.0f;

inline constexpr int kLsscDefaultBlock = 8;
inline constexpr int kLsscDefaultStep = 4;
inline constexpr int kLsscDefaultAtoms = 256;
inline constexpr int kLsscDefaultClusters = 64;
inline constexpr float kLsscDefaultSigma = 3.0f;

enum class Distance { SSD };

struct SearchConfig {
    int block = kBmBlock;
    int step = kBmDefaultStep;
    int group = kBmGroup;
    int bm_range = kBmDefaultRange;
    int radius = 0;
    int ps_num = kBmDefaultPsNum;
    int ps_range = kBmDefaultPsRange;
    // Valid slots in the fixed 2*radius+1 layout; -1 means ntemp.
    int valid_t_begin = 0;
    int valid_t_end = -1;
    // Opt in to one- and two-seed row scans. Other matchers keep their traversal.
    bool use_seed_rows = false;
};

}  // namespace nss
