// SPDX-License-Identifier: GPL-2.0-only
// PNLM on the device (model in include/nss/params/pnlm.hpp; the same bits as
// the CPU kernel). Host-callable launchers (plain C++ header).
#pragma once
#include "nss/params/pnlm.hpp"

#include <cuda_runtime.h>

#include <cstddef>

namespace nss_cuda {

inline constexpr int kPnlmMaxFrames = 2 * nss::kPnlmMaxD + 1;

// One plane: the frames searched (device planes, pitch in floats), the
// reference's at center.
struct PnlmPlane {
    const float* frames[kPnlmMaxFrames];
    int count;
    int center;
    int width, height, pitch;
    nss::PnlmScale scale;
    int a, block, group;
};

// Scratch of a plane of this size: the estimates of every reference patch,
// and optional separate match keys and counts.
std::size_t pnlm_est_bytes(int width, int height, int block);
std::size_t pnlm_keys_bytes(int width, int height, int block, int group);
// A small window (a <= 4) with a group of up to 16 can be processed
// without allocating a separate key buffer.
bool pnlm_can_fuse(int a, int group);

// Filters the plane into out (pitch floats a row). Null keys selects
// fusion or staging in est and is valid only for pnlm_can_fuse shapes.
void pnlm_run(const PnlmPlane& plane, float* est, void* keys, float* out, cudaStream_t stream);

}  // namespace nss_cuda
