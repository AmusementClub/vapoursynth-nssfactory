// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include "gpuhost/pnlm_schedule.hpp"

namespace nss_cuda {

// With no key buffer, stage the short list in the future estimate only
// when a separate weighting pass pays. Count the actual frames at the
// clip edge. A 4x4 estimate has room for just eight position/weight pairs.
constexpr bool pnlm_stage_list(int block, int group, int a, int frames) {
    if (!nss::gpuhost::pnlm_can_fuse(a, group)) return false;
    if (block == 4) return group <= 8 && frames > 1 && (a >= 3 || (a == 2 && group <= 4));
    return a >= 2 && (frames > 1 || a == 4);
}

}  // namespace nss_cuda
