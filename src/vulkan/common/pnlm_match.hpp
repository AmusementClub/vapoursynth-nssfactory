// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include "gpuhost/pnlm_schedule.hpp"

namespace nss_vk {

// Keep the portable 8/16/32 variants off NVIDIA. For B4 and small
// searches the 31-entry matcher outperforms the 27-entry variant.
constexpr int pnlm_vk_capacity(bool nvidia, int block, int a, int group) {
    if (!nvidia) return group <= 8 ? 7 : group <= 16 ? 15 : 31;
    const int k = nss::gpuhost::pnlm_match_capacity(group);
    return k == 27 && block == 4 && a < 7 ? 31 : k;
}

// Unfused matcher, K is the compiled capacity excluding the reference.
// On SM75 a single turn of the row ring and a full insertion beat the
// batched/segmented version in these long-list families. Keep the
// independently specialized weighting pass.
constexpr bool pnlm_single_turn(bool sm75, int q, int k) {
    return sm75 && ((q == 2 && (k == 23 || k == 27)) || (q == 3 && k == 23));
}

}  // namespace nss_vk
