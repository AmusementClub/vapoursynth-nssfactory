// SPDX-License-Identifier: GPL-2.0-only
#pragma once

namespace nss_vk {

// Unfused matcher, K is the compiled capacity excluding the reference.
// On SM75 a single turn of the row ring and a full insertion beat the
// batched/segmented version in these long-list families. Keep the
// independently specialized weighting pass.
constexpr bool pnlm_single_turn(bool sm75, int q, int k) {
    return sm75 && ((q == 2 && (k == 23 || k == 27)) || (q == 3 && k == 23));
}

}  // namespace nss_vk
