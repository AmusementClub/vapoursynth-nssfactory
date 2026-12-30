// SPDX-License-Identifier: GPL-2.0-only
#pragma once

namespace nss_cuda {

// Changing scratch size can change batching, the matcher and its SSD
// reduction. Grow WNNM batches only on the spatial column path.
constexpr bool wnnm_leaf_scratch(int block, int group, int step, int radius) {
    return radius == 0 && block == 8 && step == 3 && group == 32;
}

}  // namespace nss_cuda
