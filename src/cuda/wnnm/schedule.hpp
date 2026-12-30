// SPDX-License-Identifier: GPL-2.0-only
#pragma once

namespace nss_cuda {

// Changing scratch size can change batching, the matcher and its SSD
// reduction. Grow WNNM batches only on the spatial column path.
constexpr bool wnnm_leaf_scratch(int block, int group, int step, int radius) {
    return radius == 0 && block == 8 && step == 3 && group == 32;
}

// The compact WNNM window uses native warp reductions on SM80+.
// An SM80+ device may instead JIT the embedded compute_75 PTX.
// Keep incremental selection and the original seed threshold there.
constexpr bool wnnm_compact_match(int cc_major, bool native, bool forced_jit) {
    return cc_major >= 8 && native && !forced_jit;
}

}  // namespace nss_cuda
