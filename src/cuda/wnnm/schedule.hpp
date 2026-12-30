// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include <cstddef>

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

// Spatial staging and rolling uploads benefit from streaming large
// planes. Keep the legacy temporal path and partial cache lines cached.
constexpr bool wnnm_stream_rows(std::size_t row_bytes, int height, int radius, bool rolling) {
    return (radius == 0 || rolling) && row_bytes >= 1024 && row_bytes % 64 == 0 && height > 0 &&
           row_bytes * static_cast<std::size_t>(height) >= (1u << 20);
}

}  // namespace nss_cuda
