// SPDX-License-Identifier: GPL-2.0-only
#pragma once

namespace nss_cuda {

// The driver splits filtered output only for the raster supported by
// band16_kernel_local. The aggregator also checks the actual band, grid
// and batch offsets before replacing the global stable sort.
constexpr bool local_band_shape(int block, int group, int step, int range) {
    return block == 16 && group == 32 && (step == 4 || step == 8) && range >= 0 && range <= 16;
}

// Relative patch IDs occupy 16 bits. Keep the measured sub-batch
// separate from the hard capacity of the local lists.
inline constexpr int kLocalBandRefs = 1664;
inline constexpr int kLocalBandPatches = 1 << 16;
static_assert(kLocalBandRefs * 32 <= kLocalBandPatches);

}  // namespace nss_cuda
