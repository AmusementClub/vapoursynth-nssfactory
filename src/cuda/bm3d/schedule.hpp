// SPDX-License-Identifier: GPL-2.0-only
#pragma once

namespace nss_cuda {

constexpr bool bm3d_sm75_image(int ptx, int binary) { return ptx == 75 && binary == 75; }

// A forced JIT on SM75 can report the same version pair as the native
// image. Never promote a JIT-only device or a forced PTX run.
constexpr bool bm3d_turing(int major, int minor, bool native, bool forced_jit) {
    return major == 7 && minor == 5 && native && !forced_jit;
}

// The densely overlapping B8/G32 Wiener stage is register limited on
// Turing. Sparse grids did not show a consistent end-to-end improvement.
constexpr bool dense_wiener_8x32(int block, int group, int step) {
    return block == 8 && group == 32 && step > 0 && step <= block / 2;
}

}  // namespace nss_cuda
