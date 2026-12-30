// SPDX-License-Identifier: GPL-2.0-only
#pragma once

namespace nss::gpuhost {

// The 32x32 paired luma kernels need at least one full interior tile.
// Each backend checks its own shared memory and weight-map constraints.
constexpr bool nlm_pair_geometry(int width, int height, int a, int s) {
    const int reach = a + s;
    return s >= 1 && s <= 12 && reach <= 32 && width >= 64 + reach && height >= 64 + reach;
}

// Within the direct, map-free paired luma path on SM75, both backends
// favor four outputs per thread at these radii. S=9 still favors eight.
constexpr bool nlm_linear_pairs(bool sm75, int s, int d, bool unguided_welsch) {
    return sm75 && d > 0 && unguided_welsch && (s == 8 || s == 12);
}

}  // namespace nss::gpuhost
