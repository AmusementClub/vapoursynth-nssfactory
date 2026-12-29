// SPDX-License-Identifier: GPL-2.0-only
#pragma once

namespace nss::gpuhost {

// Within the direct, map-free paired luma path on SM75, both backends
// favor four outputs per thread at these radii. S=9 still favors eight.
constexpr bool nlm_linear_pairs(bool sm75, int s, int d, bool unguided_welsch) {
    return sm75 && d > 0 && unguided_welsch && (s == 8 || s == 12);
}

}  // namespace nss::gpuhost
