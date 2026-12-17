// SPDX-License-Identifier: GPL-2.0-only
#pragma once
#include <cstddef>

namespace nss_cuda {
// Avoid overflow when validating total per-block shared memory.
constexpr bool da3d_shared_fits(std::size_t stat, std::size_t dynamic, std::size_t limit) {
    return stat <= limit && dynamic <= limit - stat;
}
}  // namespace nss_cuda
