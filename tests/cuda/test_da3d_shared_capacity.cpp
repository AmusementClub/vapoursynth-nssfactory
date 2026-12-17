// SPDX-License-Identifier: GPL-2.0-only
// Host-only boundaries of the launch capacity predicate.
#include "cuda/da3d/shared_capacity.hpp"
#include <limits>
using nss_cuda::da3d_shared_fits;
static_assert(!da3d_shared_fits(8192, 66560, 65536));
static_assert(da3d_shared_fits(8192, 33280, 65536));
static_assert(da3d_shared_fits(8192, 66560, 74752));
static_assert(!da3d_shared_fits(8192, 66560, 74751));
static_assert(!da3d_shared_fits(65537, 0, 65536));
static_assert(!da3d_shared_fits(8192, 33280, 41471));
static_assert(da3d_shared_fits(8192, 33280, 41472));
static_assert(!da3d_shared_fits(std::numeric_limits<std::size_t>::max(), 1, 65536));
static_assert(da3d_shared_fits(0, 0, 0));
int main() {}
