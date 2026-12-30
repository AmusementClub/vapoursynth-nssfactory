// SPDX-License-Identifier: GPL-2.0-only
// Dispatch boundaries are host-only so they are also tested without SM75.
#include "cuda/bm3d/schedule.hpp"
#include "gpuhost/nlm_schedule.hpp"

using nss::gpuhost::nlm_linear_pairs;
using nss_cuda::bm3d_jit_override;
using nss_cuda::bm3d_sm75_image;
using nss_cuda::bm3d_turing;
using nss_cuda::dense_wiener_8x32;

static_assert(!bm3d_jit_override(nullptr) && !bm3d_jit_override("") && !bm3d_jit_override("0"));
static_assert(bm3d_jit_override("1") && bm3d_jit_override("2") && bm3d_jit_override("01"));
static_assert(bm3d_jit_override(" 1") && bm3d_jit_override("unknown"));
static_assert(bm3d_sm75_image(75, 75));
static_assert(!bm3d_sm75_image(75, 120) && !bm3d_sm75_image(70, 75) && !bm3d_sm75_image(120, 120));
static_assert(bm3d_turing(7, 5, true, false));
static_assert(!bm3d_turing(7, 5, true, true));
static_assert(!bm3d_turing(7, 5, false, false));
static_assert(!bm3d_turing(7, 0, true, false));
static_assert(!bm3d_turing(8, 6, true, false));
static_assert(!bm3d_turing(12, 0, true, false));
static_assert(dense_wiener_8x32(8, 32, 2) && dense_wiener_8x32(8, 32, 4));
static_assert(!dense_wiener_8x32(8, 32, 0) && !dense_wiener_8x32(8, 32, -1));
static_assert(!dense_wiener_8x32(8, 32, 5) && !dense_wiener_8x32(8, 32, 8));
static_assert(!dense_wiener_8x32(16, 32, 4) && !dense_wiener_8x32(8, 16, 4));
static_assert(nlm_linear_pairs(true, 8, 2, true) && nlm_linear_pairs(true, 12, 1, true));
static_assert(!nlm_linear_pairs(true, 9, 2, true) && !nlm_linear_pairs(false, 8, 2, true));
static_assert(!nlm_linear_pairs(true, 8, 0, true) && !nlm_linear_pairs(true, 12, 2, false));

int main() {}
