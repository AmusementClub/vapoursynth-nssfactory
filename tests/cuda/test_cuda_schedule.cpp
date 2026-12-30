// SPDX-License-Identifier: GPL-2.0-only
// Dispatch boundaries are host-only so they are also tested without SM75.
#include "cuda/bm3d/schedule.hpp"
#include "cuda/common/aggregate_schedule.hpp"
#include "cuda/pnlm/schedule.hpp"
#include "cuda/runtime/device.hpp"
#include "cuda/wnnm/schedule.hpp"
#include "gpuhost/nlm_schedule.hpp"

using nss::gpuhost::nlm_linear_pairs;
using nss_cuda::bm3d_sm75_image;
using nss_cuda::bm3d_turing;
using nss_cuda::cuda_jit_override;
using nss_cuda::dense_wiener_8x32;

static_assert(!cuda_jit_override(nullptr) && !cuda_jit_override("") && !cuda_jit_override("0"));
static_assert(cuda_jit_override("1") && cuda_jit_override("2") && cuda_jit_override("01"));
static_assert(cuda_jit_override(" 1") && cuda_jit_override("unknown"));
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

using nss::gpuhost::nlm_pair_geometry;
using nss::gpuhost::pnlm_can_fuse;
using nss::gpuhost::pnlm_match_capacity;
using nss_cuda::local_band_shape;
using nss_cuda::pnlm_stage_list;
using nss_cuda::wnnm_compact_match;
using nss_cuda::wnnm_leaf_scratch;
using nss_cuda::wnnm_stream_rows;
static_assert(wnnm_compact_match(8, true, false) && wnnm_compact_match(12, true, false));
static_assert(!wnnm_compact_match(7, true, false) && !wnnm_compact_match(8, false, false));
static_assert(!wnnm_compact_match(12, true, true));

static_assert(wnnm_stream_rows(1024, 1024, 0, false) && wnnm_stream_rows(3840, 540, 0, false));
static_assert(!wnnm_stream_rows(1024, 1023, 0, false) && !wnnm_stream_rows(960, 2048, 0, false));
static_assert(!wnnm_stream_rows(1919 * 4, 1080, 0, false) && !wnnm_stream_rows(1920 * 4, 1080, 1, false));
static_assert(wnnm_stream_rows(1920 * 4, 1080, 1, true) && wnnm_stream_rows(1024, 1024, 2, true));
static_assert(!wnnm_stream_rows(1920 * 4 - 4, 1080, 1, true) && !wnnm_stream_rows(1024, 1023, 2, true));

static_assert(nlm_pair_geometry(96, 96, 20, 12));
static_assert(!nlm_pair_geometry(95, 96, 20, 12) && !nlm_pair_geometry(96, 95, 20, 12));
static_assert(!nlm_pair_geometry(128, 128, 21, 12) && !nlm_pair_geometry(128, 128, 1, 13));
static_assert(!nlm_pair_geometry(128, 128, 1, 0) && nlm_pair_geometry(66, 66, 1, 1));

static_assert(pnlm_match_capacity(2) == 7 && pnlm_match_capacity(8) == 7 && pnlm_match_capacity(9) == 11);
static_assert(pnlm_match_capacity(16) == 15 && pnlm_match_capacity(17) == 19 && pnlm_match_capacity(32) == 31);
static_assert(pnlm_can_fuse(4, 16) && !pnlm_can_fuse(5, 16) && !pnlm_can_fuse(4, 17));
static_assert(pnlm_stage_list(4, 4, 2, 2) && !pnlm_stage_list(4, 5, 2, 2));
static_assert(pnlm_stage_list(4, 8, 3, 2) && !pnlm_stage_list(4, 9, 3, 2) && !pnlm_stage_list(4, 8, 3, 1));
static_assert(!pnlm_stage_list(6, 16, 3, 1) && pnlm_stage_list(6, 16, 4, 1) && pnlm_stage_list(8, 16, 2, 2));

static_assert(local_band_shape(16, 32, 4, 16) && local_band_shape(16, 32, 8, 0));
static_assert(!local_band_shape(16, 32, 6, 8) && !local_band_shape(16, 32, 4, 17));
static_assert(!local_band_shape(8, 32, 4, 8) && !local_band_shape(16, 16, 8, 8));

static_assert(wnnm_leaf_scratch(8, 32, 3, 0));
static_assert(!wnnm_leaf_scratch(8, 32, 3, 1) && !wnnm_leaf_scratch(8, 32, 4, 0));
static_assert(!wnnm_leaf_scratch(8, 31, 3, 0) && !wnnm_leaf_scratch(6, 32, 3, 0));

int main() {}
