// SPDX-License-Identifier: GPL-2.0-only
// Compile the shared dispatch boundaries in either GPU build.
#include "gpuhost/match_schedule.hpp"

using nss::gpuhost::window_item_rows;
using nss::gpuhost::wnnm_window_side;
static_assert(wnnm_window_side({80, 80, 80, 8, 6, 16}) == 0);
static_assert(wnnm_window_side({80, 80, 80, 8, 7, 2}) == 15);
static_assert(wnnm_window_side({80, 80, 80, 8, 12, 32}) == 25);
static_assert(wnnm_window_side({80, 80, 80, 8, 13, 32}) == 0);
static_assert(wnnm_window_side({80, 80, 80, 8, 7, 16, 1, 0, 6}) == 0);
static_assert(wnnm_window_side({80, 80, 80, 8, 7, 16, 3}) == 0);
// Vulkan's compiled fixed sides must agree with CUDA's row selection.
static_assert(window_item_rows(15, 8, 1, 6) == 4 && window_item_rows(17, 8, 1, 6) == 6);
static_assert(window_item_rows(19, 8, 1, 6) == 4 && window_item_rows(21, 8, 1, 6) == 3);
static_assert(window_item_rows(23, 8, 1, 6) == 6 && window_item_rows(25, 8, 1, 6) == 5);

using nss::gpuhost::wnnm_wide_prediction;
static_assert(wnnm_wide_prediction({80, 80, 80, 8, 7, 10}, 2, 4));
static_assert(wnnm_wide_prediction({80, 80, 80, 8, 9, 32}, 2, 4));
static_assert(!wnnm_wide_prediction({80, 80, 80, 8, 7, 9}, 2, 4));
static_assert(!wnnm_wide_prediction({80, 80, 80, 8, 7, 33}, 2, 4));
static_assert(!wnnm_wide_prediction({80, 80, 80, 8, 7, 16, 3}, 2, 4));
static_assert(!wnnm_wide_prediction({80, 80, 80, 4, 7, 16}, 2, 4));
static_assert(!wnnm_wide_prediction({80, 80, 80, 8, 7, 16}, 1, 4));
static_assert(!wnnm_wide_prediction({80, 80, 80, 8, 7, 16}, 2, 5));
