// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include "gpuhost/geometry.hpp"

namespace nss::gpuhost {

// Rows an item takes for a tile side and block: the fewest instructions by a
// rough count a lane makes (rounds of `per_round` items, each NY candidates of
// 2 B^2 / lanes subtractions and fused multiply-adds, its region rows' loads
// and some 40 for its keys).
constexpr int window_item_rows(int tile, int block, int lanes_per, int max_ny) {
    const int per_round = 32 / lanes_per, cols = block / lanes_per;
    int best = 2;
    long long best_cost = -1;
    for (int ny = 2; ny <= max_ny; ++ny) {
        const long long rounds = (static_cast<long long>(tile) * ((tile + ny - 1) / ny) + per_round - 1) / per_round;
        const long long cost = rounds * (ny * 2 * block * cols + (ny + block - 1) * cols + 40);
        if (best_cost < 0 || cost < best_cost) best = ny, best_cost = cost;
    }
    return best;
}

// A B8 symmetric window through side 25 has at most 20 keys per
// lane. CUDA covers all six sides. Vulkan sorts from side 19 and
// retains its separate G8 selector for sides 15 and 19.
// A zero side leaves selection to the existing tiled kernels.
constexpr int wnnm_window_side(const MatchGeometry& g) {
    if (g.channels != 1 || g.block != 8 || g.group < 2 || g.group > 32 || g.range_hi >= 0) return 0;
    return g.bm_range >= 7 && g.bm_range <= 12 ? 2 * g.bm_range + 1 : 0;
}

// The reference occupies one slot. From ten patches the other keys
// span 16 or 32 lanes, enough to process both 8-column seeds in parallel.
constexpr bool wnnm_wide_prediction(const MatchGeometry& g, int ps_num, int ps_range) {
    return g.channels == 1 && g.block == 8 && g.group >= 10 && g.group <= 32 && ps_num == 2 && ps_range == 4;
}

}  // namespace nss::gpuhost
