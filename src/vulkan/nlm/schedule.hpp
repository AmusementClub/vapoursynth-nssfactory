// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include "gpuhost/nlm_schedule.hpp"

namespace nss_vk {

// Only used after the luma tile and its two maps fit. The original
// paired kernel can still need full-frame weight maps on the border.
struct NlmPairSchedule {
    bool paired;
    bool skip_maps;
    bool stage;
    bool linear;
    bool reuse_rows;
};

struct NlmPairOptions {
    bool guided;
    bool welsch;
    bool nvidia;
    bool sm75;
    bool images_fit;
};

constexpr NlmPairSchedule nlm_pair_schedule(int width, int height, int a, int s, int d, NlmPairOptions options) {
    const auto [guided, welsch, nvidia, sm75, images_fit] = options;
    const bool plain = !guided && welsch;
    const bool original = plain && d >= 2 && s >= 2 && s <= 4;
    // At s=2,3 direct loads let several blocks fit where a staged pair fits once.
    const bool direct_small = (s == 2 || s == 3) && a <= 8;
    const bool spatial = s >= 8 || s == 5 || (direct_small && (s == 3 || a >= 3));
    const bool temporal =
        d >= 2 || s >= 5 || s == 3 || (s == 2 && a >= 3 && a <= 8) || (s == 4 && (a <= 2 || width >= 1280));
    const bool skip_maps =
        nvidia && nss::gpuhost::nlm_pair_geometry(width, height, a, s) && (d == 0 ? spatial : temporal);
    const bool paired = original || skip_maps;
    const bool stage = paired && !guided && !(skip_maps && direct_small) && images_fit;
    // Row reuse requires both the interior and border to use the direct layout.
    const bool direct = skip_maps && !stage;
    const bool linear = direct && nss::gpuhost::nlm_linear_pairs(sm75, s, d, plain);
    const bool reuse_rows = direct && !linear && (s >= 9 || (s == 8 && !guided));
    return {paired, skip_maps, stage, linear, reuse_rows};
}

}  // namespace nss_vk
