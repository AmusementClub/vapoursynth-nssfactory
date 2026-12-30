// SPDX-License-Identifier: GPL-2.0-only
#pragma once

namespace nss::gpuhost {

// K excludes the reference. Both backends compile groups up to eight
// together, then one variant per four entries through group 32.
constexpr int pnlm_match_capacity(int group) { return group <= 8 ? 7 : ((group + 3) / 4) * 4 - 1; }

// Upper bound only. The backend may still prefer a separate key buffer.
constexpr bool pnlm_can_fuse(int a, int group) { return a <= 4 && group <= 16; }

}  // namespace nss::gpuhost
