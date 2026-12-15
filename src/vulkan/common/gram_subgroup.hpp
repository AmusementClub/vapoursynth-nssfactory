// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include "vulkan/runtime/device.hpp"

#include <algorithm>
#include <cstdint>

namespace nss_vk {

// WNNM and MCWNNM split Gram rows into 8-lane segments in a workgroup
// of 128. The G16/G32 block solvers have only 32 invocations, so a device
// restricted to wave64 must still emulate those. Prefer wave32 when available.
// Zero means the pipeline does not request a native subgroup.
inline std::uint32_t gram_subgroup_size(const DeviceCaps& caps, int lanes, bool force_emulation,
                                        std::uint32_t workgroup_invocations = 0) {
    if (lanes <= 0 || force_emulation || !caps.subgroup_size_control || !caps.compute_full_subgroups ||
        !caps.required_size_in_compute || !caps.min_subgroup_size || caps.min_subgroup_size > caps.max_subgroup_size)
        return 0;
    const auto width = std::clamp(kWarpLanes, caps.min_subgroup_size, caps.max_subgroup_size);
    const auto segment = static_cast<std::uint32_t>(lanes);
    const std::uint32_t invocations = workgroup_invocations ? workgroup_invocations : lanes == 8 ? 128u : 32u;
    return width % segment == 0 && invocations % width == 0 ? width : 0u;
}

}  // namespace nss_vk
