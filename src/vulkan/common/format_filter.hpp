// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include "frontend/format16.hpp"
#include "vulkan/runtime/format16.hpp"
#include "vulkan/runtime/gpu_frames.hpp"

namespace nss_vk {

template<VSPublicFunction Create, nss::frontend::Planes16 Policy = nss::frontend::Planes16::Sigma>
inline constexpr auto gpu_create =
    nss::checked_create<nss::frontend::format_filter<Create, take_clips, convert_gpu16, Policy>, kDefaultMemoryLimitMb>;

}  // namespace nss_vk
