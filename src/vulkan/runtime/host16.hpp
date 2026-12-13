// SPDX-License-Identifier: GPL-2.0-only
#pragma once
#include "vulkan/runtime/frame_memory.hpp"
#include "vulkan/runtime/gpu_frames.hpp"
#include "vulkan/runtime/memory.hpp"

namespace nss_vk {
inline std::size_t host16_pitch(int width) { return (static_cast<std::size_t>(width) * 2 + 3) & ~std::size_t{3}; }
inline HostPlane stage_host16(PlaneStore& packed, FrameMemory& memory, const VSFrame* frame, int plane,
                              int region, std::size_t offset, int width, int height, const VSAPI* api) {
    const auto pitch = host16_pitch(width);
    const auto host = memory.pinned(frame, plane, api->getReadPtr(frame, plane), api->getStride(frame, plane), pitch);
    if (!host) packed.write(region, offset, api->getReadPtr(frame, plane),
                                                  api->getStride(frame, plane), width * 2, height, pitch);
    return host;
}
inline void record_host16(const GpuFrames& conversion, const PlaneStore& packed, const PlaneStore& decoded,
                           HostPlane host, const VSFrame* frame, int plane, int region, std::size_t offset,
                           int width, int height, Slot& slot, const VSAPI* api) {
    const auto pitch = host16_pitch(width);
    if (host) packed.record_upload(slot.commands(Slot::Upload), region, offset, pitch * height, host.buffer, host.offset);
    else packed.record_upload(slot.commands(Slot::Upload), region, offset, pitch * height);
    const auto at = packed.region_bytes() * static_cast<std::size_t>(region) + offset;
    conversion.record16(slot.commands(Slot::Compute), frame, plane, false, packed.address() + at, pitch,
                         decoded.address() + at, width * sizeof(float), width * sizeof(float), height);
    compute_barrier(slot.device(), slot.commands(Slot::Compute));
    slot.retain(frame, api);
}
}  // namespace nss_vk
