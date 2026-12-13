// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include "cuda/runtime/frame_io.hpp"
#include "cuda/runtime/format16_kernel.hpp"
#include "frontend/format16.hpp"

namespace nss_cuda {

// The caller owns a packed plane buffer and serializes all its uses on stream.
// Staged bytes and referenced frames remain alive through stream completion.
inline void unpack_host16(const VSFrame* frame, int plane, const VSVideoFormat& format, const VSAPI* api,
                          const void* staged, bool direct, void* packed, void* target,
                          int width, int height, cudaStream_t stream) {
    const auto range = nss::frontend::range16(frame, plane, format, api);
    const std::size_t row = static_cast<std::size_t>(width) * 2;
    if (direct)
        upload_direct(api->getReadPtr(frame, plane), api->getStride(frame, plane), row, height, packed, row, stream);
    else
        upload_staged(staged, row, height, packed, row, stream);
    launch_convert16(packed, row, target, row * 2, width, height, false, range.offset, range.scale, stream);
}

inline void pack_host16(const VSFrame* source, int plane, const VSVideoFormat& format, const VSAPI* api,
                        const void* input, void* packed, int width, int height, cudaStream_t stream) {
    const auto range = nss::frontend::range16(source, plane, format, api);
    const std::size_t row = static_cast<std::size_t>(width) * 2;
    launch_convert16(input, row * 2, packed, row, width, height, true, range.offset, range.scale, stream);
}

}  // namespace nss_cuda
