// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace nss_cuda {

void launch_uv(const void* u, std::size_t u_pitch, const void* v, std::size_t v_pitch,
               void* dst, int width, int height, int bytes, float offset, float scale, cudaStream_t stream);

void launch_convert16(const void* src, std::size_t src_pitch, void* dst, std::size_t dst_pitch,
                      int width, int height, bool pack, float offset, float scale, cudaStream_t stream);

}  // namespace nss_cuda
