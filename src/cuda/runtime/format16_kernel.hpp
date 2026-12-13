// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace nss_cuda {

void launch_convert16(const void* src, std::size_t src_pitch, void* dst, std::size_t dst_pitch,
                      int width, int height, bool pack, float offset, float scale, cudaStream_t stream);

}  // namespace nss_cuda
