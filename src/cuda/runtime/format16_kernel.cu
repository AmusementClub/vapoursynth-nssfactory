// SPDX-License-Identifier: GPL-2.0-only
#include "cuda/runtime/format16_kernel.hpp"
#include "cuda/runtime/error.hpp"

#include <cuda_fp16.h>

namespace nss_cuda {
namespace {

template <bool Pack, bool Half>
__global__ void convert_plane(const unsigned char* src, std::size_t src_pitch, unsigned char* dst,
                              std::size_t dst_pitch, unsigned width, unsigned height, float offset, float scale) {
    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;
    for (unsigned y = blockIdx.y * blockDim.y + threadIdx.y; y < height; y += gridDim.y * blockDim.y) {
        const auto* from = src + y * src_pitch;
        auto* to = dst + y * dst_pitch;
        if constexpr (Pack) {
            const float v = reinterpret_cast<const float*>(from)[x];
            auto* out = reinterpret_cast<unsigned short*>(to);
            if constexpr (Half) {
                out[x] = __half_as_ushort(__float2half_rn(v));
            } else {
                // Keep the two roundings, including at half-integer code values.
                const float code = __fadd_rn(__fmul_rn(v, scale), offset);
                out[x] = static_cast<unsigned short>(__float2uint_rn(fminf(65535.f, fmaxf(0.f, code))));
            }
        } else {
            const auto v = reinterpret_cast<const unsigned short*>(from)[x];
            auto* out = reinterpret_cast<float*>(to);
            if constexpr (Half) {
                out[x] = __half2float(__ushort_as_half(v));
            } else {
                out[x] = __fdiv_rn(__fsub_rn(static_cast<float>(v), offset), scale);
            }
        }
    }
}

}  // namespace

void launch_convert16(const void* src, std::size_t src_pitch, void* dst, std::size_t dst_pitch,
                      int width, int height, bool pack, float offset, float scale, cudaStream_t stream) {
    const dim3 threads(32, 8);
    const unsigned rows = (static_cast<unsigned>(height) + threads.y - 1) / threads.y;
    const dim3 blocks((static_cast<unsigned>(width) + threads.x - 1) / threads.x, rows < 65535u ? rows : 65535u);
    const auto* in = static_cast<const unsigned char*>(src);
    auto* out = static_cast<unsigned char*>(dst);
    if (pack) {
        if (scale == 0.f)
            convert_plane<true, true><<<blocks, threads, 0, stream>>>(in, src_pitch, out, dst_pitch, width, height, offset, scale);
        else
            convert_plane<true, false><<<blocks, threads, 0, stream>>>(in, src_pitch, out, dst_pitch, width, height, offset, scale);
    } else {
        if (scale == 0.f)
            convert_plane<false, true><<<blocks, threads, 0, stream>>>(in, src_pitch, out, dst_pitch, width, height, offset, scale);
        else
            convert_plane<false, false><<<blocks, threads, 0, stream>>>(in, src_pitch, out, dst_pitch, width, height, offset, scale);
    }
    NSS_CUDA_CHECK_LAUNCH();
}

}  // namespace nss_cuda
