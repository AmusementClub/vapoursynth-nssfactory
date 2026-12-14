// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include "cuda/runtime/gpu_frames.hpp"

namespace nss_cuda {

// R81 consumes a request when handing a frame to CUDA. Take the ordinary
// center first, from a separate request, so untouched planes can stay with
// the core. Never write to a shared plane or publish a new producer for it.
class SharedPlanes {
public:
    void add(int plane) { mask_ |= 1u << plane; }
    bool contains(int plane) const { return (mask_ & (1u << plane)) != 0; }

    void request(int n, VSNode* node, VSFrameContext* ctx, const VSAPI* api) const {
        if (mask_) api->requestFrameFilter(n, node, ctx);
    }

    const VSFrame* take(int n, VSNode* node, VSFrameContext* ctx, nss::FrameScope& frames) const {
        return mask_ ? frames.getFrameFilter(n, node, ctx) : nullptr;
    }

    VSFrame* output(const GpuFrames& gpu, nss::FrameScope& frames, const VSVideoInfo& vi,
                    const VSFrame* original, const VSFrame* props) const {
        if (!mask_) return gpu.new_frame(frames, &vi.format, vi.width, vi.height, props);
        const VSFrame* planes[3]{};
        const int indices[3]{0, 1, 2};
        for (int p = 0; p < vi.format.numPlanes; ++p)
            if (contains(p)) planes[p] = original;
        return frames.newVideoFrame2(&vi.format, vi.width, vi.height, planes, indices, original, gpu.core());
    }

private:
    unsigned mask_ = 0;
};

}  // namespace nss_cuda
