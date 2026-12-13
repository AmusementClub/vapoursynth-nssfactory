// SPDX-License-Identifier: GPL-2.0-only
#include "cuda/runtime/format16.hpp"

#include "cuda/runtime/gpu_frames.hpp"
#include "cuda/runtime/stream_pool.hpp"
#include "cuda/runtime/vs_api.hpp"
#include "frontend/format16.hpp"
#include "frontend/ownership.hpp"
#include "frontend/validate.hpp"

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nss_cuda {
namespace {

struct ConversionSlot {
    Stream stream;
    GpuStream gpu;

    explicit ConversionSlot(const std::shared_ptr<GpuFrames>& frames) : gpu(frames, stream.get()) {}
};

struct Conversion {
    nss::NodeRef src, bypass;
    VSVideoInfo target{};
    VSVideoFormat packed{};
    bool pack = false;
    unsigned passthrough = 0;
    int device = 0;
    std::shared_ptr<GpuFrames> gpu;
    std::unique_ptr<SlotPool<ConversionSlot>> pool;
};

bool valid_pitch(std::ptrdiff_t pitch, int width, int bytes) {
    return pitch > 0 && pitch % bytes == 0 && pitch / bytes >= width;
}

const VSFrame* convert_frame(int n, int reason, void* instance, void**, VSFrameContext* ctx, VSCore* core,
                             const VSAPI* api) {
    auto& d = *static_cast<Conversion*>(instance);
    if (reason == arInitial) {
        api->requestFrameFilter(n, d.src, ctx);
        if (d.bypass) api->requestFrameFilter(n, d.bypass, ctx);
        return nullptr;
    }
    if (reason != arAllFramesReady) return nullptr;

    DeviceGuard guard(d.device);
    nss::FrameScope frames(api);
    const auto& vi = d.target;
    const bool share_all = d.passthrough == ((1u << vi.format.numPlanes) - 1u);
    const VSFrame* src = share_all ? frames.getFrameFilter(n, d.src, ctx) : d.gpu->get_frame(n, d.src, ctx, frames);
    VSFrame* dst = nullptr;
    int written[3]{};
    int count = 0;
    if (d.bypass) {
        // Shared planes keep their original producer pairs. Never map them
        // for writing or publish a CUDA timeline on them.
        const VSFrame* original = frames.getFrameFilter(n, d.bypass, ctx);
        const VSFrame* from[3]{};
        const int index[3]{0, 1, 2};
        for (int p = 0; p < vi.format.numPlanes; ++p) {
            if (d.passthrough & (1u << p)) from[p] = original;
        }
        dst = frames.newVideoFrame2(&vi.format, vi.width, vi.height, from, index, src, core);
    } else {
        dst = d.gpu->new_frame(frames, &vi.format, vi.width, vi.height, src);
    }
    for (int p = 0; p < vi.format.numPlanes; ++p) {
        if (!(d.passthrough & (1u << p))) written[count++] = p;
    }
    if (count) {
        auto slot = d.pool->acquire();
        slot->gpu.begin();
        // Drain before the lease and the frame references unwind, even when
        // a later plane's import or the timeline publication fails.
        struct Drain {
            cudaStream_t stream;
            ~Drain() {
                if (stream) cudaStreamSynchronize(stream);
            }
        } drain{slot->stream.get()};
        for (int i = 0; i < count; ++i) {
            const int p = written[i];
            const int width = api->getFrameWidth(src, p), height = api->getFrameHeight(src, p);
            if (width < 1 || height < 1 || api->getFrameWidth(dst, p) != width ||
                api->getFrameHeight(dst, p) != height || !valid_pitch(api->getStride(src, p), width, d.pack ? 4 : 2) ||
                !valid_pitch(api->getStride(dst, p), width, d.pack ? 2 : 4))
                throw std::invalid_argument("nss_cuda: invalid plane geometry in 16-bit conversion");
            const auto range = nss::frontend::range16(src, p, d.packed, api);
            slot->gpu.convert16(src, dst, p, width, height, d.pack, range.offset, range.scale);
        }
        slot->gpu.publish(dst, written, static_cast<std::size_t>(count));
        slot->stream.synchronize();
        drain.stream = nullptr;
    }
    return frames.keep(dst);
}

void VS_CC free_conversion(void* instance, VSCore*, const VSAPI*) noexcept {
    auto* d = static_cast<Conversion*>(instance);
    // The VS free callback may run on any thread and cannot report an error.
    (void)cudaSetDevice(d->device);
    delete d;
}

}  // namespace

VSNode* convert_gpu16(VSNode* src, VSNode* bypass, unsigned passthrough, const VSVideoInfo& target,
                      VSCore* core, const VSAPI* api) {
    if (!src || (target.format.numPlanes != 1 && target.format.numPlanes != 3))
        throw std::invalid_argument("nss_cuda: invalid 16-bit conversion source or target");
    const auto& input = *api->getVideoInfo(src);
    const auto& wide = bypass ? input.format : target.format;
    const auto& packed = bypass ? target.format : input.format;
    if (wide.sampleType != stFloat || wide.bitsPerSample != 32 || wide.bytesPerSample != 4 ||
        (packed.sampleType != stFloat && packed.sampleType != stInteger) || packed.bitsPerSample != 16 ||
        packed.bytesPerSample != 2 || packed.numPlanes != wide.numPlanes || packed.colorFamily != wide.colorFamily ||
        packed.subSamplingW != wide.subSamplingW || packed.subSamplingH != wide.subSamplingH ||
        input.width != target.width || input.height != target.height || input.numFrames != target.numFrames)
        throw std::invalid_argument("nss_cuda: expected matching U16/F16 and F32 formats");

    if (bypass && passthrough && !nss::same_video(*api->getVideoInfo(bypass), target))
        throw std::invalid_argument("nss_cuda: incompatible 16-bit bypass clip");

    auto data = std::make_unique<Conversion>();
    data->src = nss::NodeRef(api->addNodeRef(src), api);
    data->target = target;
    data->packed = packed;
    data->pack = bypass != nullptr;
    data->passthrough = bypass ? passthrough & ((1u << target.format.numPlanes) - 1u) : 0;
    if (data->passthrough) data->bypass = nss::NodeRef(api->addNodeRef(bypass), api);
    const auto* gpu_api = take_clips("Format16", {{"clip", &data->src}, {"bypass", &data->bypass}}, core, api);
    if (!gpu_api) throw std::invalid_argument("nss_cuda: 16-bit GPU conversion requires exportable GPU frames");
    data->device = acquire_core_device(BackendArgs{}, "Format16", core, api, gpu_api).index;
    DeviceGuard guard(data->device);
    data->gpu = std::make_shared<GpuFrames>(core, gpu_api, api);
    std::vector<std::unique_ptr<ConversionSlot>> slots;
    // No per-frame device scratch. Overlap one import with the preceding frame's wait.
    for (int i = 0; i < 2; ++i) slots.push_back(std::make_unique<ConversionSlot>(data->gpu));
    data->pool = std::make_unique<SlotPool<ConversionSlot>>(std::move(slots));
    VSFilterDependency deps[2]{{data->src, rpStrictSpatial}, {data->bypass, rpStrictSpatial}};
    VSNode* result = vs_api::create_video_filter(api, "Format16", &data->target, nss::checked_frame<convert_frame>,
                                                  free_conversion, fmParallel, true, deps, data->bypass ? 2 : 1,
                                                  data.get(), core);
    if (!result) throw std::runtime_error("nss_cuda: failed to create 16-bit conversion filter");
    data.release();
    return result;
}

}  // namespace nss_cuda
