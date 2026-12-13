// SPDX-License-Identifier: GPL-2.0-only
#include "vulkan/runtime/format16.hpp"

#include "frontend/format16.hpp"
#include "frontend/validate.hpp"
#include "vulkan/runtime/gpu_frames.hpp"
#include "vulkan/runtime/vs_api.hpp"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace nss_vk {
namespace {

struct Push16 {
    VkDeviceAddress src, dst;
    std::uint32_t width, height, packed_pitch, float_pitch, encode;
    float offset, scale;
};
static_assert(sizeof(Push16) == 48);

struct Conversion {
    nss::NodeRef src, bypass;
    VSVideoInfo target{};
    VSVideoFormat packed{};
    unsigned passthrough = 0;
    bool encode = false;
    GpuFrames gpu;
    Pipeline convert;
    SlotPool<Slot> slots;

    explicit Conversion(const std::shared_ptr<Device>& device, const VSAPI* api)
        : gpu(device, api), convert(device, {"runtime_plane16", sizeof(Push16)}), slots(make_slots(device)) {}

    static std::vector<std::unique_ptr<Slot>> make_slots(const std::shared_ptr<Device>& device) {
        std::vector<std::unique_ptr<Slot>> result;
        // Let another frame submit while the host waits on the previous one.
        for (int i = 0; i < 2; ++i) result.push_back(std::make_unique<Slot>(device, 0));
        return result;
    }
};

std::uint32_t pitch_words(std::size_t bytes, std::uint32_t minimum, std::uint32_t height) {
    // Each packed row includes a final padding half-word for odd widths.
    if (bytes % 4 || bytes / 4 < minimum || bytes / 4 > UINT32_MAX / height)
        throw std::invalid_argument("nss_vk: unsupported stride in 16-bit conversion");
    return static_cast<std::uint32_t>(bytes / 4);
}

const VSFrame* VS_CC convert_frame(int n, int reason, void* instance, void**, VSFrameContext* ctx, VSCore* core,
                                   const VSAPI* api) {
    auto& d = *static_cast<Conversion*>(instance);
    if (reason == arInitial) {
        api->requestFrameFilter(n, d.src, ctx);
        if (d.bypass) api->requestFrameFilter(n, d.bypass, ctx);
        return nullptr;
    }
    if (reason != arAllFramesReady) return nullptr;

    nss::FrameScope frames(api);
    const VSFrame* src = frames.getFrameFilter(n, d.src, ctx);
    const auto& vi = d.target;
    const int planes = vi.format.numPlanes;
    VSFrame* dst = nullptr;
    if (d.bypass) {
        const VSFrame* original = frames.getFrameFilter(n, d.bypass, ctx);
        const VSFrame* from[3]{};
        const int indices[3]{0, 1, 2};
        for (int p = 0; p < planes; ++p)
            if (d.passthrough & (1u << p)) from[p] = original;
        dst = frames.newVideoFrame2(&vi.format, vi.width, vi.height, from, indices, src, core);
    } else {
        dst = d.gpu.new_frame(frames, &vi.format, vi.width, vi.height, src, core);
    }
    if (d.passthrough == (1u << planes) - 1u) return frames.keep(dst);

    auto slot = d.slots.acquire();
    slot->retain(src, api);
    slot->retain(dst, api);
    for (int p = 0; p < planes; ++p) {
        if (d.passthrough & (1u << p)) continue;
        const int w = api->getFrameWidth(src, p), h = api->getFrameHeight(src, p);
        if (w <= 0 || h <= 0 || w > 65535 * 64 || h > 65535 * 4 ||
            w != api->getFrameWidth(dst, p) || h != api->getFrameHeight(dst, p))
            throw std::invalid_argument("nss_vk: unsupported dimensions in 16-bit conversion");
        const auto width = static_cast<std::uint32_t>(w), height = static_cast<std::uint32_t>(h);
        const auto input = d.gpu.plane(src, p), output = d.gpu.plane(dst, p);
        if (input.ready) slot->wait_for(Slot::Compute, input.ready, input.ready_value);
        const auto range = nss::frontend::range16(src, p, d.packed, api);
        const Push16 push{input.address, output.address, width, height,
                          pitch_words(d.encode ? output.pitch : input.pitch, (width + 1) / 2, height),
                          pitch_words(d.encode ? input.pitch : output.pitch, width, height),
                          d.encode ? 1u : 0u, range.offset, range.scale};
        d.convert.dispatch(slot->commands(Slot::Compute), &push, (width + 63) / 64, (height + 3) / 4);
    }
    slot->submit();
    for (int p = 0; p < planes; ++p)
        if (!(d.passthrough & (1u << p))) d.gpu.publish(*slot, dst, p);
    slot->wait();
    return frames.keep(dst);
}

void VS_CC free_conversion(void* instance, VSCore*, const VSAPI*) {
    delete static_cast<Conversion*>(instance);
}

}  // namespace

VSNode* convert_gpu16(VSNode* src, VSNode* bypass, unsigned passthrough, const VSVideoInfo& target,
                      VSCore* core, const VSAPI* api) {
    if (!vs_api::gpu_node(api, src) || (bypass && !vs_api::gpu_node(api, bypass)))
        throw std::invalid_argument("nss_vk: 16-bit GPU conversion requires resident clips");
    const auto& input = *api->getVideoInfo(src);
    const auto& packed = bypass ? target.format : input.format;
    const auto& working = bypass ? input.format : target.format;
    if (packed.numPlanes < 1 || packed.numPlanes > 3 || packed.numPlanes != working.numPlanes ||
        packed.bitsPerSample != 16 || packed.bytesPerSample != 2 ||
        (packed.sampleType != stFloat && packed.sampleType != stInteger) ||
        working.sampleType != stFloat || working.bitsPerSample != 32 || working.bytesPerSample != 4 ||
        packed.colorFamily != working.colorFamily || packed.subSamplingW != working.subSamplingW ||
        packed.subSamplingH != working.subSamplingH || input.width != target.width || input.height != target.height ||
        input.numFrames != target.numFrames)
        throw std::invalid_argument("nss_vk: incompatible 16-bit conversion formats");

    if (bypass && passthrough && !nss::same_video(*api->getVideoInfo(bypass), target))
        throw std::invalid_argument("nss_vk: incompatible 16-bit bypass clip");

    auto device = acquire_core_device({}, "Convert16", core, api, vs_api::vulkan(api));
    auto d = std::make_unique<Conversion>(device, api);
    d->target = target;
    d->packed = packed;
    d->encode = bypass != nullptr;
    d->passthrough = bypass ? passthrough & ((1u << packed.numPlanes) - 1u) : 0u;
    d->src = nss::NodeRef(api->addNodeRef(src), api);
    if (d->passthrough) d->bypass = nss::NodeRef(api->addNodeRef(bypass), api);
    const VSFilterDependency deps[2]{{d->src, rpStrictSpatial}, {d->bypass, rpStrictSpatial}};
    VSNode* result = vs_api::create_video_filter(api, "Convert16", &d->target, nss::checked_frame<convert_frame>,
                                                  free_conversion, fmParallel, true, deps, d->bypass ? 2 : 1, d.get(), core);
    if (!result) throw std::runtime_error("nss_vk: failed to create 16-bit conversion node");
    d.release();
    return result;
}

}  // namespace nss_vk
