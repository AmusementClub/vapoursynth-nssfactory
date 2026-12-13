// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include "frontend/validate.hpp"

namespace nss::frontend {

// Packed code = normalized sample * scale + offset. A zero scale denotes
// IEEE binary16, for which the value is already in the filter's domain.
struct Range16 {
    float offset, scale;
};
Range16 range16(const VSFrame* frame, int plane, const VSVideoFormat& packed, const VSAPI* api);

// Creation-time hint for backends that cache external frame allocations.
// Applies to the two converters and the inner filter on this thread only.
bool building_format16_graph() noexcept;

using Converter16 = VSNode* (*)(VSNode*, VSNode*, unsigned, const VSVideoInfo&, VSCore*, const VSAPI*);
VSNode* convert_host16(VSNode* src, VSNode* bypass, unsigned passthrough, const VSVideoInfo& target,
                       VSCore* core, const VSAPI* api);

enum class Planes16 { Sigma, Channels, Guide, Aggregate };

void run_format16(VSPublicFunction create, Planes16 policy, Converter16 convert, const NodeRef& src,
                  const NodeRef& guide, const char* guide_key, const VSMap* in, VSMap* out,
                  void* data, VSCore* core, const VSAPI* api);

// The registered GPU filter retains its existing F32 factory, including
// argument validation, temporal graph construction and resource planning.
template<VSPublicFunction Create, auto TakeClips, Converter16 Convert, Planes16 Policy = Planes16::Sigma>
void VS_CC format_filter(const VSMap* in, VSMap* out, void* data, VSCore* core, const VSAPI* api) {
    constexpr bool aggregate = Policy == Planes16::Aggregate;
    auto src = get_node(api, in, aggregate ? "src" : "clip", 0, nullptr);
    const auto& vi = *api->getVideoInfo(src);
    const auto& fmt = vi.format;
    if (fmt.sampleType == stFloat && fmt.bitsPerSample == 32) {
        Create(in, out, data, core, api);
        return;
    }
    if (fmt.bitsPerSample != 16 || fmt.bytesPerSample != 2 ||
        (fmt.sampleType != stInteger && fmt.sampleType != stFloat))
        throw std::invalid_argument("nss: expected constant Gray/YUV/RGB U16, F16 or F32 input");
    const char* key = api->mapNumElements(in, "ref") > 0 ? "ref" : "rclip";
    NodeRef guide;
    if (api->mapNumElements(in, key) > 0) {
        guide = get_node(api, in, key, 0, nullptr);
        if (!same_video(vi, *api->getVideoInfo(guide)))
            throw std::invalid_argument(std::string("nss: ") + key + " must match clip");
    }
    Converter16 convert = convert_host16;
    if constexpr (!aggregate) {
        // This also preserves the CUDA R80 download fallback.
        if (TakeClips("Convert16", {{"clip", &src}, {key, &guide}}, core, api)) convert = Convert;
    }
    run_format16(Create, Policy, convert, src, guide, key, in, out, data, core, api);
}

}  // namespace nss::frontend
