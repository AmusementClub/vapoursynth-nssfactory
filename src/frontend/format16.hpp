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
// Covers both direct and adapter paths on the creating thread only.
bool building_format16_graph() noexcept;

using Converter16 = VSNode* (*)(VSNode*, VSNode*, unsigned, const VSVideoInfo&, VSCore*, const VSAPI*);
VSNode* convert_host16(VSNode* src, VSNode* bypass, unsigned passthrough, const VSVideoInfo& target,
                       VSCore* core, const VSAPI* api);

// Validate the F32 layout used by a filter irrespective of the external storage.
VSVideoInfo working_info(const VSVideoInfo& original, VSCore* core, const VSAPI* api);

enum class Planes16 { Sigma, Channels, Guide, Aggregate };

void run_format16(VSPublicFunction create, Planes16 policy, Converter16 convert, bool direct_host,
                  const NodeRef& src,
                  const NodeRef& guide, const char* guide_key, const VSMap* in, VSMap* out,
                  void* data, VSCore* core, const VSAPI* api);

// The backend owns filter-specific validation and the F32 working layout.
// Check external formats and residency before selecting the I/O path.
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
    bool direct_host = false;
    if constexpr (!aggregate) {
        // An R80 CUDA download replaces the local nodes. Keep the adapter
        // graph in that case, since Create would see the original GPU nodes.
        VSNode* const original = src.get();
        if (TakeClips("Convert16", {{"clip", &src}, {key, &guide}}, core, api)) convert = Convert;
        else direct_host = src.get() == original;
    }
    run_format16(Create, Policy, convert, direct_host, src, guide, key, in, out, data, core, api);
}

}  // namespace nss::frontend
