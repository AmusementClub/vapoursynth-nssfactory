// SPDX-License-Identifier: GPL-2.0-only
#include "frontend/format16.hpp"
#include "frontend/vaggregate_args.hpp"
#include "frontend/temporal_args.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string_view>

namespace nss::frontend {

Range16 range16(const VSFrame* frame, int plane, const VSVideoFormat& packed, const VSAPI* api) {
    if (packed.sampleType == stFloat) return {0.f, 0.f};
    const auto* props = api->getFramePropertiesRO(frame);
    bool full = packed.colorFamily != cfYUV;
    // API 4.2 renamed the property and reversed its polarity.
    for (const char* key : {"_Range", "_ColorRange"}) {
        if (api->mapNumElements(props, key) < 0) continue;
        int err = 0;
        const auto value = api->mapGetInt(props, key, 0, &err);
        if (err || api->mapNumElements(props, key) != 1 || (value != 0 && value != 1))
            throw std::invalid_argument(std::string("nss: invalid frame property ") + key);
        full = std::string_view(key) == "_Range" ? value == 1 : value == 0;
        break;
    }
    const bool uv = packed.colorFamily == cfYUV && plane > 0;
    return {uv ? 32768.f : (full ? 0.f : 4096.f), full ? 65535.f : (uv ? 57344.f : 56064.f)};
}

namespace {

thread_local bool in_format16 = false;

struct Format16Scope {
    const bool previous = std::exchange(in_format16, true);
    ~Format16Scope() { in_format16 = previous; }
};

// Portable IEEE binary16 conversion, including signed zero and subnormals.
// The frontend also builds for hosts without a hardware half type.
float unpack_half(std::uint16_t h) {
    const unsigned exponent = (h >> 10) & 31u;
    const unsigned fraction = h & 1023u;
    if (!exponent) return (h & 0x8000u ? -0x1p-24f : 0x1p-24f) * static_cast<float>(fraction);
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const unsigned e = exponent == 31 ? 255 : exponent + 112;
    return std::bit_cast<float>(sign | (e << 23) | (fraction << 13));
}

std::uint16_t pack_half(float f) {
    const auto bits = std::bit_cast<std::uint32_t>(f);
    const unsigned sign = (bits >> 16) & 0x8000u;
    const unsigned magnitude = bits & 0x7fffffffu;
    const unsigned exp = magnitude >> 23;
    if (exp >= 143) return static_cast<std::uint16_t>(sign | (magnitude > 0x7f800000u ? 0x7e00 : 0x7c00));
    if (exp < 102) return static_cast<std::uint16_t>(sign);
    const unsigned shift = exp < 113 ? 126 - exp : 13;
    const unsigned m = exp < 113 ? (magnitude & 0x7fffffu) | 0x800000u : magnitude - (112u << 23);
    const unsigned rounded = m + (1u << (shift - 1)) - 1 + ((m >> shift) & 1u);
    return static_cast<std::uint16_t>(sign | (rounded >> shift));
}

std::uint16_t pack_integer(float value, Range16 r) {
    // The two operations round separately, as on the device.
    volatile float scaled = value * r.scale;
    const float code = scaled + r.offset;
    if (!(code > 0.f)) return 0;
    if (code >= 65535.f) return 65535;
    const auto whole = static_cast<unsigned>(code);
    const float tail = code - static_cast<float>(whole);
    return static_cast<std::uint16_t>(whole + (tail > .5f || (tail == .5f && (whole & 1))));
}

struct Conversion {
    NodeRef src, original;
    VSVideoInfo target;
    VSVideoFormat packed;
    unsigned passthrough;
    bool encode;
};

const VSFrame* VS_CC frame16(int n, int reason, void* instance, void**, VSFrameContext* ctx,
                            VSCore* core, const VSAPI* api) {
    auto& d = *static_cast<Conversion*>(instance);
    if (reason == arInitial) {
        api->requestFrameFilter(n, d.src, ctx);
        if (d.original) api->requestFrameFilter(n, d.original, ctx);
        return nullptr;
    }
    if (reason != arAllFramesReady) return nullptr;
    FrameScope frames(api);
    const VSFrame* src = frames.getFrameFilter(n, d.src, ctx);
    const VSFrame* from[3]{};
    const int planes[]{0, 1, 2};
    if (d.original) {
        const VSFrame* original = frames.getFrameFilter(n, d.original, ctx);
        for (int p = 0; p < d.packed.numPlanes; ++p)
            if (d.passthrough & (1u << p)) from[p] = original;
    }
    const auto& vi = d.target;
    VSFrame* dst = frames.newVideoFrame2(&vi.format, vi.width, vi.height, from, planes, src, core);
    for (int p = 0; p < vi.format.numPlanes; ++p) {
        if (from[p]) continue;
        const Range16 r = range16(src, p, d.packed, api);
        auto* input = api->getReadPtr(src, p);
        auto* output = api->getWritePtr(dst, p);
        const auto is = api->getStride(src, p), os = api->getStride(dst, p);
        const int w = api->getFrameWidth(src, p), h = api->getFrameHeight(src, p);
        for (int y = 0; y < h; ++y) {
            if (d.encode) {
                const auto* in = reinterpret_cast<const float*>(input + y * is);
                auto* out = reinterpret_cast<std::uint16_t*>(output + y * os);
                for (int x = 0; x < w; ++x) out[x] = r.scale == 0 ? pack_half(in[x]) : pack_integer(in[x], r);
            } else {
                const auto* in = reinterpret_cast<const std::uint16_t*>(input + y * is);
                auto* out = reinterpret_cast<float*>(output + y * os);
                for (int x = 0; x < w; ++x)
                    out[x] = r.scale == 0 ? unpack_half(in[x]) : (static_cast<float>(in[x]) - r.offset) / r.scale;
            }
        }
    }
    return frames.keep(dst);
}

void VS_CC free16(void* instance, VSCore*, const VSAPI*) { delete static_cast<Conversion*>(instance); }

unsigned bypass_mask(Planes16 policy, const VSVideoInfo& vi, const VSMap* in, const VSAPI* api) {
    const int np = vi.format.numPlanes;
    if (policy == Planes16::Channels) {
        int err = 0;
        const char* arg = api->mapGetData(in, "channels", 0, &err);
        const std::string_view mode = err ? "AUTO" : arg;
        if (mode == "UV") return 1;
        if (mode == "Y" || (mode == "AUTO" && vi.format.colorFamily != cfRGB)) return (1u << np) - 2;
        return 0;
    }
    unsigned mask = 0;
    if (policy == Planes16::Aggregate) {
        const auto p = parse_vaggregate(api, in, vi, "nss");
        for (int i = 0; i < np; ++i) if (!p.planes[i]) mask |= 1u << i;
    } else {
        float sigma[3];
        map_float_array(api, in, "sigma", sigma, np, 1.f);
        for (int i = 0; i < np; ++i) if (sigma[i] == 0.f) mask |= 1u << i;
    }
    return mask;
}

}  // namespace

bool building_format16_graph() noexcept { return in_format16; }

VSNode* convert_host16(VSNode* src, VSNode* bypass, unsigned passthrough, const VSVideoInfo& target,
                       VSCore* core, const VSAPI* api) {
    auto d = std::make_unique<Conversion>();
    d->src = NodeRef(api->addNodeRef(src), api);
    d->encode = bypass != nullptr;
    d->target = target;
    d->packed = bypass ? target.format : api->getVideoInfo(src)->format;
    d->passthrough = passthrough;
    if (passthrough) d->original = NodeRef(api->addNodeRef(bypass), api);
    const VSFilterDependency deps[]{{src, rpStrictSpatial}, {d->original, rpStrictSpatial}};
    auto* node = api->createVideoFilter2("Convert16", &d->target, checked_frame<frame16>, free16, fmParallel,
                                         deps, d->original ? 2 : 1, d.get(), core);
    if (!node) throw std::runtime_error("nss: cannot create host format conversion");
    d.release();
    return node;
}

VSVideoInfo working_info(const VSVideoInfo& original, VSCore* core, const VSAPI* api) {
    if (original.format.bitsPerSample == 32) return original;
    auto working = original;
    const auto& fmt = original.format;
    if (!api->queryVideoFormat(&working.format, fmt.colorFamily, stFloat, 32, fmt.subSamplingW, fmt.subSamplingH, core) ||
        !is_const_32f(working))
        throw std::invalid_argument("nss: expected constant Gray/YUV/RGB U16, F16 or F32");
    return working;
}

void run_format16(VSPublicFunction create, Planes16 policy, Converter16 convert, bool direct_host,
                  const NodeRef& src,
                  const NodeRef& guide, const char* guide_key, const VSMap* in, VSMap* out,
                  void* data, VSCore* core, const VSAPI* api) {
    Format16Scope scope;
    const auto original = *api->getVideoInfo(src);
    // Drivers that accept packed host frames share the resident I/O
    // boundary. Legacy temporal outputs still need F32 numerator/weight slices.
    if (direct_host || convert != convert_host16) {
        const int radius = map_int(api, in, "radius", 0);
        if (radius <= 0 || api->mapNumElements(in, "temporal_mode") <= 0 ||
            parse_temporal_mode(api, in, radius, "Convert16", "nss", TemporalMode::Rolling) == TemporalMode::Rolling) {
            create(in, out, data, core, api);
            return;
        }
    }
    const auto working = working_info(original, core, api);
    std::unique_ptr<VSMap, decltype(api->freeMap)> args(api->createMap(), api->freeMap);
    if (!args) throw std::bad_alloc();
    api->copyMap(in, args.get());
    const auto decode = [&](VSNode* input, const char* key) {
        NodeRef node(convert(input, nullptr, 0, working, core, api), api);
        if (!node || api->mapSetNode(args.get(), key, node, maReplace)) throw std::bad_alloc();
    };
    decode(src, policy == Planes16::Aggregate ? "src" : "clip");
    if (guide) decode(guide, guide_key);
    create(args.get(), out, data, core, api);
    if (api->mapGetError(out)) return;
    int error = 0;
    auto filtered = get_node(api, out, "clip", 0, &error);
    if (error || !filtered) throw std::runtime_error("nss: filter did not return a clip");
    // Legacy temporal outputs are F32 num/den slices; only VAggregate
    // normalizes them, then packs once into the original source format.
    if (api->getVideoInfo(filtered)->height != original.height) return;
    VSNode* original_planes = policy == Planes16::Guide ? guide.get() : src.get();
    NodeRef output(convert(filtered, original_planes, bypass_mask(policy, original, in, api), original, core, api), api);
    if (!output || api->mapSetNode(out, "clip", output, maReplace)) throw std::bad_alloc();
}

}  // namespace nss::frontend
