// SPDX-License-Identifier: GPL-2.0-only
// nss_cuda.WNNM: parse_wnnm with the "nss_cuda" prefix around the
// shared group driver and the WNNM group kernel. rclip guides matching only.
#include "cuda/common/format_filter.hpp"
#include "cuda/common/gram_group.hpp"
#include "cuda/common/group_driver.hpp"
#include "cuda/runtime/gpu_frames.hpp"
#include "cuda/wnnm/kernels.hpp"
#include "cuda/wnnm/schedule.hpp"
#include "frontend/validate.hpp"
#include "frontend/wnnm_args.hpp"

#include <stdexcept>
#include <string>

namespace nss_cuda {
namespace {

void VS_CC create(const VSMap* in, VSMap* out, void*, VSCore* core, const VSAPI* vsapi) {
    // Same validation order and text as nss.WNNM.
    const auto temporal = nss::frontend::parse_temporal(vsapi, in, nss::kWnnmDefaultRadius, "WNNM", "nss_cuda", kDefaultTemporalMode, kRollingCache);
    GroupFilterConfig config;
    config.name = "WNNM";
    config.model = nss::Model::WNNM;
    config.node = nss::get_node(vsapi, in, "clip", 0, nullptr);
    config.vi = *vsapi->getVideoInfo(config.node);
    const auto working = nss::frontend::working_info(config.vi, core, vsapi);
    const nss::WnnmParams p = nss::frontend::parse_wnnm(vsapi, in, working, "nss_cuda");
    int err = 0;
    config.guide = nss::get_node(vsapi, in, "rclip", 0, &err);
    if (err) {
        config.guide = nullptr;
    } else if (!nss::same_video(config.vi, *vsapi->getVideoInfo(config.guide))) {
        throw std::invalid_argument("nss_cuda.WNNM: rclip must match clip");
    }
    nss::validate_group_planes(config.vi, p.sigma, p.block_size);
    config.radius = p.radius;
    config.mode = temporal.rolling ? GroupMode::Rolling : GroupMode::Legacy;
    config.rolling = temporal.params;
    config.gpu_api = take_clips("WNNM", {{"clip", &config.node}, {"rclip", &config.guide}}, core, vsapi);
    config.backend = parse_backend_args(vsapi, in, "WNNM");
    config.direct_streams = 2;  // a third measured no faster
    config.device = config.gpu_api ? acquire_core_device(config.backend, "WNNM", core, vsapi, config.gpu_api)
                                   : acquire_device(config.backend.device_id, "WNNM", core, vsapi);
    const bool compact =
        wnnm_compact_match(config.device.cc_major, config.device.support == Support::native, forced_ptx_jit());
    config.match_tuning = compact ? MatchTuning::wnnm : MatchTuning::paired;
    for (int plane = 0; plane < config.vi.format.numPlanes; ++plane) {
        GroupPlane& g = config.planes[plane];
        g.sigma = p.sigma[plane] / 255.f;
        g.active = p.sigma[plane] != 0.f;
        g.block = p.block_size;
        g.group = p.group_size;
        g.step = p.block_step;
        g.range = p.bm_range;
        g.ps_num = p.ps_num;
        g.ps_range = p.ps_range;
        g.fused = true;
    }
    // Spatial matching by the column or square matcher where it applies; the
    // square matcher also takes the centre frame of a temporal search.
    config.square_match = true;
    config.column_match = true;
    const int residual = p.residual, adaptive = p.adaptive;
    config.launch = [residual, adaptive](const GroupLaunch& l) {
        WnnmGroupArgs args{};
        args.src = l.src;
        args.pitch = l.pitch;
        args.matches = l.matches;
        args.counts = l.counts;
        args.batch = l.batch;
        args.block = l.plane->block;
        args.group = l.plane->group;
        args.sigma = l.plane->sigma;
        args.residual = residual;
        args.adaptive = adaptive;
        args.values = l.values;
        args.patches = l.patches;
        args.fused = l.fused;
        args.scratch = l.scratch;
        wnnm_filter_groups(args, l.stream);
    };
    config.scratch_floats = [radius = config.radius](const GroupPlane& g, bool) {
        if (wnnm_leaf_scratch(g.block, g.group, g.step, radius)) return static_cast<std::size_t>(kGramLeafFloats);
        return gram_scratch_floats(g.group, true);
    };
    group_filter_install(std::move(config), out, core, vsapi);
}

}  // namespace

void register_wnnm(VSPlugin* plugin, const VSPLUGINAPI* vspapi, bool gpu_frames) {
    const std::string args = residency_args(signature(nss::frontend::kWnnmSignature), gpu_frames);
    vspapi->registerFunction("WNNM", args.c_str(), clip_return(gpu_frames), gpu_create<create>,
                             nullptr, plugin);
}

}  // namespace nss_cuda
