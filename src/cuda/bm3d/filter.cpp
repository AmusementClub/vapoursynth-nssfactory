// SPDX-License-Identifier: GPL-2.0-only
// nss_cuda.BM3D. Arguments, defaults and errors come from the shared
// frontend (parse_bm3d / parse_temporal_mode / parse_rolling with the
// "nss_cuda" prefix); the node itself is the shared group driver
// (common/group_driver.hpp) around the BM3D group kernel. `ref` is the guide
// clip: it drives matching and supplies the Wiener reference cube.
#include "cuda/common/format_filter.hpp"
#include "cuda/bm3d/kernels.hpp"
#include "cuda/bm3d/schedule.hpp"
#include "cuda/common/group_driver.hpp"
#include "cuda/runtime/gpu_frames.hpp"
#include "frontend/bm3d_args.hpp"
#include "frontend/temporal_args.hpp"
#include "frontend/validate.hpp"

#include <cstdlib>
#include <string>

namespace nss_cuda {
namespace {

void VS_CC create(const VSMap* in, VSMap* out, void*, VSCore* core, const VSAPI* vsapi) {
    // Same validation order as nss.BM3D so shared errors match.
    const int radius = nss::map_int(vsapi, in, "radius", 0);
    const bool rolling =
        nss::frontend::parse_temporal_mode(vsapi, in, radius, "BM3D", "nss_cuda", kDefaultTemporalMode) ==
        nss::TemporalMode::Rolling;
    GroupFilterConfig config;
    config.name = "BM3D";
    config.model = nss::Model::BM3D;
    config.node = nss::get_node(vsapi, in, "clip", 0, nullptr);
    config.vi = *vsapi->getVideoInfo(config.node);
    int err = 0;
    config.guide = nss::get_node(vsapi, in, "ref", 0, &err);
    if (err) config.guide = nullptr;
    const auto working = nss::frontend::working_info(config.vi, core, vsapi);
    // The packed frontend checked that ref and clip match before dispatch.
    const VSVideoInfo* ref_vi = config.guide ? vsapi->getVideoInfo(config.guide) : nullptr;
    if (ref_vi && config.vi.format.bytesPerSample == 2) ref_vi = &working;
    const nss::Bm3dParams p = nss::frontend::parse_bm3d(vsapi, in, working, ref_vi, "nss_cuda");
    config.gpu_api = take_clips("BM3D", {{"clip", &config.node}, {"ref", &config.guide}}, core, vsapi);
    if (rolling) config.rolling = nss::frontend::parse_rolling(vsapi, in, p.radius, "BM3D", "nss_cuda", kRollingCache);
    // final: the driver keeps the first stage's estimate on the device for
    // spatial and rolling output. The legacy intermediate chains two nodes.
    if (p.final && p.radius > 0 && !rolling) {
        (void)parse_backend_args(vsapi, in, "BM3D");
        nss::frontend::bm3d_two_nodes(vsapi, in, out, core, "nss_cuda");
        return;
    }
    config.radius = p.radius;
    config.mode = rolling ? GroupMode::Rolling : GroupMode::Legacy;
    config.backend = parse_backend_args(vsapi, in, "BM3D");
    config.direct_streams = 2;  // a third measured no faster
    config.device = config.gpu_api ? acquire_core_device(config.backend, "BM3D", core, vsapi, config.gpu_api)
                                   : acquire_device(config.backend.device_id, "BM3D", core, vsapi);
    for (int plane = 0; plane < config.vi.format.numPlanes; ++plane) {
        GroupPlane& g = config.planes[plane];
        g.sigma = p.sigma[plane];
        g.active = g.sigma != 0.f;
        g.block = p.block_size[plane];
        g.group = p.group_size[plane];
        g.step = p.block_step[plane];
        g.range = p.bm_range[plane];
        g.ps_num = p.ps_num[plane];
        g.ps_range = p.ps_range[plane];
        g.fused = bm3d_fuses(g.block, g.group, config.guide != nullptr || p.final);
        if (!p.final) continue;
        GroupPlane& b = config.basic[plane];
        b = g;
        b.sigma = p.sigma_basic[plane];
        b.active = b.sigma != 0.f;
        b.block = p.block_size_basic[plane];
        b.group = p.group_size_basic[plane];
        b.step = p.block_step_basic[plane];
        b.ps_num = p.ps_num_basic[plane];
        b.fused = bm3d_fuses(b.block, b.group, false);
    }
    config.two_stage = p.final;
    // Spatial matching by the square or column matcher where it applies.
    config.square_match = true;
    config.column_match = true;
    // Two 64-bit keys in each direction per reference. The regular slot planner
    // accounts for this workspace and can shrink the batch under memory pressure.
    config.scratch_floats = [columns = p.radius == 2 && rolling && !p.chroma](const GroupPlane& g, bool guide) {
        if (columns && !guide && g.fused && g.block == 8 && g.group == 8 && g.step == 4 && g.ps_num == 2 &&
            g.ps_range == 4 && g.width % 4 == 0 && g.width <= 65535 && g.height <= 65535)
            return std::size_t{8};
        return bm3d_scratch_floats(g.block, g.group, guide);
    };
    if (p.chroma) {
        // CBM3D: one unit of three planes, groups matched on plane 0. Plane 0
        // carries the geometry, which the frontend made the same for all.
        config.channels = 3;
        config.shared_match = true;
    }
    // One plane, or with chroma each filtered plane of the unit in turn: its
    // own sigma (l.plane[c] is planes[c]), values, patch records and sums.
    const auto forced = [](const char* key) {
        const char* value = std::getenv(key);
        return value && value[0] == '1';
    };
    const bool sm75 = bm3d_turing(config.device.cc_major, config.device.cc_minor,
                                  config.device.support == Support::native,
                                  forced("CUDA_FORCE_PTX_JIT") || forced("CUDA_FORCE_JIT"));
    config.launch = [sm75](const GroupLaunch& l) {
        Bm3dGroupArgs args{};
        args.src = l.src;
        args.ref = l.guide;
        args.pitch = l.pitch;
        args.matches = l.matches;
        args.counts = l.counts;
        args.batch = l.batch;
        args.block = l.plane->block;
        args.group = l.plane->group;
        args.ref_cube = l.scratch;
        const std::size_t patches = static_cast<std::size_t>(l.batch) * l.plane->group;
        const std::size_t values = patches * l.plane->block * l.plane->block;
        for (int c = 0; c < l.channels; ++c) {
            if (l.channels > 1 && !l.channel_active[c]) continue;
            args.plane_offset = c * l.channel_step;
            args.sigma = l.plane[c].sigma;
            args.values = l.values ? l.values + c * values : nullptr;
            args.patches = l.patches ? l.patches + c * patches : nullptr;
            args.fused = l.fused;
            if (args.fused.num) {
                args.fused.num += c * l.fused.channel_step;
                args.fused.den += c * l.fused.channel_step;
            }
            if (l.prediction) {
                bm3d_predict_groups(args, *l.prediction, l.plane->grid, l.ref_begin, l.plane->height, l.stream);
            } else {
                bm3d_filter_groups(args, l.plane->step, l.stream, sm75);
            }
        }
    };
    group_filter_install(std::move(config), out, core, vsapi);
}

}  // namespace

void register_bm3d(VSPlugin* plugin, const VSPLUGINAPI* vspapi, bool gpu_frames) {
    const std::string args = residency_args(signature(nss::frontend::kBm3dSignature), gpu_frames);
    vspapi->registerFunction("BM3D", args.c_str(), clip_return(gpu_frames), gpu_create<create>,
                             nullptr, plugin);
}

}  // namespace nss_cuda
