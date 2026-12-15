// SPDX-License-Identifier: GPL-2.0-only
#include "vulkan/bm3d/kernels.hpp"
#include "vulkan/common/match.hpp"

#include <algorithm>
#include <stdexcept>

namespace nss_vk {
namespace {

struct SpatialPush {
    VkDeviceAddress src, source;
    FixedTarget fused;
    std::int32_t pitch, height, nx, ref_begin, batch;
    float sigma;
};
static_assert(sizeof(SpatialPush) == 104);

struct PredictPush {
    VkDeviceAddress src, matches, counts;
    FixedTarget fused;
    std::int32_t pitch, height, nx, ref_begin, batch, radius, valid_begin, valid_end;
    float sigma;
    std::int32_t step;
};
static_assert(sizeof(PredictPush) == 128);

struct Push {
    VkDeviceAddress src, ref, matches, counts, scratch;
    std::int64_t plane_offset;
    FixedTarget fused;
    std::int32_t pitch, batch;
    float sigma;
    std::int32_t pad;
};
static_assert(sizeof(Push) == 128, "matches the push block of shaders/bm3d/common.glsl");

// The shapes the warp kernel serves, as nss_cuda's warp_serves (admitted
// there on paired measurements against the block kernel): up to 128 samples
// a lane for both stages, 256 for the hard threshold only, and 16 / 16.
bool warp_shape(int block, int group, bool wiener) {
    switch (block * 100 + group) {
        case 402: case 404: case 408: case 416: case 432:
        case 802: case 804: case 808: case 816:
        case 1602: case 1604: case 1608: case 1616:
            return true;
        case 464: case 832: case 1632:
            return !wiener;
        default:
            return false;
    }
}

// Shared memory of the warp kernel (shaders/bm3d/group_warp.comp): the
// transpose buffer, the Wiener stage's parked gains, and the emulated layer's
// exchange (counted on both layers). Only block 16, group 16 Wiener (34,880
// bytes) is above 32 KiB: a 32 KiB device runs it on the block kernel.
std::size_t warp_shared_bytes(int block, int group, bool wiener) {
    const std::size_t floats = static_cast<std::size_t>(block) * 33 + (wiener ? 32u * group * block : 0u);
    return floats * sizeof(float) + 32 * 8;
}

// The warp kernel with its Wiener gains in device scratch (GAINS_GLOBAL) at
// block 16 / group 16: its 32 KiB of shared gains left about a quarter of the
// workgroups an SM, and with only the transpose buffer shared the Wiener
// stage is 1.22x (YUV420) / 1.28x (gray) faster on the RTX 5080 (no other
// shape gained: 0.89-1.00x). It also fits a 32 KiB device. Scratch: one
// cube a group.
bool warp_gains_global(int block, int group, bool wiener, std::uint32_t shared) {
    return wiener && block == 16 && group == 16 && warp_shared_bytes(block, group, false) <= shared;
}

// The dedicated CTA uses exactly its 8192-float cube as shared storage.
// Preserve the existing warp fallback if a device exposes less capacity.
bool large_basic_serves(int block, int group, bool wiener, std::uint32_t shared) {
    return block == 16 && group == 32 && !wiener && shared >= 8192u * sizeof(float);
}

bool warp_serves(int block, int group, bool wiener, std::uint32_t shared) {
    if (large_basic_serves(block, group, wiener, shared)) return false;
    return warp_shape(block, group, wiener) &&
           (warp_shared_bytes(block, group, wiener) <= shared || warp_gains_global(block, group, wiener, shared));
}

// nss_cuda's kCubeSharedBytes: the block kernel keeps larger cubes in scratch.
constexpr std::size_t kCubeSharedBytes = 24 * 1024;

std::size_t cube_bytes(int block, int group, bool wiener) {
    return static_cast<std::size_t>(group) * block * block * sizeof(float) * (wiener ? 2 : 1);
}

}  // namespace

bool Bm3dKernels::warp_kernel(int block, int group, bool wiener, std::uint32_t shared) {
    return warp_serves(block, group, wiener, shared);
}

std::size_t bm3d_scratch_floats(int block, int group, bool wiener, std::uint32_t shared) {
    if (large_basic_serves(block, group, wiener, shared)) return 0;
    if (warp_gains_global(block, group, wiener, shared)) return static_cast<std::size_t>(group) * block * block;
    if (warp_serves(block, group, wiener, shared) || cube_bytes(block, group, wiener) <= kCubeSharedBytes) return 0;
    return static_cast<std::size_t>(group) * block * block * (wiener ? 2 : 1);
}

bool Bm3dKernels::supports(int block, int group) {
    const bool b = block == 1 || block == 2 || block == 4 || block == 8 || block == 12 || block == 16 || block == 32;
    const bool g = group >= 1 && group <= 64 && (group & (group - 1)) == 0;
    return b && g;
}

const Pipeline& Bm3dKernels::pipeline(int block, int group, bool wiener, bool& warp) {
    if (!supports(block, group)) throw std::logic_error("nss_vk: unsupported BM3D block or group size");
    warp = warp_serves(block, group, wiener, device_->caps().shared_memory);
    // The warp kernel (a 32-invocation workgroup) runs natively on the
    // widest selectable subgroup up to 32 where segments of B lanes are
    // native (D23), else on the emulated layer.
    const DeviceCaps& caps = device_->caps();
    const std::uint32_t width = std::clamp<std::uint32_t>(32, caps.min_subgroup_size, caps.max_subgroup_size);
    const bool native = warp && !force_emulation_ && width <= 32 &&
                        device_->support().native_lanes >= static_cast<std::uint32_t>(block);
    const bool large_basic = large_basic_serves(block, group, wiener, caps.shared_memory);
    const bool large_wiener = block == 16 && group == 32 && wiener && caps.shared_memory >= 8192u * sizeof(float);
    std::string id = large_wiener  ? "bm3d_large_b16_g32_w"
                     : large_basic ? "bm3d_large_b16_g32_h"
                                   : std::string(warp ? "bm3d_warp" : "bm3d_shape") + "_b" + std::to_string(block) +
                                         "_g" + std::to_string(group) + (wiener ? "_w" : "_h");
    if (warp) id += native ? "_n" : "_e";
    if (warp && warp_gains_global(block, group, wiener, caps.shared_memory)) id += "_gg";
    std::lock_guard lock(mutex_);
    auto it = pipelines_.find(id);
    if (it == pipelines_.end()) {
        it = pipelines_.emplace(id, Pipeline(device_, {id, sizeof(Push), native ? width : 0u, {}})).first;
    }
    return it->second;
}

void Bm3dKernels::prepare(int block, int group, bool wiener) {
    bool warp = false;
    pipeline(block, group, wiener, warp);
}

void Bm3dKernels::spatial(VkCommandBuffer commands, const Bm3dGroupArgs& a, VkDeviceAddress source,
                          int nx, int height, int begin) {
    const SpatialPush push{a.src, source, a.fused, a.pitch, height, nx, begin, a.batch, a.sigma};
    const auto& p = [&]() -> const Pipeline& {
        std::lock_guard lock(mutex_);
        const std::string id = "bm3d_spatial_b8_g8";
        auto it = pipelines_.find(id);
        if (it == pipelines_.end()) {
            it = pipelines_.emplace(id, Pipeline(device_, {id, sizeof(SpatialPush), 32, {}})).first;
        }
        return it->second;
    }();
    const std::uint32_t groups = (static_cast<std::uint32_t>(a.batch) + 3) / 4;
    const std::uint32_t x = std::min(groups, max_groups_x_);
    p.dispatch(commands, &push, x, (groups + x - 1) / x);
}

void Bm3dKernels::predict(VkCommandBuffer commands, const Bm3dGroupArgs& a, const TemporalWindow& w,
                          int nx, int height, int begin, int step) {
    const PredictPush push{a.src, a.matches, a.counts, a.fused, a.pitch, height, nx, begin, a.batch,
                           w.radius, w.valid_begin, w.valid_end, a.sigma, step};
    const auto& p = [&]() -> const Pipeline& {
        std::lock_guard lock(mutex_);
        const std::string id = "bm3d_predict_b8_g8";
        auto it = pipelines_.find(id);
        if (it == pipelines_.end()) {
            // SPLIT_SEEDS distributes the nine vertical offsets across lanes.
            it = pipelines_.emplace(id, Pipeline(device_, {id, sizeof(PredictPush), 32, {1u}})).first;
        }
        return it->second;
    }();
    const std::uint32_t groups = (static_cast<std::uint32_t>(a.batch) + 3) / 4;
    const std::uint32_t x = std::min(groups, max_groups_x_);
    p.dispatch(commands, &push, x, (groups + x - 1) / x);
}

void Bm3dKernels::filter(VkCommandBuffer commands, const Bm3dGroupArgs& a) {
    if (a.batch <= 0) return;
    bool warp = false;
    const Pipeline& p = pipeline(a.block, a.group, a.ref != 0, warp);
    Push push{};
    push.src = a.src;
    push.ref = a.ref;
    push.matches = a.matches;
    push.counts = a.counts;
    push.scratch = a.scratch;
    push.plane_offset = a.plane_offset;
    push.fused = a.fused;
    push.pitch = a.pitch;
    push.batch = a.batch;
    push.sigma = a.sigma;
    // Warp kernel: 32 / block groups a workgroup; block kernel: one.
    const std::uint32_t per = warp ? static_cast<std::uint32_t>(32 / a.block) : 1u;
    const std::uint32_t groups = (static_cast<std::uint32_t>(a.batch) + per - 1) / per;
    const std::uint32_t x = std::min(groups, max_groups_x_);
    p.dispatch(commands, &push, x, (groups + x - 1) / x);
}

}  // namespace nss_vk
