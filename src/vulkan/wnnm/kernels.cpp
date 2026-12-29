// SPDX-License-Identifier: GPL-2.0-only
#include "vulkan/wnnm/kernels.hpp"

#include "vulkan/common/gram_subgroup.hpp"

#include <algorithm>
#include <stdexcept>

namespace nss_vk {
namespace {

struct Push {
    VkDeviceAddress src, matches, counts, scratch;
    FixedTarget fused;
    std::int32_t pitch, batch, block, group;
    float sigma;
    std::int32_t flags;  // 1 residual, 2 adaptive
};
static_assert(sizeof(Push) == 120, "matches the push block of shaders/wnnm/common.glsl");

// shaders/wnnm/gram8.glsl's kSplitFloats. From 17 patches the
// register merge and the subsequent matrix share a single allocation
// (shaders/wnnm/common.glsl, G32_OPTIMIZED).
constexpr std::size_t kSplitFloats = 36 + 64 + 1;
constexpr std::size_t kBlockFloats = 32 * 32 + 1;
static_assert(20 * 32 + 8 <= kBlockFloats);

// Workgroups: up to 8 patches, the rows and apply kernels 16 groups (128
// invocations, 8 a group) and the solve kernel 64; then one workgroup of 32
// takes two groups of 16 or one group of 32.
constexpr std::uint32_t kGroupsPerSplitWorkgroup = 16, kSolveWorkgroup = 64;
// From 17 patches the apply kernel: 128 invocations, one a patch of 4 groups.
constexpr std::uint32_t kGroupsPerApplyWorkgroup = 4;

}  // namespace

std::size_t wnnm_scratch_floats(int group) {
    if (group <= 8) return kSplitFloats;
    return group > 16 ? kBlockFloats : 0;
}

const Pipeline& WnnmKernels::pipeline(const std::string& name, int lanes, bool uncentered, std::uint32_t invocations,
                                      int columns) {
    const auto width = gram_subgroup_size(device_->caps(), lanes, force_emulation_, invocations);
    std::string id = name;
    if (lanes > 0) id += width ? "_n" : "_e";
    // Both G32 stages must agree on which rows of M are materialized.
    const bool nvidia = device_->caps().vendor_id == 0x10de;
    const bool compact = nvidia && lanes == 32 && columns < 32;
    // USED defaults to 32 even for short groups on other devices. Select
    // parallel leaves from the actual group size and the native solve path.
    const bool paired = nvidia && width == 32 && name == "wnnm_gram_block_g32" && columns >= 24;
    std::string key = uncentered ? id + "_uncentered" : id;
    if (compact) key += "_cols" + std::to_string(columns);
    std::lock_guard lock(mutex_);
    auto it = pipelines_.find(key);
    if (it == pipelines_.end()) {
        PipelineDesc desc{id, sizeof(Push), width, {}};
        if (compact || paired)
            desc.constants = {uncentered ? 1u : 0u, static_cast<std::uint32_t>(columns)};
        else if (uncentered)
            desc.constants = {1u};
        if (paired) desc.constants.push_back(1u);
        it = pipelines_.emplace(key, Pipeline(device_, desc)).first;
    }
    return it->second;
}

void WnnmKernels::prepare(int group, bool residual) {
    if (group < 1 || group > 32) throw std::logic_error("nss_vk: unsupported WNNM group size");
    if (group <= 8) {
        pipeline("wnnm_gram_rows", 8);
        pipeline("wnnm_gram_solve", 0);
        pipeline("wnnm_gram_apply", 0);
    } else {
        pipeline(group <= 16 ? "wnnm_gram_block_n16" : "wnnm_gram_block_g32", group <= 16 ? 16 : 32, !residual, 0, group);
        if (group > 16) pipeline("wnnm_gram_apply_g32", 32, !residual, 128, group);
    }
}

void WnnmKernels::dispatch(VkCommandBuffer commands, const Pipeline& p, const void* push, std::uint32_t groups) const {
    const std::uint32_t x = std::min(groups, max_groups_x_);
    p.dispatch(commands, push, x, (groups + x - 1) / x);
}

void WnnmKernels::filter(VkCommandBuffer commands, const WnnmGroupArgs& a) {
    if (a.batch <= 0) return;
    if (a.group < 1 || a.group > 32) throw std::logic_error("nss_vk: unsupported WNNM group size");
    Push push{};
    push.src = a.src;
    push.matches = a.matches;
    push.counts = a.counts;
    push.scratch = a.scratch;
    push.fused = a.fused;
    push.pitch = a.pitch;
    push.batch = a.batch;
    push.block = a.block;
    push.group = a.group;
    push.sigma = a.sigma;
    push.flags = (a.residual ? 1 : 0) | (a.adaptive ? 2 : 0);
    const std::uint32_t batch = static_cast<std::uint32_t>(a.batch);
    if (a.group <= 8) {
        if (!a.scratch) throw std::logic_error("nss_vk: WNNM groups of up to 8 need the Gram scratch");
        const std::uint32_t split = (batch + kGroupsPerSplitWorkgroup - 1) / kGroupsPerSplitWorkgroup;
        dispatch(commands, pipeline("wnnm_gram_rows", 8), &push, split);
        compute_barrier(*device_, commands);
        dispatch(commands, pipeline("wnnm_gram_solve", 0), &push, (batch + kSolveWorkgroup - 1) / kSolveWorkgroup);
        compute_barrier(*device_, commands);
        dispatch(commands, pipeline("wnnm_gram_apply", 0), &push, split);
    } else if (a.group <= 16) {
        dispatch(commands, pipeline("wnnm_gram_block_n16", 16, !a.residual), &push, (batch + 1) / 2);
    } else {
        if (!a.scratch) throw std::logic_error("nss_vk: WNNM groups above 16 need the eigen scratch");
        dispatch(commands, pipeline("wnnm_gram_block_g32", 32, !a.residual, 0, a.group), &push, batch);
        compute_barrier(*device_, commands);
        dispatch(commands, pipeline("wnnm_gram_apply_g32", 32, !a.residual, 128, a.group), &push,
                 (batch + kGroupsPerApplyWorkgroup - 1) / kGroupsPerApplyWorkgroup);
    }
}

}  // namespace nss_vk
