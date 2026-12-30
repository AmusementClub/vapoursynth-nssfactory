// SPDX-License-Identifier: GPL-2.0-only
// D22/D23 support classification (as amended 2026-10-24) on synthetic device
// capabilities; needs no Vulkan device or loader.
#include "vulkan/bm3d/kernels.hpp"
#include "vulkan/common/gram_subgroup.hpp"
#include "vulkan/common/pnlm_match.hpp"
#include "vulkan/nlm/schedule.hpp"
#include "vulkan/wnnm/schedule.hpp"
#include "vulkan/runtime/device.hpp"
#include "vulkan/runtime/shaders.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

int failures = 0;

void expect(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

bool lists(const nss_vk::Classification& c, const std::string& prefix) {
    for (const std::string& item : c.missing) {
        if (item.compare(0, prefix.size(), prefix) == 0) return true;
    }
    return false;
}

// Every D22 requirement met, subgroup sizes [min, max], shared memory in KiB.
nss_vk::DeviceCaps device(std::uint32_t min_size, std::uint32_t max_size, std::uint32_t shared_kib) {
    nss_vk::DeviceCaps caps;
    caps.api_version = VK_API_VERSION_1_3;
    caps.has_compute_queue = true;
    caps.buffer_device_address = true;
    caps.timeline_semaphore = true;
    caps.shader_int64 = true;
    caps.buffer_int64_atomics = true;
    caps.vulkan_memory_model = true;
    caps.subgroup_size_control = true;
    caps.compute_full_subgroups = true;
    caps.required_size_in_compute = true;
    caps.subgroup_in_compute = true;
    caps.subgroup_ops = nss_vk::kRequiredSubgroupOps | VK_SUBGROUP_FEATURE_CLUSTERED_BIT;
    caps.subgroup_size = max_size;
    caps.min_subgroup_size = min_size;
    caps.max_subgroup_size = max_size;
    caps.shared_memory = shared_kib * 1024;
    return caps;
}

void check_wnnm_schedule() {
    for (const auto& shader : {nss_vk::kGramWarp16, nss_vk::kGramFused32}) {
        const auto id = std::string(shader.name) + "_n";
        expect(nss_vk::shader(id).count != 0, id.c_str());
    }
    for (int lanes : {16, 32}) {
        const auto id = "match_lane_b8_l" + std::to_string(lanes) + "_c1_p_n_ps2_seed";
        expect(nss_vk::shader(id).count != 0, id.c_str());
    }
    for (int side : {19, 21, 23, 25}) {
        const auto id = "match_window_sorted_s" + std::to_string(side);
        expect(nss_vk::shader(id).count != 0, id.c_str());
    }
    for (int group = 17; group <= 32; ++group) {
        for (bool nvidia : {false, true}) {
            const int columns = nvidia ? group : 32;
            for (unsigned width : {0u, 16u, 32u, 64u}) {
                const auto solve = nss_vk::wnnm_gram_schedule(nss_vk::kGramBlock32, group, nvidia, width);
                const auto fused = nss_vk::wnnm_gram_schedule(nss_vk::kGramFused32, group, nvidia, width);
                expect(nss_vk::wnnm_warp_solve(nvidia, width) == (nvidia && width == 32),
                       "WNNM single-warp solve requires native NVIDIA warp");
                expect(solve.columns == fused.columns && solve.paired == fused.paired, "WNNM fused solver schedule");
                const auto apply = nss_vk::wnnm_gram_schedule(nss_vk::kGramApply32, group, nvidia, width);
                expect(solve.columns == columns && apply.columns == columns, "WNNM solve/apply column agreement");
                expect(solve.paired == (nvidia && width == 32 && group >= 24) && !apply.paired,
                       "WNNM paired leaves only in the native G32 solver");
            }
        }
    }
}

void check_bm3d_schedule() {
    using nss_vk::bm3d_scratch_floats;
    using nss_vk::Bm3dKernels;
    auto caps = device(32, 32, 32);
    caps.max_workgroup_invocations = 256;
    expect(Bm3dKernels::warp_kernel(16, 16, true, caps) && bm3d_scratch_floats(16, 16, true, caps) == 4096,
           "portable B16/G16 Wiener external gains");
    caps.vendor_id = 0x10de;
    expect(!Bm3dKernels::warp_kernel(16, 16, true, caps) && bm3d_scratch_floats(16, 16, true, caps) == 0,
           "cooperative B16/G16 Wiener local gains");
    caps.max_workgroup_invocations = 255;
    expect(Bm3dKernels::warp_kernel(16, 16, true, caps) && bm3d_scratch_floats(16, 16, true, caps) == 4096,
           "B16/G16 workgroup limit restores external gains");
    expect(Bm3dKernels::warp_kernel(8, 32, false, caps, 3) && !Bm3dKernels::warp_kernel(8, 32, false, caps, 4),
           "B8/G32 Basic dense grid cutoff");
    expect(bm3d_scratch_floats(16, 32, true, caps) == 0 && bm3d_scratch_floats(32, 32, true, caps) == 65536,
           "large and generic Wiener cubes");
}

void check_pair_schedule() {
    using nss_vk::nlm_pair_schedule;
    nss_vk::NlmPairOptions options{.welsch = true, .nvidia = true, .sm75 = true};
    const auto small = nlm_pair_schedule(64, 64, 4, 4, 2, options);
    expect(small.paired && !small.skip_maps, "small portable pairs retain border maps");
    expect(!nlm_pair_schedule(1279, 720, 4, 4, 1, options).paired &&
               nlm_pair_schedule(1280, 720, 4, 4, 1, options).skip_maps,
           "S4 temporal width boundary");
    expect(nlm_pair_schedule(1280, 720, 6, 8, 2, options).linear &&
               nlm_pair_schedule(1280, 720, 6, 9, 2, options).reuse_rows,
           "SM75 direct linear and row reuse");
    options.guided = true;
    const auto guided = nlm_pair_schedule(1280, 720, 6, 8, 2, options);
    expect(guided.skip_maps && !guided.linear && !guided.reuse_rows, "S8 guide needs separate row sums");
    options.guided = false;
    options.images_fit = true;
    const auto staged = nlm_pair_schedule(1280, 720, 2, 4, 2, options);
    expect(staged.stage && !staged.linear && !staged.reuse_rows, "staged pairs exclude direct layouts");
    expect(!nlm_pair_schedule(1280, 720, 2, 3, 2, options).stage, "small direct pairs");
}

void check_pnlm_capacity() {
    using nss_vk::pnlm_vk_capacity;
    constexpr int capacities[] = {7, 7, 11, 15, 19, 23, 27, 31};
    for (int group = 2; group <= 32; ++group) {
        const int k = capacities[(group - 1) / 4];
        expect(pnlm_vk_capacity(true, 4, 7, group) == k && pnlm_vk_capacity(true, 6, 6, group) == k,
               "PNLM intermediate capacities");
        expect(pnlm_vk_capacity(true, 4, 6, group) == (k == 27 ? 31 : k), "B4 short search bypasses K27");
        expect(pnlm_vk_capacity(false, 4, 7, group) == (group <= 8    ? 7
                                                        : group <= 16 ? 15
                                                                      : 31),
               "portable PNLM capacity");
    }
}

}  // namespace

int main() {
    check_wnnm_schedule();
    check_bm3d_schedule();
    check_pair_schedule();
    check_pnlm_capacity();
    using nss::gpuhost::nlm_linear_pairs;
    using nss_vk::pnlm_single_turn;
    using nss_vk::Support;
    // Look up the actual embedded variants even on hosts without a GPU.
    for (int s = 1; s <= 12; ++s) {
        const bool linear = nlm_linear_pairs(true, s, 2, true);
        expect(linear == (s == 8 || s == 12), "SM75 direct NLM schedule");
        if (linear) {
            const auto id = "nlm_pairs_s" + std::to_string(s) + "_linear";
            expect(nss_vk::shader(id).count != 0, id.c_str());
        }
        expect(!nlm_linear_pairs(false, s, 2, true) && !nlm_linear_pairs(true, s, 0, true) &&
                   !nlm_linear_pairs(true, s, 2, false),
               "keep other devices, spatial patches and flexible NLM");
    }
    for (int q : {2, 3, 4}) {
        for (int k : {7, 11, 15, 19, 23, 27, 31}) {
            expect(!pnlm_single_turn(false, q, k), "keep other devices' PNLM matchers");
            const bool single = pnlm_single_turn(true, q, k);
            expect(single == ((k == 23 && q <= 3) || (k == 27 && q == 2)), "SM75 single-turn PNLM schedule");
            if (single) {
                const auto id = "pnlm_match_q" + std::to_string(q) + "_k" + std::to_string(k) + "_m1_single";
                expect(nss_vk::shader(id).count != 0, id.c_str());
            }
        }
    }
    // RTX 5080 (NVIDIA 595): subgroup 32 only, 48 KiB.
    const auto nvidia = nss_vk::classify(device(32, 32, 48));
    expect(nvidia.support == Support::native && nvidia.native_lanes == 32 && nvidia.missing.empty(), "nvidia native");
    // AMD RDNA: wave32 and wave64, 64 KiB.
    const auto rdna = nss_vk::classify(device(32, 64, 64));
    expect(rdna.support == Support::native && rdna.native_lanes == 64, "rdna native");
    // GCN, wave64 only: native segments require a workgroup of at least 64.
    const auto wave64 = device(64, 64, 64);
    const auto gcn = nss_vk::classify(wave64);
    expect(gcn.support == Support::native && gcn.native_lanes == 64, "wave64-only native");

    using nss_vk::gram_subgroup_size;
    expect(gram_subgroup_size(wave64, 8, false) == 64, "wave64-only Gram rows use native segments");
    expect(gram_subgroup_size(wave64, 16, false) == 0 && gram_subgroup_size(wave64, 32, false) == 0,
           "32-thread Gram solvers cannot request wave64");
    expect(gram_subgroup_size(wave64, 32, false, 128) == 64, "four-group apply uses wave64 segments");
    expect(gram_subgroup_size(wave64, 32, true, 128) == 0, "four-group apply can force emulation");
    expect(gram_subgroup_size(device(32, 64, 32), 32, false, 128) == 32, "four-group apply prefers wave32");
    expect(gram_subgroup_size(device(8, 16, 48), 32, false, 128) == 0, "four-group apply keeps narrow fallback");
    expect(gram_subgroup_size(wave64, 8, true) == 0, "explicit Gram emulation");
    expect(gram_subgroup_size(wave64, 0, false) == 0, "no subgroup for scalar Gram stages");
    for (int lanes : {8, 16, 32}) {
        expect(gram_subgroup_size(device(32, 64, 32), lanes, false) == 32, "RDNA prefers wave32");
        expect(gram_subgroup_size(device(32, 32, 48), lanes, false) == 32, "fixed wave32");
    }
    expect(gram_subgroup_size(device(8, 16, 48), 8, false) == 16, "narrow native Gram rows");
    expect(gram_subgroup_size(device(8, 16, 48), 32, false) == 0, "narrow emulated Gram block");

    // Intel Xe: 8 to 32.
    const auto xe = nss_vk::classify(device(8, 32, 64));
    expect(xe.support == Support::native && xe.native_lanes == 32, "xe native");
    // A device whose widest subgroup is 16: lane kernels up to L = 16 native, wider ones emulated.
    const auto narrow = nss_vk::classify(device(8, 16, 48));
    expect(narrow.support == Support::emulated && narrow.native_lanes == 16, "narrow emulated");
    // The 32 KiB tier (D22 as amended 2026-11-05): AMD's Windows driver and
    // AMDVLK on RDNA, Intel's Windows driver before Battlemage.
    const auto amd_windows = nss_vk::classify(device(32, 64, 32));
    expect(amd_windows.support == Support::native && amd_windows.missing.empty(), "32 KiB native");
    // lavapipe (Mesa 26): subgroup 8 and 32 KiB: wider kernels on the emulated layer.
    const auto lavapipe = nss_vk::classify(device(8, 8, 32));
    expect(lavapipe.support == Support::emulated && lavapipe.native_lanes == 8, "lavapipe emulated");
    // Below the floor.
    const auto small = nss_vk::classify(device(32, 32, 16));
    expect(small.support == Support::unsupported, "16 KiB unsupported");
    expect(small.missing.size() == 1 && lists(small, "maxComputeSharedMemorySize 16 KiB < 32 KiB"), "16 KiB reason");
    expect(small.native_lanes == 0, "unsupported has no native lanes");

    auto old = device(32, 32, 48);
    old.api_version = VK_API_VERSION_1_2;
    expect(lists(nss_vk::classify(old), "Vulkan 1.3"), "1.2 device");
    auto no_model = device(32, 32, 48);
    no_model.vulkan_memory_model = false;
    expect(lists(nss_vk::classify(no_model), "vulkanMemoryModel"), "memory model");
    auto no_atomics = device(32, 32, 48);
    no_atomics.buffer_int64_atomics = false;
    expect(lists(nss_vk::classify(no_atomics), "shaderBufferInt64Atomics"), "int64 atomics");
    auto no_shuffle = device(32, 32, 48);
    no_shuffle.subgroup_ops &= ~VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    expect(lists(nss_vk::classify(no_shuffle), "subgroup shuffle"), "shuffle");
    auto no_control = device(32, 32, 48);
    no_control.required_size_in_compute = false;
    no_control.compute_full_subgroups = false;
    expect(gram_subgroup_size(no_control, 8, false) == 0, "no required width without full compute subgroups");
    const auto control = nss_vk::classify(no_control);
    expect(lists(control, "computeFullSubgroups") && lists(control, "required subgroup size"), "size control");
    auto bad_range = device(64, 32, 48);
    expect(lists(nss_vk::classify(bad_range), "subgroup size range"), "inverted range");
    // FP64, cooperative matrix and host import stay optional (D22).
    auto optional = device(32, 32, 48);
    optional.shader_float64 = true;
    optional.cooperative_matrix = true;
    optional.transfer_queues = 2;
    expect(nss_vk::join(nss_vk::optional_features(optional)) == "shaderFloat64,cooperative_matrix,transfer_queue",
           "optional list");
    expect(nss_vk::join({}).empty(), "empty join");

    if (failures) return EXIT_FAILURE;
    std::printf("vk support OK\n");
    return EXIT_SUCCESS;
}
