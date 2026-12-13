// SPDX-License-Identifier: GPL-2.0-only
// Exercise the actual WNNM and MCWNNM Gram row shaders at each usable
// wave size, even if normal dispatch prefers wave32. No CPU plugin required.
#include "vulkan/common/aggregate.hpp"
#include "vulkan/common/match.hpp"
#include "vulkan/runtime/instance.hpp"
#include "vulkan/runtime/memory.hpp"
#include "vulkan/runtime/slot.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
using namespace nss_vk;

// One full scratch chunk, then a partial chunk and a partial workgroup.
constexpr int kBatch = 67, kSide = 32, kPlane = kSide * kSide, kGroup = 8;
struct Params {
    float weight[3], smin, rho, mu;
    int iterations, flags, classes, class_of[3], channel_of[3], pad;
};
struct Input {
    float image[3 * kPlane];
    DeviceMatch matches[kBatch][kGroup];
    int counts[kBatch];
    alignas(16) Params params;
    VkDeviceAddress source;
};
struct Push {
    VkDeviceAddress src, matches, counts, scratch;
    FixedTarget fused;
    int pitch, batch, block, group;
    float sigma;
    int flags;
};
struct McPush {
    VkDeviceAddress src, matches, counts, scratch, params;
    FixedTarget fused;
    int channel_step, pitch, batch, block, group, pad;
};
static_assert(sizeof(Params) == 64 && sizeof(Push) == 120 && sizeof(McPush) == 128);

bool check(const std::shared_ptr<Device>& device, std::uint32_t width, int classes, bool center) {
    // classes=0: one WNNM plane. MCWNNM uses joint or distinct channel classes.
    const bool mc = classes != 0;
    const int stride = mc ? 641 : 101;  // group8.glsl / gram8.glsl, floats per group
    std::vector<float> scratch(kBatch * stride);
    Input in{};
    UploadPlane input(device, sizeof(in), 1);
    DownloadPlane output(device, scratch.size() * sizeof(float), 1);
    const VkDeviceAddress addr = input.address();
    in.source = addr;
    in.params.classes = classes;
    in.params.flags = center;
    for (int c = 0; c < 3; ++c) in.params.class_of[c] = classes == 3 ? c : 0;
    // Dyadic values and power-of-two counts make all products and sums exact.
    std::uint32_t seed = 123;
    for (float& pixel : in.image) {
        seed = seed * 1664525u + 1013904223u;
        pixel = static_cast<float>(seed >> 28) / 16.f;
    }
    for (int r = 0; r < kBatch; ++r) {
        in.counts[r] = 1 << (r % 4);
        for (int j = 0; j < kGroup; ++j) in.matches[r][j] = {(r + 5 * j) % 25, (7 * r + j) % 25, 0, 0.f};
    }
    const auto table = addr + offsetof(Input, source);
    const auto matches = addr + offsetof(Input, matches);
    const auto counts = addr + offsetof(Input, counts);
    const Push w{table, matches, counts, output.address(), {}, kSide, kBatch, 8, kGroup, 0.f, int(center)};
    const McPush m{table, matches, counts, output.address(), addr + offsetof(Input, params), {}, kPlane, kSide, kBatch,
                   8,     kGroup,  0};
    const std::string id = std::string(mc ? "mcwnnm_rows8" : "wnnm_gram_rows") + (width ? "_n" : "_e");
    Pipeline pipeline(device, {id, static_cast<std::uint32_t>(mc ? sizeof(m) : sizeof(w)), width, {}});
    Slot slot(device);
    input.write(&in, 0, sizeof(in));
    if (input.needs_copy()) input.record_upload(slot.commands(Slot::Upload));
    pipeline.dispatch(slot.commands(Slot::Compute), mc ? static_cast<const void*>(&m) : &w, (kBatch + 15) / 16);
    output.record_download(slot.commands(Slot::Download));
    slot.submit();
    slot.wait();
    output.read(scratch.data(), 0, scratch.size() * sizeof(float));

    for (int r = 0; r < kBatch; ++r) {
        const int n = in.counts[r], chunk = r / 64 * 64, step = std::min(64, kBatch - chunk);
        for (int cls = 0; cls < std::max(1, classes); ++cls) {
            float gram[8][8]{};
            for (int c = 0; c < (mc ? 3 : 1); ++c) {
                if (in.params.class_of[c] != cls) continue;
                for (int p = 0; p < 64; ++p) {
                    float v[8]{}, sum = 0.f;
                    for (int j = 0; j < n; ++j) {
                        const auto& patch = in.matches[r][j];
                        v[j] = in.image[c * kPlane + (patch.y + p / 8) * kSide + patch.x + p % 8];
                        sum += v[j];
                    }
                    if (center) {
                        for (int j = 0; j < n; ++j) v[j] -= sum / static_cast<float>(n);
                    }
                    for (int j = 0; j < n; ++j)
                        for (int k = 0; k < n; ++k) gram[j][k] += v[j] * v[k];
                }
            }
            for (int j = 0; j < (mc ? n : kGroup); ++j) {
                for (int k = 0; k < (mc ? n : j + 1); ++k) {
                    const int e = mc ? cls * 64 + j * 8 + k : j * (j + 1) / 2 + k;
                    const float got = scratch[chunk * stride + r % 64 + e * step];
                    if (got != gram[j][k]) {
                        std::fprintf(stderr, "%s width=%u classes=%d center=%d group=%d class=%d [%d,%d]: %g != %g\n",
                                     id.c_str(), width, classes, int(center), r, cls, j, k, got, gram[j][k]);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    const auto& vk = instance();
    int index = argc > 1 ? std::atoi(argv[1]) : -1;
    for (int i = 0; i < static_cast<int>(vk.devices.size()) && index < 0; ++i) {
        if (classify(query_caps(vk.devices[i])).support != Support::unsupported) index = i;
    }
    if (index < 0) return 77;
    auto device = Device::open(index, argc > 1);
    const auto& caps = device->caps();
    for (std::uint32_t width : {0u, std::min(kWarpLanes, caps.max_subgroup_size), 64u}) {
        if (width && (width < 8 || width < caps.min_subgroup_size || width > caps.max_subgroup_size)) continue;
        for (int classes : {0, 1, 3})
            for (bool center : {false, true})
                if (!check(device, width, classes, center)) return EXIT_FAILURE;
        std::printf("Gram rows OK: %s, width %u (0 = emulated)\n", caps.name.c_str(), width);
    }
    return EXIT_SUCCESS;
}
