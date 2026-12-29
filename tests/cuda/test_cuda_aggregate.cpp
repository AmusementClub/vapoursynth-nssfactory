// SPDX-License-Identifier: GPL-2.0-only
// Patch aggregation: the ordered (deterministic) path must equal a host
// reference that accumulates in patch-id order with the same fmaf, bit for
// bit, and be bitwise repeatable; the atomic path must agree within float
// tolerance. --bench times both at 1080p BM3D-like loads (D17 study).
#include "cuda/common/aggregate.hpp"
#include "cuda/runtime/device.hpp"
#include "cuda/runtime/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

struct Load {
    int width, height, block, slices;
    std::vector<nss_cuda::AggregatePatch> patches;
    std::vector<float> values;
};

// BM3D-like: raster references at `step`, `group` patches each within
// +-range of the reference, temporal slices assigned round-robin.
Load make_load(int width, int height, int block, int step, int group, int range, int slices, unsigned seed) {
    Load load{width, height, block, slices, {}, {}};
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> offset(-range, range);
    std::uniform_real_distribution<float> value(-0.2f, 1.2f), weight(0.05f, 40.f);
    for (int y0 = 0; y0 < height - block + step; y0 += step) {
        const int y = std::min(y0, height - block);
        for (int x0 = 0; x0 < width - block + step; x0 += step) {
            const int x = std::min(x0, width - block);
            const float w = weight(rng);
            for (int j = 0; j < group; ++j) {
                const int px = j ? std::clamp(x + offset(rng), 0, width - block) : x;
                const int py = j ? std::clamp(y + offset(rng), 0, height - block) : y;
                load.patches.push_back({px, py, j % slices, w});
                for (int i = 0; i < block * block; ++i) load.values.push_back(value(rng));
            }
        }
    }
    return load;
}

struct Device {
    nss_cuda::DeviceBuffer values, patches, num, den;
    nss_cuda::AggregateTarget target{};
    explicit Device(const Load& load)
        : values(load.values.size() * sizeof(float)), patches(load.patches.size() * sizeof(nss_cuda::AggregatePatch)),
          num(static_cast<std::size_t>(load.width) * load.height * load.slices * sizeof(float)),
          den(num.bytes()) {
        NSS_CUDA_CHECK(cudaMemcpy(values.get(), load.values.data(), values.bytes(), cudaMemcpyHostToDevice));
        NSS_CUDA_CHECK(cudaMemcpy(patches.get(), load.patches.data(), patches.bytes(), cudaMemcpyHostToDevice));
        target = {num.as<float>(), den.as<float>(), load.width, load.height, load.width, load.slices,
                  static_cast<std::size_t>(load.width) * load.height};
    }
    std::vector<float> fetch(const nss_cuda::DeviceBuffer& buffer) const {
        std::vector<float> out(buffer.bytes() / sizeof(float));
        NSS_CUDA_CHECK(cudaMemcpy(out.data(), buffer.get(), buffer.bytes(), cudaMemcpyDeviceToHost));
        return out;
    }
};

int correctness(int block, int slices, bool batched, bool bands = false) {
    // A dense raster spans all 31 x 31 relative origins of two intersecting
    // 16 x 16 squares. Interior bins need several chunks, edge bins a tail.
    Load load = bands ? make_load(47, 81, block, 1, 1, 0, slices, 17u)
                      : make_load(181, 97, block, std::max(1, block / 2), 8, 9, slices, 11u + block);
    if (batched) {
        for (std::size_t p = 3; p < load.patches.size(); p += 7) load.patches[p].slice = -1;  // empty slots
    }
    const std::size_t plane = static_cast<std::size_t>(load.width) * load.height;
    std::vector<float> num(plane * slices, 0.f), den(plane * slices, 0.f);
    for (std::size_t p = 0; p < load.patches.size(); ++p) {
        const auto& patch = load.patches[p];
        if (patch.slice < 0) continue;
        for (int r = 0; r < block; ++r) {
            for (int c = 0; c < block; ++c) {
                const std::size_t i = patch.slice * plane + static_cast<std::size_t>(patch.y + r) * load.width + patch.x + c;
                num[i] = std::fmaf(patch.weight, load.values[p * block * block + r * block + c], num[i]);
                den[i] += patch.weight;
            }
        }
    }
    Device dev(load);
    // Fine tiles (8x8 for blocks up to 8) in the batched runs, the default tiles in the others.
    nss_cuda::OrderedAggregator ordered(load.width, load.height, slices, load.patches.size(), nullptr, batched);
    if (batched) {  // two batches in patch-id order: overwrite, then accumulate
        const int half = static_cast<int>(load.patches.size() / 2);
        const int last = bands ? load.patches[half - 1].y + block - 1 : -1;
        const int first = bands ? load.patches[half].y : 0;
        ordered.run(dev.values.as<float>(), dev.patches.as<nss_cuda::AggregatePatch>(), half, block, dev.target,
                    nullptr, false, nullptr, 1, 0, last, bands);
        ordered.run(dev.values.as<float>() + static_cast<std::size_t>(half) * block * block,
                    dev.patches.as<nss_cuda::AggregatePatch>() + half, static_cast<int>(load.patches.size()) - half,
                    block, dev.target, nullptr, true, nullptr, 1, first, load.height - 1, bands);
    } else {
        ordered.run(dev.values.as<float>(), dev.patches.as<nss_cuda::AggregatePatch>(),
                    static_cast<int>(load.patches.size()), block, dev.target, nullptr);
    }
    const auto num1 = dev.fetch(dev.num), den1 = dev.fetch(dev.den);
    ordered.run(dev.values.as<float>(), dev.patches.as<nss_cuda::AggregatePatch>(), static_cast<int>(load.patches.size()),
                block, dev.target, nullptr);
    const auto num2 = dev.fetch(dev.num);
    int failures = 0;
    if (std::memcmp(num1.data(), num.data(), num.size() * sizeof(float)) ||
        std::memcmp(den1.data(), den.data(), den.size() * sizeof(float))) {
        std::printf("FAIL: ordered aggregation b%d s%d%s differs from the patch-order host reference\n", block, slices,
                    bands ? " banded" : batched ? " batched" : "");
        ++failures;
    }
    if (!batched && std::memcmp(num1.data(), num2.data(), num.size() * sizeof(float))) {
        std::printf("FAIL: ordered aggregation b%d s%d is not repeatable\n", block, slices);
        ++failures;
    }
    NSS_CUDA_CHECK(cudaMemset(dev.num.get(), 0, dev.num.bytes()));
    NSS_CUDA_CHECK(cudaMemset(dev.den.get(), 0, dev.den.bytes()));
    nss_cuda::aggregate_atomic(dev.values.as<float>(), dev.patches.as<nss_cuda::AggregatePatch>(),
                               static_cast<int>(load.patches.size()), block, dev.target, nullptr);
    const auto numa = dev.fetch(dev.num);
    double worst = 0.0;
    for (std::size_t i = 0; i < num.size(); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(numa[i]) - num[i]) / std::max(1.0, std::fabs(1.0 * num[i])));
    }
    if (worst > 1e-5) {
        std::printf("FAIL: atomic aggregation b%d s%d relative error %.3g\n", block, slices, worst);
        ++failures;
    }
    return failures;
}

// Compare the bounded index with the stable sort on the same patch IDs.
// Both the final reference and the final tile are clipped on each axis.
int check_spatial_grid(int step, int range, int dense_batch = 0) {
    constexpr int block = 16, group = 32;
    const int width = dense_batch ? 111 : 83, height = dense_batch ? 365 : 157;
    const int columns = 1 + (width - block + step - 1) / step;
    Load load = make_load(width, height, block, step, group, range, 1, 95u + range);
    const int refs = static_cast<int>(load.patches.size()) / group;
    for (int i = 0; i < refs * group; ++i) {
        if (dense_batch) {
            // Fill a complete segment of the local list, including the
            // clamped right edge. The tile at (64,64) needs another pass.
            const int x = std::min(width - block, (i / group % columns) * step);
            const int y = std::min(height - block, (i / group / columns) * step);
            load.patches[i].x = std::clamp(64, x - range, x + range);
            load.patches[i].y = std::clamp(64, y - range, y + range);
        } else if (i / group % 13 == 0 || i % 7 == 4) {
            // Include an entirely empty first batch and scattered holes.
            load.patches[i].slice = -1;
        }
    }
    Device dev(load);
    nss_cuda::OrderedAggregator ordered(width, height, 1, load.patches.size(), nullptr, true);
    ordered.run(dev.values.as<float>(), dev.patches.as<nss_cuda::AggregatePatch>(), refs * group, block,
                dev.target, nullptr);
    const auto num = dev.fetch(dev.num), den = dev.fetch(dev.den);
    const auto row = [=](int id) { return std::min(height - block, (id / columns) * step); };
    for (int first = 0; first < refs;) {
        const int count = std::min(dense_batch ? dense_batch : first == 0 ? 1 : 3 * columns + 1, refs - first);
        const int low = std::max(0, row(first) - range);
        const int high = std::min(height - 1, row(first + count - 1) + block - 1 + range);
        const nss_cuda::AggregateGrid grid{first, columns, step, range, group};
        ordered.run(dev.values.as<float>() + first * group * block * block,
                    dev.patches.as<nss_cuda::AggregatePatch>() + first * group,
                    count * group, block, dev.target, nullptr, first != 0, nullptr, 1, low, high, true, grid);
        first += count;
    }
    const auto next_num = dev.fetch(dev.num), next_den = dev.fetch(dev.den);
    if (std::memcmp(num.data(), next_num.data(), dev.num.bytes()) ||
        std::memcmp(den.data(), next_den.data(), dev.den.bytes())) {
        std::printf("FAIL: spatial B16 index step %d range %d batch %d differs from stable sort\n",
                    step, range, dense_batch);
        return 1;
    }
    return 0;
}

// The fused B8 finish takes no scratch and must support in-place fallback
// on uncovered pixels. Use nonzero padding, signed values and partial tiles.
int check_fixed8(int width, int height) {
    using Cell = unsigned long long;
    const int pitch = width + 3, size = pitch * height;
    std::vector<Cell> num(size), den(size, 42);
    std::vector<float> out(size, -2.f), expected = out;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int i = y * pitch + x;
            num[i] = static_cast<Cell>(i % 17 - 8) << 32;
            den[i] = (x + y) % 13 == 0 && x > 0 ? 1ull << 32 : 0;
            Cell w = 0;
            for (int k = 0; k < 8 && k <= y; ++k)
                for (int j = 0; j < 8 && j <= x; ++j) w += den[i - k * pitch - j];
            if (w) expected[i] = static_cast<float>(i % 17 - 8) / static_cast<float>(w >> 32);
        }
    }
    nss_cuda::DeviceBuffer a(size * sizeof(Cell)), b(size * sizeof(Cell)), dst(size * sizeof(float));
    NSS_CUDA_CHECK(cudaMemcpy(a.get(), num.data(), a.bytes(), cudaMemcpyHostToDevice));
    NSS_CUDA_CHECK(cudaMemcpy(b.get(), den.data(), b.bytes(), cudaMemcpyHostToDevice));
    NSS_CUDA_CHECK(cudaMemcpy(dst.get(), out.data(), dst.bytes(), cudaMemcpyHostToDevice));
    nss_cuda::fixed_finish({a.as<Cell>(), b.as<Cell>(), pitch}, 8, dst.as<float>(), width, height,
                           nullptr, dst.as<float>(), nullptr);
    NSS_CUDA_CHECK(cudaMemcpy(out.data(), dst.get(), dst.bytes(), cudaMemcpyDeviceToHost));
    return out != expected;
}

void bench() {
    for (const int slices : {1, 3}) {
        for (const int step : {8, 4}) {
            const Load load = make_load(1920, 1080, 8, step, 8, 7, slices, 5u);
            Device dev(load);
            const int n = static_cast<int>(load.patches.size());
            nss_cuda::OrderedAggregator ordered(load.width, load.height, slices, load.patches.size(), nullptr);
            cudaEvent_t a, b;
            cudaEventCreate(&a);
            cudaEventCreate(&b);
            auto time = [&](auto&& body) {
                for (int i = 0; i < 3; ++i) body();
                cudaEventRecord(a);
                constexpr int kIters = 50;
                for (int i = 0; i < kIters; ++i) body();
                cudaEventRecord(b);
                cudaEventSynchronize(b);
                float ms = 0.f;
                cudaEventElapsedTime(&ms, a, b);
                return ms / kIters;
            };
            const float t_ordered = time([&] {
                ordered.run(dev.values.as<float>(), dev.patches.as<nss_cuda::AggregatePatch>(), n, 8, dev.target, nullptr);
            });
            const float t_atomic = time([&] {
                cudaMemsetAsync(dev.num.get(), 0, dev.num.bytes());
                cudaMemsetAsync(dev.den.get(), 0, dev.den.bytes());
                nss_cuda::aggregate_atomic(dev.values.as<float>(), dev.patches.as<nss_cuda::AggregatePatch>(), n, 8,
                                           dev.target, nullptr);
            });
            // Repeatability of the atomic path over a few runs.
            std::vector<float> first;
            int differing = 0;
            for (int run = 0; run < 5; ++run) {
                cudaMemset(dev.num.get(), 0, dev.num.bytes());
                cudaMemset(dev.den.get(), 0, dev.den.bytes());
                nss_cuda::aggregate_atomic(dev.values.as<float>(), dev.patches.as<nss_cuda::AggregatePatch>(), n, 8,
                                           dev.target, nullptr);
                const auto out = dev.fetch(dev.num);
                if (run == 0) first = out;
                else differing += std::memcmp(first.data(), out.data(), out.size() * sizeof(float)) != 0;
            }
            std::printf("bench 1920x1080 b8 g8 step%d slices%d: %d patches, ordered %.3f ms, atomic %.3f ms, "
                        "atomic runs differing from run 0: %d/4\n",
                        step, slices, n, t_ordered, t_atomic, differing);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (nss_cuda::runtime_info().device_count == 0) {
        std::printf("test_cuda_aggregate SKIP: no CUDA device\n");
        return 77;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        bench();
        return 0;
    }
    int failures = check_fixed8(8, 8) + check_fixed8(67, 35);
    failures += correctness(16, 1, true, true);
    for (const int step : {4, 8})
        for (const int range : {0, 9, 16, 17}) failures += check_spatial_grid(step, range);
    // Highest 16-bit patch ID and the first batch beyond the local path.
    failures += check_spatial_grid(4, 16, 2048);
    failures += check_spatial_grid(4, 16, 2049);
    for (const int block : {1, 4, 8, 12, 16, 32}) {
        for (const int slices : {1, 3}) {
            failures += correctness(block, slices, false);
            failures += correctness(block, slices, true);
        }
    }
    std::printf("test_cuda_aggregate: %d failures\n", failures);
    return failures ? 1 : 0;
}
