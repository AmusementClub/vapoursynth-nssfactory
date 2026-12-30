// SPDX-License-Identifier: GPL-2.0-only
// Kernel-level timing of the exact matchers on a 1080p plane (not a
// test): bench_cuda_match [reps]. Each line is one shape, every path that
// takes it timed with CUDA events over `reps` launches after a warm-up, the
// paths' outputs checked for the same bits. NSS_BENCH_SWEEP=wnnm compares
// the two WNNM policies directly, independent of device admission.
#include "cuda/common/match.hpp"
#include "cuda/runtime/error.hpp"
#include "cuda/runtime/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

using Path = std::function<bool(const float*, const nss_cuda::MatchGeometry&, const nss_cuda::RasterGrid&, int, int,
                                nss_cuda::DeviceMatch*, int*, cudaStream_t)>;

// A declined window search has no output to compare.
const char* agreement(double window_us, bool same) {
    if (window_us < 0) return "n/a";
    return same ? "yes" : "NO";
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    const int reps = argc > 1 ? std::atoi(argv[1]) : 20;
    const int width = 1920, height = 1080;
    std::mt19937 rng(5);
    std::normal_distribution<float> noise(0.f, 0.04f);
    std::vector<float> plane(static_cast<std::size_t>(width) * height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            plane[static_cast<std::size_t>(y) * width + x] =
                0.5f + 0.25f * std::sin(x * 0.013f) * std::cos(y * 0.021f) + noise(rng);
        }
    }
    nss_cuda::DeviceBuffer d_plane(plane.size() * sizeof(float));
    NSS_CUDA_CHECK(cudaMemcpy(d_plane.get(), plane.data(), d_plane.bytes(), cudaMemcpyHostToDevice));
    const Path lanes = [](const float* plane, const nss_cuda::MatchGeometry& g, const nss_cuda::RasterGrid& grid,
                          int begin, int count, nss_cuda::DeviceMatch* out, int* counts, cudaStream_t stream) {
        nss_cuda::spatial_match_general(plane, g, grid, begin, count, out, counts, stream);
        return true;
    };
    const Path window = [](const float* plane, const nss_cuda::MatchGeometry& g, const nss_cuda::RasterGrid& grid,
                           int begin, int count, nss_cuda::DeviceMatch* out, int* counts, cudaStream_t stream) {
        return nss_cuda::spatial_match_window(plane, g, grid, begin, count, out, counts, stream);
    };
    const Path column = nss_cuda::spatial_match_column;
    struct Shape {
        int block, step, range, group;
    };
    std::vector<Shape> shapes;
    const char* sweep = std::getenv("NSS_BENCH_SWEEP");
    const bool wnnm = sweep && std::strcmp(sweep, "wnnm") == 0;
    if (sweep && *sweep == '2') {
        // Generalization sweep: wide windows (tree), groups 34 to 64
        // (chain), blocks 12 and 16 at steps the column and square matchers
        // leave (split).
        for (const int range : {16, 17, 20, 24, 32, 48, 64}) {
            shapes.push_back({8, 8, range, 8});
            shapes.push_back({8, 8, range, 16});
            shapes.push_back({4, 4, range, 16});
        }
        for (const int group : {34, 48, 64}) {
            for (const int range : {2, 4, 6, 9, 12, 16, 24, 32, 48, 64}) {
                shapes.push_back({8, 8, range, group});
                if (group == 64) shapes.push_back({4, 4, range, group});
            }
        }
        for (const int range : {2, 4, 6, 9, 12, 16, 24}) {
            for (const int group : {8, 16, 32}) {
                shapes.push_back({12, 8, range, group});
                shapes.push_back({16, 6, range, group});
            }
        }
    } else if (sweep && *sweep == '1') {
        // Admission sweep: every block, sparse and dense steps, sides 5 to 33.
        for (int block = 2; block <= 8; ++block) {
            for (const int range : {2, 3, 4, 5, 6, 7, 9, 12, 16}) {
                shapes.push_back({block, block, range, 8});
                shapes.push_back({block, std::max(1, block / 2), range, 16});
            }
        }
    } else if (!wnnm) {
        for (const int range : {4, 6, 9, 12, 16}) shapes.push_back({8, 8, range, 8});
        for (const int group : {2, 4, 16, 32}) shapes.push_back({8, 8, 9, group});
        for (const int step : {1, 2, 3, 4, 5, 6, 7}) shapes.push_back({8, step, 9, 8});
        for (const int step : {1, 3, 4, 6}) shapes.push_back({8, step, 9, 16});
        shapes.push_back({8, 4, 16, 16});
        shapes.push_back({8, 3, 7, 16});
        for (const int block : {4, 5, 6, 7}) shapes.push_back({block, block, 9, 16});
    }
    cudaEvent_t start, stop;
    NSS_CUDA_CHECK(cudaEventCreate(&start));
    NSS_CUDA_CHECK(cudaEventCreate(&stop));
    if (!wnnm) std::printf("block step range group refs | general_us window_us column_us | window/general same\n");
    for (const Shape& s : shapes) {
        const auto grid = nss_cuda::make_raster_grid(width, height, s.block, s.step);
        const nss_cuda::MatchGeometry g{width, height, width, s.block, s.range, s.group};
        const int n = grid.count();
        nss_cuda::DeviceBuffer outs[3]{nss_cuda::DeviceBuffer(static_cast<std::size_t>(n) * s.group * sizeof(nss_cuda::DeviceMatch)),
                                       nss_cuda::DeviceBuffer(static_cast<std::size_t>(n) * s.group * sizeof(nss_cuda::DeviceMatch)),
                                       nss_cuda::DeviceBuffer(static_cast<std::size_t>(n) * s.group * sizeof(nss_cuda::DeviceMatch))};
        nss_cuda::DeviceBuffer counts[3]{nss_cuda::DeviceBuffer(n * sizeof(int)), nss_cuda::DeviceBuffer(n * sizeof(int)),
                                         nss_cuda::DeviceBuffer(n * sizeof(int))};
        const Path* paths[3]{&lanes, &window, &column};
        double us[3]{-1, -1, -1};
        for (int p = 0; p < 3; ++p) {
            if (p == 2 && !nss_cuda::spatial_match_column_takes(g, grid)) continue;
            if (p == 1 && !nss_cuda::spatial_match_window_takes(g, grid)) continue;
            NSS_CUDA_CHECK(cudaMemset(outs[p].get(), 0, outs[p].bytes()));
            const auto run = [&] {
                return (*paths[p])(d_plane.as<float>(), g, grid, 0, n, outs[p].as<nss_cuda::DeviceMatch>(),
                                   counts[p].as<int>(), nullptr);
            };
            if (!run()) continue;
            run();
            NSS_CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < reps; ++i) run();
            NSS_CUDA_CHECK(cudaEventRecord(stop));
            NSS_CUDA_CHECK(cudaEventSynchronize(stop));
            float ms = 0.f;
            NSS_CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            us[p] = 1000.0 * ms / reps;
        }
        bool same = true;
        if (us[0] >= 0 && us[1] >= 0) {
            std::vector<nss_cuda::DeviceMatch> a(static_cast<std::size_t>(n) * s.group), b(a.size());
            std::vector<int> ca(n), cb(n);
            NSS_CUDA_CHECK(cudaMemcpy(a.data(), outs[0].get(), outs[0].bytes(), cudaMemcpyDeviceToHost));
            NSS_CUDA_CHECK(cudaMemcpy(b.data(), outs[1].get(), outs[1].bytes(), cudaMemcpyDeviceToHost));
            NSS_CUDA_CHECK(cudaMemcpy(ca.data(), counts[0].get(), n * sizeof(int), cudaMemcpyDeviceToHost));
            NSS_CUDA_CHECK(cudaMemcpy(cb.data(), counts[1].get(), n * sizeof(int), cudaMemcpyDeviceToHost));
            for (int r = 0; r < n && same; ++r) {
                same = ca[r] == cb[r] && !std::memcmp(a.data() + static_cast<std::size_t>(r) * s.group,
                                                      b.data() + static_cast<std::size_t>(r) * s.group,
                                                      sizeof(nss_cuda::DeviceMatch) * ca[r]);
            }
        }
        std::printf("%5d %4d %5d %5d %6d | %8.1f %9.1f %9.1f | %6.3f %s\n", s.block, s.step, s.range, s.group, n, us[0],
                    us[1], us[2], us[0] > 0 && us[1] > 0 ? us[0] / us[1] : 0.0, agreement(us[1], same));
    }
    // Wide windows where the tensor-core matcher also applies (sm_80+, block
    // 8, group <= 16, side 40-129): tensor against window (both exact).
    if (sweep && *sweep == '2') {
        std::printf("tensor block step range group | tensor_us window_us | window/tensor same\n");
        nss_cuda::DeviceBuffer scratch(nss_cuda::spatial_match_scratch_bytes(width, height));
        for (const int range : {20, 24, 32, 48, 64}) {
            for (const int group : {8, 16}) {
                const auto grid = nss_cuda::make_raster_grid(width, height, 8, 8);
                const nss_cuda::MatchGeometry g{width, height, width, 8, range, group};
                if (!nss_cuda::spatial_match_tensor(g, grid)) continue;
                const int n = grid.count();
                double us[2]{};
                std::vector<nss_cuda::DeviceMatch> host[2];
                for (int p = 0; p < 2; ++p) {
                    nss_cuda::DeviceBuffer o(static_cast<std::size_t>(n) * group * sizeof(nss_cuda::DeviceMatch));
                    nss_cuda::DeviceBuffer c(n * sizeof(int));
                    const auto run = [&] {
                        if (p == 0) {
                            nss_cuda::spatial_match_prepare(d_plane.as<float>(), g, scratch.get(), nullptr);
                            nss_cuda::spatial_match(d_plane.as<float>(), g, grid, 0, n, o.as<nss_cuda::DeviceMatch>(),
                                                    c.as<int>(), nullptr, scratch.get());
                        } else {
                            nss_cuda::spatial_match_window(d_plane.as<float>(), g, grid, 0, n,
                                                           o.as<nss_cuda::DeviceMatch>(), c.as<int>(), nullptr);
                        }
                    };
                    run();
                    NSS_CUDA_CHECK(cudaEventRecord(start));
                    for (int i = 0; i < reps; ++i) run();
                    NSS_CUDA_CHECK(cudaEventRecord(stop));
                    NSS_CUDA_CHECK(cudaEventSynchronize(stop));
                    float ms = 0.f;
                    NSS_CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
                    us[p] = 1000.0 * ms / reps;
                    host[p].resize(static_cast<std::size_t>(n) * group);
                    NSS_CUDA_CHECK(cudaMemcpy(host[p].data(), o.get(), o.bytes(), cudaMemcpyDeviceToHost));
                }
                const bool same = !std::memcmp(host[0].data(), host[1].data(), host[0].size() * sizeof(nss_cuda::DeviceMatch));
                std::printf("%6d %4d %5d %5d | %9.1f %9.1f | %6.3f %s\n", 8, 8, range, group, us[0], us[1],
                            us[0] / us[1], same ? "yes" : "NO");
            }
        }
    }
    // Temporal: the predictive search (radius 1, ps_num 2, ps_range 4) with
    // its centre by the lane kernels, and seeded by the window matcher.
    std::vector<nss_cuda::DeviceBuffer> frames;
    std::vector<const float*> pointers;
    for (int t = 0; t < 3; ++t) {
        frames.emplace_back(plane.size() * sizeof(float));
        NSS_CUDA_CHECK(cudaMemcpy(frames.back().get(), plane.data() + t * 3, (plane.size() - t * 3) * sizeof(float),
                                  cudaMemcpyHostToDevice));
        NSS_CUDA_CHECK(cudaMemcpy(frames.back().as<float>() + plane.size() - t * 3, plane.data(), t * 3 * sizeof(float),
                                  cudaMemcpyHostToDevice));
        pointers.push_back(frames.back().as<float>());
    }
    nss_cuda::DeviceBuffer table(pointers.size() * sizeof(const float*));
    NSS_CUDA_CHECK(cudaMemcpy(table.get(), pointers.data(), table.bytes(), cudaMemcpyHostToDevice));
    const nss_cuda::TemporalWindow tw{table.as<const float*>(), 3, 1, 1, 0, 3, 2, 4};
    const auto compare = [&](const Shape& s, bool temporal) {
        const auto grid = nss_cuda::make_raster_grid(width, height, s.block, s.step);
        const nss_cuda::MatchGeometry g{width, height, width, s.block, s.range, s.group};
        const int n = grid.count();
        std::vector<nss_cuda::DeviceMatch> host[2];
        std::vector<int> host_counts[2];
        double us[2]{-1, -1};
        for (int p = 0; p < 2; ++p) {
            nss_cuda::DeviceBuffer o(static_cast<std::size_t>(n) * s.group * sizeof(nss_cuda::DeviceMatch));
            nss_cuda::DeviceBuffer c(n * sizeof(int));
            auto search = tw;
            if (wnnm) search.tuning = p ? nss_cuda::MatchTuning::wnnm : nss_cuda::MatchTuning::paired;
            const auto run = [&] {
                auto* out = o.as<nss_cuda::DeviceMatch>();
                auto* count = c.as<int>();
                if (!temporal) {
                    return nss_cuda::spatial_match_window(d_plane.as<float>(), g, grid, 0, n, out, count, nullptr,
                                                          search.tuning);
                }
                // Each WNNM policy chooses its own centre seed threshold.
                // The ordinary sweep times only a successful window launch in column two.
                if (wnnm || p) {
                    const bool seeded = nss_cuda::predictive_match_window(g, search, grid, 0, n, out, count, nullptr);
                    if (seeded || !wnnm) return seeded;
                }
                nss_cuda::predictive_match(g, search, grid, 0, n, out, count, nullptr);
                return true;
            };
            if (!run()) continue;
            NSS_CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < reps; ++i) run();
            NSS_CUDA_CHECK(cudaEventRecord(stop));
            NSS_CUDA_CHECK(cudaEventSynchronize(stop));
            float ms = 0.f;
            NSS_CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            us[p] = 1000.0 * ms / reps;
            host[p].resize(static_cast<std::size_t>(n) * s.group);
            host_counts[p].resize(n);
            NSS_CUDA_CHECK(cudaMemcpy(host[p].data(), o.get(), o.bytes(), cudaMemcpyDeviceToHost));
            NSS_CUDA_CHECK(cudaMemcpy(host_counts[p].data(), c.get(), c.bytes(), cudaMemcpyDeviceToHost));
        }
        bool same = us[0] >= 0 && us[1] >= 0;
        for (int r = 0; same && r < n; ++r) {
            same = host_counts[0][r] > 0 && host_counts[0][r] <= s.group && host_counts[0][r] == host_counts[1][r] &&
                   !std::memcmp(host[0].data() + static_cast<std::size_t>(r) * s.group,
                                host[1].data() + static_cast<std::size_t>(r) * s.group,
                                sizeof(nss_cuda::DeviceMatch) * host_counts[0][r]);
        }
        if (wnnm) std::printf("%-8s", temporal ? "temporal" : "spatial");
        std::printf("%8d %4d %5d %5d %6d | %8.1f %16.1f | %6.3f %s\n", s.block, s.step, s.range, s.group, n, us[0],
                    us[1], us[1] > 0 ? us[0] / us[1] : 0.0, agreement(us[1], same));
        return same;
    };
    if (wnnm) {
        std::printf("WNNM       block step range group refs | prior_us          tuned_us | speed same\n");
        bool ok = true;
        for (int range = 7; range <= 12; ++range) {
            for (int group : {8, 16, 32}) {
                if (!compare({8, 8, range, group}, false)) ok = false;
            }
        }
        for (int range = 5; range <= 12; ++range) {
            for (int group : {16, 32}) {
                if (!compare({8, 8, range, group}, true)) ok = false;
            }
        }
        return ok ? 0 : 1;
    }
    std::printf("temporal block step range group refs | lanes_us window_seeded_us | speed same\n");
    constexpr Shape temporal_shapes[]{{8, 8, 9, 8}, {8, 8, 7, 8}, {8, 6, 9, 16}, {8, 8, 12, 16}, {6, 6, 9, 16}};
    for (const Shape& s : temporal_shapes) compare(s, true);
    return 0;
}
