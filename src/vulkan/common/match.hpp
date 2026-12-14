// SPDX-License-Identifier: GPL-2.0-only
// Device block matching for the patch-group filters (docs/vulkan-plan.md V3):
// the lane kernels of shaders/common/match_lane.comp and, for the searches
// they do not take, the block fallback of match_block.comp, with nss_cuda's
// semantics (src/cuda/common/match.hpp: reference first, then (finite,
// distance, t, y, x); distances summed per lane then across lanes, so near
// ties may resolve differently from the CPU). Geometry is gpuhost's.
#pragma once

#include "gpuhost/geometry.hpp"
#include "vulkan/runtime/context.hpp"
#include "vulkan/runtime/pipeline.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>

namespace nss_vk {

using nss::gpuhost::MatchGeometry;
using nss::gpuhost::RasterGrid;
using nss::gpuhost::make_raster_grid;

// A match as the shaders write it (as nss_cuda's DeviceMatch).
struct DeviceMatch {
    int x;
    int y;
    int t;
    float dist;
};

// The predictive search's window (nss_cuda's TemporalWindow, with a device
// table of ntemp plane addresses instead of a pointer array).
struct TemporalWindow {
    VkDeviceAddress frames;  // ntemp VkDeviceAddress of the planes (same pitch)
    int ntemp;
    int t0;
    int radius;
    int valid_begin;  // first usable index (clip boundary)
    int valid_end;    // one past the last usable index (< 0: ntemp)
    int ps_num;
    int ps_range;
};

// Lanes per reference the lane kernels use for this search (0: none), as
// nss_cuda's lane_group: the fewest of 8, 16 and 32 that hold the matches and
// the layer's best; block 32 takes 32.
int lane_group(const MatchGeometry& g, int ps_num);

class Matcher {
public:
    explicit Matcher(std::shared_ptr<Device> device) : device_(std::move(device)) {}

    // Whether this build has kernels for the search: the lane kernels
    // (lane_group: blocks 1-16 and 32 for one channel, 1-8 for three, groups
    // up to 33 incl. the reference), else the block fallback (1 to 3
    // channels, any block, groups and ps_num up to 256).
    bool supports(const MatchGeometry& g, int ps_num) const;
    // Whether the lane kernels serve the search (else the block fallback).
    bool lanes(const MatchGeometry& g, int ps_num) const;
    // Creates the pipeline a search will use (at filter creation). Seeded
    // predictive reuses the center matches already in the output buffer.
    void prepare(const MatchGeometry& g, bool predictive, int ps_num, bool seeded = false, int radius = 0);

    // References [ref_begin, ref_begin + ref_count) of the grid; `matches`
    // holds ref_count * g.group DeviceMatch (group-strided), `counts`
    // ref_count ints. Recorded into `commands` (compute).
    void spatial(VkCommandBuffer commands, VkDeviceAddress plane, const MatchGeometry& g, const RasterGrid& grid,
                 int ref_begin, int ref_count, VkDeviceAddress matches, VkDeviceAddress counts);
    void predictive(VkCommandBuffer commands, const MatchGeometry& g, const TemporalWindow& window,
                    const RasterGrid& grid, int ref_begin, int ref_count, VkDeviceAddress matches,
                    VkDeviceAddress counts, bool seeded = false);
    // Whether a search of this shape runs on the emulated warp layer here (D23;
    // never the block fallback, which has no subgroup operations).
    bool emulated(const MatchGeometry& g, int ps_num) const;
    // Whether spatial() takes the exact candidate-parallel kernel
    // (common/match_window.comp: one channel, blocks 4 and 8 from their
    // measured minimum window sides to 33, groups up to 32, a native subgroup
    // of 32) instead of the lane kernels: the same distances and keys, bit for
    // bit.
    bool window(const MatchGeometry& g) const;
    // Whether predictive_window() takes a temporal search: the window kernel
    // and the seeded lane kernels both serve it, and the window is large
    // enough for the extra dispatch to pay.
    bool window_seeds(const MatchGeometry& g, int ps_num) const;
    // Spatial seeds only. The caller supplies the dependency before prediction.
    void seed_window(VkCommandBuffer commands, const MatchGeometry& g, const TemporalWindow& window,
                     const RasterGrid& grid, int ref_begin, int ref_count, VkDeviceAddress matches,
                     VkDeviceAddress counts);
    // The predictive search with its centre frame by the window kernel, a
    // barrier, then the seeded lane kernels: the predictive lane search's
    // matches, bit for bit. Returns false (and records nothing) where
    // window_seeds() does not hold.
    bool predictive_window(VkCommandBuffer commands, const MatchGeometry& g, const TemporalWindow& window,
                           const RasterGrid& grid, int ref_begin, int ref_count, VkDeviceAddress matches,
                           VkDeviceAddress counts);
    // Tests: the emulated layer on any device (it gives the native bits; it
    // also turns the window kernel off).
    void force_emulation(bool on) noexcept { force_emulation_ = on; }
    // Tests and benchmarks: the lane kernels where the window kernel would run.
    void disable_window(bool on) noexcept { disable_window_ = on; }
    void enable_bm3d_pair2() noexcept { bm3d_pair2_ = true; }
    void enable_wnnm_seed7(int step) noexcept {
        wnnm_seed7_ = true;
        split_pair_ = step == 8;
    }
    // Tests: rows of at most `x` workgroups (default 65535), so that small
    // searches take the multi-row dispatch.
    void limit_groups_x(int x) noexcept { max_groups_x_ = x; }

private:
    bool use_pair2(const MatchGeometry& g, int radius, int ps_num) const;
    const Pipeline& pipeline(const MatchGeometry& g, bool predictive, int ps_num, bool seeded = false,
                             bool pair2 = false);
    void dispatch(VkCommandBuffer commands, const MatchGeometry& g, bool predictive, int ps_num, const void* push,
                  int ref_count, bool seeded = false, bool pair2 = false);

    const Pipeline& window_pipeline(const MatchGeometry& g, bool temporal);
    // frame >= 0: `source` is a frame table and the plane its frame `frame`.
    void dispatch_window(VkCommandBuffer commands, VkDeviceAddress source, int frame, const MatchGeometry& g,
                         const RasterGrid& grid, int ref_begin, int ref_count, VkDeviceAddress matches,
                         VkDeviceAddress counts);

    std::shared_ptr<Device> device_;
    bool force_emulation_ = false, disable_window_ = false;
    bool bm3d_pair2_ = false;
    bool wnnm_seed7_ = false, split_pair_ = false;
    // Dispatches wider than this go in rows (common/warp.glsl's w_workgroup,
    // match_block.comp's main): 65535 is the smallest
    // maxComputeWorkGroupCount Vulkan allows.
    int max_groups_x_ = 65535;
    std::mutex mutex_;
    std::map<std::string, Pipeline> pipelines_;
};

// Exact column-reuse matching for one-channel block-4/8/12/16 spatial
// searches. The SSD reduction and top-K ordering match Matcher's lane kernels.
bool spatial_match_column_takes(const MatchGeometry& g, const RasterGrid& grid);

class ColumnMatcher {
public:
    explicit ColumnMatcher(std::shared_ptr<Device> device) : device_(std::move(device)) {}
    void prepare(const MatchGeometry& g, const RasterGrid& grid);
    void spatial(VkCommandBuffer commands, VkDeviceAddress plane, const MatchGeometry& g, const RasterGrid& grid,
                 int ref_begin, int ref_count, VkDeviceAddress matches, VkDeviceAddress counts);

private:
    bool use_pair2(const MatchGeometry& g, int radius, int ps_num) const;
    const Pipeline& pipeline(int block, int group, int step);
    std::shared_ptr<Device> device_;
    std::mutex mutex_;
    std::map<std::string, Pipeline> pipelines_;
};

// Square matching for BM3D's block = R * step shapes. The tile-distance
// arithmetic differs from the lane kernels in the last bits, so near ties may
// resolve differently. spatial() declines a shape that admission rejects and
// leaves it to Matcher's existing path.
bool spatial_match_square_shape(const MatchGeometry& g, const RasterGrid& grid);
bool spatial_match_square_takes(const MatchGeometry& g, const RasterGrid& grid);

class SquareMatcher {
public:
    explicit SquareMatcher(std::shared_ptr<Device> device) : device_(std::move(device)) {}
    void prepare(const MatchGeometry& g, const RasterGrid& grid, bool temporal = false);
    void spatial(VkCommandBuffer commands, VkDeviceAddress plane, const MatchGeometry& g, const RasterGrid& grid,
                 int ref_begin, int ref_count, VkDeviceAddress matches, VkDeviceAddress counts, int frame = -1);
    void temporal(VkCommandBuffer commands, VkDeviceAddress frames, int t0, const MatchGeometry& g,
                  const RasterGrid& grid, int ref_begin, int ref_count, VkDeviceAddress matches,
                  VkDeviceAddress counts);

private:
    bool use_pair2(const MatchGeometry& g, int radius, int ps_num) const;
    const Pipeline& pipeline(int q, int r, int group, bool temporal = false);
    std::shared_ptr<Device> device_;
    std::mutex mutex_;
    std::map<std::string, Pipeline> pipelines_;
};

}  // namespace nss_vk
