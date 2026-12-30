// SPDX-License-Identifier: GPL-2.0-only
// nss_vk.NLM (docs/vulkan-plan.md V4). Arguments and errors come from
// parse_nlm with the "nss_vk" prefix; the whole frame (distances, box sums,
// weights, accumulation, normalization) runs on the device, as nss_cuda.NLM.
//
// Two paths, as in nss_cuda. The tile path runs a frame as one dispatch
// (shaders/nlm/tile.comp): the window frames stay on the device in a cache
// shared by the slots, so that a frame is uploaded once however many windows
// it is part of; a slot that reads a frame another slot uploads waits for that
// upload on the device. The plane path (a window, a patch or a memory limit
// the tile path cannot take; shaders/nlm/plane.comp) keeps only the centre
// frame and the current backward/forward pair resident.
//
// On vapoursynth-classic (VSFrameMemory.h) the copy queues read the planes of
// imported frames and write the output into the frame itself (FrameMemory);
// other planes are written into BAR memory or staging by the host, and read
// back through the readback buffer, as before. GPU frames (VapourSynth R80+,
// D29) run on VapourSynth's device: their planes are copied on the device
// where CPU frames are uploaded, and the result into the output frame's planes
// where CPU frames are downloaded (GpuFrames).
#include "vulkan/common/format_filter.hpp"
#include "frontend/format16.hpp"
#include "frontend/nlm_args.hpp"
#include "frontend/ownership.hpp"
#include "frontend/temporal.hpp"
#include "frontend/validate.hpp"
#include "gpuhost/nlm_schedule.hpp"
#include "vulkan/common/window_cache.hpp"
#include "vulkan/runtime/context.hpp"
#include "vulkan/runtime/frame_memory.hpp"
#include "vulkan/runtime/gpu_frames.hpp"
#include "vulkan/runtime/host16.hpp"
#include "vulkan/runtime/memory.hpp"
#include "vulkan/runtime/pipeline.hpp"
#include "vulkan/runtime/slot.hpp"
#include "vulkan/runtime/timing.hpp"
#include "vulkan/runtime/vs_api.hpp"

#include <VSHelper4.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace nss_vk {
namespace {

using nss::host_detail::temporal_last;
using nss::host_detail::temporal_slot_frame;

// The shaders' DISTANCE values (nss::ChannelMode Y / UV / YUV / RGB).
enum class Distance : std::uint32_t { Luma, Chroma, Yuv, Rgb };

// Tile path limits, as nss_cuda: the window frames a dispatch takes, the
// tile, the shared memory of nss_cuda's tiles (at most the device's: on a
// 32 KiB device fewer shapes take the tile path, or keep their windows out of
// shared memory), the radii with unrolled sums.
constexpr int kTileFrames = 17;
constexpr int kTileWidth = 32, kTileHeight = 32;
constexpr std::size_t kTileSharedBytes = 48 * 1024;
constexpr int kTileFixedS = 8;
constexpr int kTileWindowMinS = 4;  // below it the windows stay in memory (see the tile path)
// Frames in flight beyond num_streams on the tile path (nss_cuda's stages).
// nss_cuda's two extra stages are host staging around its streams; here every
// frame in flight is a Slot of its own (command buffers, timeline, readback):
// the tile path has num_streams + 2 slots, the plane path num_streams.
constexpr std::size_t kTileExtraSlots = 2;
// Output frames beyond the slots: a request holds an output permit until its
// frame is returned, and gives its slot back before that (holding the slot
// until then cost RGB 1080p d=1 3.5% with three slots), so one request can
// finish while another uses its slot. A memory limit takes it first (one
// permit per slot still works, without the overlap).
constexpr std::size_t kExtraOutputs = 1;

constexpr int map_pitch(int floats) { return (floats + 3) & ~3; }
// Shared floats of a tile: distance map, row sums, weights (nss_cuda tile_floats).
constexpr long long tile_floats(int a, int s, int height) {
    const long long rw = kTileWidth + a, rh = height + a, hp = map_pitch(kTileWidth + a),
                    dp = hp + map_pitch(2 * s);
    return dp * (rh + 2LL * s) + hp * (rh + 2LL * s) + rw * rh;
}
// And of the windows of three frames (the centre and one pair).
constexpr long long window_floats(int a, int s, int channels) {
    return 3LL * channels * (kTileWidth + 4LL * a + 2 * s) * (kTileHeight + 4LL * a + 2 * s);
}

struct PackPush {
    VkDeviceAddress u, v, dst;
    std::uint32_t width, height, pitch_u, pitch_v;
};
static_assert(sizeof(PackPush) == 40);

struct TilePush {
    VkDeviceAddress frames, out;
    std::int32_t width, height, d, a, s;
    float h2_inv_norm, wref;
    std::uint32_t frame_floats, ref_offset;
    std::uint32_t slots[5];
    struct { VkDeviceAddress save, load; } maps[3];
    std::uint32_t full_range;  // bit t: full-range U16 chroma in window slot t
};
static_assert(sizeof(TilePush) == 128, "matches the push block of shaders/nlm/tile.comp");

struct HsumPush {
    VkDeviceAddress frames, hsum;
    std::uint32_t center, neighbor;
    std::int32_t ox, oy, s, width, height;
};
struct AccumulatePush {
    VkDeviceAddress frames, hsum_bwd, hsum_fwd, sums;
    std::uint32_t src_bwd, src_fwd;
    std::int32_t ox, oy, s, width, height;
    float h2_inv_norm;
};
struct ResetPush {
    VkDeviceAddress sums;
    std::uint32_t count;
};
struct FinishPush {
    VkDeviceAddress frames, sums, out;
    std::uint32_t src, count;
    float wref;
};

struct TileSlot {
    Slot slot;
    DownloadPlane packed_out;
    DownloadPlane out;  // nc planes stacked
    TileSlot(const std::shared_ptr<Device>& device, std::size_t row_bytes, int rows,
             const std::shared_ptr<nss::ResourceBudget>& budget, bool gpu)
        : slot(device), out(device, row_bytes, rows, budget, !gpu) {}
    void settle() noexcept { slot.settle(); }
};

// One cache per gap j. Maps saved by n are eligible for n+j only
// (tile.comp weight_save), shared by the slots so that the frame after it
// finds them whichever slot it gets (nss_cuda's WeightCache). Guarded by
// WeightCache::mu.
struct WeightSet {
    Buffer maps;  // (2a + 1)^2 planes
    // The compute stages of the last frames that saved and loaded them.
    std::pair<VkSemaphore, std::uint64_t> written{VK_NULL_HANDLE, 0}, read{VK_NULL_HANDLE, 0};
    int frame = -1;       // the frame that saved them, -1: none
    bool busy = false;    // a request is recording a dispatch that saves or loads them
    bool loaded = false;  // a dispatch loaded them since they were saved
    std::uint64_t used = 0;
};

struct WeightCache {
    std::mutex mu;
    std::vector<std::unique_ptr<WeightSet>> sets;
    std::uint64_t clock = 0;
};

// The sets a frame's dispatch loads and saves, taken under the cache's lock:
// its compute stage waits for the frame that saved what it loads, and for the
// frames that last saved or loaded the set it overwrites. Nothing waits on
// the host, so requests in any order cannot block one another; a frame whose
// predecessor has not submitted yet computes in full.
class WeightLease {
public:
    WeightLease(WeightCache& cache, int n, Slot& slot, int gap) : cache_(cache) {
        if (cache.sets.empty()) return;
        std::lock_guard lock(cache.mu);
        for (auto& w : cache.sets) {
            if (n >= gap && w->frame == n - gap && !w->busy && !w->loaded) load_ = w.get();
        }
        // A set that was loaded or holds nothing before the oldest that still waits for its frame.
        const auto rank = [](const WeightSet* w) { return std::pair(w->frame >= 0 && !w->loaded, w->used); };
        for (auto& w : cache.sets) {
            if (w.get() != load_ && !w->busy && (!save_ || rank(w.get()) < rank(save_))) save_ = w.get();
        }
        const auto wait = [&](const std::pair<VkSemaphore, std::uint64_t>& stage) {
            if (stage.first) slot.wait_for(Slot::Compute, stage.first, stage.second);
        };
        if (load_) {
            load_->busy = true;
            wait(load_->written);
        }
        if (save_) {
            save_->busy = true;
            save_->frame = -1;
            wait(save_->written);
            wait(save_->read);
        }
    }
    WeightLease(const WeightLease&) = delete;
    WeightLease& operator=(const WeightLease&) = delete;
    // Without submitted(), as after an error: the sets are given back holding
    // nothing (a frame that was not submitted wrote nothing).
    ~WeightLease() {
        if (!load_ && !save_) return;
        std::lock_guard lock(cache_.mu);
        if (load_) load_->busy = false;
        if (save_) save_->busy = false;
    }
    VkDeviceAddress load() const noexcept { return load_ ? load_->maps.address() : 0; }
    VkDeviceAddress save() const noexcept { return save_ ? save_->maps.address() : 0; }
    // After the slot submitted frame n: frame n+gap may load the saved
    // set from now on.
    void submitted(int n, const Slot& slot) {
        if (!load_ && !save_) return;
        const auto compute = slot.done(Slot::Compute);
        std::lock_guard lock(cache_.mu);
        if (load_) {
            load_->read = compute;
            load_->loaded = true;
            load_->busy = false;
        }
        if (save_) {
            save_->written = compute;
            save_->frame = n;
            save_->loaded = false;
            save_->used = ++cache_.clock;
            save_->busy = false;
        }
        load_ = save_ = nullptr;
    }

private:
    WeightCache& cache_;
    WeightSet* load_ = nullptr;
    WeightSet* save_ = nullptr;
};

// Plane path: the slot's centre, backward and forward frames (regions 0-2),
// the row sums of the two pairs, the sums and the output.
struct PlaneSlot {
    Slot slot;
    PlaneStore frames, packed_frames;
    Buffer hsum_bwd, hsum_fwd, sums;
    DownloadPlane packed_out;
    DownloadPlane out;
    void settle() noexcept { slot.settle(); }
    PlaneSlot(const std::shared_ptr<Device>& device, std::size_t frame_bytes, int region_count,
              std::size_t plane_bytes, int nc, int rows, const std::shared_ptr<nss::ResourceBudget>& budget, bool gpu)
        : slot(device),
          frames(device, frame_bytes, region_count, budget,
                 gpu ? UploadPlane::Mode::device : UploadPlane::Mode::automatic),
          hsum_bwd(device, plane_bytes, Memory::Device, budget),
          hsum_fwd(device, plane_bytes, Memory::Device, budget),
          sums(device, plane_bytes * static_cast<std::size_t>(2 + nc), Memory::Device, budget),
          out(device, plane_bytes / static_cast<std::size_t>(rows), rows * nc, budget, !gpu) {}
};

struct NlmData : nss::NlmParams {
    nss::NodeRef node, rclip;
    VSVideoInfo vi{};
    std::shared_ptr<nss::ResourceBudget> budget;
    BackendArgs backend;
    std::shared_ptr<Device> device;
    int width = 0, height = 0, nc = 1, first_plane = 0;
    Distance distance = Distance::Luma;
    std::size_t plane_bytes = 0;
    bool tiles = false;
    // Tile path.
    Pipeline tile, pack_uv;
    bool packed_uv = false;
    int tile_height = kTileHeight;
    std::unique_ptr<SlotPool<TileSlot>> tile_pool;
    WindowCache window;
    PlaneStore packed_window;
    WeightCache weights[3];
    // Plane path.
    Pipeline hsum, accumulate, reset, finish;
    std::unique_ptr<SlotPool<PlaneSlot>> pool;
    // Output frames in flight (slots + kExtraOutputs, see Held).
    struct OutputPermit {
        void settle() noexcept {}
    };
    std::unique_ptr<SlotPool<OutputPermit>> outputs;
    TimingStats timing;
    // GPU frames (VapourSynth's device), else null.
    std::unique_ptr<GpuFrames> gpu, host16;
    // Last: destroyed first, so that its imports go before the device can.
    std::unique_ptr<FrameMemory> frame_memory;
};

// Planes per frame: the averaged ones, then (with rclip) the reference ones.
int planes_per_frame(const NlmData& d) { return d.nc * (d.rclip ? 2 : 1); }
std::uint32_t frame_floats(const NlmData& d) {
    return static_cast<std::uint32_t>(d.plane_bytes / sizeof(float)) * static_cast<std::uint32_t>(planes_per_frame(d));
}
std::uint32_t ref_offset(const NlmData& d) {
    return d.rclip ? static_cast<std::uint32_t>(d.plane_bytes / sizeof(float)) * static_cast<std::uint32_t>(d.nc) : 0u;
}

float h2_inv_norm(const NlmData& d) {
    return (255.0f * 255.0f) /
           (3.0f * d.h * d.h * (static_cast<float>(2 * d.s + 1) * static_cast<float>(2 * d.s + 1)));
}

using Frames = std::vector<const VSFrame*>;

// A plane the upload stage copies into a store region: from an imported frame
// (`source`), a GPU frame (`gpu`), else from the store's staging mirror.
struct PlaneUpload {
    int region = 0;
    std::size_t offset = 0;
    HostPlane source;
    const VSFrame* frame = nullptr;  // the imported frame or the GPU frame
    int plane = 0;
    bool gpu = false;
};

// Frame t of the window (averaged planes, then reference planes) into region
// `region` of `store`: the host writes the planes that are not imported, and
// `uploads` gets the copies the upload stage makes. The frames are held until
// the slot's wait.
void write_frame(const NlmData& d, PlaneStore& store, PlaneStore& packed, int region, const Frames& srcf, const Frames& reff, int t,
                 const VSAPI* vsapi, std::vector<PlaneUpload>& uploads) {
    const std::size_t row_bytes = static_cast<std::size_t>(d.width) * sizeof(float);
    const auto write = [&](const VSFrame* frame, int plane, int index) {
        const std::size_t offset = d.plane_bytes * static_cast<std::size_t>(index);
        if (d.gpu) {
            uploads.push_back({region, offset, {}, frame, plane, true});
            return;
        }
        if (d.host16) {
            const auto host = stage_host16(packed, *d.frame_memory, frame, plane, region, offset, d.width, d.height, vsapi);
            uploads.push_back({region, offset, host, frame, plane, false});
            return;
        }
        const std::uint8_t* data = vsapi->getReadPtr(frame, plane);
        const std::ptrdiff_t stride = vsapi->getStride(frame, plane);
        if (const HostPlane source = d.frame_memory->pinned(frame, plane, data, stride, row_bytes)) {
            uploads.push_back({region, offset, source, frame});
            return;
        }
        store.write(region, offset, data, stride, row_bytes, d.height, row_bytes);
        if (store.needs_copy()) uploads.push_back({region, offset, {}});
    };
    for (int c = 0; c < d.nc; ++c) {
        write(srcf[t], d.first_plane + c, c);
        if (d.rclip) write(reff[t], d.first_plane + c, d.nc + c);
    }
}

// The copies of the upload stage; the slot keeps the imported frames until they are done.
void record_uploads(const NlmData& d, const PlaneStore& store, const PlaneStore& packed, const std::vector<PlaneUpload>& uploads, Slot& slot,
                    const VSAPI* vsapi, FrameTimer& timer) {
    timer.upload_begin();
    VkCommandBuffer commands = slot.commands(Slot::Upload);
    const std::size_t row_bytes = static_cast<std::size_t>(d.width) * sizeof(float);
    for (const PlaneUpload& u : uploads) {
        if (d.packed_uv) {
            if (u.offset != 0) continue;  // one dispatch consumes both planes
            const auto a = d.gpu->plane(u.frame, d.first_plane);
            const auto b = d.gpu->plane(u.frame, d.first_plane + 1);
            slot.retain(u.frame, vsapi);
            const auto pitch = [&](const GpuFrames::Plane& p) {
                if (p.ready) slot.wait_for(Slot::Upload, p.ready, p.ready_value);
                if (p.pitch % 4 || p.pitch / 4 < (d.width + 1u) / 2 || p.pitch / 4 > UINT32_MAX / d.height)
                    throw std::invalid_argument("nss_vk.NLM: unsupported packed UV stride");
                return static_cast<std::uint32_t>(p.pitch / 4);
            };
            const PackPush push{a.address, b.address, store.address() + store.region_bytes() * u.region,
                                static_cast<std::uint32_t>(d.width), static_cast<std::uint32_t>(d.height),
                                pitch(a), pitch(b)};
            d.pack_uv.dispatch(commands, &push, (d.width + 63) / 64, (d.height + 3) / 4);
        } else if (d.host16) {
            record_host16(*d.host16, packed, store, u.source, u.frame, u.plane, u.region, u.offset,
                          d.width, d.height, slot, vsapi);
        } else if (u.gpu) {
            const VkDeviceSize at = store.region_bytes() * static_cast<std::size_t>(u.region) + u.offset;
            d.gpu->read(slot, Slot::Upload, u.frame, u.plane, store.buffer(), store.address(), at, row_bytes, d.height);
        } else if (u.source) {
            slot.retain(u.frame, vsapi);
            store.record_upload(commands, u.region, u.offset, d.plane_bytes, u.source.buffer, u.source.offset);
        } else {
            store.record_upload(commands, u.region, u.offset, d.plane_bytes);
        }
    }
}

// The output planes the download stage copies into the frame itself (empty:
// through the readback buffer). Takes the write pointers.
using DirectOut = std::array<HostPlane, 3>;
DirectOut direct_out(const NlmData& d, VSFrame* dst, const VSAPI* vsapi) {
    const std::size_t row_bytes = d.host16 ? host16_pitch(d.width) : static_cast<std::size_t>(d.width) * sizeof(float);
    DirectOut direct{};
    if (d.gpu) return direct;  // record_result writes GPU frames
    for (int c = 0; c < d.nc; ++c) {
        const int plane = d.first_plane + c;
        direct[c] = d.frame_memory->pinned(dst, plane, vsapi->getWritePtr(dst, plane), vsapi->getStride(dst, plane),
                                           row_bytes);
    }
    return direct;
}

// The download stage's copies; the slot keeps the output frame until they are done when they write it.
void record_result(const NlmData& d, const DownloadPlane& out, const DownloadPlane& packed, const DirectOut& direct, VSFrame* dst, Slot& slot,
                   const VSAPI* vsapi) {
    if (d.gpu) {
        const std::size_t row_bytes = static_cast<std::size_t>(d.width) * sizeof(float);
        for (int c = 0; c < d.nc; ++c) {
            d.gpu->write(slot, Slot::Download, out.buffer(), out.address(),
                         out.pitch() * static_cast<std::size_t>(c * d.height), dst, d.first_plane + c, row_bytes,
                         d.height);
        }
        return;
    }
    if (d.host16) {
        compute_barrier(slot.device(), slot.commands(Slot::Compute));
        for (int c = 0; c < d.nc; ++c)
            d.host16->record16(slot.commands(Slot::Compute), dst, d.first_plane + c, true,
                              out.address() + out.pitch() * c * d.height, out.pitch(),
                              packed.address() + packed.pitch() * c * d.height, packed.pitch(),
                              static_cast<std::size_t>(d.width) * sizeof(float), d.height);
    }
    const auto& target = d.host16 ? packed : out;
    VkCommandBuffer commands = slot.commands(Slot::Download);
    if (std::any_of(direct.begin(), direct.end(), [](const HostPlane& p) { return static_cast<bool>(p); })) {
        slot.retain(dst, vsapi);
    }
    for (int c = 0; c < d.nc; ++c) target.record_download(commands, c * d.height, d.height, direct[c].buffer, direct[c].offset);
    target.record_host_barrier(commands);
}

// After the submission: a GPU frame's planes have the slot as their producer.
void publish_result(const NlmData& d, const Slot& slot, const VSFrame* dst) {
    if (!d.gpu) return;
    for (int c = 0; c < d.nc; ++c) d.gpu->publish(slot, dst, d.first_plane + c);
}

// After the slot's wait: the planes the copies did not write.
void read_result(const NlmData& d, const DownloadPlane& out, const DownloadPlane& packed, const DirectOut& direct, VSFrame* dst, const VSAPI* vsapi) {
    if (d.gpu) return;
    const std::size_t row_bytes = static_cast<std::size_t>(d.width) * (d.host16 ? 2 : sizeof(float));
    for (int c = 0; c < d.nc; ++c) {
        if (direct[c]) continue;
        const int plane = d.first_plane + c;
        (d.host16 ? packed : out).read(vsapi->getWritePtr(dst, plane), vsapi->getStride(dst, plane), row_bytes, c * d.height, d.height);
    }
}

// The output frame is made once the request holds its slot and an output
// permit (make_output). The permit is held until getFrame() has handed the
// frame back (FrameScope::keep uncharges it), so that output frames, and their
// charges, stay within what the memory plan counts however many VapourSynth
// threads ask; the slot goes back when its work is done. The permit is taken
// after the slot: a request holding a slot waits only for permits of requests
// that are handing their frame back.
using MakeOutput = std::function<VSFrame*()>;
struct Held {
    std::optional<SlotPool<NlmData::OutputPermit>::Lease> output;
};

void plane_frame(NlmData& d, const Frames& srcf, const Frames& reff, const MakeOutput& make_output,
                 Held& held, const VSAPI* vsapi) {
    auto lease = d.pool->acquire();
    held.output.emplace(d.outputs->acquire());
    VSFrame* dst = make_output();
    const DirectOut direct = direct_out(d, dst, vsapi);
    PlaneSlot& p = *lease;
    Slot& slot = p.slot;
    FrameTimer timer(slot);
    const int w = d.width, h = d.height;
    const std::uint32_t count = static_cast<std::uint32_t>(w) * static_cast<std::uint32_t>(h);
    const std::uint32_t ff = frame_floats(d), ro = ref_offset(d);
    const std::uint32_t center = 0, bwd = ff, fwd = 2 * ff;
    const float h2 = h2_inv_norm(d);
    const int span = 2 * d.a + 1;
    const VkDeviceAddress frames = p.frames.address();
    auto upload = [&](int region, int t) {
        std::vector<PlaneUpload> uploads;
        write_frame(d, p.frames, p.packed_frames, region, srcf, reff, t, vsapi, uploads);
        if (!uploads.empty()) record_uploads(d, p.frames, p.packed_frames, uploads, slot, vsapi, timer);
    };
    upload(0, d.d);
    timer.compute_begin();
    {
        const ResetPush push{p.sums.address(), count};
        d.reset.dispatch(slot.commands(Slot::Compute), &push, (count + 255) / 256);
        compute_barrier(slot.device(), slot.commands(Slot::Compute));
    }
    for (int i = -d.d; i <= 0; ++i) {
        timer.compute_begin();
        // The pair's regions are reused: the previous pair has finished (wait below).
        if (i < 0) {
            upload(1, d.d + i);
            upload(2, d.d - i);
        }
        const std::uint32_t bwd_frame = i < 0 ? bwd : center, fwd_frame = i < 0 ? fwd : center;
        VkCommandBuffer commands = slot.commands(Slot::Compute);
        for (int oy = -d.a; oy <= d.a; ++oy) {
            for (int ox = -d.a; ox <= d.a; ++ox) {
                if (static_cast<std::int64_t>(i) * span * span + static_cast<std::int64_t>(oy) * span + ox >= 0) continue;
                const HsumPush first{frames, p.hsum_bwd.address(), center + ro, bwd_frame + ro, ox, oy, d.s, w, h};
                d.hsum.dispatch(commands, &first, (w + 31) / 32, (h + 7) / 8);
                if (i < 0) {
                    const HsumPush second{frames, p.hsum_fwd.address(), fwd_frame + ro, center + ro, ox, oy, d.s, w, h};
                    d.hsum.dispatch(commands, &second, (w + 31) / 32, (h + 7) / 8);
                }
                compute_barrier(slot.device(), commands);
                const AccumulatePush push{frames,    p.hsum_bwd.address(), i < 0 ? p.hsum_fwd.address() : p.hsum_bwd.address(),
                                          p.sums.address(), bwd_frame,     fwd_frame,
                                          ox,        oy,                   d.s,
                                          w,         h,                    h2};
                d.accumulate.dispatch(commands, &push, (w + 31) / 32, (h + 7) / 8);
                compute_barrier(slot.device(), commands);
            }
        }
        if (i == 0) {
            timer.match_end();
            const FinishPush push{frames, p.sums.address(), p.out.address(), center, count, d.wref};
            d.finish.dispatch(commands, &push, (count + 255) / 256);
            timer.aggregate_end();
            timer.next_stage();
            timer.download_begin();
            record_result(d, p.out, p.packed_out, direct, dst, slot, vsapi);
            timer.download_end();
        }
        timer.upload_end();
        slot.submit();
        if (i == 0) publish_result(d, slot, dst);
        timer.wait();
    }
    read_result(d, p.out, p.packed_out, direct, dst, vsapi);
    d.timing.add(timer.values());
}

void tile_frame(NlmData& d, int n, const Frames& srcf, const Frames& reff, const MakeOutput& make_output,
                Held& held, const VSAPI* vsapi) {
    // The pins outlive the lease: returning it settles the slot (waits for
    // submitted work), and only then may other requests reuse the cache
    // frames this frame reads.
    Window window(d.window, n, d.d, d.vi.numFrames);
    PlaneStore& store = d.window.store;
    // The host writes need no slot. Neither does waiting for the frames other
    // requests upload: a request holding a slot there could wait forever for
    // an uploader that waits for a slot (as nss_cuda, which waits before it
    // takes a stream).
    std::vector<PlaneUpload> uploads;
    for (WindowFrame* f : window.uploads()) {
        int t = 0;
        while (&window.slot(t) != f) ++t;
        write_frame(d, store, d.packed_window, f->region, srcf, reff, t, vsapi, uploads);
    }
    // With BAR memory the frames the host wrote are on the device: the
    // requests that share them need not wait for this one's slot and
    // submission. Copies (staging, imported frames) are ready once this
    // request's upload stage is.
    const bool staged = !uploads.empty();
    if (!staged) window.mark_queued(VK_NULL_HANDLE, 0);
    window.wait_queued();
    auto lease = d.tile_pool->acquire();
    held.output.emplace(d.outputs->acquire());
    VSFrame* dst = make_output();
    const DirectOut direct = direct_out(d, dst, vsapi);
    Slot& slot = lease->slot;
    FrameTimer timer(slot);
    if (staged) {
        for (const auto& [semaphore, value] : window.previous_uses()) slot.wait_for(Slot::Upload, semaphore, value);
        record_uploads(d, store, d.packed_window, uploads, slot, vsapi, timer);
    }
    // Frames other requests upload: wait for their upload stages on the device.
    for (WindowFrame* f : window.pinned()) {
        if (!window.uploads(f)) slot.wait_for(Slot::Compute, f->ready, f->ready_value);
    }

    timer.compute_begin();
    TilePush push{};
    push.frames = store.address();
    push.out = lease->out.address();
    push.width = d.width;
    push.height = d.height;
    push.d = d.d;
    push.a = d.a;
    push.s = d.s;
    push.h2_inv_norm = h2_inv_norm(d);
    push.wref = d.wref;
    push.frame_floats = static_cast<std::uint32_t>(store.region_bytes() / sizeof(float));
    push.ref_offset = ref_offset(d);
    for (int t = 0; t < 2 * d.d + 1; ++t) {
        if (d.packed_uv && d.vi.format.sampleType == stInteger) {
            const auto range = nss::frontend::range16(srcf[t], d.first_plane, d.vi.format, vsapi);
            if (range.scale == 65535.f) push.full_range |= 1u << t;
        }
        push.slots[t / 4] |= static_cast<std::uint32_t>(window.slot(t).region) << (8 * (t % 4));
    }
    WeightLease weights[] = {{d.weights[0], n, slot, 1}, {d.weights[1], n, slot, 2}, {d.weights[2], n, slot, 3}};
    for (int i = 0; i < 3; ++i) {
        push.maps[i].save = weights[i].save();
        push.maps[i].load = weights[i].load();
    }
    slot.begin_label(Slot::Compute, "nlm.tile");
    d.tile.dispatch(slot.commands(Slot::Compute), &push, static_cast<std::uint32_t>((d.width + kTileWidth - 1) / kTileWidth),
                    static_cast<std::uint32_t>((d.height + d.tile_height - 1) / d.tile_height));
    slot.end_label(Slot::Compute);
    // The fused tile has no separate match or aggregate stage.
    timer.filter_end();
    timer.download_begin();
    record_result(d, lease->out, lease->packed_out, direct, dst, slot, vsapi);
    timer.download_end();
    timer.upload_end();
    slot.submit();
    publish_result(d, slot, dst);
    for (auto& lease_maps : weights) lease_maps.submitted(n, slot);
    if (staged) {
        const auto uploaded = slot.done(d.host16 ? Slot::Compute : Slot::Upload);
        window.mark_queued(uploaded.first, uploaded.second);
    }
    window.read_by(slot.done(Slot::Compute));
    timer.wait();
    read_result(d, lease->out, lease->packed_out, direct, dst, vsapi);
    d.timing.add(timer.values());
}

const VSFrame* getFrame(int n, int activation, void* instance, void**, VSFrameContext* ctx, VSCore* core,
                        const VSAPI* vsapi) {
    auto* d = static_cast<NlmData*>(instance);
    if (activation == arInitial) {
        for (int i = std::max(0, n - d->d); i <= temporal_last(n, d->d, d->vi.numFrames); ++i) {
            vsapi->requestFrameFilter(i, d->node, ctx);
            if (d->rclip) vsapi->requestFrameFilter(i, d->rclip, ctx);
        }
        return nullptr;
    }
    if (activation != arAllFramesReady) return nullptr;
    nss::ResourceScope resource_scope(d->budget);
    nss::FrameScope frames(vsapi);

    const int ntemp = 2 * d->d + 1;
    std::vector<const VSFrame*> srcf(ntemp), reff(ntemp, nullptr);
    for (int t = 0; t < ntemp; ++t) {
        const int fn = temporal_slot_frame(n, t, d->d, d->vi.numFrames);
        srcf[t] = frames.getFrameFilter(fn, d->node, ctx);
        if (d->rclip) reff[t] = frames.getFrameFilter(fn, d->rclip, ctx);
    }
    const VSFrame* src_center = srcf[d->d];
    VSFrame* dst = nullptr;
    const MakeOutput make_output = [&]() -> VSFrame* {
        if (d->channels == nss::ChannelMode::Y && d->vi.format.numPlanes > 1) {
            const VSFrame* fr[3]{nullptr, src_center, src_center};
            const int pl[3]{0, 1, 2};
            dst = frames.newVideoFrame2(&d->vi.format, d->vi.width, d->vi.height, fr, pl, src_center, core);
        } else if (d->channels == nss::ChannelMode::UV && d->vi.format.numPlanes > 1) {
            const VSFrame* fr[3]{src_center, nullptr, nullptr};
            const int pl[3]{0, 1, 2};
            dst = frames.newVideoFrame2(&d->vi.format, d->vi.width, d->vi.height, fr, pl, src_center, core);
        } else if (d->gpu) {
            dst = d->gpu->new_frame(frames, &d->vi.format, d->vi.width, d->vi.height, src_center, core);
        } else {
            dst = frames.newVideoFrame(&d->vi.format, d->vi.width, d->vi.height, src_center, core);
        }
        return dst;
    };
    Held held;
    if (d->tiles) {
        tile_frame(*d, n, srcf, reff, make_output, held, vsapi);
    } else {
        plane_frame(*d, srcf, reff, make_output, held, vsapi);
    }
    for (int t = 0; t < ntemp; ++t) {
        frames.freeFrame(srcf[t]);
        if (reff[t]) frames.freeFrame(reff[t]);
    }
    return frames.keep(dst);
}

void VS_CC freeFilter(void* instance, VSCore*, const VSAPI*) {
    auto* d = static_cast<NlmData*>(instance);
    if (timing_enabled()) d->timing.print("nss_vk.NLM");
    delete d;
}

std::vector<std::uint32_t> constants(const NlmData& d) {
    return {static_cast<std::uint32_t>(d.distance), static_cast<std::uint32_t>(d.weight),
            static_cast<std::uint32_t>(d.nc)};
}

std::unique_ptr<SlotPool<NlmData::OutputPermit>> output_permits(std::size_t count) {
    std::vector<std::unique_ptr<NlmData::OutputPermit>> permits;
    for (std::size_t i = 0; i < count; ++i) permits.push_back(std::make_unique<NlmData::OutputPermit>());
    return std::make_unique<SlotPool<NlmData::OutputPermit>>(std::move(permits));
}

void VS_CC create(const VSMap* in, VSMap* out, void*, VSCore* core, const VSAPI* vsapi) {
    // Same validation order and text as nss.NLM.
    auto d = std::make_unique<NlmData>();
    d->node = nss::get_node(vsapi, in, "clip", 0, nullptr);
    d->vi = *vsapi->getVideoInfo(d->node);
    const auto working = nss::frontend::working_info(d->vi, core, vsapi);
    static_cast<nss::NlmParams&>(*d) = nss::frontend::parse_nlm(vsapi, in, working, "nss_vk");
    int err = 0;
    d->rclip = nss::get_node(vsapi, in, "rclip", 0, &err);
    if (err) {
        d->rclip = nullptr;
    } else if (!nss::same_video(d->vi, *vsapi->getVideoInfo(d->rclip))) {
        throw std::invalid_argument("nss_vk.NLM: rclip must match clip");
    }
    d->backend = parse_backend_args(vsapi, in, "NLM");
    // GPU clips run on VapourSynth's device (or are downloaded, take_clips).
    const VSVULKANAPI* gpu_api = take_clips("NLM", {{"clip", &d->node}, {"rclip", &d->rclip}}, core, vsapi);
    d->device = gpu_api ? acquire_core_device(d->backend, "NLM", core, vsapi, gpu_api)
                        : acquire_device(d->backend.device_id, "NLM", core, vsapi);
    d->budget = nss::current_budget();
    if (gpu_api) d->gpu = std::make_unique<GpuFrames>(d->device, vsapi, d->vi.format.bitsPerSample == 16);
    else d->frame_memory = std::make_unique<FrameMemory>(d->device, core, vsapi);

    const bool uv = d->channels == nss::ChannelMode::UV;
    d->width = uv ? d->vi.width >> d->vi.format.subSamplingW : d->vi.width;
    d->height = uv ? d->vi.height >> d->vi.format.subSamplingH : d->vi.height;
    d->nc = d->channels == nss::ChannelMode::Y ? 1 : uv ? 2 : 3;
    if (!d->gpu && d->vi.format.bitsPerSample == 16) d->host16 = std::make_unique<GpuFrames>(d->device, vsapi, true);
    d->first_plane = uv ? 1 : 0;
    d->distance = d->channels == nss::ChannelMode::Y     ? Distance::Luma
                  : uv                                   ? Distance::Chroma
                  : d->channels == nss::ChannelMode::YUV ? Distance::Yuv
                                                         : Distance::Rgb;
    d->plane_bytes = static_cast<std::size_t>(d->width) * d->height * sizeof(float);
    const std::size_t row_bytes = static_cast<std::size_t>(d->width) * sizeof(float);
    const std::size_t frame_bytes = d->plane_bytes * static_cast<std::size_t>(planes_per_frame(*d));
    // The plan assumes BAR uploads on a ReBAR device. Should BAR memory run
    // out (other users), PlaneStore falls back to staging, which doubles the
    // cache: under a limit that is reported as memory_limit_mb exceeded.
    const bool staged = !d->gpu && !d->device->rebar();

    const std::size_t limit = d->budget ? d->budget->snapshot().limit : SIZE_MAX;
    std::size_t output_bytes = 0;
    for (int plane = 0; plane < d->vi.format.numPlanes; ++plane) {
        // FrameScope accounts for every output plane, including shared ones.
        const std::size_t bytes = static_cast<std::size_t>(nss::plane_width(d->vi, plane)) * d->vi.format.bytesPerSample;
        const std::size_t row = (bytes + 63) & ~std::size_t{63};
        output_bytes += row * static_cast<std::size_t>(nss::plane_height(d->vi, plane));
    }
    // Tile path: the cache holds a window at least; by default every frame in
    // flight can have its own new frame and one is spare. A limit takes frames
    // in flight first, then the spare cache frames; below a bare window the
    // plane path remains (as nss_cuda).
    const std::size_t streams = static_cast<std::size_t>(d->backend.num_streams);
    const std::size_t window = static_cast<std::size_t>(2 * d->d + 1);
    std::size_t slots = streams + kTileExtraSlots, cached = 0;
    // With d = 1 a frame's forward weight maps are the backward maps of the
    // frame after it: the slots share one set of (2a + 1)^2 maps more than
    // there are streams (WeightCache; 1080p gray: the kernel 1.79 to 1.13 ms,
    // every frame rendered in order reusing, with one or two streams). They
    // are the first thing a limit takes, and without a limit they may use a
    // quarter of the device (nss_cuda).
    const std::size_t span = static_cast<std::size_t>(2 * d->a + 1);
    const std::size_t offsets = span * span;
    std::array<std::size_t, 3> maps_per_set{};
    std::uint32_t partial_gap = 0;
    std::size_t extra_outputs = kExtraOutputs;
    if (d->d == 1 && (streams + 1) * offsets * d->plane_bytes <= d->device->caps().device_local_bytes / 4)
        maps_per_set[0] = offsets;
    auto set_count = [&](std::size_t bank) { return d->d == 1 ? streams + 1 : bank + 2; };
    const bool rgb = d->channels == nss::ChannelMode::RGB;
    const bool common_tile = d->device->caps().vendor_id == 0x10de && !d->rclip &&
                             d->weight == nss::NlmWeight::Welsch && d->a == 2 && d->s == 4 && (uv || rgb || d->nc == 1);
    const bool reuse = common_tile && d->d >= 2 && d->d <= 4;
    const bool spatial = common_tile && d->d == 0;
    const bool half_input = d->gpu && d->vi.format.sampleType == stFloat && d->vi.format.bitsPerSample == 16;
    // RGB shares the compact tile's vertical sums, but keeps all three
    // working planes in float. The two-channel upload is UV only.
    const bool compact = (uv && (reuse || (spatial && half_input))) ||
                         (rgb && common_tile && d->d >= 1 && d->d <= 4);
    // Match the two spatial shader heights. The planar variant needs
    // 3832 shared floats at 26 rows instead of 4516 at 32 rows.
    if (compact) d->tile_height = 28;
    else if (spatial) d->tile_height = 26;
    // U16 uses bit 31 of the frame offset for the per-frame range tag.
    const bool tag_fits = d->plane_bytes / sizeof(float) * (window + slots + 1) < (1ull << 31);
    d->packed_uv = compact && uv && d->gpu && d->vi.format.bitsPerSample == 16 &&
                   (d->vi.format.sampleType == stFloat || tag_fits);
    const std::size_t cache_bytes = d->packed_uv ? d->plane_bytes : frame_bytes;
    auto tile_bytes = [&] {
        std::size_t maps = 0;
        for (std::size_t bank = 0; bank < maps_per_set.size(); ++bank)
            maps += maps_per_set[bank] * set_count(bank);
        return cache_bytes * cached * (d->host16 ? 3 : staged ? 2 : 1) +
               d->plane_bytes * slots * (d->host16 ? 4 : d->gpu ? 1 : 2) * static_cast<std::size_t>(d->nc) +
               (slots + extra_outputs) * output_bytes +
               d->plane_bytes * maps;
    };
    const long long tile_shared =
        static_cast<long long>(std::min<std::size_t>(kTileSharedBytes, d->device->caps().shared_memory));
    const long long shared_maps = tile_floats(d->a, d->s, d->tile_height);
    const long long shared_all = shared_maps + window_floats(d->a, d->s, d->nc);
    d->tiles = 2 * d->d + 1 <= kTileFrames &&
               shared_maps * static_cast<long long>(sizeof(float)) <= tile_shared &&
               d->device->caps().max_workgroup_invocations >= static_cast<std::uint32_t>(kTileWidth * d->tile_height / 2) &&
               // Float offsets into the cache are 32-bit (the plane path's into
               // its three frames are too: fine up to planes of 2^30 / 3 floats).
               cache_bytes / sizeof(float) * (window + slots + 1) < (1ull << 32);
    const long long pair_maps = 2LL * (map_pitch(kTileWidth + 2 * d->s) + kTileWidth) * (d->tile_height + 2 * d->s);
    const long long pair_images = 2LL * (kTileWidth + 2LL * (d->a + d->s)) * (d->tile_height + 2LL * (d->a + d->s));
    const bool luma_tile = d->nc == 1 && d->channels == nss::ChannelMode::Y && d->tile_height == kTileHeight &&
                           std::max(shared_maps, pair_maps) * static_cast<long long>(sizeof(float)) <= tile_shared;
    const bool original_pair = !d->rclip && d->weight == nss::NlmWeight::Welsch &&
                               d->d >= 2 && d->s >= 2 && d->s <= 4;
    const int reach = d->a + d->s;
    // Small spatial patches still favor the original tile. At s=2,3
    // direct loads let several blocks fit where a staged pair fits once.
    const bool direct_pair = (d->s == 2 || d->s == 3) && d->a <= 8;
    const bool spatial_pair = d->s >= 8 || d->s == 5 || (direct_pair && (d->s == 3 || d->a >= 3));
    const bool temporal_pair = d->d >= 2 || d->s >= 5 || d->s == 3 ||
                               (d->s == 2 && d->a >= 3 && d->a <= 8) ||
                               (d->s == 4 && (d->a <= 2 || d->width >= 1280));
    const bool native_pair = d->device->caps().vendor_id == 0x10de && d->s >= 1 && d->s <= 12 &&
                             d->width >= 64 + reach && d->height >= 64 + reach && reach <= 32 &&
                             (d->d == 0 ? spatial_pair : temporal_pair);
    const bool paired = luma_tile && (original_pair || native_pair);
    // The paired kernel already computes both directions in the same
    // pass. Full-frame maps here duplicate the work and dominate memory.
    const bool skip_maps = luma_tile && native_pair;
    if (skip_maps) maps_per_set.fill(0);
    if (d->tiles) {
        cached = window + slots;
        // Keep one save destination beyond the live frames for each gap.
        // Under a user limit RGB can reuse a prefix of the last bank's
        // offsets. Uncached offsets are computed in the original order.
        if (reuse && !skip_maps) {
            const auto base = tile_bytes();
            const auto room = std::min<std::size_t>(limit > base ? limit - base : 0,
                                                     d->device->caps().device_local_bytes / 4);
            auto remaining = room / d->plane_bytes;
            for (int bank = 0; bank < std::min(3, d->d); ++bank) {
                const auto count = set_count(bank);
                const auto maps = std::min(offsets, remaining / count);
                if (!maps) break;
                if (maps < offsets) {
                    if (!rgb || limit == SIZE_MAX) break;
                    partial_gap = static_cast<std::uint32_t>(bank + 1);
                }
                maps_per_set[bank] = maps;
                if (partial_gap) break;
                remaining -= maps * count;
            }
        }
        if (tile_bytes() > limit) extra_outputs = 0;
        if (tile_bytes() > limit) {
            maps_per_set.fill(0);
            partial_gap = 0;
        }
        while (tile_bytes() > limit && slots > streams) cached = window + --slots;
        while (tile_bytes() > limit && cached > window) --cached;
        d->tiles = tile_bytes() <= limit;
    }
    if (!d->tiles) {
        d->packed_uv = false;
        // Resident frames need neither upload staging nor a readback mirror.
        // The working output is F32 even when the VS frame is packed.
        const int regions = d->d > 0 ? 3 : 1;
        extra_outputs = kExtraOutputs;  // whatever the tile path's plan gave up
        const std::size_t need = frame_bytes * regions * (d->host16 ? 3 : staged ? 2 : 1) +
                                 d->plane_bytes * (2 + (2 + d->nc) + (d->host16 ? 4 : d->gpu ? 1 : 2) * d->nc) + output_bytes;
        if (!d->backend.streams_explicit) {
            d->backend.num_streams = static_cast<int>(std::clamp<std::size_t>(limit / need, 1, kDefaultStreams));
        }
        const std::size_t streams_need = need * static_cast<std::size_t>(d->backend.num_streams);
        if (limit / static_cast<std::size_t>(d->backend.num_streams) < need) {
            throw std::invalid_argument("nss_vk.NLM: memory_limit_mb is too small for this clip: each of the " +
                                        std::to_string(d->backend.num_streams) + " stream(s) needs at least " +
                                        std::to_string(1 + ((need - 1) >> 20)) + " MiB");
        }
        if (limit - streams_need < kExtraOutputs * output_bytes) extra_outputs = 0;
    }

    if (d->tiles) {
        d->window.filter = "nss_vk.NLM";
        // The windows in shared memory where they fit, from patch radius 4:
        // below it this tile is slower on Vulkan than reading the windows from
        // memory (RTX 5080, 1080p, d 0 to 2, a 1 to 4: 1.17-1.67x at s 0 to 3;
        // from s 4, 0.83-0.99x, the defaults among them). The generic CUDA tile
        // keeps them in shared memory at every s when they fit.
        const bool pair_stage =
            paired && !d->rclip && !(native_pair && direct_pair) &&
            std::max(shared_maps, pair_maps + pair_images) * static_cast<long long>(sizeof(float)) <= tile_shared;
        // The direct kernel can reuse its two padded maps when the
        // border path also skips full-frame weight maps (paired.glsl).
        const bool direct = skip_maps && !pair_stage;
        const bool linear = direct && nss::gpuhost::nlm_linear_pairs(d->device->caps().sm75, d->s, d->d,
                                                                     !d->rclip && d->weight == nss::NlmWeight::Welsch);
        const bool reuse_rows = direct && !linear && (d->s >= 9 || (d->s == 8 && !d->rclip));
        const int row_pitch = map_pitch(kTileWidth + 2 * d->s) + (d->s == 8 ? 4 : 0);
        // The linear shader uses separate horizontal sums, but both border
        // and interior use the same two maps. No generic tile scratch.
        const long long paired_shared = linear ? pair_maps
                                        : reuse_rows
                                            ? 2LL * row_pitch * (d->tile_height + 2 * d->s)
                                            : std::max(shared_maps, pair_maps + (pair_stage ? pair_images : 0));
        const bool windows = !compact && !spatial && d->s >= kTileWindowMinS &&
                             shared_all * static_cast<long long>(sizeof(float)) <= tile_shared;
        const int fixed = d->s <= kTileFixedS ? d->s : -1;
        const bool uint_uv = d->packed_uv && d->vi.format.sampleType == stInteger;
        const std::string id = linear                    ? "nlm_pairs_s" + std::to_string(d->s) + "_linear"
                               : reuse_rows && d->s == 8 ? "nlm_pairs_s8_rows"
                               : paired  ? "nlm_pairs_s" + std::to_string(d->s) + "_stage" + (pair_stage ? "1" : "0")
                               : spatial ? (compact ? "nlm_spatial_a2_s4_half" : "nlm_spatial_a2_s4")
                               : partial_gap ? "nlm_rgb28_partial"
                               : uint_uv     ? "nlm_uv28_u16"
                               : compact     ? (d->packed_uv ? "nlm_uv28_h1" : "nlm_uv28_h0")
                                             : "nlm_tile_s" + (fixed < 0 ? std::string("x") : std::to_string(fixed)) +
                                               "_i" + (windows ? "1" : "0");
        std::vector<std::uint32_t> spec = constants(*d);
        spec.push_back(static_cast<std::uint32_t>(paired ? paired_shared : windows ? shared_all : shared_maps));
        if (paired) {
            spec.push_back(skip_maps ? 1u : 0u);
            spec.push_back(d->rclip ? 1u : 0u);
        }
        if (partial_gap) {
            spec.push_back(partial_gap);
            spec.push_back(static_cast<std::uint32_t>(maps_per_set[partial_gap - 1]));
        }
        d->tile = Pipeline(d->device, {id, sizeof(TilePush), 0, spec});
        if (d->packed_uv) d->pack_uv = Pipeline(d->device, {"nlm_pack_uv", sizeof(PackPush), 0, {}});
        d->window.store = PlaneStore(d->device, cache_bytes, static_cast<int>(cached), d->budget,
                                     (d->gpu || d->host16) ? UploadPlane::Mode::device : UploadPlane::Mode::automatic);
        if (d->host16) d->packed_window = PlaneStore(d->device, frame_bytes, static_cast<int>(cached), d->budget,
                                                       UploadPlane::Mode::staging);
        for (std::size_t i = 0; i < cached; ++i) {
            auto frame = std::make_unique<WindowFrame>();
            frame->region = static_cast<int>(i);
            d->window.frames.push_back(std::move(frame));
        }
        std::vector<std::unique_ptr<TileSlot>> leases;
        for (std::size_t i = 0; i < slots; ++i) {
            leases.push_back(
                std::make_unique<TileSlot>(d->device, row_bytes, d->height * d->nc, d->budget, d->gpu != nullptr || d->host16 != nullptr));
        }
        if (d->host16) for (auto& lease : leases)
            lease->packed_out = DownloadPlane(d->device, host16_pitch(d->width), d->height * d->nc, d->budget);
        d->tile_pool = std::make_unique<SlotPool<TileSlot>>(std::move(leases));
        d->outputs = output_permits(slots + extra_outputs);
        // The maps only save work: a device without room for them runs without.
        for (std::size_t bank = 0; bank < maps_per_set.size() && maps_per_set[bank]; ++bank) {
            auto& sets = d->weights[bank].sets;
            const auto count = set_count(bank);
            try {
                for (std::size_t w = 0; w < count; ++w) {
                    auto set = std::make_unique<WeightSet>();
                    set->maps = Buffer(d->device, d->plane_bytes * maps_per_set[bank], Memory::Device, d->budget);
                    sets.push_back(std::move(set));
                }
            } catch (const std::exception&) {
                sets.clear();
                break;
            }
        }
    } else {
        const std::vector<std::uint32_t> spec = constants(*d);
        d->hsum = Pipeline(d->device, {"nlm_plane_hsum", sizeof(HsumPush), 0, spec});
        d->accumulate = Pipeline(d->device, {"nlm_plane_accumulate", sizeof(AccumulatePush), 0, spec});
        d->reset = Pipeline(d->device, {"nlm_plane_reset", sizeof(ResetPush), 0, spec});
        d->finish = Pipeline(d->device, {"nlm_plane_finish", sizeof(FinishPush), 0, spec});
        std::vector<std::unique_ptr<PlaneSlot>> leases;
        for (int i = 0; i < d->backend.num_streams; ++i) {
            leases.push_back(std::make_unique<PlaneSlot>(d->device, frame_bytes, d->d > 0 ? 3 : 1, d->plane_bytes,
                                                         d->nc, d->height, d->budget, d->gpu != nullptr || d->host16 != nullptr));
        }
        if (d->host16) for (auto& lease : leases) {
            lease->packed_frames = PlaneStore(d->device, frame_bytes, d->d > 0 ? 3 : 1, d->budget, UploadPlane::Mode::staging);
            lease->packed_out = DownloadPlane(d->device, host16_pitch(d->width), d->height * d->nc, d->budget);
        }
        d->pool = std::make_unique<SlotPool<PlaneSlot>>(std::move(leases));
        d->outputs = output_permits(static_cast<std::size_t>(d->backend.num_streams) + extra_outputs);
    }
    d->device->save_pipeline_cache();

    const auto pattern = d->d == 0 ? rpStrictSpatial : rpGeneral;
    VSFilterDependency deps[2]{{d->node, pattern}, {d->rclip, pattern}};
    NlmData* raw = d.get();
    VSNode* node = vs_api::create_video_filter(vsapi, "NLM", &raw->vi, nss::checked_frame<getFrame>, freeFilter,
                                               fmParallel, raw->gpu != nullptr, deps, d->rclip ? 2 : 1, raw, core);
    if (!node) throw std::runtime_error("nss_vk.NLM: failed to create filter");
    d.release();
    vsapi->mapConsumeNode(out, "clip", node, maAppend);
}

}  // namespace

void register_nlm(VSPlugin* plugin, const VSPLUGINAPI* vspapi, bool gpu_frames) {
    const std::string args = residency_args(signature(nss::frontend::kNlmSignature), gpu_frames);
    vspapi->registerFunction("NLM", args.c_str(), clip_return(gpu_frames), gpu_create<create, nss::frontend::Planes16::Channels>,
                             nullptr, plugin);
}

}  // namespace nss_vk
