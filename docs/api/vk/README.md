# nss_vk.* Reference (preview)

`libnss_vk` (namespace `nss_vk`) runs filters of the CPU plugin on Vulkan
GPUs. It is a **preview**: five filters are ported so far, [BM3D](bm3d.md),
[NLM](nlm.md), [PNLM](pnlm.md), [WNNM](wnnm.md) and [MCWNNM](mcwnnm.md), and it has been validated
on NVIDIA GPUs only (AMD and Intel GPUs are untested). The arguments, defaults and models are the CPU plugin's;
the output agrees with it to the CUDA plugin's 60 dB PSNR gate or better (not
bit for bit) and is identical from run to run on a given GPU, driver and
build. On VapourSynth R80 and later it also processes frames that are already
on the GPU ([GPU frames](#gpu-frames-vapoursynth-r80)), so a chain of GPU
filters keeps its frames in video memory.

All filters here accept [U16, F16 and F32](../README.md#sample-formats).
Finished output retains the input format. Legacy temporal output stays
F32 for `core.nss.VAggregate`. Existing performance and quality figures
refer to F32 unless otherwise indicated.

## Speed

What each filter costs: frames per second at 1920x1080 YUV420 (MCWNNM: RGB)
with noise of sigma 3, on an RTX 5080, with the frames already on the GPU
(VapourSynth R81 [GPU frames](#gpu-frames-vapoursynth-r80)), so copies to and
from host memory are not counted. **Default** is the filter's default arguments, **heavy** the
slower arguments nearer its paper (as in
[`nss_cuda`'s table](../cuda/README.md#speed)). Take them as cost tiers: they
scale with the pixel count and differ between GPUs.

| Filter | Default | Heavy |
|---|---:|---:|
| [BM3D](bm3d.md) | 1440 | 24 |
| [NLM](nlm.md) | 820 | 135 |
| [PNLM](pnlm.md) | 1170 | 216 |
| [WNNM](wnnm.md) | 1340 | 13 |
| [MCWNNM](mcwnnm.md) (RGB) | 310 | 0.85 |

- NLM filters luma only at its defaults; PNLM and WNNM filter every plane.
- WNNM runs at about 0.95 times `nss_cuda`'s speed at its defaults and 0.65
  times at its heavy arguments (groups of 32), measured in the same runs;
  MCWNNM about 1.2 and 1.05 times.
- MCWNNM takes RGB only.

## Performance notes

- **Frames.** CPU frames are uploaded through resizable BAR memory (or
  staging) and downloaded through host memory; that is also the path on R78
  and older. On vapoursynth-classic,
  [direct transfers](#direct-transfers-with-vapoursynth-classic) skip the host
  staging copies. On R80+, [GPU frames](#gpu-frames-vapoursynth-r80) let a
  chain of GPU filters keep its frames in video memory: the fastest way to run
  BM3D and PNLM, which are otherwise bound by their transfers.
- A single filter between `std.GPUUpload` and `std.GPUDownload` runs at about
  the speed of its CPU-frame path: the upload and download cost what the
  filter's own transfers did. The gain of GPU frames is in chains
  ([below](#when-gpu-frames-pay)).
- **Search shapes.** BM3D's block matching has faster dedicated paths for some
  shapes, the defaults among them; see
  [BM3D's matching notes](bm3d.md#notes). For large NLM windows or several
  frames, consider [PNLM](pnlm.md).

## Functions

| Function | GPU page | CPU page (algorithm, paper) |
|---|---|---|
| `core.nss_vk.BM3D` | [bm3d.md](bm3d.md) | [bm3d.md](../bm3d.md) |
| `core.nss_vk.NLM` | [nlm.md](nlm.md) | [nlm.md](../nlm.md) |
| `core.nss_vk.PNLM` | [pnlm.md](pnlm.md) | [pnlm.md](../pnlm.md) |
| `core.nss_vk.WNNM` | [wnnm.md](wnnm.md) | [wnnm.md](../wnnm.md) |
| `core.nss_vk.MCWNNM` | [mcwnnm.md](mcwnnm.md) | [mcwnnm.md](../mcwnnm.md) |

```python
core.nss_vk.Version()                 # version:data
core.nss_vk.Backend([int device_id])  # loader, device, support level, GPU frames
```

The other filters of the CPU plugin are not ported yet.
`VAggregate` is the CPU plugin's alone: `core.nss.VAggregate` reduces the
legacy temporal output of `nss_vk.BM3D`, `nss_vk.WNNM` and `nss_vk.MCWNNM` (also when it is a GPU clip: the core
downloads it).

## Shared by every filter

Each filter takes the arguments of its `nss` counterpart (same names,
defaults, ranges and error messages, under the `nss_vk` name) plus these, as
in [`nss_cuda`](../cuda/README.md#shared-by-every-filter):

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `device_id` | 0 | device index | The Vulkan device of CPU-frame clips, in the loader's order. `core.nss_vk.Backend(device_id)` reports whether it is supported. GPU frames run on VapourSynth's device; there `device_id` may be omitted, or must name that device. |
| `num_streams` | 1 | [1, 16] | Frames (or temporal chunks) in flight at once; each adds its own buffers. Beyond them NLM keeps two more frames in flight and BM3D one (spatial and legacy), as far as `memory_limit_mb` allows. |
| `memory_limit_mb` | none | > 0 | Caps the instance's device memory and the host memory it allocates; the work is batched to fit, the output does not change, and a limit too small for the clip is an error when the filter is created. |

Temporal output (`radius > 0`) works as in `nss_cuda`: `temporal_mode`
`"rolling"` (default, finished frames) or `"legacy"` (the CPU plugin's
intermediate for `VAggregate`), with `rolling_chunk`, `rolling_cache_chunks`
and `rolling_cache_limit` ([temporal output](../cuda/README.md#temporal-output)).

## Device requirements

A device runs `nss_vk` when it has Vulkan 1.3 with:

- buffer device address, timeline semaphores, 64-bit integers in shaders and
  64-bit integer atomics on buffers (the sums are fixed point);
- the Vulkan memory model with device scope (required by Vulkan 1.3);
- subgroup basic, vote, ballot, shuffle and arithmetic operations in compute
  shaders, subgroup size control with full subgroups;
- 32 KiB of shared memory per workgroup.

On a device with less than 48 KiB (AMD's Windows driver and AMDVLK report 32
KiB, as does Intel's Windows driver before Arc B-series), a few shapes take a
smaller path: PNLM's weighting of groups 9 to 16, NLM's larger tiles and
BM3D's matching windows at blocks 12 and 16 use less shared memory there. The
matches are the same; the output stays within the same tolerances, at some
cost in speed for those shapes.

On GPUs that support both 32- and 64-lane subgroups, WNNM and MCWNNM
prefer 32 lanes. On wave64-only GPUs, groups of up to 8 patches use native
8-lane segments for the Gram rows. Groups of 9 to 32 patches keep the
emulated path for their 32-thread block solvers.

`core.nss_vk.Backend(device_id)` reports it:

| Key | Meaning |
|---|---|
| `support` | `native`: the device supports subgroups of at least 32 lanes. `emulated`: the widest subgroup is below 32; kernels with more lanes per reference run on an emulated warp (same results, slower). `unsupported`: `missing` lists what the device lacks. |
| `name`, `driver_name`, `driver_info`, `api_version` | The device and its driver. |
| `optional` | Optional features present: `external_memory_host` (direct transfers), `transfer_queue` (copies beside the kernels), `host_visible_device_memory` (resizable BAR uploads). |
| `probe_ok`, `probe_ms` | A kernel run at load. |
| `gpu_frames` | Whether GPU frames are processed on this core: `yes (R81)`, or why not (see below). |

- **Vendors.** Validated on NVIDIA (RTX 5080, driver 595.91.07, Linux); the
  32 KiB paths are checked there with the device's shared memory capped to 32
  KiB (`NSS_VK_SHARED_LIMIT_KIB=32`). AMD and Intel GPUs that meet the list
  should run, but are untested, as are Windows drivers at run time. Mesa's
  software device (lavapipe, 32 KiB) runs it `emulated`, very slowly.
- **No loader needed to load.** The plugin finds the Vulkan loader when a
  filter is created; without one, `Backend()` says so.
- **Host device lifetime.** CPU-frame filters on a physical device share a
  Vulkan device. Each active core retains a cache reference across filter
  creations. A VS log handler releases that reference when the core removes
  its handlers. The device closes after the last core and filter release it.
  The handler does not collect messages. On hosts that print to stderr only
  when no handler is present, install a log handler to keep receiving messages.
- **Pipeline cache.** Compiled kernels are kept on disk per device and driver
  (`~/.cache/nssfactory/vk`, `%LOCALAPPDATA%\nssfactory\vk` on Windows), so
  only the first filter creation after an update compiles them.
  `NSS_VK_PIPELINE_CACHE` names another directory, or `off`.

## GPU frames (VapourSynth R80+)

On VapourSynth R80 and later (API 4.3), every clip argument of an `nss_vk`
filter is declared `vnode:all`: it takes CPU frames and GPU frames, and its
output is where its input is.

```python
gpu = clip.std.GPUUpload()                                  # once, at the head of the chain
den = core.nss_vk.BM3D(gpu, sigma=3, final=1)               # on the GPU
den = core.nss_vk.NLM(den, d=1, h=2.4)                      # still on the GPU
out = den.std.GPUDownload()                                 # or leave it: output() downloads
```

- **Same output.** A filter gives the same bits on GPU frames as on CPU
  frames (the same kernels and plan; the planes are copied on the device
  instead of uploaded).
- **The device is VapourSynth's.** GPU frames are processed on the core's
  Vulkan device (plugins may not create their own for them); choose it with
  `core.set_vulkan_device(index)` before the first GPU filter.
  `device_id` may be omitted, or must name the same device in nss_vk's order
  (an error otherwise). CPU-frame clips keep running on `device_id`.
- **Residency.** A filter's clips must all be CPU frames or all GPU frames
  (`clip` and `ref` / `rclip`); mixing them is an error naming both (pass one
  through `std.GPUUpload` or `std.GPUDownload`).
- **VRAM.** nss_vk's buffers on the core's device are reported to its VRAM
  budget (`core.max_vram_cache_size`), so VapourSynth makes room for them by
  evicting cached GPU frames; `memory_limit_mb` still caps nss_vk's own
  buffers.
- **Planes left alone** (NLM's `channels="Y"` or `"UV"`, BM3D and PNLM
  planes with `sigma=0`) share the source's GPU planes: no copy.
- **Legacy temporal output** stays on the GPU too; `core.nss.VAggregate`
  (a CPU filter) gets it downloaded by the core.

### Status

`Backend()["gpu_frames"]` says whether GPU frames are processed:

| `gpu_frames` | Meaning |
|---|---|
| `yes (R81)` | GPU frames are processed on the GPU (any core with API 4.3: R80 and later). |
| `no (VapourSynth API R4.2: R80 or later)` | R78, vapoursynth-classic and older: CPU frames only, plain `vnode` arguments. |
| `no (built without VSVulkan4.h)` | Built against headers older than R80. |

### When GPU frames pay

- **Chains on the GPU.** Frames stay in video memory between GPU filters
  (`nss_vk`, the core's GPU filters, other GPU plugins): one upload at the
  head of the chain and one download at the end, instead of one each per
  filter.
- **Not a single filter.** Between `std.GPUUpload` and `std.GPUDownload`
  alone, a filter runs at about its CPU-frame speed: the core's transfers
  replace the filter's own.
- **Kernel-bound filters gain less.** NLM's defaults and BM3D with `final=1`
  are bound by their kernels; for them a chain saves the transfers' CPU and
  bus time rather than adding frames per second.
- **vapoursynth-classic** has no GPU frames; there
  [direct transfers](#direct-transfers-with-vapoursynth-classic) are the fast
  path for CPU frames.

## Direct transfers with vapoursynth-classic

Under [vapoursynth-classic](https://github.com/AmusementClub/vapoursynth-classic)
[R57.A14](https://github.com/AmusementClub/vapoursynth-classic/releases/tag/R57.A14)
or newer, nss_vk imports the frames' memory into the device
(`VK_EXT_external_memory_host`, where the device has it) and its copy queues
read the input planes from and write the output planes into the frames
themselves, as `nss_cuda` does with page-locked memory
([details](../cuda/README.md#direct-transfers-with-vapoursynth-classic)). At
most half the core's frame cache is imported.
`NSS_VK_DIRECT_IO=0` turns it off, `NSS_VK_DIRECT_IO_MAX_MB` sets the cap and
`NSS_VK_DIRECT_IO_STATS` prints counts when a core's last instance is freed.

## Environment

| Variable | Meaning |
|---|---|
| `NSS_VK_PIPELINE_CACHE` | Pipeline cache directory, or `off`. |
| `NSS_VK_DIRECT_IO`, `NSS_VK_DIRECT_IO_MAX_MB`, `NSS_VK_DIRECT_IO_STATS` | Direct transfers with vapoursynth-classic (above). |
| `NSS_VK_WAIT_TIMEOUT_MS` | How long a frame may take on the device before it is an error (default 60000). |
| `NSS_VK_REBAR=0`, `NSS_VK_COPY_QUEUES=0/1/2` | Diagnostics: no resizable BAR uploads; fewer copy queues. |
| `NSS_VK_SHARED_LIMIT_KIB` | Diagnostics: treat the device as having at most this much shared memory per workgroup (for example `32`, the paths of a 32 KiB device). |
| `NSS_VK_TIMES` | `1`: record per-slot timestamps and print aggregate upload/match/filter/aggregate/download/wait/submit statistics when a filter is freed. Disabled by default. |

Times are compared only within each stage queue. Stages with no commands are not
submitted. Each rolling stage starts at the previous stage's last timestamp;
`_NSSVkComputeWallNs` covers the marked compute interval, and the three stage
sums do not exceed it. `_NSSVkSquareNs` and `_NSSVkPredictiveNs` split BM3D's
temporal matcher. `_NSSVkTimingOverflow` counts submissions whose stage detail
was dropped after the query capacity was reached. NLM's fused tile has no
separate match or aggregate stage; its plane path times match as distance/weight
accumulation and aggregate as finish. PNLM's gather is its aggregate stage.
