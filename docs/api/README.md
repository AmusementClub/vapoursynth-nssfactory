# nss.* API Guide

`libnss` is the CPU plugin (namespace `nss`). Each page documents one filter:
its signature, the parameters (the ones you usually touch first), the paper
and where this implementation departs from it, the defaults, cost and
pitfalls. [CUDA](cuda/README.md) provides all eleven denoisers.
The [Vulkan preview](vk/README.md) provides BM3D, NLM, PNLM, WNNM and
MCWNNM. Both use the CPU plugin for VAggregate.

## Choosing a filter

What each filter costs: frames per second at 1920x1080 YUV420 (MCWNNM: RGB)
with noise of sigma 3, on a Ryzen 9 5950X (16 cores, VapourSynth's default
threads). **Default** is the filter's default arguments, **heavy** the slower
arguments nearer its paper (see
[Closer to the papers](cuda/README.md#closer-to-the-papers)). Take them as
cost tiers: they scale with the pixel count and the cores. The GPU plugins
are far faster: [CUDA](cuda/README.md#speed), [Vulkan](vk/README.md#speed).

| Filter | Default | Heavy | Temporal | Good for |
|---|---:|---:|---|---|
| [BM3D](bm3d.md) | 148 | 1.3 | yes | General use; the fastest |
| [WNNM](wnnm.md) | 81 | 0.95 | yes | Texture and edge retention |
| [NLM](nlm.md) | 74 | 12.8 | yes (`d`) | Light noise |
| [LSSC](lssc.md) | 68 | 42 | no | Structured noise, film grain, text |
| [PNLM](pnlm.md) | 47 | 5.7 | yes (`d`) | Light noise; edges and line art; large windows and several frames |
| [NCSR](ncsr.md) | 34 | 1.6 | yes | Sparse-coding quality at moderate cost |
| [MCWNNM](mcwnnm.md) (RGB) | 6.7 | 0.029 | yes | RGB color noise |
| [TWSC](twsc.md) | 6.6 | 0.012 | yes | Real-world noise |
| [DA3D](da3d.md) | 5.0 | — | no | Refining another filter's output |
| [NLH](nlh.md) | 2.3 | — | yes | Real-world noise of unknown level |
| [BM4D](bm4d.md) | 1.5 | — | yes | Still and slowly moving content |

- NLM filters luma only at its defaults; PNLM filters every plane.
- NLH's defaults are its paper's preset already; BM4D and DA3D have no
  heavier settings. DA3D is timed after its guide (`BM3D(final=1)`), which is
  not counted; its cost grows as the noise falls.

[BM4D](bm4d.md) (temporal by construction) treats the clip as a volume of 3D
cubes; it beats temporal BM3D on still and slowly moving content, and is the
slowest. [DA3D](da3d.md) is not a denoiser on its own: it takes the noisy clip
and another filter's output and returns a refined result (see its page for
its gain and cost).

Some argument combinations have faster paths on the GPU plugins: see
[BM3D's optimized search shapes](cuda/bm3d.md#optimized-search-shapes) (also
WNNM and NCSR) and [PNLM against NLM](cuda/pnlm.md#cost).

## Conventions

- **Input** must be constant-format Gray, YUV or RGB. CPU denoisers take
  F32. CUDA and Vulkan take U16, F16 and F32, with the same plane and
  subsampling requirements as their F32 paths.
- **`sigma`**: the noise standard deviation in 8-bit units (0–255), one value
  per plane; a single value applies to all. `sigma=0` passes the plane through
  unchanged (DA3D: passes its guide's plane through). NLH estimates sigma per frame when it is omitted, TWSC with
  `estimate_sigma=1`; the other filters take it as given. It sets the
  filter's strength, which matches the noise's σ only for some filters and
  settings: at the defaults BM3D wants about 4/3 σ, NCSR 1.8 σ, WNNM 2.2 σ,
  MCWNNM 2.5 σ and TWSC 3.4 σ, PNLM σ itself, and NLM `h` about 0.6 to
  0.8 σ (the models
  are the same on both backends; see
  [Sigma at the default settings](cuda/README.md#sigma-at-the-default-settings)).
- **`rclip` / `ref`**: an optional clip of the same format and size that guides
  the matching; denoising still applies to `clip`.
- **`bm_range` and `search_window`**: `search_window = 2 * bm_range + 1`.
  TWSC and NLH accept either (not both); the others take `bm_range`.
- **`memory_limit_mb`**: caps the filter's working memory; without it there is
  no cap. Exceeding it is an error, never a silent change of output.
- **Frame properties**: NLH and TWSC stamp per-frame `_NSS*` properties (the
  resolved shapes, sigma, model version, solver statistics), DA3D its patch
  counts; the other filters stamp none.
- **Threads**: VapourSynth runs frames in parallel; each frame is computed on
  one thread.

## Sample formats

Every filter provided by `nss_cuda` or `nss_vk` accepts 16-bit unsigned
integer (U16), IEEE binary16 (F16), or 32-bit float (F32) clips. A 10-bit
sample stored in a 16-bit container still counts as 10-bit and is rejected.
Use matching format, geometry, frame count and residency for `clip` and
`ref` or `rclip`. All existing requirements on active planes still apply.

For example, with a YUV420P16 or YUV420PH input named `src`, these calls preserve its format.

```python
out = core.nss_cuda.WNNM(src, sigma=[0, 3, 3], radius=1)
gpu = core.std.GPUUpload(src)
filtered = core.nss_vk.BM3D(gpu, sigma=4, final=1)
fat = core.nss_vk.WNNM(src, sigma=5, radius=1, temporal_mode="legacy")
finished = core.nss.VAggregate(fat, src, radius=1)
```

A filter unpacks 16-bit samples before processing. Its numerical
pipeline keeps the existing F32 working format through matching, estimation
and aggregation. The final frame uses the original sample type. Skipped
planes come from the original clip (the guide for DA3D). For multiple
filters in sequence, F32 inputs avoid repeated quantization. F16 samples
already represent normalized floating-point values.

U16 uses `sample = (code - offset) / scale`. On output the filter multiplies
by the scale, adds the offset, rounds ties to even, and clamps to the
unsigned 16-bit container. The integer conversion preserves headroom and
footroom. Sigma stays in 8-bit units.

| Plane | Full offset | Full scale | Limited offset | Limited scale |
|---|---:|---:|---:|---:|
| Gray, Y, R, G, B | 0 | 65535 | 4096 | 56064 |
| U, V | 32768 | 65535 | 32768 | 57344 |

The per-frame `_Range` property takes precedence (1 full, 0 limited).
The older `_ColorRange` has the opposite polarity. Untagged YUV defaults
to limited range and untagged Gray or RGB defaults to full range.

With GPU-resident clips, each CUDA and Vulkan denoiser reads 16-bit
samples directly into its F32 working buffers and packs the finished output
on the device. A skipped plane can still participate in joint matching.
Its output retains the original samples. Rolling filters keep F32 sums and
weights until normalization.

For spatial and rolling output from host frames, both GPU backends transfer
U16 and F16 samples in their original storage format. Conversion happens on
the device. Host input still produces host output. On vapoursynth-classic,
eligible planes can use direct DMA via VSFrameMemory. Other planes use
staging. No frame allocator or explicit upload node is required.

Legacy temporal output keeps the F32 intermediate for VAggregate. This
path and the CUDA R80 GPU download fallback use conversion nodes. The
denoiser's `memory_limit_mb` and resource properties describe its working
buffers. Packed transfers can change staging and device memory usage.
A half-sized input does not halve the solver workspace.

## Temporal output

With `radius > 0` a filter also uses the `radius` frames on each side
(BM3D, WNNM, MCWNNM, NCSR, TWSC, NLH). `temporal_mode` chooses what it
returns:

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `temporal_mode` | `"legacy"` | legacy / rolling | `"legacy"` returns the weighted intermediate (numerator and denominator slices in a taller frame) for `VAggregate`; `"rolling"` returns finished frames. |
| `rolling_chunk` | 4 | [1, 64] | Frames computed together in rolling mode. |
| `rolling_cache_chunks`, `rolling_cache_limit` | 1 | [1, 64] | Finished chunks kept for later frame requests in rolling mode. Give one of the two. |

```python
fat = core.nss.WNNM(clip, sigma=5, radius=1)                            # intermediate
out = core.nss.VAggregate(fat, clip, radius=1)                          # finished frames
out = core.nss.WNNM(clip, sigma=5, radius=1, temporal_mode="rolling")   # the same in one call
```

On the CPU only BM3D computes rolling chunks itself. For WNNM, MCWNNM, NCSR,
TWSC and NLH, `"rolling"` is the intermediate reduced by `VAggregate` inside
the call: same result, same cost and memory as the two calls above, and
`rolling_chunk` and the cache arguments are checked but change nothing.

NLM is temporal through its own `d` argument and always returns finished
frames; BM4D is temporal by construction (no `radius`) and returns finished
frames; LSSC has no temporal mode. The GPU plugin returns finished frames by
default and rolls every temporal filter on the device.

### VAggregate

```python
core.nss.VAggregate(clip clip, clip src[, int radius = 0, int[] planes,
                    int allow_legacy = 0, int memory_limit_mb])
```

| Parameter | Default | Meaning |
|---|---|---|
| `clip` | required | The intermediate: a filter's output with `radius > 0` in legacy mode, from either plugin. Its height is `src`'s x (2 x radius + 1) x 2. |
| `src` | required | The clip the intermediate was computed from; it gives the output format and the planes that are not aggregated. |
| `radius` | 0 | The radius the intermediate was made with (checked against its frame properties). |
| `planes` | all | Planes to aggregate; the others are copied from `src`. |
| `allow_legacy` | 0 | 1 also accepts an intermediate without identity properties (old builds). |
| `memory_limit_mb` | none | Caps the working memory. |

A legacy intermediate always stores F32 numerators and denominators.
`VAggregate` accepts an original U16, F16 or F32 `src`, reduces the slices
in F32, and returns the format of `src`. Supply the original clip with its
range metadata intact. The CPU denoisers themselves still require F32.

The intermediate records its model, model version, radius and layout as
frame properties; one made by a different model version is rejected and must
be regenerated.
