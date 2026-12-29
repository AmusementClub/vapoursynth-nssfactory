#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""nss_cuda.WNNM vs nss.WNNM on small random clips across block and group
sizes (every group kernel capacity), residual centering, adaptive
aggregation, rclip and the temporal radius (legacy + nss.VAggregate and the
rolling mode, including clip boundary frames). Each case must reach the WNNM
tolerance (tests/data/cuda_tolerances_v1.json) and be run-to-run identical.
Exits 77 without VapourSynth or a CUDA device.

usage: test_cuda_wnnm_live.py --cpu PATH --cuda PATH [--quick]
"""
import argparse
import json
import sys
from pathlib import Path

try:
    import numpy as np
    import vapoursynth as vs
except ImportError as error:
    print(f"cuda wnnm live SKIP: {error}")
    raise SystemExit(77)

REPO = Path(__file__).resolve().parents[2]


def make_clip(core, fmt, width, height, seed, length=4):
    rng = np.random.default_rng(seed)
    blank = core.std.BlankClip(width=width, height=height, format=fmt, length=length)
    frames = []
    for t in range(length):
        planes = []
        for p in range(blank.format.num_planes):
            w = width >> (blank.format.subsampling_w if p else 0)
            h = height >> (blank.format.subsampling_h if p else 0)
            y, x = np.mgrid[:h, :w]
            clean = 0.5 + 0.2 * np.sin((x + 2 * t) / (5 + p)) * np.cos((y + t) / 7)
            if blank.format.color_family == vs.YUV and p:
                clean = clean - 0.5
            planes.append((clean + rng.normal(0, 5 / 255, clean.shape)).astype(np.float32))
        frames.append(planes)

    def fill(n, f):
        out = f.copy()
        for p, plane in enumerate(frames[n]):
            np.asarray(out[p])[:] = plane
        return out
    return core.std.ModifyFrame(blank, blank, fill)


def frame_planes(node, n):
    f = node.get_frame(n)
    return [np.array(f[p], dtype=np.float64) for p in range(f.format.num_planes)]


def psnr(a, b):
    mse = sum(float(np.sum((x - y) ** 2)) for x, y in zip(a, b)) / sum(x.size for x in a)
    return float("inf") if mse == 0 else 10 * np.log10(1 / mse)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", required=True)
    parser.add_argument("--cuda", required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    core = vs.core
    core.num_threads = 4
    core.std.LoadPlugin(path=str(Path(args.cpu).resolve()))
    core.std.LoadPlugin(path=str(Path(args.cuda).resolve()))
    if core.nss_cuda.Backend()["device_count"] == 0:
        print("cuda wnnm live SKIP: no CUDA device")
        return 77
    floor = json.loads((REPO / "tests" / "data" / "cuda_tolerances_v1.json").read_text())["filters"]["WNNM"]["min_psnr"]

    gray = make_clip(core, vs.GRAYS, 53, 47, 1)
    yuv420 = make_clip(core, vs.YUV420PS, 56, 48, 2)
    rgb = make_clip(core, vs.RGBS, 41, 37, 4)
    guide = make_clip(core, vs.GRAYS, 53, 47, 9)
    small = dict(bm_range=5)
    cases = [
        ("gray default", gray, dict(sigma=5, **small)),
        ("gray residual", gray, dict(sigma=5, residual=True, **small)),
        ("gray non-adaptive", gray, dict(sigma=5, adaptive_aggregation=False, **small)),
        ("gray g1", gray, dict(sigma=5, group_size=1, ps_num=1, **small)),
        ("gray g3 b4", gray, dict(sigma=5, group_size=3, block_size=4, block_step=4, **small)),
        ("gray g16 step4", gray, dict(sigma=8, group_size=16, block_step=4, **small)),
        ("gray g16 residual", gray, dict(sigma=8, group_size=16, block_step=4, residual=True, **small)),
        ("gray g32 b6", gray, dict(sigma=8, group_size=32, block_size=6, block_step=3, **small)),
        ("gray g24 step6", gray, dict(sigma=8, group_size=24, block_step=6, **small)),
        ("gray b16 g32", gray, dict(sigma=8, group_size=32, block_size=16, block_step=8, **small)),
        ("gray b2 g32", gray, dict(sigma=8, group_size=32, block_size=2, block_step=2, **small)),
        ("gray rclip", gray, dict(sigma=5, rclip=guide, **small)),
        ("yuv420 per-plane", yuv420, dict(sigma=[5, 0, 3], **small)),
        ("rgb default", rgb, dict(sigma=5, **small)),
        # Groups of up to 8: many groups (more than one chunk of the scratch)
        # and a block wider than the 8 threads of a group.
        ("gray step2", gray, dict(sigma=5, block_step=2, **small)),
        ("gray step2 residual", gray, dict(sigma=5, block_step=2, residual=True, **small)),
        ("gray b16 g8", gray, dict(sigma=8, block_size=16, block_step=8, **small)),
        ("gray b12 g5", gray, dict(sigma=8, block_size=12, group_size=5, block_step=6, **small)),
        # With 53 x 47 pixels, B8/S4 makes 13 x 11 groups. The last
        # Jacobi warp has only one live matrix. A 3 x 3 search also
        # leaves the second tridiagonal leaf completely diagonal.
        ("gray g9 odd batch", gray, dict(sigma=8, group_size=9, block_step=4, **small)),
        ("gray g17 short", gray, dict(sigma=8, group_size=17, block_step=4, bm_range=1)),
        ("gray g18 residual", gray, dict(sigma=8, group_size=18, block_step=4, residual=True, **small)),
        # The 20- and 28-column panel arrays have independent sizes.
        # Exercise both the single and paired tridiagonal leaf schedules,
        # including a partially filled final leaf and a zero-padded suffix.
        ("gray g20 b4", gray, dict(sigma=8, group_size=20, block_size=4, block_step=2, **small)),
        ("gray g25 b12", gray, dict(sigma=8, group_size=25, block_size=12, block_step=4, **small)),
        ("gray g25 paired short", gray, dict(sigma=8, group_size=25, block_size=4, block_step=2, bm_range=1)),
        ("gray g27 b6", gray, dict(sigma=8, group_size=27, block_size=6, block_step=3, **small)),
        ("gray g28 paired", gray, dict(sigma=8, group_size=28, block_size=8, block_step=4,
                                      adaptive_aggregation=False, **small)),
        ("gray g29 paired residual", gray, dict(sigma=8, group_size=29, block_size=4, block_step=2,
                                               residual=True, **small)),
        ("gray g31 paired guide", gray, dict(sigma=8, group_size=31, block_size=8, block_step=4,
                                            residual=True, rclip=guide, **small)),
    ]
    temporal = [
        ("gray r1", gray, dict(sigma=5, radius=1, **small)),
        ("rgb r2 g16", rgb, dict(sigma=5, radius=2, group_size=16, block_step=4, **small)),
    ]
    if args.quick:
        cases = [cases[0], cases[1], cases[5], cases[8]]
        temporal = temporal[:1]
    failures, worst, count = [], float("inf"), 0

    def check(label, clip, cpu, gpu, again):
        nonlocal worst, count
        for n in range(clip.num_frames):  # includes both clip boundaries
            a, b = frame_planes(cpu, n), frame_planes(gpu, n)
            value = psnr(a, b)
            worst = min(worst, value)
            count += 1
            if value < floor:
                failures.append(f"{label} frame {n}: psnr {value:.2f} < {floor}")
            if any(not np.array_equal(x, y) for x, y in zip(b, frame_planes(again, n))):
                failures.append(f"{label} frame {n}: not run-to-run identical")

    for label, clip, kw in cases:
        check(label, clip, core.nss.WNNM(clip, **kw), core.nss_cuda.WNNM(clip, **kw), core.nss_cuda.WNNM(clip, **kw))
    for label, clip, kw in temporal:
        r = kw["radius"]
        check(label, clip, core.nss.VAggregate(core.nss.WNNM(clip, **kw), clip, radius=r),
              core.nss.VAggregate(core.nss_cuda.WNNM(clip, temporal_mode="legacy", **kw), clip, radius=r),
              core.nss.VAggregate(core.nss_cuda.WNNM(clip, temporal_mode="legacy", **kw), clip, radius=r))
        # The default rolling mode.
        check(label + " rolling", clip, core.nss.VAggregate(core.nss.WNNM(clip, **kw), clip, radius=r),
              core.nss_cuda.WNNM(clip, **kw), core.nss_cuda.WNNM(clip, **kw))
    if not args.quick:
        # Compare a one-slot forward gap against a fresh walk in center
        # order. Include the exact 2R cutoff, reverse seeks and the last
        # short chunk. Disable the VS output cache to force each walk.
        src = make_clip(core, vs.GRAYS, 83, 71, 131, length=23)
        for chunk in (1, 3):
            opts = dict(sigma=5, group_size=17, block_step=4, radius=3, rolling_chunk=chunk,
                        rolling_cache_chunks=1, num_streams=1, bm_range=4)
            sequential = core.nss_cuda.WNNM(src, **opts)
            expected = []
            for n in range(src.num_frames):
                with sequential.get_frame(n) as frame:
                    expected.append(np.asarray(frame[0]).tobytes())
            seek = core.nss_cuda.WNNM(src, **opts)
            core.std.SetVideoCache(seek, mode=0)
            for n in (0, 2 * chunk, 3 * chunk + 6, 22, 21, 1, 6, 8, 15, 0):
                with seek.get_frame(n) as frame:
                    if np.asarray(frame[0]).tobytes() != expected[n]:
                        failures.append(f"gap carry chunk {chunk} at {n}: different from sequential")
                count += 1

    # Repeated create/free must not leak device memory or fail.
    for _ in range(2 if args.quick else 20):
        core.nss_cuda.WNNM(gray, sigma=5).get_frame(0)
    for line in failures:
        print("FAIL:", line)
    print(f"cuda wnnm live: {count} frames, worst psnr {worst:.2f} dB, {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
