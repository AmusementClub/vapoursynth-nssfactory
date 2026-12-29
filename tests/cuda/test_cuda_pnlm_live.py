#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""nss_cuda.PNLM vs nss.PNLM: the device runs the CPU model operation for
operation (include/nss/params/pnlm.hpp), so every frame must have the same
bits, with one stream and with three, frames requested in order and out of
order. Gray, YUV420 with a bypassed plane, RGB; odd and tiny sizes
(clamped grid edges); patches of 4, 6 and 8; short and long lists; groups
of 2 to 32; d of 0 to 3 and 31 at the ends of the clip and inside it. Exits 77
without VapourSynth or a CUDA device.

usage: test_cuda_pnlm_live.py --cpu PATH --cuda PATH
"""
import argparse
import sys

try:
    import numpy as np
    import vapoursynth as vs
except ImportError as error:
    print(f"cuda pnlm live SKIP: {error}")
    raise SystemExit(77)


def make_clip(core, fmt, width, height, seed, sigma, length):
    rng = np.random.default_rng(seed)
    blank = core.std.BlankClip(width=width, height=height, format=fmt, length=length)
    frames = []
    for t in range(length):
        planes = []
        for p in range(blank.format.num_planes):
            w = width >> (blank.format.subsampling_w if p else 0)
            h = height >> (blank.format.subsampling_h if p else 0)
            y, x = np.mgrid[:h, :w]
            clean = 0.45 + 0.25 * (((x + 2 * t) // 11 + y // 9) % 2) + 0.1 * np.sin((x + t) / (5 + p)) * np.cos(y / 7)
            planes.append((clean + rng.normal(0, sigma / 255, clean.shape)).astype(np.float32))
        frames.append(planes)

    def fill(n, f):
        out = f.copy()
        for p, plane in enumerate(frames[n]):
            np.asarray(out[p])[:] = plane
        return out
    return core.std.ModifyFrame(blank, blank, fill)


def bits(frame):
    return [np.array(frame[p], dtype=np.float32).view(np.uint32) for p in range(frame.format.num_planes)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", required=True)
    ap.add_argument("--cuda", required=True)
    args = ap.parse_args()
    core = vs.core
    core.num_threads = 4
    core.std.LoadPlugin(args.cpu)
    core.std.LoadPlugin(args.cuda)
    if core.nss_cuda.Backend()["device_count"] == 0:
        print("cuda pnlm live SKIP: no CUDA device")
        return 77

    clips = [
        (vs.GRAYS, 333, 201, 6.0, None),
        (vs.GRAYS, 256, 128, 2.0, None),
        (vs.YUV420PS, 262, 146, 8.0, [8.0, 0.0, 5.0]),
        (vs.RGBS, 141, 97, 12.0, None),
        (vs.GRAYS, 9, 8, 10.0, None),       # a grid of two references a row, the last clamped
        (vs.GRAYS, 9, 9, 10.0, None),       # both axes clamped at every patch size
        (vs.GRAYS, 8, 23, 10.0, None),      # one reference column at block_size 8
    ]
    settings = [
        dict(),                                            # defaults: block 6, a 2, group 16, d 1
        dict(d=0, block_size=4),
        dict(d=0, block_size=8, a=1, group_size=2),
        dict(d=2, block_size=4, a=4, group_size=8),
        dict(d=1, block_size=6, a=5, group_size=16),       # key path
        dict(d=3, block_size=8, a=7, group_size=32),
        dict(d=0, block_size=6, a=3, group_size=24),
    ]
    failures = 0
    length = 6
    for i, (fmt, w, h, sigma, sig) in enumerate(clips):
        src = make_clip(core, fmt, w, h, 200 + i, sigma, length)
        # Exercise both sides of the 15/31-key transition, including
        # clamped reference rows and requests enqueued in reverse order.
        extra = []
        if fmt == vs.GRAYS and w >= 128:
            # Enter and leave each rectangular lattice. The odd width
            # and height also exercise the shifted passes for B4.
            extra = [dict(block_size=b, group_size=g, a=7, d=1)
                     for b in (4, 6) for g in (16, 17, 20, 21, 24, 25, 28, 29, 32)]
            extra.append(dict(block_size=6, group_size=32, a=11, d=3))
            # Partial displacement batches at both ends of the long list.
            extra.extend([dict(block_size=4, group_size=17, a=4, d=1),
                          dict(block_size=4, group_size=32, a=10, d=2)])
        if fmt == vs.GRAYS and w in (9, 333):
            # Short-list cutoffs and a final partial block of estimates.
            extra.extend(dict(block_size=b, group_size=g, a=a, d=d)
                         for b in (4, 6, 8) for g in (2, 4, 8, 9, 12, 13, 15, 16)
                         for a, d in ((2, 0), (4, 1)))
            # A single participating frame can select a different path.
            extra.extend(dict(block_size=b, group_size=g, a=a, d=d)
                         for b, g in ((4, 8), (6, 12), (8, 16))
                         for a, d in ((1, 1), (2, 1), (3, 0), (4, 0)))
        for kw in settings + extra:
            kw = dict(kw, sigma=sig if sig is not None else sigma)
            cpu = core.nss.PNLM(src, **kw)
            one = core.nss_cuda.PNLM(src, num_streams=1, **kw)
            three = core.nss_cuda.PNLM(src, num_streams=3, **kw)
            futures = [three.get_frame_async(n) for n in reversed(range(length))]
            out_of_order = [f.result() for f in reversed(futures)]
            same = True
            for n in range(length):
                want = bits(cpu.get_frame(n))
                for got in (bits(one.get_frame(n)), bits(out_of_order[n])):
                    same = same and len(got) == len(want) and all(np.array_equal(a, b) for a, b in zip(want, got))
            failures += not same
            print(f"{vs.core.get_video_format(fmt).name} {w}x{h} {kw}: "
                  f"{'same bits' if same else 'DIFFERENT BITS  FAIL'}", flush=True)

    # At t=31 and y>=7168, the packed position can have all eight
    # exponent bits set when held in a float slot. The position must
    # survive as bits, just as at t=0 near the top of the image.
    tall = make_clip(core, vs.GRAYS, 11, 8192, 871, 6.0, 32)
    for b in (4, 6, 8):
        kw = dict(block_size=b, group_size=8 if b == 4 else 16, a=4, d=31, sigma=6.0)
        cpu = core.nss.PNLM(tall, **kw)
        gpu = core.nss_cuda.PNLM(tall, num_streams=1, **kw)
        for n in (31, 0):
            same = np.array_equal(bits(cpu.get_frame(n))[0], bits(gpu.get_frame(n))[0])
            failures += not same
            print(f"tall b{b} frame {n} {'same bits' if same else 'DIFFERENT BITS  FAIL'}", flush=True)

    # A limit too small for the clip is a creation error.
    src = make_clip(core, vs.GRAYS, 320, 240, 9, 5.0, 2)
    try:
        core.nss_cuda.PNLM(src, memory_limit_mb=1)
        print("memory_limit_mb=1 accepted  FAIL")
        failures += 1
    except vs.Error as error:
        print(f"memory_limit_mb=1: {error}")
    print("test_cuda_pnlm_live:", "ok" if not failures else f"{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
