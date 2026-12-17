#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Check U16/F16 I/O against each GPU filter's F32 path, including fat frames."""
import argparse
from pathlib import Path

try:
    import numpy as np
    import vapoursynth as vs
except ImportError as exc:
    print(f"format16 SKIP: {exc}")
    raise SystemExit(77)

# Small odd chroma dimensions exercise row padding and the last packed half.
COMMON = ("NLM", "PNLM", "BM3D", "WNNM", "MCWNNM")
CUDA_ONLY = ("BM4D", "DA3D", "NCSR", "TWSC", "NLH", "LSSC")
TEMPORAL = {"BM3D", "WNNM", "MCWNNM", "NCSR", "TWSC", "NLH"}
GUIDED = {"NLM", "WNNM", "MCWNNM", "NCSR", "TWSC", "NLH"}
OPTIONS = {
    "NLM": dict(channels="UV", d=1, a=2, s=1),
    "PNLM": dict(d=1, a=1),
    "MCWNNM": dict(iters=1, admm_iter=2),
    "NCSR": dict(iters=1),
    "TWSC": dict(iters=1, admm_iter=2, block_step=4, group_size=8, search_window=13),
    "NLH": dict(search_window=11, basic_iters=1, wiener_iters=1),
}
YUV420 = (vs.YUV, 1, 1, 50, 38)
RGB = (vs.RGB, 0, 0, 41, 37)
GRAY = (vs.GRAY, 0, 0, 43, 39)
YUV444 = (vs.YUV, 0, 0, 45, 37)


def levels(family, plane, range_prop):
    full = family != vs.YUV if range_prop is None else bool(range_prop)
    uv = family == vs.YUV and plane != 0
    offset = 32768 if uv else (0 if full else 4096)
    scale = 65535 if full else (57344 if uv else 56064)
    return np.float32(offset), np.float32(scale)


def source(core, layout, kind, range_prop, seed, reference):
    family, sw, sh, w, h = layout
    fmt = core.query_video_format(family, vs.FLOAT if reference else kind, 32 if reference else 16, sw, sh)
    blank = core.std.BlankClip(format=fmt.id, width=w, height=h, length=3)

    def fill(n, f):
        out = f.copy()
        out.props["_Format16Frame"] = n + seed
        frame_range = range_prop[n] if isinstance(range_prop, tuple) else range_prop
        if frame_range is not None:
            out.props["_Range"] = frame_range
        elif "_Range" in out.props:
            del out.props["_Range"]
        for p in range(fmt.num_planes):
            dst = np.asarray(out[p])
            rng = np.random.default_rng(seed + 3 * n + p)
            off, scale = levels(family, p, frame_range)
            centre = 0 if family == vs.YUV and p else 0.5
            samples = rng.normal(centre, 0.04, dst.shape)
            if kind == vs.INTEGER:
                raw = np.rint(samples * scale + off).clip(0, 65535).astype(np.uint16)
                raw[0, :7] = (0, 4096, 32767, 32768, 60160, 61440, 65535)
                dst[:] = (raw.astype(np.float32) - off) / scale if reference else raw
            else:
                raw = samples.astype(np.float16)
                raw[0, :7] = (0, -0.0, -0.5, 0.5, 1, -0.125, 1.125)
                dst[:] = raw
        return out

    return blank.std.ModifyFrame(blank, fill)


def run_case(core, ns, gpu, name, layout, kind, range_prop=None, mode="spatial", *,
             guided=True, guide_range=None, packed_uv=False, **overrides):
    family, sw, sh, w, h = layout
    fat = mode == "legacy"
    options = OPTIONS.get(name, {}).copy()
    if name != "NLM":
        options["sigma"] = [7] if family == vs.GRAY else [7, 0, 5]
    if mode != "spatial":
        options.update(radius=1, temporal_mode=mode)
    options.update(overrides)
    if name == "NLM":
        bypass = {"Y": {1, 2}, "UV": {0}, "YUV": set(), "RGB": set(),
                  "AUTO": set() if family == vs.RGB else {1, 2}}[options["channels"]]
    else:
        bypass = {p for p, sigma in enumerate(options["sigma"]) if sigma == 0}
    guide_key = None
    if name == "DA3D" or (guided and name == "BM3D" and not options.get("final")):
        guide_key = "ref"
    elif guided and name in GUIDED:
        guide_key = "rclip"
    if guide_range is None:
        guide_range = range_prop

    def run(reference):
        src = source(core, layout, kind, range_prop, 103, reference)
        kw = options.copy()
        if guide_key:
            guide = source(core, layout, kind, guide_range, 907, reference)
            kw[guide_key] = guide.std.GPUUpload() if gpu else guide
        clip = src.std.GPUUpload() if gpu else src
        if gpu:
            assert clip.gpu_resident and clip.format.id == src.format.id
            if guide_key:
                assert kw[guide_key].gpu_resident and kw[guide_key].format.id == src.format.id
        out = getattr(ns, name)(clip, **kw)
        expected = core.query_video_format(family, vs.FLOAT, 32, sw, sh) if fat else src.format
        assert out.format.id == expected.id, (out.format.name, expected.name)
        assert (out.width, out.height, out.num_frames) == (w, h * (6 if fat else 1), 3)
        assert bool(getattr(out, "gpu_resident", False)) == gpu
        return (guide if name == "DA3D" else src), out.std.GPUDownload() if gpu else out

    label = f"{name} {layout} {'U16' if kind == vs.INTEGER else 'F16'} range={range_prop} {mode}"
    label += f" guide={guide_range if guide_key else 'off'} {options}"
    print(label, flush=True)
    src, actual = run(False)
    _, reference = run(True)
    if packed_uv:
        # Repeated requests are held to the same bit-exact standard as before.
        core.std.SetVideoCache(actual, mode=0)
        first = tuple(np.asarray(plane).tobytes() for plane in actual.get_frame(2))
    # Start with the incomplete last chunk, then consume both frames of the first.
    edges = mode == "rolling" or options.get("d", 0) or name == "BM4D"
    for n in ((2, 0, 1) if edges else (1,)):
        original, got, want = src.get_frame(n), actual.get_frame(n), reference.get_frame(n)
        assert got.props["_Format16Frame"] == n + 103, label
        frame_range = range_prop[n] if isinstance(range_prop, tuple) else range_prop
        if frame_range is not None:
            assert got.props["_Range"] == frame_range, label
        if fat:
            for key in ("_NSSFatLayout", "_NSSFatVersion", "_NSSFatRadius", "_NSSFatCenter",
                        "_NSSModel", "_NSSModelVersion", "_NSSNoiseProfile"):
                assert got.props[key] == want.props[key], (label, key)
            assert got.props["_NSSFatRadius"] == 1 and got.props["_NSSFatCenter"] == n
        else:
            assert "_NSSFatRadius" not in got.props, label
        for p in range(got.format.num_planes):
            pixels = np.asarray(got[p])
            expected = np.asarray(want[p])
            assert np.isfinite(expected).all() and np.isfinite(pixels).all(), (label, n, p)
            if not fat and p in bypass:
                expected = np.asarray(original[p])
            elif not fat and kind == vs.INTEGER:
                off, scale = levels(family, p, frame_range)
                expected = np.rint(expected * scale + off).clip(0, 65535).astype(np.uint16)
            elif not fat:
                expected = expected.astype(np.float16)
            assert pixels.shape == expected.shape and pixels.dtype == expected.dtype, (label, n, p)
            # Compare representation, including F16 negative zero on bypassed planes.
            word = np.uint32 if fat else np.uint16
            different = pixels.view(word) != expected.view(word)
            if packed_uv and p not in bypass:
                # Reciprocal multiplication rounds once per decoded UV sample.
                # Only this resident Vulkan path permits a one-code difference.
                delta = np.abs(pixels.astype(np.int32) - expected.astype(np.int32))
                different = delta > 1
            if different.any():
                y, x = np.argwhere(different)[0]
                raise AssertionError(f"{label} frame={n} plane={p}: {different.sum()} mismatches, "
                                     f"first at ({x},{y}): {pixels[y, x]} != {expected[y, x]}")

    if packed_uv:
        assert first == tuple(np.asarray(plane).tobytes() for plane in actual.get_frame(2)), label


def check_nlm_budget(core, ns, gpu):
    # 1024² makes every plane an exact MiB multiple. Charge the output
    # by its sample size, while the internal slot remains float32.
    for kind, reference in ((vs.INTEGER, False), (vs.FLOAT, False), (vs.FLOAT, True)):
        src = source(core, (vs.GRAY, 0, 0, 1024, 1024), kind, 1, 106, reference)
        if gpu:
            src = src.std.GPUUpload()
        for a, s, host_mib, gpu_mib in ((2, 4, 20, 10), (1, 32, 40, 30)):
            # s=32 exceeds the tile capacity. This also checks the plane
            # slot reservation independently of the default tile selection.
            mib = gpu_mib + (2 if reference else 0) if gpu else host_mib
            opts = dict(a=a, s=s, d=0, num_streams=1)
            try:
                ns.NLM(src, memory_limit_mb=mib - 1, **opts)
            except vs.Error as error:
                if "memory_limit_mb" not in str(error):
                    raise
            else:
                raise AssertionError(f"NLM accepted {mib - 1} MiB for {src.format.name}, s={s}")
            normal = ns.NLM(src, **opts)
            limited = ns.NLM(src, memory_limit_mb=mib, **opts)
            if gpu:
                normal, limited = normal.std.GPUDownload(), limited.std.GPUDownload()
            with normal.get_frame(0) as x, limited.get_frame(0) as y:
                assert np.asarray(x[0]).tobytes() == np.asarray(y[0]).tobytes()
                assert y.props["_NSSResourcePeak"] <= y.props["_NSSResourceLimit"] == mib << 20


def check_pnlm_budget(core, ns):
    # Keep the same two streams and full window. The extra 8x8 match keys
    # fit only in the unlimited node. Include short windows at both ends.
    src = source(core, (vs.GRAY, 0, 0, 512, 256), vs.FLOAT, 1, 103, False).std.GPUUpload()
    opts = dict(block_size=8, group_size=16, a=2, d=1, num_streams=2, sigma=6.)
    nodes = [ns.PNLM(src, **opts), ns.PNLM(src, memory_limit_mb=11, **opts)]
    reads = [n.std.GPUDownload() for n in nodes]
    for n in (2, 0, 1):
        a, b = (read.get_frame(n) for read in reads)
        assert np.asarray(a[0]).tobytes() == np.asarray(b[0]).tobytes()
        assert b.props["_NSSResourcePeak"] <= 11 << 20


def check_shared_planes(core, ns, kind):
    # An ordinary plane survives two CUDA hand-offs and a rolling cache hit.
    # Compare bytes to catch signed zero changes on unfiltered half planes.
    src = source(core, YUV420, kind, (0, 1, 0), 103, False)
    first = ns.PNLM(src.std.GPUUpload(), sigma=[7, 0, 0], d=1)
    second = ns.WNNM(first, sigma=[0, 6, 0], radius=1, temporal_mode="rolling", rolling_chunk=2)
    assert first.gpu_resident and second.gpu_resident
    core.std.SetVideoCache(second, mode=0)
    read = second.std.GPUDownload()
    core.std.SetVideoCache(read, mode=0)
    previous = {}
    for n in (2, 1, 0, 1, 2):
        out = read.get_frame(n)
        original = src.get_frame(n)
        assert out.props["_Format16Frame"] == n + 103
        assert np.asarray(out[2]).tobytes() == np.asarray(original[2]).tobytes()
        bits = tuple(np.asarray(out[p]).tobytes() for p in range(3))
        assert previous.setdefault(n, bits) == bits


def check_packed_paths(core, ns, names, kind, gpu, vulkan):
    # The source and guide can have different ranges, even for the same frame.
    # Decode them independently and encode using the requested output frame.
    ranges = (0, 1, 0)
    guide = (1, 0, 1)
    if gpu and not vulkan:
        check_shared_planes(core, ns, kind)
    for name in names:
        if name in TEMPORAL:
            layout = RGB if name == "MCWNNM" else YUV420
            run_case(core, ns, gpu, name, layout, kind, ranges, mode="rolling",
                     guide_range=guide, rolling_chunk=2)

    # Internal basic -> Wiener must keep the basic result in float. In the
    # joint case luma guides all planes but is bypassed in the final output.
    run_case(core, ns, gpu, "BM3D", YUV420, kind, 0, final=1)
    run_case(core, ns, gpu, "BM3D", YUV444, kind, ranges, mode="rolling", rolling_chunk=2,
             final=1, chroma=1, sigma=[0, 7, 9], sigma_basic=[6, 7, 8])
    run_case(core, ns, gpu, "BM3D", YUV444, kind, 1, chroma=1, guide_range=0)

    # Both seeded BM3D paths, including a partial last warp, clipped bottom
    # reference row and a short final chunk. Odd widths skip column reuse.
    for step, width in ((8, 101), (4, 100), (4, 101)):
        run_case(core, ns, gpu, "BM3D", (vs.GRAY, 0, 0, width, 93), kind, ranges, mode="rolling",
                 guided=False, radius=2, rolling_chunk=2, block_step=step, block_size=8,
                 group_size=8, bm_range=9, ps_num=2, ps_range=4)

    # Resident 16-bit UV is interleaved on upload only for the unguided Welsch tile.
    # Odd chroma dimensions exercise partial blocks and independent pitches.
    if "NLM" in names:
        if gpu and not vulkan:
            # CUDA reads an exportable copy but shares Y from the ordinary frame.
            for d in (0, 1):
                run_case(core, ns, gpu, "NLM", (vs.YUV, 1, 1, 258, 226), kind, ranges,
                         guided=False, channels="UV", d=d, a=2, s=4, h=12., wmode=0)
        for guided, wmode in ((False, 0), (True, 0), (False, 1)):
            run_case(core, ns, gpu, "NLM", (vs.YUV, 1, 1, 202, 198), kind, ranges,
                     guided=guided, guide_range=guide, channels="UV", d=2, a=2, s=4, h=12., wmode=wmode,
                     packed_uv=vulkan and gpu and kind == vs.INTEGER and not guided and wmode == 0)
        if vulkan:
            for d in (0, 1, 2, 4):
                run_case(core, ns, gpu, "NLM", (vs.RGB, 0, 0, 101, 91), kind, ranges,
                         guided=False, channels="RGB", d=d, a=2, s=4, h=12., wmode=0)
            run_case(core, ns, gpu, "BM3D", (vs.RGB, 0, 0, 87, 71), kind, ranges, guided=False,
                     sigma=[7, 5, 4], block_size=8, group_size=8, block_step=8, bm_range=9)
            for channels in ("Y", "UV"):
                run_case(core, ns, gpu, "NLM", (vs.YUV, 1, 1, 258, 226), kind, ranges,
                         guided=False, channels=channels, d=0, a=2, s=4, h=12., wmode=0)
        if vulkan and gpu and kind == vs.INTEGER:
            for d in (3, 4):
                run_case(core, ns, gpu, "NLM", (vs.YUV, 1, 1, 202, 198), kind, (1, 0, 1),
                         guided=False, channels="UV", d=d, a=2, s=4, h=12., wmode=0, packed_uv=True)

    # The common case already exercises UV. Include both joint layouts, a
    # luma-only plane path and the default channel mapping without a guide.
    for layout, channels in ((YUV420, "Y"), (YUV444, "YUV"), (RGB, "RGB"), (YUV420, "AUTO")):
        run_case(core, ns, gpu, "NLM", layout, kind, ranges, channels=channels,
                 guided=channels != "AUTO", guide_range=guide, s=30 if channels == "Y" else 1)
    run_case(core, ns, gpu, "PNLM", RGB, kind, ranges, a=5, group_size=17)
    run_case(core, ns, gpu, "MCWNNM", RGB, kind, 1, sigma=[0, 0, 0], guided=False)
    if "BM4D" in names:
        # The packed cache has to encode each output with its own source range.
        run_case(core, ns, gpu, "BM4D", YUV420, kind, ranges, sigma=[0, 8, 0])
        run_case(core, ns, gpu, "DA3D", YUV420, kind, ranges, guide_range=guide)
        run_case(core, ns, gpu, "LSSC", YUV420, kind, ranges, sigma=[0, 8, 0])


def reject_lower(core, ns, gpu, names):
    def clip(bits):
        fmt = core.query_video_format(vs.RGB, vs.INTEGER, bits, 0, 0)
        node = core.std.BlankClip(format=fmt.id, width=48, height=40, length=3)
        return node.std.GPUUpload() if gpu else node

    def rejected(name, src, label, **kw):
        try:
            getattr(ns, name)(src, **kw)
        except vs.Error:
            return
        raise AssertionError(f"{name} accepted {label}")

    for bits in range(8, 16):
        src = clip(bits)
        for name in names:
            rejected(name, src, f"{bits}-bit integer input", **({"ref": src} if name == "DA3D" else {}))
    valid, invalid = clip(16), clip(10)
    for name in names:
        if name in GUIDED or name in ("BM3D", "DA3D"):
            key = "rclip" if name in GUIDED else "ref"
            rejected(name, valid, f"10-bit {key}", **{key: invalid})


def check_aggregate(core, ns, gpu, kind):
    # Only the final estimate may be packed. Keep numerator and weight slices
    # in F32 for the CPU plugin, including when the original clip lives on GPU.
    def graph(reference):
        src = source(core, YUV420, kind, 0, 77, reference)
        clip = src.std.GPUUpload() if gpu else src
        fat = ns.WNNM(clip, sigma=[0, 7, 9], radius=1, temporal_mode="legacy")
        assert fat.format.id == vs.YUV420PS
        if gpu:
            fat = fat.std.GPUDownload()
        result = core.nss.VAggregate(fat, src, radius=1, planes=[1, 2])
        assert result.format.id == src.format.id
        return src, result

    src, actual = graph(False)
    _, reference = graph(True)
    for n in [0, 2, 1]:
        got, want = actual.get_frame(n), reference.get_frame(n)
        assert np.asarray(got[0]).tobytes() == np.asarray(src.get_frame(n)[0]).tobytes()
        for p in [1, 2]:
            a = np.asarray(want[p])
            off, scale = levels(vs.YUV, p, 0)
            expected = (np.rint(a * scale + off).clip(0, 65535).astype(np.uint16)
                        if kind == vs.INTEGER else a.astype(np.float16))
            assert np.asarray(got[p]).tobytes() == expected.tobytes(), (n, p, kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin", type=Path, required=True)
    parser.add_argument("--ns", choices=("nss_cuda", "nss_vk"), required=True)
    parser.add_argument("--cpu", type=Path, help="also test VAggregate with a packed source")
    parser.add_argument("--gpu", action="store_true", help="use R81 GPUUpload and GPUDownload")
    args = parser.parse_args()
    core = vs.core
    core.num_threads = 4
    core.std.LoadPlugin(path=str(args.plugin.resolve()))
    if args.cpu:
        core.std.LoadPlugin(path=str(args.cpu.resolve()))
    ns = getattr(core, args.ns)
    info = ns.Backend()
    if args.ns == "nss_cuda":
        names = COMMON + CUDA_ONLY
        supported = info.get("device_count", 0) > 0
    else:
        names = COMMON
        supported = info.get("support") in ("native", "emulated", b"native", b"emulated")
    if not supported:
        print(f"{args.ns} format16 SKIP: no supported device")
        return 77
    if args.gpu:
        if not hasattr(core, "set_vulkan_device") or (args.ns == "nss_cuda" and core.core_version.release_major < 81):
            print("format16 SKIP: R81 GPU frames unavailable")
            return 77
        core.set_vulkan_device(0)
        if args.ns == "nss_cuda":
            check_pnlm_budget(core, ns)
            # Device-resident rolling WNNM imports source and guide directly.
            # ResourceKind::Pinned is the third entry in the budget snapshot.
            for fmt in (vs.YUV420P16, vs.YUV420PH, vs.YUV420PS):
                src = core.std.BlankClip(width=66, height=50, length=5, format=fmt).std.GPUUpload()
                out = ns.WNNM(src, rclip=src, sigma=[0, 3, 3], radius=1, rolling_chunk=2)
                assert out.gpu_resident and out.format.id == fmt
                assert out.get_frame(2).props["_NSSResourceBytes"][2] == 0
    if args.ns == "nss_cuda":
        check_nlm_budget(core, ns, args.gpu)
    reject_lower(core, ns, args.gpu, names)
    for kind in (vs.INTEGER, vs.FLOAT):
        if args.cpu:
            check_aggregate(core, ns, args.gpu, kind)
        for name in names:
            layout = RGB if name == "MCWNNM" else YUV420
            run_case(core, ns, args.gpu, name, layout, kind)
            if name in TEMPORAL:
                run_case(core, ns, args.gpu, name, layout, kind, mode="legacy")
        run_case(core, ns, args.gpu, "BM3D", GRAY, kind, guided=False)
        run_case(core, ns, args.gpu, "WNNM", YUV420, kind, 1, mode="rolling")
        # Odd chroma widths, mixed ranges within one chunk, and a bypassed
        # full-resolution plane. Exercise the unguided WNNM device ring.
        run_case(core, ns, args.gpu, "WNNM", YUV420, kind, (0, 1, 0), mode="rolling",
                 guided=False, sigma=[0, 7, 9], rolling_chunk=2)
        if args.ns == "nss_cuda" and not args.gpu:
            # Read the short final chunk first, then a miss and a hit in the
            # first chunk. Check all three packed slices against the F32 path.
            run_case(core, ns, False, "BM3D", YUV420, kind, (0, 1, 0), mode="rolling",
                     guided=False, sigma=[3, 5, 7], rolling_chunk=2, num_streams=2)
        check_packed_paths(core, ns, names, kind, args.gpu, args.ns == "nss_vk")
    run_case(core, ns, args.gpu, "PNLM", YUV444, vs.INTEGER, 0)
    run_case(core, ns, args.gpu, "PNLM", GRAY, vs.INTEGER, 0)
    print(f"{args.ns} format16 OK: {len(names)} filters, GPU input={args.gpu}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
