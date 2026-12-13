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
        if range_prop is not None:
            out.props["_Range"] = range_prop
        elif "_Range" in out.props:
            del out.props["_Range"]
        for p in range(fmt.num_planes):
            dst = np.asarray(out[p])
            rng = np.random.default_rng(seed + 3 * n + p)
            off, scale = levels(family, p, range_prop)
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


def run_case(core, ns, gpu, name, layout, kind, range_prop=None, mode="spatial", basic=False):
    family, sw, sh, w, h = layout
    fat = mode == "legacy"
    options = OPTIONS.get(name, {}).copy()
    if name == "NLM":
        bypass = {0}
    else:
        options["sigma"] = [7] if family == vs.GRAY else [7, 0, 5]
        bypass = set() if family == vs.GRAY else {1}
    if mode != "spatial":
        options.update(radius=1, temporal_mode=mode)

    def run(reference):
        src = source(core, layout, kind, range_prop, 103, reference)
        kw = options.copy()
        if name in GUIDED or name == "DA3D" or (name == "BM3D" and not basic):
            guide = source(core, layout, kind, range_prop, 907, reference)
            kw["rclip" if name in GUIDED else "ref"] = guide.std.GPUUpload() if gpu else guide
        out = getattr(ns, name)(src.std.GPUUpload() if gpu else src, **kw)
        expected = core.query_video_format(family, vs.FLOAT, 32, sw, sh) if fat else src.format
        assert out.format.id == expected.id, (out.format.name, expected.name)
        assert (out.width, out.height, out.num_frames) == (w, h * (6 if fat else 1), 3)
        assert bool(getattr(out, "gpu_resident", False)) == gpu
        return (guide if name == "DA3D" else src), out.std.GPUDownload() if gpu else out

    label = f"{name} {layout} {'U16' if kind == vs.INTEGER else 'F16'} range={range_prop} {mode}"
    print(label, flush=True)
    src, actual = run(False)
    _, reference = run(True)
    for n in ((2, 0, 1) if mode == "rolling" else (1,)):
        original, got, want = src.get_frame(n), actual.get_frame(n), reference.get_frame(n)
        assert got.props["_Format16Frame"] == n + 103, label
        if range_prop is not None:
            assert got.props["_Range"] == range_prop, label
        if fat:
            for key in ("_NSSFatLayout", "_NSSFatVersion", "_NSSFatRadius", "_NSSFatCenter",
                        "_NSSModel", "_NSSModelVersion", "_NSSNoiseProfile"):
                assert got.props[key] == want.props[key], (label, key)
            assert got.props["_NSSFatRadius"] == 1 and got.props["_NSSFatCenter"] == n
        for p in range(got.format.num_planes):
            pixels = np.asarray(got[p])
            expected = np.asarray(want[p])
            assert np.isfinite(expected).all() and np.isfinite(pixels).all(), (label, n, p)
            if not fat and p in bypass:
                expected = np.asarray(original[p])
            elif not fat and kind == vs.INTEGER:
                off, scale = levels(family, p, range_prop)
                expected = np.rint(expected * scale + off).clip(0, 65535).astype(np.uint16)
            elif not fat:
                expected = expected.astype(np.float16)
            assert pixels.shape == expected.shape and pixels.dtype == expected.dtype, (label, n, p)
            # Compare representation, including F16 negative zero on bypassed planes.
            word = np.uint32 if fat else np.uint16
            different = pixels.view(word) != expected.view(word)
            if different.any():
                y, x = np.argwhere(different)[0]
                raise AssertionError(f"{label} frame={n} plane={p}: {different.sum()} mismatches, "
                                     f"first at ({x},{y}): {pixels[y, x]} != {expected[y, x]}")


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
    reject_lower(core, ns, args.gpu, names)
    for kind in (vs.INTEGER, vs.FLOAT):
        if args.cpu:
            check_aggregate(core, ns, args.gpu, kind)
        for name in names:
            layout = RGB if name == "MCWNNM" else YUV420
            run_case(core, ns, args.gpu, name, layout, kind)
            if name in TEMPORAL:
                run_case(core, ns, args.gpu, name, layout, kind, mode="legacy")
        run_case(core, ns, args.gpu, "BM3D", GRAY, kind, basic=True)
        run_case(core, ns, args.gpu, "WNNM", YUV420, kind, 1, mode="rolling")
    run_case(core, ns, args.gpu, "PNLM", YUV444, vs.INTEGER, 0)
    run_case(core, ns, args.gpu, "PNLM", GRAY, vs.INTEGER, 0)
    print(f"{args.ns} format16 OK: {len(names)} filters, GPU input={args.gpu}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
