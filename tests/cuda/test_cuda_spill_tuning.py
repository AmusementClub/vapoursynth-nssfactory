#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Compare two builds on one GPU. Pass the untuned build first, then one or more candidates."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

from test_cuda_nlm_live import make_clip, np, vs


def cases(quick):
    # A short tile forces the temporal border path. A non-multiple of 32
    # with a full interior exercises both row owners in a single launch.
    yield "NLM", 37, 33, dict(a=1, s=2, d=0, wmode=1)
    yield "NLM", 83, 81, dict(a=2, s=9, d=1)
    yield "BM3D", 35, 31, dict(block_size=8, group_size=32, block_step=4, bm_range=4, ref=True)
    yield "BM3D", 55, 43, {"block_size": 16, "group_size": 16, "sigma": 7.25, "ref": True}
    for s in (8, 12):
        yield "NLM", 97, 97, {"a": 13, "s": s, "d": 1}
    if quick:
        return
    for s, a in itertools.product(range(8), range(1, 5)):
        # Force generic tiles with and without a separate reference.
        yield "NLM", 101, 79, dict(a=a, s=s, d=0, wmode=1, rclip=True)
        yield "NLM", 41, 39, dict(a=a, s=s, d=2)
    for s, a, d in itertools.product((8, 9, 10, 12), (2, 6, 10), (1, 2)):
        yield "NLM", 163, 131, dict(a=a, s=s, d=d)
        yield "NLM", 163, 131, dict(a=a, s=s, d=d, rclip=True)
    for s in (8, 12):
        yield "NLM", 97, 97, {"a": 6, "s": s, "d": 2, "wmode": 1}
    for step, search, radius in itertools.product((2, 3, 4, 5, 8), (4, 10, 16), (0, 1)):
        kw = dict(block_size=8, group_size=32, block_step=step, bm_range=search, radius=radius)
        yield "BM3D", 87, 73, dict(kw, ref=True)
        yield "BM3D", 87, 73, dict(kw, final=1)
    # Non-integral sigma values expose a change of contraction site in
    # the first Wiener denominator. Check separate guides and both stages.
    for (block, group), sigma, radius in itertools.product(((8, 16), (16, 8), (16, 16)), (2.4, 7.25), (0, 1)):
        kw = {
            "block_size": block,
            "group_size": group,
            "block_step": 4,
            "bm_range": 9,
            "sigma": sigma,
            "radius": radius,
        }
        yield "BM3D", 87, 73, dict(kw, ref=True)
        yield "BM3D", 87, 73, dict(kw, final=1)
    for block, group in ((8, 16), (8, 32), (16, 16), (16, 32)):
        for final in (0, 1):
            yield "BM3D", 97, 83, dict(block_size=block, group_size=group, final=final)


def digest(plugin, name, src, guide, params, frames):
    kw = {key: guide if key in ("rclip", "ref") else value for key, value in params.items()}
    clip = getattr(plugin, name)(src, num_streams=1, **kw)
    result = []
    for n in frames:
        with clip.get_frame(n) as frame:
            pixels = np.asarray(frame[0])
            if not np.isfinite(pixels).all():
                raise ValueError(f"non-finite {name} {params}, frame {n}")
            result.append(hashlib.sha256(pixels.tobytes()).hexdigest())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidates", nargs="+", type=Path)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    core = vs.core
    plugins = []
    for index, path in enumerate([args.baseline, *args.candidates]):
        ns = f"spill{index}"
        core.std.LoadPlugin(str(path.resolve()), forcens=ns, forceid=f"nss.spill.{ns}")
        plugin = getattr(core, ns)
        if not path.samefile(plugin.plugin_path):
            raise RuntimeError(f"unexpected plugin for {path}")
        plugins.append(plugin)
        print(json.dumps(dict(plugin=ns, sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
    frames = (3,) if args.quick else (0, 3, 6)
    for count, (name, w, h, params) in enumerate(cases(args.quick), 1):
        src = make_clip(core, vs.GRAYS, w, h, 3, length=7)
        guide = make_clip(core, vs.GRAYS, w, h, 7, length=7)
        expected = digest(plugins[0], name, src, guide, params, frames)
        for index, plugin in enumerate(plugins[1:], 1):
            for _ in range(2):
                result = digest(plugin, name, src, guide, params, frames)
                if result != expected:
                    raise RuntimeError(f"spill{index} differs on {name} {w}x{h} {params}: {expected} vs {result}")
        print(json.dumps(dict(filter=name, width=w, height=h, params=params, output=expected)))
    print(json.dumps(dict(cases=count, frames=count * len(frames), candidates=len(args.candidates))))


if __name__ == "__main__":
    main()
