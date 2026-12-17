#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""The product of these 1D ownership sets is the 2D map ownership set."""

import json


def shift(w, t, offset, guard):
    def clip(i):
        return max(0, min(w - 1, i))

    counts = [0] * w
    for x0 in range(0, w, t):
        x1 = min(w - 1, x0 + t - 1)
        if guard and not (x1 >= offset and x0 - offset < w):
            continue
        for q in range(clip(x0 - offset), clip(x1 - offset) + 1):
            counts[q] += 1
    return counts


def main():
    cases = duplicate = 0
    for tile in (8, 16, 24, 26, 28, 32, 40):
        for width in sorted(
            set(range(1, 2 * tile + 3))
            | {98, 99, 101, 113, 854, 960, 1080, 1919, 1920, 3840}
        ):
            for dx in range(-64, 65):
                a = shift(width, tile, dx, False)
                b = shift(width, tile, dx, True)
                assert all(n == int(0 <= q + dx < width) for q, n in enumerate(b))
                cases += 1
                duplicate += max(a) > 1
    old = shift(33, 32, -2, False)
    new = shift(33, 32, -2, True)
    assert old[32] == 2 and new[32] == 1
    print(
        json.dumps(
            dict(
                cases=cases,
                old_with_duplicates=duplicate,
                new_with_duplicates=0,
                width33_tile32_offset_minus2_last=[old[32], new[32]],
            )
        )
    )


if __name__ == "__main__":
    main()
