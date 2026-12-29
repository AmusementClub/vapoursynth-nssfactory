#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Check shift maps, paired luma tile order and border distance-map ownership."""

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


def check_paired_tiles():
    # nlm_paired_luma admits a full interior with reach no larger than
    # one tile. Cover both possible numbers of trailing border tiles.
    grids = set()
    for reach in range(1, 33):
        for size in range(64 + reach, 385):
            grids.add(((size + 31) // 32, (size - reach) // 32 - 1))
    for width, height, reach in ((853, 479, 19), (1281, 721, 22), (1920, 1080, 14)):
        for size in (width, height):
            grids.add(((size + 31) // 32, (size - reach) // 32 - 1))
    for nx, inner_x in grids:
        for ny, inner_y in grids:
            assert inner_x > 0 and inner_y > 0
            rows, cols = ny - inner_y, nx - inner_x
            result = []
            for y in range(ny):
                for x in range(nx):
                    if y < rows:
                        result.append((x, y + inner_y if y else 0))
                        continue
                    index = (y - rows) * nx + x
                    if index < cols * inner_y:
                        column, offset = divmod(index, inner_y)
                        result.append((column + inner_x if column else 0, offset + 1))
                    else:
                        row, column = divmod(index - cols * inner_y, inner_x)
                        result.append((column + 1, row + 1))
            assert len(result) == nx * ny
            assert set(result) == {(x, y) for x in range(nx) for y in range(ny)}
            assert result[-inner_x * inner_y:] == [
                (x, y) for y in range(1, inner_y + 1) for x in range(1, inner_x + 1)
            ]


def check_border_map():
    # Each half warp owns up to 16 columns at a time. Last rows and
    # columns need exactly one writer, without touching the padding.
    for threads in (128, 256):
        for radius in range(1, 13):
            side = 32 + 2 * radius
            pixels = 1024 // threads
            vector_end = (side + 3) // 4 * 4
            wide = pixels == 8 and radius >= 8
            pitch = vector_end + (4 if wide and vector_end % 8 == 0 else 0)
            assert not wide or pitch % 8 == 4
            owners = [0] * (side * pitch)
            for tid in range(threads):
                for y in range(tid // 16, side, threads // 16):
                    for x in range(tid % 16, side, 16):
                        owners[y * pitch + x] += 1
            assert owners == ([1] * side + [0] * (pitch - side)) * side

            # The two maps have independent rows but share the thread
            # grid. Test the narrow horizontal / wide vertical split at
            # radius four, and the rows that overwrite their own input.
            inplace = pixels == 8 and radius >= 9
            assert 2 * side * (pitch + (0 if inplace else 32)) * 4 <= 48 * 1024
            run = 32 if inplace else 4 if radius <= 4 else pixels
            sums = [0] * (2 * side * 32)
            for tid in range(threads):
                for e in range(tid, len(sums) // run, threads):
                    y, x = divmod(e * run, 32)
                    length = 16 if inplace else run
                    for start in range(x, x + run, length):
                        # The final vector can contain two initialized
                        # padding samples but cannot touch stride padding.
                        loaded = start + (length + 2 * radius + 3) // 4 * 4
                        assert loaded <= vector_end <= pitch
                        assert start + length + 2 * radius <= side
                        if inplace:
                            # The spill-tuned variant stages these same quads.
                            # Both eight-output runs must fit the private copy
                            # and must see original taps, including the overlap.
                            staged = list(range(start, loaded))
                            for offset in (0, 8):
                                assert offset + (8 + 2 * radius + 3) // 4 * 4 <= len(staged)
                                for col in range(offset, offset + 8):
                                    taps = staged[col:col + 2 * radius + 1]
                                    assert taps == list(range(start + col, start + col + 2 * radius + 1))
                    if inplace:
                        assert tid == y
                    for i in range(run):
                        sums[e * run + i] += 1
            assert all(n == 1 for n in sums)


def main():
    check_paired_tiles()
    check_border_map()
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
