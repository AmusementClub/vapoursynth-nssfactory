// SPDX-License-Identifier: GPL-2.0-only
// Shared by the standalone window matcher and the spatial B8 G8 BM3D kernel.
#ifndef WINDOW_SIDE
#define WINDOW_SIDE 0
#endif
#ifndef B
#define B 8
#endif
#ifndef MODE
#define MODE 0
#endif
#ifndef PAIR
#define PAIR 0
#endif
#ifndef TEMPORAL
#define TEMPORAL 0
#endif
#ifndef WNNM_SORTED
#define WNNM_SORTED 0
#endif
#if WNNM_SORTED && (!WINDOW_SIDE || MODE != 0 || B != 8 || SPATIAL_BM3D || TEMPORAL)
#error WNNM_SORTED needs a standalone, single-tile B8 tree with a specialized source
#endif
#define WARPS 4
#if MODE == 1
#define SLOTS 2
#else
#define SLOTS 1
#endif
#if MODE == 2
#define LANES 2  // invocations a candidate
#define COLS 8   // block columns an invocation
#if PAIR != 0
#define CHAINS 4
#else
#define CHAINS 8
#endif
#else
#define LANES 1
#define COLS B
#if MODE == 0
#define CHAINS B
#else
#define CHAINS 1
#endif
#endif

#if SPATIAL_BM3D
const int REGION_FLOATS = (WINDOW_SIDE + B - 1) * ((WINDOW_SIDE + B - 1) | 1);
shared float region[REGION_FLOATS];
shared Match selected[32];
shared int sizes[4];
#else
layout(local_size_x = 32 * WARPS) in;
// A warp's region in floats, set per pipeline for its tile: (tile_h + B - 1)
// rows of pitch (tile_w + B - 1) | 1. A region sized for the largest tile (33)
// cost a fifth of BM3D's default speed (side 19): fewer workgroups an SM.
layout(constant_id = 0) const int REGION_FLOATS = 1;
shared float region[WARPS * REGION_FLOATS];
#if WNNM_SORTED
layout(constant_id = 1) const int WINDOW_GROUP = 16;
layout(constant_id = 2) const int TABLE_SOURCE = 0;
#endif

struct Match {
    int x;
    int y;
    int t;
    float dist;
};
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Plane { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Table { uint64_t p[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) writeonly buffer Matches { Match m[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer Counts { int c[]; };

layout(push_constant) uniform Push {
    uint64_t source, matches, counts;
    int width, height, pitch, group;
    int lo, hi, nx, step;
    int max_x, max_y, ref_begin, ref_count;
    int frame, tile_w, tile_h, tile_cols;
} pc;
#endif

const uint64_t EMPTY = 0xffffffffffffffffUL;
const uint INF_BITS = 0x7f800000u;

// Lane `src`'s 64-bit value (two 32-bit shuffles: 64-bit subgroup operations
// need shaderSubgroupExtendedTypes, which D22 does not require).
uint64_t shfl64(uint64_t x, uint src) {
    const uvec2 h = unpackUint2x32(x);
    return packUint2x32(uvec2(subgroupShuffle(h.x, src), subgroupShuffle(h.y, src)));
}

void order(inout uint64_t a, inout uint64_t b) {
    const uint64_t low = a < b ? a : b;
    b = a < b ? b : a;
    a = low;
}

#if MODE == 0
// The lane kernel's xor tree over the B column sums.
precise float column_tree(float c[B]) {
#if B == 2
    return c[0] + c[1];
#elif B == 3
    return (c[0] + c[1]) + c[2];
#elif B == 4
    return (c[0] + c[1]) + (c[2] + c[3]);
#elif B == 5
    return ((c[0] + c[1]) + (c[2] + c[3])) + c[4];
#elif B == 6
    return ((c[0] + c[1]) + (c[2] + c[3])) + (c[4] + c[5]);
#elif B == 7
    return ((c[0] + c[1]) + (c[2] + c[3])) + ((c[4] + c[5]) + c[6]);
#else
    return ((c[0] + c[1]) + (c[2] + c[3])) + ((c[4] + c[5]) + (c[6] + c[7]));
#endif
}
#endif

uint64_t held[SLOTS];

// Every invocation: the key of rank `rank`.
uint64_t held_at(int rank) {
#if SLOTS > 1
    const uint64_t v = rank >= 32 ? held[1] : held[0];
#else
    const uint64_t v = held[0];
#endif
    return shfl64(v, uint(rank & 31));
}

// Every invocation, the same `next`: the entries from its rank on move up one.
void held_insert(uint64_t next, uint lane) {
    const uint64_t pre0 = shfl64(held[0], max(lane, 1u) - 1u);
#if SLOTS > 1
    const uint64_t top0 = shfl64(held[0], 31u);
    const uint64_t up1 = shfl64(held[1], max(lane, 1u) - 1u);
    const uint64_t pre1 = lane == 0u ? top0 : up1;
    if (next < held[1]) held[1] = !(next < pre1) ? next : pre1;
#endif
    if (next < held[0]) held[0] = (lane == 0u || !(next < pre0)) ? next : pre0;
}

#if SPATIAL_BM3D
void select_window(int part) {
    const uint lane = gl_SubgroupInvocationID;
    const int warp = 0;
    const int r = min(w_workgroup() * 4 + part, pc.batch - 1);
    const int ref_count = pc.batch, frame_width = pc.pitch, step = 8;
    const int xmax = frame_width - B, ymax = pc.height - B;
#else
void main() {
    const int ref_count = pc.ref_count, frame_width = pc.width, step = pc.step;
    const int xmax = pc.max_x, ymax = pc.max_y;
    const uint lane = gl_SubgroupInvocationID;
    const int warp = int(gl_SubgroupID);
    const int r = int(gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) * WARPS + warp;
#endif
    // A short last workgroup still participates in every workgroup
    // barrier. Give its padding subgroups a valid reference for the
    // unconditional loads, then suppress their candidates and writes.
    const bool active_ref = r < ref_count;
#if WINDOW_SIDE
    // One complete B8 window. Each lane holds at most 20 keys
    // including padding. Select only after all SSDs are ready.
    const int side = WINDOW_SIDE, lo = side / 2;
#if WNNM_SORTED
    const int group = WINDOW_GROUP;
#else
    const int group = 8;
#endif
    const int tile_w = side, tile_h = side, tile_cols = 1;
    const int rounds = (side * ((side + NY - 1) / NY) + 31) / 32;
    uint64_t candidates[rounds * NY];
#else
    const int side = pc.lo + pc.hi + 1, lo = pc.lo, group = pc.group;
    const int tile_w = pc.tile_w, tile_h = pc.tile_h, tile_cols = pc.tile_cols;
#endif
    const int pitch = (tile_w + B - 1) | 1;
    const int base = warp * REGION_FLOATS;
    const int at_ref = pc.ref_begin + min(r, ref_count - 1);
    const int cx = min((at_ref % pc.nx) * step, xmax), cy = min((at_ref / pc.nx) * step, ymax);
    const int x_lo = cx - lo, y_lo = cy - lo;
    const int last_col = frame_width - 1, last_row = pc.height - 1;
#if WNNM_SORTED
    const uint64_t source = TABLE_SOURCE != 0 ? Table(pc.source).p[pc.frame] : pc.source;
#elif TEMPORAL
    const uint64_t source = Table(pc.source).p[pc.frame];
#else
    const uint64_t source = pc.source;
#endif
    // The invocation's block columns (MODE 2: see the file comment; columns
    // at or past B are absent).
    int column[COLS];
    bool has[COLS];
    [[unroll]] for (int q = 0; q < COLS; ++q) {
#if MODE == 2
        const int part_of = int(lane & 1u);
#if PAIR != 0
        column[q] = 4 * part_of + (q & 3) + (q < 4 ? 0 : 8);
#else
        column[q] = 8 * part_of + q;
#endif
#else
        column[q] = q;
#endif
        has[q] = column[q] < B;
        column[q] = has[q] ? column[q] : 0;
    }
    float ref[B][COLS];
    [[unroll]] for (int y = 0; y < B; ++y) {
        [[unroll]] for (int q = 0; q < COLS; ++q) ref[y][q] = Plane(source).v[(cy + y) * pc.pitch + cx + column[q]];
    }

    const int max_x = frame_width - B, max_y = pc.height - B;
    const uint self = uint(cy) << 16 | uint(cx);
    const int wanted = min(group, 32 * SLOTS + 1) - 1;  // the list's length
    [[unroll]] for (int s = 0; s < SLOTS; ++s) held[s] = EMPTY;
    const int tile_rows = (side + tile_h - 1) / tile_h;
    for (int ty = 0; ty < tile_rows; ++ty) {
        const int oy = ty * tile_h, ch = min(tile_h, side - oy);
        for (int tx = 0; tx < tile_cols; ++tx) {
            const int ox = tx * tile_w, cw = min(tile_w, side - ox);
            const int rows = ch + B - 1, width = cw + B - 1;
            // The tile's region, clamped at the plane's edges (only positions
            // outside the plane read the clamped values, and they never enter).
            // Finish the previous tile's reads before reusing region.
            // The tile loop bounds and this branch are workgroup-uniform.
            if (tx != 0 || ty != 0) barrier();
            for (int rx = int(lane); active_ref && rx < width; rx += 32) {
                const int x = clamp(x_lo + ox + rx, 0, last_col);
                for (int ry = 0; ry < rows; ++ry) {
                    region[base + ry * pitch + rx] = Plane(source).v[clamp(y_lo + oy + ry, 0, last_row) * pc.pitch + x];
                }
            }
            barrier();
            const int bands = (ch + NY - 1) / NY, items = cw * bands;
#if WNNM_SORTED
            // This specialization has one tile. Every subgroup has
            // reached its last shared-memory barrier, including padding.
            if (!active_ref) return;
            [[unroll]] for (int first = 0; first < rounds * 32; first += 32) {
#else
            for (int first = 0; active_ref && first < items; first += 32 / LANES) {
#endif
                const int item = first + int(lane) / LANES;
                const bool live = item < items;
                const int col = live ? item % cw : 0, band = live ? item / cw : 0;
                const int y0 = band * NY;
                precise float acc[NY][CHAINS];
                [[unroll]] for (int k = 0; k < NY; ++k) {
                    [[unroll]] for (int c = 0; c < CHAINS; ++c) acc[k][c] = 0.0;
                }
                // Region row y0 + i is row i - k of candidate k's block.
                [[unroll]] for (int i = 0; i < NY + B - 1; ++i) {
                    const int row = base + min(y0 + i, rows - 1) * pitch + col;
                    float v[COLS];
                    [[unroll]] for (int q = 0; q < COLS; ++q) v[q] = region[row + column[q]];
                    [[unroll]] for (int k = 0; k < NY; ++k) {
                        const int y = i - k;
                        if (y < 0 || y >= B) continue;
                        [[unroll]] for (int q = 0; q < COLS; ++q) {
                            if (!has[q]) continue;
                            precise float d = ref[y][q] - v[q];
#if MODE == 0
                            acc[k][q] = fma(d, d, acc[k][q]);
#elif MODE == 1
                            acc[k][0] = fma(d, d, acc[k][0]);
#elif PAIR != 0
                            acc[k][q & 3] = fma(d, d, acc[k][q & 3]);
#else
                            acc[k][q] = fma(d, d, acc[k][q]);
#endif
                        }
                    }
                }
                uint64_t key[NY];
                [[unroll]] for (int k = 0; k < NY; ++k) {
#if MODE == 0
                    float columns[B];
                    [[unroll]] for (int c = 0; c < B; ++c) columns[c] = acc[k][c];
                    precise float sum = column_tree(columns);
                    const bool mine = true;
#elif MODE == 1
                    precise float sum = acc[k][0];
                    const bool mine = true;
#else
#if PAIR != 0
                    precise float part = (acc[k][0] + acc[k][1]) + (acc[k][2] + acc[k][3]);
#else
                    precise float part = ((acc[k][0] + acc[k][1]) + (acc[k][2] + acc[k][3])) +
                                         ((acc[k][4] + acc[k][5]) + (acc[k][6] + acc[k][7]));
#endif
                    const float other = subgroupShuffleXor(part, 1u);
                    precise float sum = part + other;
                    const bool mine = (lane & 1u) == 0u;
#endif
                    const int x = x_lo + ox + col, y = y_lo + oy + y0 + k;
                    const uint at = uint(y) << 16 | uint(x);
                    const bool ok = mine && live && y0 + k < ch && x >= 0 && x <= max_x && y >= 0 && y <= max_y &&
                                    at != self;
                    key[k] = ok ? (uint64_t(min(floatBitsToUint(sum), INF_BITS)) << 32 | uint64_t(at)) : EMPTY;
                }
#if WINDOW_SIDE
                [[unroll]] for (int k = 0; k < NY; ++k) candidates[first / 32 * NY + k] = key[k];
#else
                // The invocation's keys in ascending order (a transposition network).
                [[unroll]] for (int pass = 0; pass < NY - 1; ++pass) {
                    [[unroll]] for (int k = 0; k + 1 < NY - pass; ++k) order(key[k], key[k + 1]);
                }
                // Insert the round's keys below the list's last, smallest
                // first: the invocation with the smallest head gives it up.
                uint64_t bound = held_at(wanted - 1);
                while (true) {
                    const bool enters = key[0] < bound;
                    if (!subgroupAny(enters)) break;
                    const uint head_hi = uint(key[0] >> 32);
                    const uint top = subgroupMin(enters ? head_hi : 0xffffffffu);
                    const uint low = subgroupMin(enters && head_hi == top ? uint(key[0]) : 0xffffffffu);
                    const uint64_t next = packUint2x32(uvec2(low, top));
                    held_insert(next, lane);
                    if (key[0] == next) {
                        [[unroll]] for (int k = 0; k < NY - 1; ++k) key[k] = key[k + 1];
                        key[NY - 1] = EMPTY;
                    }
                    bound = held_at(wanted - 1);
                }
#endif
            }
        }
    }
    if (!active_ref) return;
#if WINDOW_SIDE
    // Select the minimum (distance bits, position) with two 32-bit
    // reductions. Positions are unique, so only the winning lane advances.
#if WNNM_SORTED
    // Larger lists amortize a single local sort across all ranks.
    [[unroll]] for (int pass = 0; pass < rounds * NY - 1; ++pass) {
        [[unroll]] for (int i = 0; i + 1 < rounds * NY - pass; ++i) order(candidates[i], candidates[i + 1]);
    }
#endif
    for (int rank = 0; rank < wanted; ++rank) {
#if WNNM_SORTED
        const uint64_t best = candidates[0];
#else
        uint64_t best = EMPTY;
        [[unroll]] for (int j = 0; j < rounds * NY; ++j) best = min(best, candidates[j]);
#endif
        const uint high = subgroupMin(uint(best >> 32));
        const uint low = subgroupMin(uint(best >> 32) == high ? uint(best) : 0xffffffffu);
        const uint64_t next = packUint2x32(uvec2(low, high));
#if WNNM_SORTED
        held[0] = int(lane) == rank ? next : held[0];
        const bool advance = best == next;
        [[unroll]] for (int j = 1; j < rounds * NY; ++j)
            candidates[j - 1] = advance ? candidates[j] : candidates[j - 1];
        candidates[rounds * NY - 1] = advance ? EMPTY : candidates[rounds * NY - 1];
#else
        if (int(lane) == rank) held[0] = next;
        [[unroll]] for (int j = 0; j < rounds * NY; ++j) {
            if (candidates[j] == next) candidates[j] = EMPTY;
        }
#endif
    }
#endif
#if SPATIAL_BM3D
    const int dst = part * group;
#else
    const int dst = r * group;
#endif
    int filled = 0;
    [[unroll]] for (int s = 0; s < SLOTS; ++s) {
        const int rank = 32 * s + int(lane);
        const bool mine = rank < wanted && held[s] != EMPTY;
        filled += int(subgroupBallotBitCount(subgroupBallot(mine)));
        if (mine) {
            const uint at = uint(held[s]), bits = uint(held[s] >> 32);
            const Match m = Match(int(at & 0xffffu), int(at >> 16), 0, uintBitsToFloat(bits));
#if SPATIAL_BM3D
            selected[dst + 1 + rank] = m;
#else
            Matches(pc.matches).m[dst + 1 + rank] = m;
#endif
        }
    }
    if (lane == 0u) {
#if SPATIAL_BM3D
        selected[dst] = Match(cx, cy, 0, 0.0);
        sizes[part] = 1 + filled;
#else
        Matches(pc.matches).m[dst] = Match(cx, cy, 0, 0.0);
        Counts(pc.counts).c[r] = 1 + filled;
#endif
    }
}
