// SPDX-License-Identifier: GPL-2.0-only
// Shared by match_lane.comp and the seeded BM3D B8 G8 kernel.
#if JOINT_BM3D
#define MATCH_SOURCE pc.src
#define MATCH_WIDTH pc.pitch
#define MATCH_GROUP 8
#define MATCH_CHANNEL_STEP 0l
#define MATCH_STEP pc.step
#define MATCH_MAX_X (pc.pitch - 8)
#define MATCH_MAX_Y (pc.height - 8)
#define MATCH_REF_COUNT pc.batch
#define MATCH_T0 pc.radius
#define MATCH_NTEMP (2 * pc.radius + 1)
#define MATCH_PS_NUM 2
#define MATCH_PS_RANGE 4
#else
#define MATCH_SOURCE pc.source
#define MATCH_WIDTH pc.width
#define MATCH_GROUP pc.group
#define MATCH_CHANNEL_STEP pc.channel_step
#define MATCH_STEP pc.step
#define MATCH_MAX_X pc.max_x
#define MATCH_MAX_Y pc.max_y
#define MATCH_REF_COUNT pc.ref_count
#define MATCH_T0 pc.t0
#define MATCH_NTEMP pc.ntemp
#define MATCH_PS_NUM pc.ps_num
#define MATCH_PS_RANGE pc.ps_range
#endif

// Lanes that total one candidate, block columns a lane owns, and candidates
// summed at once (nss_cuda's kLaneWidth, kLaneCols, kLaneParts).
const int KWIDTH = L <= B ? L : (B <= 1 ? 1 : B <= 2 ? 2 : B <= 4 ? 4 : B <= 8 ? 8 : B <= 16 ? 16 : 32);
const int KCOLS = L <= B ? (B + L - 1) / L : 1;
const int KPARTS = L / KWIDTH;
const bool KEVEN = B % KWIDTH == 0;
const uint INF_BITS = 0x7f800000u;
const uint64_t EMPTY = 0xffffffffffffffffUL;

int lane_column(int sub, int c) { return sub % KWIDTH + c * KWIDTH; }
uint lane_position(int x, int y) { return uint(y) << 16 | uint(x); }

// Channel ch of a joint frame starts channel_step floats after the one before.
float plane_at(uint64_t plane, int ch, int index) {
    if (C == 1) return Plane(plane).v[index];
    return Plane(plane + uint64_t(int64_t(ch) * MATCH_CHANNEL_STEP * 4l)).v[index];
}

// The lane's terms of the reference block, channel by channel and row-major.
float g_ref[C * B * KCOLS];

void lane_reference(uint64_t plane, int cx, int cy, int sub) {
    [[unroll]] for (int ch = 0; ch < C; ++ch) {
        [[unroll]] for (int row = 0; row < B; ++row) {
            [[unroll]] for (int c = 0; c < KCOLS; ++c) {
                g_ref[(ch * B + row) * KCOLS + c] =
                    plane_at(plane, ch, (cy + row) * pc.pitch + cx + min(lane_column(sub, c), B - 1));
            }
        }
    }
}

// Written out: a shift-stepped loop does not unroll in the SPIR-V.
float lane_tree(float sum) {
    if (KWIDTH > 1) sum += w_xor_f(sum, 1);
    if (KWIDTH > 2) sum += w_xor_f(sum, 2);
    if (KWIDTH > 4) sum += w_xor_f(sum, 4);
    if (KWIDTH > 8) sum += w_xor_f(sum, 8);
    if (KWIDTH > 16) sum += w_xor_f(sum, 16);
    return sum;
}

// Candidates of the window [mx - lo, mx + hi] x [my - lo, my + hi] of
// `plane` into the lane-held list `held` (nss_cuda's lane_scan). `skip` never
// enters (the reference itself), `enabled` switches the window off. With
// dedupe a key already held is dropped (a position scanned twice from two
// overlapping windows has the same key both times). Every invocation runs the
// same iterations: the loop bounds depend on lo and hi only.
void lane_scan(uint64_t plane, int mx, int my, int lo, int hi, bool enabled, uint skip, bool dedupe,
               inout uint64_t held) {
    const int sub = w_sub();
    int column[KCOLS];
    bool has[KCOLS];
    [[unroll]] for (int c = 0; c < KCOLS; ++c) {
        has[c] = KEVEN || lane_column(sub, c) < B;
        column[c] = min(lane_column(sub, c), B - 1);
    }
    const int max_x = MATCH_WIDTH - B, max_y = pc.height - B, last_row = pc.height - 1;
    const int bottom = my + hi;
    for (int x0 = mx - lo; x0 <= mx + hi; x0 += KPARTS) {
        const int x = x0 + sub / KWIDTH;  // this part's column
        const bool col_ok = enabled && x >= 0 && x <= max_x && x <= mx + hi;
        const int col = clamp(x, 0, max_x);
        // v[(ch * KCOLS + c) * B + k]: row y + k of the candidate's block. The
        // rows move down one slot per candidate and the new row enters last:
        // constant indices only (nss_cuda's ring of slots (i + 1 + k) % B needs
        // its phase loop unrolled, which a break in it prevents in the SPIR-V,
        // and a dynamic index puts the array in local memory). The sum runs
        // over k ascending either way: the same bits.
        float v[C * KCOLS * B];
        [[unroll]] for (int k = 1; k < B; ++k) {
            const int row = clamp(my - lo + k - 1, 0, last_row) * pc.pitch + col;
            [[unroll]] for (int ch = 0; ch < C; ++ch) {
                [[unroll]] for (int c = 0; c < KCOLS; ++c) v[(ch * KCOLS + c) * B + k] = plane_at(plane, ch, row + column[c]);
            }
        }
        for (int y = my - lo; y <= bottom; ++y) {
            {
                const int row = clamp(y + B - 1, 0, last_row) * pc.pitch + col;
                precise float sum = 0.0f;
                [[unroll]] for (int ch = 0; ch < C; ++ch) {
                    [[unroll]] for (int c = 0; c < KCOLS; ++c) {
                        [[unroll]] for (int k = 0; k < B - 1; ++k) v[(ch * KCOLS + c) * B + k] = v[(ch * KCOLS + c) * B + k + 1];
                        v[(ch * KCOLS + c) * B + B - 1] = plane_at(plane, ch, row + column[c]);
                    }
                    [[unroll]] for (int k = 0; k < B; ++k) {
                        [[unroll]] for (int c = 0; c < KCOLS; ++c) {
                            precise float d = has[c] ? g_ref[(ch * B + k) * KCOLS + c] - v[(ch * KCOLS + c) * B + k] : 0.0f;
                            sum = fma(d, d, sum);
                        }
                    }
                }
                // The same value on every lane of the candidate.
                sum = lane_tree(sum);
                const uint at = lane_position(x, y);
                const bool ok = col_ok && y >= 0 && y <= max_y && at != skip;
                const uint64_t mine = ok ? (uint64_t(min(floatBitsToUint(sum), INF_BITS)) << 32 | uint64_t(at)) : EMPTY;
                [[unroll]] for (int part = 0; part < KPARTS; ++part) {
#if L <= B
                    const uint64_t key = mine;  // KPARTS == 1
#else
                    const uint64_t key = w_shfl64(mine, part * KWIDTH);
#endif
                    bool enters = key < held;
                    if (dedupe) {
                        // Every lane takes part in the ballot: computed first, not as
                        // `enters && ...`, which would skip it on the lanes where
                        // enters is false, among them the one holding the key.
                        const int same = w_count(held == key);
                        enters = enters && same == 0;
                    }
                    // Most candidates enter no list: the shift is skipped then (w_any
                    // is uniform over the subgroup). The update is a select, not a
                    // branch: Vulkan does not promise that the invocations of a
                    // subgroup reconverge after divergent control flow (no
                    // maximal reconvergence in D22), and the next ballot needs
                    // every lane of the segment.
                    if (w_any(enters)) {
                        const uint64_t pre = w_up64(held);
                        held = enters ? ((sub == 0 || !(key < pre)) ? key : pre) : held;
                    }
                }
            }
        }
    }
}

#if PAIR2 && SEEDED && !WARP_EMULATED
layout(constant_id = 0) const uint SPLIT_SEEDS = 0u;
#else
const uint SPLIT_SEEDS = 0u;
#endif

#if PS2 && L <= B
// The temporal layer needs only two keys. Every lane has the same candidate
// after lane_tree, so keep the same best two on every lane instead of a
// lane-held list with ballot and shuffle insertion.
void lane_scan2(uint64_t plane, int mx, int my, int lo, int hi, bool enabled, uint skip, inout uint64_t best0,
                inout uint64_t best1) {
    const int sub = w_sub();
    const int column = sub;
    const int max_x = MATCH_WIDTH - B, max_y = pc.height - B, last_row = pc.height - 1;
    const int bottom = my + hi;
    for (int x = mx - lo; x <= mx + hi; ++x) {
        const bool col_ok = enabled && x >= 0 && x <= max_x;
        const int col = clamp(x, 0, max_x);
        float v[B];
        [[unroll]] for (int k = 1; k < B; ++k) {
            const int row = clamp(my - lo + k - 1, 0, last_row) * pc.pitch + col;
            v[k] = Plane(plane).v[row + column];
        }
        for (int y = my - lo; y <= bottom; ++y) {
            const int row = clamp(y + B - 1, 0, last_row) * pc.pitch + col;
            precise float sum = 0.0f;
            [[unroll]] for (int k = 0; k < B - 1; ++k) v[k] = v[k + 1];
            v[B - 1] = Plane(plane).v[row + column];
            [[unroll]] for (int k = 0; k < B; ++k) {
                precise float d = g_ref[k] - v[k];
                sum = fma(d, d, sum);
            }
            sum = lane_tree(sum);
            const uint at = lane_position(x, y);
            const bool ok = col_ok && y >= 0 && y <= max_y && at != skip;
            const uint64_t key = ok ? (uint64_t(min(floatBitsToUint(sum), INF_BITS)) << 32 | uint64_t(at)) : EMPTY;
            const bool first = key < best0;
            if (SPLIT_SEEDS != 0u) {
                // Each (x,y) in a single window occurs once. Repeated EMPTY
                // keys leave the list unchanged, even for a clipped window.
                const uint64_t runner = first ? best0 : key;
                best1 = runner < best1 ? runner : best1;
            } else {
                const bool fresh = key != best0 && key != best1;
                const bool second = fresh && !first && key < best1;
                best1 = first ? best0 : second ? key : best1;
            }
            best0 = first ? key : best0;
        }
    }
}
#endif

Match lane_match(uint64_t key, int t) {
    const uint at = uint(key), bits = uint(key >> 32);
    return Match(int(at & 0xffffu), int(at >> 16), t, uintBitsToFloat(bits));
}

#if SEEDED
uint64_t key_of(Match m) {
    return uint64_t(floatBitsToUint(m.dist)) << 32 | uint64_t(m.y) << 16 | uint64_t(m.x);
}
#endif

#if PS2
#if B == 8 && SEEDED && !WARP_EMULATED
// A set of eight lanes owns a column of the prediction window. L8
// visits the two seeds in turn. L16 splits them across the segment,
// and L32 also splits even and odd columns, masking the tenth column.
uint64_t scan2_split(uint64_t plane, uint centers, int nc, bool enabled) {
    const int sub = w_sub(), lane = sub & 7;
    const int stride = L == 32 ? 2 : 1;
    uint64_t first = EMPTY, second = EMPTY;
    [[unroll]] for (int seed = 0; seed < (L == 8 ? 2 : 1); ++seed) {
        const int h = L == 8 ? seed : (sub / 8) & 1;
        const uint center = w_shfl(centers, h);
        const int y0 = int(center >> 16) - 4;
        for (int col = 0; col < 9; col += stride) {
            const int pos = col + sub / 16;
            const int x = int(center & 65535u) - 4 + pos;
            const int sx = clamp(x, 0, MATCH_WIDTH - 8) + lane;
            float v[16];
            [[unroll]] for (int k = 0; k < 16; ++k)
                v[k] = Plane(plane).v[clamp(y0 + k, 0, pc.height - 1) * pc.pitch + sx];
            precise float sums[9];
            [[unroll]] for (int j = 0; j < 9; ++j) {
                sums[j] = 0.0;
                [[unroll]] for (int k = 0; k < 8; ++k) {
                    precise float d = g_ref[k] - v[j + k];
                    sums[j] = fma(d, d, sums[j]);
                }
            }
            // Preserve lane_tree's XOR ordering, exchanging only the
            // half each lane drops. The ninth offset uses the old tree.
            [[unroll]] for (int bit = 1; bit < 8; bit *= 2) {
                [[unroll]] for (int j = 0; j < 8; j += bit * 2) {
                    precise float low = sums[j], high = sums[j + bit];
                    const bool upper = (lane & bit) != 0;
                    sums[j] = (upper ? high : low) + w_xor_f(upper ? low : high, bit);
                }
            }
            sums[8] = lane_tree(sums[8]);
            [[unroll]] for (int j = 0; j < 2; ++j) {
                const int y = y0 + (j == 0 ? lane : 8);
                const bool ok = enabled && h < nc && pos < 9 && (j == 0 || lane == 0) &&
                                x >= 0 && x <= MATCH_WIDTH - 8 && y >= 0 && y <= pc.height - 8;
                const uint64_t key = ok ? (uint64_t(min(floatBitsToUint(sums[j * 8]), INF_BITS)) << 32 |
                                           uint64_t(lane_position(x, y))) : EMPTY;
                second = key == first ? second : min(second, max(first, key));
                first = min(first, key);
            }
        }
    }
    // Merge distinct minima, including overlapping prediction windows.
    [[unroll]] for (int bit = 1; bit < L; bit *= 2) {
        const uint64_t other = w_shfl64(first, sub ^ bit);
        const uint64_t runner = w_shfl64(second, sub ^ bit);
        second = min(second, runner);
        second = first == other ? second : min(second, max(first, other));
        first = min(first, other);
    }
    return sub == 0 ? first : sub == 1 ? second : EMPTY;
}
#endif

uint64_t scan2_direction(uint64_t plane, uint centers, int nc, bool enabled) {
#if L > B
    // Only compiled for native B8 with two radius-four seeds.
    return scan2_split(plane, centers, nc, enabled);
#else
#if PAIR2 && SEEDED && !WARP_EMULATED
    if (SPLIT_SEEDS != 0u && MATCH_PS_RANGE == 4) return scan2_split(plane, centers, nc, enabled);
#endif
    const int sub = w_sub();
    uint64_t best0 = EMPTY, best1 = EMPTY;
    const uint c0 = w_shfl(centers, 0);
    lane_scan2(plane, int(c0 & 0xffffu), int(c0 >> 16), MATCH_PS_RANGE, MATCH_PS_RANGE, 0 < nc && enabled, 0xffffffffu,
               best0, best1);
    const uint c1 = w_shfl(centers, 1);
    uint64_t other0 = SPLIT_SEEDS != 0u ? EMPTY : best0;
    uint64_t other1 = SPLIT_SEEDS != 0u ? EMPTY : best1;
    lane_scan2(plane, int(c1 & 0xffffu), int(c1 >> 16), MATCH_PS_RANGE, MATCH_PS_RANGE, 1 < nc && enabled, 0xffffffffu,
               other0, other1);
    if (SPLIT_SEEDS != 0u) {
        // The union's runner-up is the smaller local runner-up or the
        // losing minimum, unless the two minima are the same position.
        const uint64_t next = best1 < other1 ? best1 : other1;
        const uint64_t loser = best0 < other0 ? other0 : best0;
        best1 = best0 == other0 ? next : (next < loser ? next : loser);
        best0 = best0 < other0 ? best0 : other0;
    } else {
        best0 = other0;
        best1 = other1;
    }
    return sub == 0 ? best0 : sub == 1 ? best1 : EMPTY;
#endif
}

void merge2(uint64_t local, int t, int found, inout uint64_t held, inout int held_t) {
    const int sub = w_sub();
    [[unroll]] for (int i = 0; i < 2; ++i) {
        const uint64_t e = w_shfl64(local, i);
        const uint64_t pre = w_up64(held);
        const int pre_t = int(w_up(uint(held_t)));
        const uint bits = uint(e >> 32), at = uint(e);
        const uint h_bits = uint(held >> 32), p_bits = uint(pre >> 32);
        const bool before_held = bits < h_bits || (bits == h_bits && (t < held_t || (t == held_t && at < uint(held))));
        const bool before_pre = bits < p_bits || (bits == p_bits && (t < pre_t || (t == pre_t && at < uint(pre))));
        const bool insert = i < found && before_held;
        const bool head = sub == 0 || !before_pre;
        held = insert ? (head ? e : pre) : held;
        held_t = insert ? (head ? t : pre_t) : held_t;
    }
}
#endif

// The joint kernel consumes the same sorted candidates in workgroup memory.
#if JOINT_BM3D
shared Match selected[32];
int select_matches() {
#else
void main() {
#endif
    const int sub = w_sub();
    const int r = w_segment();
    const bool live = r < MATCH_REF_COUNT;
    const int rr = live ? r : MATCH_REF_COUNT - 1;  // idle lanes mirror the last reference and store nothing
    const int gi = pc.ref_begin + rr;
    const int cx = min((gi % pc.nx) * MATCH_STEP, MATCH_MAX_X);
    const int cy = min((gi / pc.nx) * MATCH_STEP, MATCH_MAX_Y);
    const int wanted = MATCH_GROUP - 1;
    uint64_t held = EMPTY;
#if PREDICTIVE
    const int t0 = MATCH_T0;
    const uint64_t center_plane = Table(MATCH_SOURCE).p[t0];
    lane_reference(center_plane, cx, cy, sub);
#if SEEDED
    // Read the count only on its writer lane. All lanes participate in
    // the exchange, but an idle group must not touch the last live seed.
    int own_count = 0;
    if (live && sub == 0) own_count = Counts(pc.counts).c[r];
    const int seeds_here = int(w_shfl(uint(own_count), 0));
    if (live && sub < wanted && sub < seeds_here - 1) {
        held = key_of(Matches(pc.matches).m[r * MATCH_GROUP + 1 + sub]);
    }
#else
    lane_scan(center_plane, cx, cy, pc.lo, pc.hi, true, lane_position(cx, cy), false, held);
#endif
    held = sub >= wanted ? EMPTY : held;
    int held_t = t0;
    if (pc.radius > 0 && MATCH_NTEMP > 1) {
        // Seeds: the reference itself followed by the best spatial matches.
        const int spatial = w_count(held != EMPTY);
        const int seed_count = min(1 + spatial, MATCH_PS_NUM);
        const uint shifted = uint(w_up64(held));
        const uint seeds = sub == 0 ? lane_position(cx, cy) : shifted;
        const int first = max(0, pc.valid_begin);
        const int last = pc.valid_end < 0 ? MATCH_NTEMP : min(MATCH_NTEMP, pc.valid_end);
        const int local_k = min(MATCH_PS_NUM, MATCH_GROUP);
#if PAIR2
        if (pc.radius == 1) {
            const int backward = t0 - 1, forward = t0 + 1;
            const bool use_backward = backward >= first && backward < last;
            const bool use_forward = forward >= first && forward < last;
            const uint64_t local_backward = scan2_direction(Table(MATCH_SOURCE).p[backward], seeds, seed_count, use_backward);
            const uint64_t local_forward = scan2_direction(Table(MATCH_SOURCE).p[forward], seeds, seed_count, use_forward);
            const int found_backward = w_count(sub < local_k && local_backward != EMPTY);
            const int found_forward = w_count(sub < local_k && local_forward != EMPTY);
            merge2(local_backward, backward, found_backward, held, held_t);
            merge2(local_forward, forward, found_forward, held, held_t);
        } else
#endif
        {
            for (int sign = -1; sign <= 1; sign += 2) {
                uint centers = seeds;
                int nc = seed_count;
                for (int dt = 1; dt <= pc.radius; ++dt) {
                    const int t = t0 + sign * dt;
                    if (t < first || t >= last) break;
                    const uint64_t plane = Table(MATCH_SOURCE).p[t];
                    uint64_t local = EMPTY;
#if PS2
                    local = scan2_direction(plane, centers, nc, true);
#else
                    for (int i = 0; i < MATCH_PS_NUM; ++i) {
                        const uint c = w_shfl(centers, i);
#if PS1
                        lane_scan(plane, int(c & 0xffffu), int(c >> 16), MATCH_PS_RANGE, MATCH_PS_RANGE, i < nc, 0xffffffffu,
                                  false, local);
#else
                        lane_scan(plane, int(c & 0xffffu), int(c >> 16), MATCH_PS_RANGE, MATCH_PS_RANGE, i < nc, 0xffffffffu,
                                  true, local);
#endif
                    }
#endif
                    const int found = w_count(sub < local_k && local != EMPTY);
#if PS2
                    merge2(local, t, found, held, held_t);
#else
                    for (int i = 0; i < MATCH_PS_NUM; ++i) {
                        const uint64_t e = w_shfl64(local, i);
                        const uint64_t pre = w_up64(held);
                        const int pre_t = int(w_up(uint(held_t)));
                        const uint bits = uint(e >> 32), at = uint(e);
                        const uint h_bits = uint(held >> 32), p_bits = uint(pre >> 32);
                        const bool before_held =
                            bits < h_bits || (bits == h_bits && (t < held_t || (t == held_t && at < uint(held))));
                        const bool before_pre =
                            bits < p_bits || (bits == p_bits && (t < pre_t || (t == pre_t && at < uint(pre))));
                        const bool insert = i < found && before_held;
                        const bool head = sub == 0 || !before_pre;
                        held = insert ? (head ? e : pre) : held;
                        held_t = insert ? (head ? t : pre_t) : held_t;
                    }
#endif
                    centers = uint(local);
                    nc = found;
                }
            }
        }
    }
#else
    const int held_t = 0;
    const int t0 = 0;
    lane_reference(MATCH_SOURCE, cx, cy, sub);
    lane_scan(MATCH_SOURCE, cx, cy, pc.lo, pc.hi, true, lane_position(cx, cy), false, held);
#endif
    const bool mine = sub < wanted && held != EMPTY;
    const int filled = w_count(mine);
#if JOINT_BM3D
    const int dst = (r % 4) * 8;
    if (mine) selected[dst + 1 + sub] = lane_match(held, held_t);
    if (sub == 0) selected[dst] = Match(cx, cy, t0, 0.0f);
    barrier();
    return 1 + filled;
#else
    if (!live) return;
    const int dst = r * MATCH_GROUP;
    if (mine) Matches(pc.matches).m[dst + 1 + sub] = lane_match(held, held_t);
    if (sub == 0) {
        Matches(pc.matches).m[dst] = Match(cx, cy, t0, 0.0f);
        Counts(pc.counts).c[r] = 1 + filled;
    }
#endif
}
