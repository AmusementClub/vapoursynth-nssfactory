// SPDX-License-Identifier: GPL-2.0-only
// Workgroup-wide paired temporal maps. No subgroup size assumptions.
// With direct reads, give each thread the PIX samples it will average.
// Then cover the top and bottom strips, followed by both sides. Bounds
// are checked on the linear index before using the remapped coordinates.
const bool kEarlySource = S == 3 || S == 4;

int paired_index(int j, int tid) {
#if PAIR_STAGE || PAIR_LINEAR
    return tid + j * NT;
#else
    if (HAS_GUIDE != 0 && !kEarlySource) return tid + j * NT;
    const int side = TW + 2 * S;
    if (j < PIX) return ((tid / TW) * PIX + S + j) * side + S + tid % TW;
    const int n = (j - PIX) * NT + tid;
    if (n < 2 * S * side) return n < S * side ? n : n + TH * side;
    const int edge = n - 2 * S * side;
    const int x = edge % (2 * S);
    return (S + edge / (2 * S)) * side + x + (x < S ? 0 : TW);
#endif
}

// The two maps are consecutive. With wide direct tiles, one invocation
// owns each row of either map. It can overwrite consumed samples from
// left to right because the next window starts beyond the last store.
#if PAIR_COMPACT && !PAIR_LINEAR
const bool kReuseRows = true;
#else
const bool kReuseRows = false;
#endif
#if PAIR_LINEAR
const int kRun = 4;
#else
const int kRun = kReuseRows ? (S == 9 || S == 10 ? TW : 16) : S > 8 ? 8 : 4;
#endif

int paired_pitch(int side) {
    // A 48-float pitch maps consecutive row owners to just two banks.
    // Pad the in-place rows by one more vector, as in the host planner.
    return map_pitch(side) + (kReuseRows && S == 8 ? 4 : 0);
}
void paired_run(int y, int x, int dp, int hs_pair) {
    float v[kRun + 2 * S];
    [[unroll]] for (int j = 0; j < kRun + 2 * S; ++j) v[j] = smem[y * dp + x + j];
    [[unroll]] for (int k = 0; k < kRun; ++k) {
        float value = 0.0f;
        [[unroll]] for (int j = 0; j < 2 * S + 1; ++j) value += v[k + j];
        smem[hs_pair + y * (kReuseRows ? dp : TW) + x + k] = value;
    }
}
void paired_rows(int tid, int dp, int hs_pair) {
    const int rows = 2 * (TH + 2 * S);
    if (kReuseRows) {
        // At most 112 rows for 128 invocations.
        if (tid < rows) {
            [[dont_unroll]] for (int x = 0; x < TW; x += kRun) paired_run(tid, x, dp, hs_pair);
        }
    } else {
        for (int e = tid; e < rows * (TW / kRun); e += NT)
            paired_run(e / (TW / kRun), (e % (TW / kRun)) * kRun, dp, hs_pair);
    }
}

// Only whole interior tiles enter: p -> q=p-offset is an unclamped bijection.
void paired_luma(int tid, int x0, int y0, inout float sums[PIX],
                     inout float weights[PIX], inout float highest[PIX]) {
    const int side = TW + 2 * S, dp = paired_pitch(side);
    const int hp = kReuseRows ? dp : TW;
    const int area = dp * (TH + 2 * S), hsize = hp * (TH + 2 * S);
    const int hs_pair = kReuseRows ? 0 : 2 * area, images = 2 * (area + hsize);
    const int items = (side * (TH + 2 * S) + NT - 1) / NT;
    const int row = (tid / TW) * PIX, column = tid % TW;
    const int w = pc.width, a = pc.a, reach = a + S;
    const int iw = TW + 2 * reach, ih = TH + 2 * reach, image_size = iw * ih;
    const int base = (y0 - S) * w + x0 - S;
    const int first = (y0 - reach) * w + x0 - reach;
    // Only distances use the optional guide. The weighted sum below
    // always reads source samples. Staging is for unguided frames only.
    const uint center = frame_base(pc.d) + pc.ref_offset;
    float cached[(TW + 2 * S) * (TH + 2 * S) / NT + 1];
    [[unroll]] for (int j = 0; j < items; ++j) {
        const int e = paired_index(j, tid);
        cached[j] = tid + j * NT < side * (TH + 2 * S)
                        ? Floats(pc.frames).v[center + uint(base + (e / side) * w + e % side)] : 0.0f;
    }
    // Pair the center with itself for the spatial half-window. The
    // forward map then evaluates the mirrored patch in the same tap
    // order. Both cache lookups return zero for the spatial layer.
    for (int i = -pc.d; i <= 0; ++i) {
        const uint bwd = frame_base(pc.d + i), fwd = frame_base(pc.d - i);
#if PAIR_STAGE
        for (int e = tid; e < image_size; e += NT) {
            const int at = first + (e / iw) * w + e % iw;
            smem[images + e] = Floats(pc.frames).v[bwd + uint(at)];
            smem[images + image_size + e] = Floats(pc.frames).v[fwd + uint(at)];
        }
        memoryBarrierShared(); barrier();
        const int stride_pair = iw, top = a * (iw + 1);
#else
        const int stride_pair = w, top = base;
#endif
        for (int oy = -a; oy <= (i == 0 ? 0 : a); ++oy) {
            for (int ox = -a; ox <= (i == 0 && oy == 0 ? -1 : a); ++ox) {
                const int shift = oy * stride_pair + ox;
#if !PAIR_STAGE && !PAIR_LINEAR
                float left[PIX], right[PIX];
#endif
                [[unroll]] for (int j = 0; j < items; ++j) {
                    if (tid + j * NT < side * (TH + 2 * S)) {
                        const int e = paired_index(j, tid);
                        const int y = e / side, x = e % side;
                        const int at = top + y * stride_pair + x;
#if PAIR_STAGE
                        const float back = smem[images + at + shift];
                        const float front = smem[images + image_size + at - shift];
#else
                        const float back = Floats(pc.frames).v[bwd + pc.ref_offset + uint(at + shift)];
                        const float front = Floats(pc.frames).v[fwd + pc.ref_offset + uint(at - shift)];
#if !PAIR_LINEAR
                        if (j < PIX) {
                            left[j] = back;
                            right[j] = front;
                        }
#endif
#endif
                        const float db = cached[j] - back, df = front - cached[j];
                        smem[y * dp + x] = 3.0f * db * db;
                        smem[area + y * dp + x] = 3.0f * df * df;
                    }
                }
                memoryBarrierShared(); barrier();
                paired_rows(tid, dp, hs_pair);
#if !PAIR_STAGE && !PAIR_LINEAR
                // A guide supplies only the distances. These small
                // windows can load the original samples before the
                // barrier that publishes the horizontal sums.
                if (kEarlySource && HAS_GUIDE != 0) {
                    [[unroll]] for (int k = 0; k < PIX; ++k) {
                        const int at = (y0 + row + k) * w + x0 + column;
                        left[k] = Floats(pc.frames).v[bwd + uint(at + shift)];
                        right[k] = Floats(pc.frames).v[fwd + uint(at - shift)];
                    }
                }
#endif
                memoryBarrierShared(); barrier();
                float pair_weight[2][PIX];
                [[unroll]] for (int dir = 0; dir < 2; ++dir) {
                    float v[2 * S + PIX];
                    [[unroll]] for (int j = 0; j < 2 * S + PIX; ++j)
                        v[j] = smem[hs_pair + dir * hsize + (row + j) * hp + column];
                    [[unroll]] for (int k = 0; k < PIX; ++k) {
                        float value = 0.0f;
                        [[unroll]] for (int j = 0; j < 2 * S + 1; ++j) value += v[k + j];
                        pair_weight[dir][k] = weight_of(value);
                    }
                }
                const int index = (oy + a) * (2 * a + 1) + ox + a;
                const uint64_t map = uint64_t(index) * uint64_t(pc.width * pc.height) * 4ul;
                [[unroll]] for (int k = 0; k < PIX; ++k) {
                    const int at = (y0 + row + k) * w + x0 + column;
                    // Retain the existing cached backward value when available.
                    const float u = NO_WEIGHT_MAPS == 0 && load_map(i) != 0ul ? Floats(load_map(i) + map).v[at] : pair_weight[0][k];
                    const float v = pair_weight[1][k];
                    // q+offset=p is in bounds; no clamping or duplicate ownership.
                    if (NO_WEIGHT_MAPS == 0 && save_map(i) != 0ul) Out(save_map(i) + map).v[at - oy * w - ox] = v;
#if PAIR_STAGE
                    const int here = top + (S + row + k) * stride_pair + S + column;
                    const float back = smem[images + here + shift];
                    const float front = smem[images + image_size + here - shift];
#elif PAIR_LINEAR
                    const float back = Floats(pc.frames).v[bwd + uint(at + shift)];
                    const float front = Floats(pc.frames).v[fwd + uint(at - shift)];
#else
                    const bool ready = HAS_GUIDE == 0 || kEarlySource;
                    const float back = ready ? left[k] : Floats(pc.frames).v[bwd + uint(at + shift)];
                    const float front = ready ? right[k] : Floats(pc.frames).v[fwd + uint(at - shift)];
#endif
                    weights[k] += u + v;
                    highest[k] = max(max(u, v), highest[k]);
                    sums[k] += u * back + v * front;
                }
                // Every vertical read must finish before replacing the distances.
                if (kReuseRows) { memoryBarrierShared(); barrier(); }
            }
        }
        memoryBarrierShared(); barrier(); // the next pair may overwrite images
    }
}

// Both 32 x 32 tiles use patch taps in the original order. Mirrored
// samples clamp the patch coordinate before adding the displacement.
void paired_border(int tid, int x0, int y0, inout float sums[PIX],
                   inout float weights[PIX], inout float highest[PIX]) {
    const int side = TW + 2 * S, dp = paired_pitch(side);
    const int hp = kReuseRows ? dp : TW;
    const int area = dp * (TH + 2 * S), hsize = hp * (TH + 2 * S);
    const int hs_pair = kReuseRows ? 0 : 2 * area;
    const int items = (side * (TH + 2 * S) + NT - 1) / NT;
    const int row = (tid / TW) * PIX, col = tid % TW;
    const int w = pc.width, h = pc.height, a = pc.a;
    const uint center = frame_base(pc.d) + pc.ref_offset;
#if !PAIR_STAGE && !PAIR_LINEAR && (S >= 10 || defined(PAIR_WIDE))
    // Only the backward distance has a fixed center across all offsets.
    // Clamp even the unused lanes of the final partial row before loading.
    float anchors[items];
    [[unroll]] for (int j = 0; j < items; ++j) {
        const int e = tid + j * NT;
        const int x = clampi(x0 + e % side - S, 0, w - 1);
        const int y = clampi(y0 + e / side - S, 0, h - 1);
        anchors[j] = Floats(pc.frames).v[center + uint(y * w + x)];
    }
#endif
    for (int i = -pc.d; i <= 0; ++i) {
        const uint bwd = frame_base(pc.d + i), fwd = frame_base(pc.d - i);
        for (int oy = -a; oy <= (i == 0 ? 0 : a); ++oy) {
            for (int ox = -a; ox <= (i == 0 && oy == 0 ? -1 : a); ++ox) {
                const int qx0 = clampi(x0 - ox, 0, w - TW), qy0 = clampi(y0 - oy, 0, h - TH);
                // Keep the small-radius loop compact. Wider patches
                // favor issuing their independent distance loads together.
#if S >= 9
                [[unroll]]
#else
                [[dont_unroll]]
#endif
                for (int j = 0; j < items; ++j) {
                    const int e = tid + j * NT;
                    if (e < side * (TH + 2 * S)) {
                        const int y = e / side, x = e % side;
                        const int px = clampi(x0 + x - S, 0, w - 1), py = clampi(y0 + y - S, 0, h - 1);
                        const int qx = clampi(qx0 + x - S, 0, w - 1), qy = clampi(qy0 + y - S, 0, h - 1);
                        const int prev_at = clampi(py + oy, 0, h - 1) * w + clampi(px + ox, 0, w - 1);
                        const int ctr_at = clampi(qy + oy, 0, h - 1) * w + clampi(qx + ox, 0, w - 1);
                        const float back = Floats(pc.frames).v[bwd + pc.ref_offset + uint(prev_at)];
                        const float front = Floats(pc.frames).v[fwd + pc.ref_offset + uint(qy * w + qx)];
#if !PAIR_STAGE && !PAIR_LINEAR && (S >= 10 || defined(PAIR_WIDE))
                        const float db = anchors[j] - back;
#else
                        const float db = Floats(pc.frames).v[center + uint(py * w + px)] - back;
#endif
                        const float df = front - Floats(pc.frames).v[center + uint(ctr_at)];
                        smem[y * dp + x] = 3.0f * db * db;
                        smem[area + y * dp + x] = 3.0f * df * df;
                    }
                }
                memoryBarrierShared(); barrier();
                paired_rows(tid, dp, hs_pair);
                memoryBarrierShared(); barrier();
                const int px = clampi(x0 + col + ox, 0, w - 1), qx = clampi(x0 + col - ox, 0, w - 1);
                float val[2 * S + PIX];
                [[unroll]] for (int j = 0; j < 2 * S + PIX; ++j)
                    val[j] = smem[hs_pair + (row + j) * hp + col];
#if !PAIR_LINEAR
                // The mirrored rows can repeat at the image boundary. They
                // fit in one window of PIX consecutive vertical sums.
                const int begin = clampi(y0 + row - oy - qy0, 0, TH - PIX);
                float alt[2 * S + PIX], candidates[PIX];
                [[unroll]] for (int j = 0; j < 2 * S + PIX; ++j)
                    alt[j] = smem[hs_pair + hsize + (begin + j) * hp + qx - qx0];
                [[unroll]] for (int k = 0; k < PIX; ++k) {
                    float last_sum = 0.0f;
                    [[unroll]] for (int j = 0; j < 2 * S + 1; ++j) last_sum += alt[k + j];
                    candidates[k] = weight_of(last_sum);
                }
#endif
                [[unroll]] for (int k = 0; k < PIX; ++k) {
                    const int py = clampi(y0 + row + k + oy, 0, h - 1);
                    const int qy = clampi(y0 + row + k - oy, 0, h - 1);
#if PAIR_LINEAR
                    // Four rows per invocation, with a separate horizontal
                    // map. Read each clamped row directly as in the interior.
                    float first_sum = 0.0f, last_sum = 0.0f;
                    [[unroll]] for (int j = 0; j < 2 * S + 1; ++j) {
                        first_sum += val[k + j];
                        last_sum += smem[hs_pair + hsize + (qy - qy0 + j) * hp + qx - qx0];
                    }
                    const float u = weight_of(first_sum), v = weight_of(last_sum);
#else
                    float first_sum = 0.0f;
                    [[unroll]] for (int j = 0; j < 2 * S + 1; ++j) first_sum += val[k + j];
                    const float u = weight_of(first_sum);
                    float v = candidates[0];
                    [[unroll]] for (int j = 1; j < PIX; ++j)
                        if (qy - qy0 - begin == j) v = candidates[j];
#endif
                    const float prev = Floats(pc.frames).v[bwd + uint(py * w + px)];
                    const float next_ = Floats(pc.frames).v[fwd + uint(qy * w + qx)];
                    weights[k] += u + v;
                    highest[k] = max(max(u, v), highest[k]);
                    sums[k] += u * prev + v * next_;
                }
                if (kReuseRows) { memoryBarrierShared(); barrier(); }
            }
        }
    }
}
