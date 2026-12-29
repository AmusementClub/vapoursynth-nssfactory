// SPDX-License-Identifier: GPL-2.0-only
// Workgroup-wide paired temporal maps. No subgroup size assumptions.
// Only whole interior tiles enter: p -> q=p-offset is an unclamped bijection.
void paired_luma(int tid, int x0, int y0, inout float sums[PIX],
                     inout float weights[PIX], inout float highest[PIX]) {
    const int side = TW + 2 * S, dp = map_pitch(side);
    const int area = dp * (TH + 2 * S), hsize = TW * (TH + 2 * S);
    const int hs_pair = 2 * area, images = 2 * (area + hsize);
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
        const int e = tid + j * NT;
        cached[j] = e < side * (TH + 2 * S) ? Floats(pc.frames).v[center + uint(base + (e / side) * w + e % side)] : 0.0f;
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
                [[unroll]] for (int j = 0; j < items; ++j) {
                    const int e = tid + j * NT;
                    if (e < side * (TH + 2 * S)) {
                        const int y = e / side, x = e % side;
                        const int at = top + y * stride_pair + x;
#if PAIR_STAGE
                        const float back = smem[images + at + shift];
                        const float front = smem[images + image_size + at - shift];
#else
                        const float back = Floats(pc.frames).v[bwd + pc.ref_offset + uint(at + shift)];
                        const float front = Floats(pc.frames).v[fwd + pc.ref_offset + uint(at - shift)];
#endif
                        const float db = cached[j] - back, df = front - cached[j];
                        smem[y * dp + x] = 3.0f * db * db;
                        smem[area + y * dp + x] = 3.0f * df * df;
                    }
                }
                memoryBarrierShared(); barrier();
                for (int e = tid; e < 2 * hsize / 4; e += NT) {
                    const int y = e / (TW / 4), x = (e % (TW / 4)) * 4;
                    float v[4 + 2 * S];
                    [[unroll]] for (int j = 0; j < 4 + 2 * S; ++j) v[j] = smem[y * dp + x + j];
                    [[unroll]] for (int k = 0; k < 4; ++k) {
                        float value = 0.0f;
                        [[unroll]] for (int j = 0; j < 2 * S + 1; ++j) value += v[k + j];
                        smem[hs_pair + y * TW + x + k] = value;
                    }
                }
                memoryBarrierShared(); barrier();
                float pair_weight[2][PIX];
                [[unroll]] for (int dir = 0; dir < 2; ++dir) {
                    float v[2 * S + PIX];
                    [[unroll]] for (int j = 0; j < 2 * S + PIX; ++j)
                        v[j] = smem[hs_pair + dir * hsize + (row + j) * TW + column];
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
#else
                    const float back = Floats(pc.frames).v[bwd + uint(at + oy * w + ox)];
                    const float front = Floats(pc.frames).v[fwd + uint(at - oy * w - ox)];
#endif
                    weights[k] += u + v;
                    highest[k] = max(max(u, v), highest[k]);
                    sums[k] += u * back + v * front;
                }
                // Next dm->hs barrier protects these hs reads. Images disjoint.
            }
        }
        memoryBarrierShared(); barrier(); // the next pair may overwrite images
    }
}

// Both 32 x 32 tiles use patch taps in the original order. Mirrored
// samples clamp the patch coordinate before adding the displacement.
void paired_border(int tid, int x0, int y0, inout float sums[PIX],
                   inout float weights[PIX], inout float highest[PIX]) {
    const int side = TW + 2 * S, dp = map_pitch(side);
    const int area = dp * (TH + 2 * S), hsize = TW * (TH + 2 * S);
    const int hs_pair = 2 * area;
    const int items = (side * (TH + 2 * S) + NT - 1) / NT;
    const int row = (tid / TW) * PIX, col = tid % TW;
    const int w = pc.width, h = pc.height, a = pc.a;
    const uint center = frame_base(pc.d) + pc.ref_offset;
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
                        const float db = Floats(pc.frames).v[center + uint(py * w + px)] - back;
                        const float df = front - Floats(pc.frames).v[center + uint(ctr_at)];
                        smem[y * dp + x] = 3.0f * db * db;
                        smem[area + y * dp + x] = 3.0f * df * df;
                    }
                }
                memoryBarrierShared(); barrier();
                for (int e = tid; e < 2 * hsize / 4; e += NT) {
                    const int y = e / (TW / 4), x = (e % (TW / 4)) * 4;
                    float v[4 + 2 * S];
                    [[unroll]] for (int j = 0; j < 4 + 2 * S; ++j) v[j] = smem[y * dp + x + j];
                    [[unroll]] for (int k = 0; k < 4; ++k) {
                        float value = 0.0f;
                        [[unroll]] for (int j = 0; j < 2 * S + 1; ++j) value += v[k + j];
                        smem[hs_pair + y * TW + x + k] = value;
                    }
                }
                memoryBarrierShared(); barrier();
                const int px = clampi(x0 + col + ox, 0, w - 1), qx = clampi(x0 + col - ox, 0, w - 1);
                float val[2 * S + PIX];
                [[unroll]] for (int j = 0; j < 2 * S + PIX; ++j)
                    val[j] = smem[hs_pair + (row + j) * TW + col];
                [[unroll]] for (int k = 0; k < PIX; ++k) {
                    const int py = clampi(y0 + row + k + oy, 0, h - 1);
                    const int qy = clampi(y0 + row + k - oy, 0, h - 1);
                    float first_sum = 0.0f, last_sum = 0.0f;
                    [[unroll]] for (int j = 0; j < 2 * S + 1; ++j) {
                        first_sum += val[k + j];
                        last_sum += smem[hs_pair + hsize + (qy - qy0 + j) * TW + qx - qx0];
                    }
                    const float u = weight_of(first_sum), v = weight_of(last_sum);
                    const float prev = Floats(pc.frames).v[bwd + uint(py * w + px)];
                    const float next_ = Floats(pc.frames).v[fwd + uint(qy * w + qx)];
                    weights[k] += u + v;
                    highest[k] = max(max(u, v), highest[k]);
                    sums[k] += u * prev + v * next_;
                }
            }
        }
    }
}
