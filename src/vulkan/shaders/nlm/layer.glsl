// SPDX-License-Identifier: GPL-2.0-only
// One temporal pair or the spatial layer of tile.comp. Updates the same
// per-pixel sums in offset order in both the combined and split loops.
        const uint bwd_frame = frame_base(radius + i), fwd_frame = frame_base(radius - i);
#if IMG
        if (i < 0) {
            const uint pair = img + uint(CHANNELS * plane);
            memoryBarrierShared();
            barrier();  // the pair before is no longer read
            load_window(pair, bwd_frame + pc.ref_offset, ix0, iy0, iw, ih, tid);
            load_window(pair + uint(CHANNELS * plane), fwd_frame + pc.ref_offset, ix0, iy0, iw, ih, tid);
        }
        memoryBarrierShared();
        barrier();
        const uint center = img;
        const uint bwd = img + (i < 0 ? uint(CHANNELS * plane) : 0u);
        const uint fwd = img + (i < 0 ? uint(2 * CHANNELS * plane) : 0u);
#else
        const uint center = center_ref;
        const uint bwd = bwd_frame + pc.ref_offset;
        const uint fwd = fwd_frame + pc.ref_offset;
#endif
#if SPATIAL_A2
        {
            // The first half of the 5x5 search, excluding its center.
            for (int offset = 0; offset < span * span / 2; ++offset) {
                const int ox = offset % span - a, oy = offset / span - a;
#else
        for (int oy = -a; oy <= a; ++oy) {
            for (int ox = -a; ox <= a; ++ox) {
#if !HALF_UV || SPATIAL_ONLY
                if (i * span * span + oy * span + ox >= 0) continue;
#endif
#endif
                // The mirrored pixels of the tile, q = clamp(p - o).
                const int qx0 = clampi(x0 - ox, 0, width - 1), qx1 = clampi(x1 - ox, 0, width - 1);
                const int qy0 = clampi(y0 - oy, 0, height - 1), qy1 = clampi(y1 - oy, 0, height - 1);
                float u4[PIX], u4_mq[PIX];
                if (spatial) {
                    // One map serves both: the weights of the tile and of its mirror.
                    const int rx0 = min(x0, qx0), ry0 = min(y0, qy0);
#if SPATIAL_A2
                    // Pad the union to the maximum extent already reserved in smem.
                    // Interior reach includes this margin. Edge loads clamp as usual.
                    const int rx1 = rx0 + TW + a - 1, ry1 = ry0 + TH + a - 1;
#else
                    const int rx1 = max(x1, qx1), ry1 = max(y1, qy1);
#endif
                    tile_weights(dm, hs, wt, center, center, ox, oy, rx0, ry0, rx1, ry1, tid, interior, stride,
                                 origin, plane, 0ul);
                    const int rw = rx1 - rx0 + 1;
                    [[unroll]] for (int k = 0; k < PIX; ++k) {
                        const int mx = clampi(x[k] - ox, 0, width - 1), my = clampi(y[k] - oy, 0, height - 1);
                        u4[k] = inside[k] ? smem[wt + uint((y[k] - ry0) * rw + x[k] - rx0)] : 0.0f;
                        u4_mq[k] = inside[k] ? smem[wt + uint((my - ry0) * rw + mx - rx0)] : 0.0f;
                    }
                } else {
                    // Floats from the maps' start to offset o's map (64-bit: (2a + 1)^2 planes).
                    const int index = (oy + a) * span + ox + a;
#ifdef PARTIAL_MAPS
                    const bool cached = i != -PARTIAL_GAP || index < CACHED_OFFSETS;
#else
                    const bool cached = true;
#endif
                    const uint64_t map = uint64_t(index) * uint64_t(frame_plane) * 4ul;
                    // The frame before saved this map wherever p + o is inside the image (uniform
                    // in the workgroup, so the barriers in tile_weights are reached by all).
                    if (cached && load_map(i) != 0ul && x0 + ox >= 0 && x1 + ox < width && y0 + oy >= 0 && y1 + oy < height) {
                        [[unroll]] for (int k = 0; k < PIX; ++k) {
                            u4[k] = inside[k] ? Floats(load_map(i) + map).v[y[k] * width + x[k]] : 0.0f;
                        }
                    } else {
                        tile_weights(dm, hs, wt, center, bwd, ox, oy, x0, y0, x1, y1, tid, interior, stride, origin,
                                     plane, 0ul);
                        [[unroll]] for (int k = 0; k < PIX; ++k) {
                            u4[k] = inside[k] ? smem[wt + uint((y[k] - y0) * (x1 - x0 + 1) + x[k] - x0)] : 0.0f;
                        }
                    }
                    // A completely clamped tile has no image point of its own
                    // in this map. Keep the local values, but suppress the store.
                    const bool owns_map = x1 >= ox && y1 >= oy && x0 - ox < width && y0 - oy < height;
                    const uint64_t save = cached && owns_map && save_map(i) != 0ul ? save_map(i) + map : 0ul;
#if DIRECT_UV
                    if (interior) {
                        forward_weights(dm, hs, fwd, center, ox, oy, qx0, qy0, tid, save, u4_mq);
                    } else
#endif
                    {
                        tile_weights(dm, hs, wt, fwd, center, ox, oy, qx0, qy0, qx1, qy1, tid, interior, stride, origin,
                                     plane, save);
                        [[unroll]] for (int k = 0; k < PIX; ++k) {
                            const int mx = clampi(x[k] - ox, 0, width - 1), my = clampi(y[k] - oy, 0, height - 1);
                            u4_mq[k] = inside[k] ? smem[wt + uint((my - qy0) * (qx1 - qx0 + 1) + mx - qx0)] : 0.0f;
                        }
                    }
                }
                [[unroll]] for (int k = 0; k < PIX; ++k) {
                    if (!inside[k]) continue;
                    const int px = clampi(x[k] + ox, 0, width - 1), py = clampi(y[k] + oy, 0, height - 1);
                    const int mx = clampi(x[k] - ox, 0, width - 1), my = clampi(y[k] - oy, 0, height - 1);
                    weight[k] += u4[k] + u4_mq[k];
                    max_weight[k] = max(max(u4[k], u4_mq[k]), max_weight[k]);
                    // The averaged planes: the windows when they are the reference, else the frames.
                    float b0, b1 = 0.0f, b2 = 0.0f, f0, f1 = 0.0f, f2 = 0.0f;
#if IMG
                    if (own_src) {
                        const int pq = py * stride + px - origin, mq = my * stride + mx - origin;
                        b0 = smem[bwd + uint(pq)];
                        f0 = smem[fwd + uint(mq)];
                        if (CHANNELS > 1) {
                            b1 = smem[bwd + uint(plane + pq)];
                            f1 = smem[fwd + uint(plane + mq)];
                        }
                        if (CHANNELS > 2) {
                            b2 = smem[bwd + uint(2 * plane + pq)];
                            f2 = smem[fwd + uint(2 * plane + mq)];
                        }
                    } else
#endif
                    {
                        const uint pq = uint(py * width + px), mq = uint(my * width + mx);
                        const uint fp = uint(frame_plane);
#if PACKED_UV
                        const vec2 back = decode_uv(bwd_frame, uv_word(bwd_frame, pq));
                        const vec2 front = decode_uv(fwd_frame, uv_word(fwd_frame, mq));
                        b0 = back.x;
                        b1 = back.y;
                        f0 = front.x;
                        f1 = front.y;
#else
                        b0 = Floats(pc.frames).v[bwd_frame + pq];
                        f0 = Floats(pc.frames).v[fwd_frame + mq];
                        if (CHANNELS > 1) {
                            b1 = Floats(pc.frames).v[bwd_frame + fp + pq];
                            f1 = Floats(pc.frames).v[fwd_frame + fp + mq];
                        }
                        if (CHANNELS > 2) {
                            b2 = Floats(pc.frames).v[bwd_frame + 2u * fp + pq];
                            f2 = Floats(pc.frames).v[fwd_frame + 2u * fp + mq];
                        }
#endif
                    }
                    sum0[k] += u4[k] * b0 + u4_mq[k] * f0;
                    if (CHANNELS > 1) sum1[k] += u4[k] * b1 + u4_mq[k] * f1;
                    if (CHANNELS > 2) sum2[k] += u4[k] * b2 + u4_mq[k] * f2;
                }
            }
        }
