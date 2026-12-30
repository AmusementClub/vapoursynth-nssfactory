// SPDX-License-Identifier: GPL-2.0-only
// Parallel cyclic Jacobi eigendecomposition for the matrices of one workgroup
// (nss_cuda's block_jacobi<float, KN>, block_jacobi.cuh): each round rotates
// the disjoint index pairs of a round-robin schedule, so the rotations of a
// round commute and the result does not depend on scheduling; g then takes
// J^T g J and v takes v J. Every matrix of the workgroup has KN = N and its
// own g, v and cs (s_g, s_v, s_cs at gb, gb, cb). The workgroup votes
// with a single ballot in WNNM_WARP_SOLVE or records the last rotation
// by atomic max on s_flag. Sweeps stop when no matrix rotates. Further
// sweeps leave a converged matrix unchanged. Called by the whole workgroup.
//
// Needs: N (even), shared float s_g[], s_v[], s_cs[] and, outside
// WNNM_WARP_SOLVE, shared int s_flag.
#ifndef NSS_VK_WNNM_BLOCK_JACOBI_GLSL
#define NSS_VK_WNNM_BLOCK_JACOBI_GLSL

// Pair `pair` of round `round` in a round-robin schedule over K indices.
void jacobi_schedule(int round, int pair, int K, out int p, out int q) {
    int a = round + pair;
    if (a >= K - 1) a -= K - 1;
    int b = round - pair;
    if (b < 0) b += K - 1;
    if (pair == 0) b = K - 1;
    p = min(a, b);
    q = max(a, b);
}

float copysign_one(float x) { return uintBitsToFloat(0x3f800000u | (floatBitsToUint(x) & 0x80000000u)); }

// g (row-major N x N at s_g[gb]) to its eigenvalues on the diagonal, v
// (s_v[gb]) to the eigenvectors (column i for eigenvalue i), from v = I with
// `identity`, else from the v given (MCWNNM's ADMM goes on from the last
// step's vectors); lane: invocation index within the matrix.
void block_jacobi(int gb, int cb, int lane, bool identity) {
    const int k = N, hk = N / 2;
#ifdef WNNM_JACOBI_PAIR
    // Both halves of a native 16-lane segment solve their own pair.
    // Only one half publishes it for the rotations of the rows.
    const bool repeat_rotation = true;
#else
    const bool repeat_rotation = false;
#endif
    const int row_step = 2;
#ifdef WNNM_JACOBI_PAIR
    // Keep one column of V per lane for the whole solve. This path is
    // entered only by the two native 16-lane WNNM matrices.
    float column[N];
    [[unroll]] for (int i = 0; i < N; ++i)
        column[i] = identity ? (i == lane ? 1.0f : 0.0f) : s_v[gb + i * N + lane];
#else
    for (int e = lane; identity && e < k * k; e += row_step * hk) s_v[gb + e] = (e / k == e % k) ? 1.0f : 0.0f;
#endif
    const float tolerance = 1e-7f;
    barrier();
    float trace = 0.0f;
    for (int i = 0; i < k; ++i) trace += abs(s_g[gb + i * k + i]);  // identical on every invocation
    const float floor_ = tolerance * trace / float(k);
    const int row_first = lane / hk, mine = lane % hk;
    for (int sweep = 0; sweep < 30; ++sweep) {
#ifdef WNNM_WARP_SOLVE
        bool rotated = false;
#else
        if (gl_LocalInvocationIndex == 0u) s_flag = 0;  // one writer (nss_cuda: every matrix's lane 0)
        barrier();
#endif
        for (int round = 0; round < k - 1; ++round) {
#ifdef WNNM_WARP_SOLVE
            bool pair_rotated = false;
#endif
            int p, q;
            float c = 1.0f, sn = 0.0f;
            if (repeat_rotation || lane < hk) {
                jacobi_schedule(round, repeat_rotation ? mine : lane, k, p, q);
                const float apq = s_g[gb + p * k + q], app = s_g[gb + p * k + p], aqq = s_g[gb + q * k + q];
                if (abs(apq) > tolerance * sqrt(abs(app * aqq)) && abs(apq) > floor_) {
                    const float theta = (aqq - app) / (2.0f * apq);
                    const float t = copysign_one(theta) / (abs(theta) + sqrt(theta * theta + 1.0f));
                    c = 1.0f / sqrt(t * t + 1.0f);
                    sn = t * c;
#ifdef WNNM_WARP_SOLVE
                    pair_rotated = true;
#else
                    // The round rotated: atomically (lanes of a round store at
                    // once; plain stores of one value would still race).
                    if (!repeat_rotation || lane < hk) atomicMax(s_flag, round + 1);
#endif
                }
                if (!repeat_rotation || lane < hk) {
                    s_cs[cb + 2 * lane] = c;
                    s_cs[cb + 2 * lane + 1] = sn;
                }
            }
            barrier();
            // No pair of this round rotates: nothing to apply (the barrier
            // stays: the next round writes what this test reads).
#ifdef WNNM_WARP_SOLVE
            // One native subgroup covers both 16-lane matrices. Use
            // the whole ballot, including an idle last segment, so
            // both halves take the same branches around barriers.
            if (subgroupBallot(pair_rotated).x == 0u) {
                barrier();
                continue;
            }
            rotated = true;
#else
            if (s_flag != round + 1) {
                barrier();
                continue;
            }
#endif
            if (!repeat_rotation) {
                c = s_cs[cb + 2 * mine];
                sn = s_cs[cb + 2 * mine + 1];
                jacobi_schedule(round, mine, k, p, q);
            }
#ifdef WNNM_JACOBI_PAIR
            // The last column is paired with the round index. For all
            // other columns the pair number is the shorter cyclic distance
            // to that index. Both columns need the old vector elements.
            const int distance = lane == N - 1 ? 0 : abs(lane - round);
            const int pair = min(distance, N - 1 - distance);
            subgroupBarrier();
            const int peer = int(w_shfl(uint(p + q), pair)) - lane;
            const float cc = s_cs[cb + 2 * pair], ss = s_cs[cb + 2 * pair + 1];
            // Collect every peer element before the lane-dependent arithmetic.
            // This keeps the shuffles converged and preserves the two
            // expressions used by the shared-memory vector update.
            float other[N];
            [[unroll]] for (int j = 0; j < N; ++j) other[j] = w_shfl_f(column[j], peer);
            [[unroll]] for (int j = 0; j < N; ++j) {
                const float value = column[j];
                column[j] = lane < peer ? cc * value - ss * other[j] : ss * other[j] + cc * value;
            }
#endif
            [[unroll]] for (int i = 0; i < k / row_step; ++i) {
                const int row = row_first + row_step * i;
#ifndef WNNM_JACOBI_PAIR
                if (repeat_rotation || sn != 0.0f) {
                    const float vip = s_v[gb + row * k + p], viq = s_v[gb + row * k + q];
                    s_v[gb + row * k + p] = c * vip - sn * viq;
                    s_v[gb + row * k + q] = sn * vip + c * viq;
                }
#endif
                if (row < hk) {
                    // Rows (pr, qr) of the pair `row`, columns (p, q).
                    const float cr = s_cs[cb + 2 * row], sr = s_cs[cb + 2 * row + 1];
                    if (repeat_rotation || sn != 0.0f || sr != 0.0f) {
                        int pr, qr;
                        jacobi_schedule(round, row, k, pr, qr);
                        float a = s_g[gb + pr * k + p], b = s_g[gb + pr * k + q];
                        float d = s_g[gb + qr * k + p], e = s_g[gb + qr * k + q];
                        if (repeat_rotation || sn != 0.0f) {
                            const float ap = c * a - sn * b, aq = sn * a + c * b;
                            const float dp = c * d - sn * e, dq = sn * d + c * e;
                            a = ap;
                            b = aq;
                            d = dp;
                            e = dq;
                        }
                        if (repeat_rotation || sr != 0.0f) {
                            const float ap = cr * a - sr * d, dp = sr * a + cr * d;
                            const float bp = cr * b - sr * e, ep = sr * b + cr * e;
                            a = ap;
                            d = dp;
                            b = bp;
                            e = ep;
                        }
                        s_g[gb + pr * k + p] = a;
                        s_g[gb + pr * k + q] = b;
                        s_g[gb + qr * k + p] = d;
                        s_g[gb + qr * k + q] = e;
                    }
                }
            }
            barrier();
        }
#ifdef WNNM_WARP_SOLVE
        if (!rotated) break;
#else
        // Every invocation takes the sweep's verdict before lane 0 may reset it.
        const int rotated = s_flag;
        barrier();
        if (rotated == 0) break;
#endif
    }
#ifdef WNNM_JACOBI_PAIR
    [[unroll]] for (int i = 0; i < N; ++i) s_v[gb + i * N + lane] = column[i];
    barrier();
#endif
}

#endif  // NSS_VK_WNNM_BLOCK_JACOBI_GLSL
