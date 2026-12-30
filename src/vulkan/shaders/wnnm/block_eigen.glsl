// SPDX-License-Identifier: GPL-2.0-only
// Symmetric eigendecomposition of a 32 x 32 matrix on one 32-invocation
// workgroup, the GLSL port of nss_cuda's block_eigen<float, true> with divide
// and conquer (block_tridiag.cuh; only the divide-and-conquer branch, which
// is what the Gram kernels take at 17 to 32 patches): Householder
// tridiagonalization, divide and conquer on the tridiagonal matrix (Cuppen;
// dlaed2's deflation, the vectors of Gu and Eisenstat; leaves of at most 16
// solved by warp_eigen on the warp), then the reflectors applied to the
// vectors. Every sum has a fixed order: run-to-run identical.
//
// The workgroup is one 32-lane warp (WARP_L 32; native or emulated), so
// nss_cuda's __syncthreads and __syncwarp are both sync() here. Storage: a
// (the matrix, then the vectors, one per row) s_g, the reflectors s_v, fast
// s_fast (N), slow s_slow (2 N for d and e), all shared; the divide and
// conquer's scratch in device memory at `dc`, its
// integers stored as float bits.
//
// Needs: N == 32, common/warp.glsl (WARP_L 32), wnnm/common.glsl (Scratch),
// shared float s_g[N * N], s_v[] (full rows or four-reflector panels),
// s_fast[N], s_slow[2 * N].
#ifndef NSS_VK_WNNM_BLOCK_EIGEN_GLSL
#define NSS_VK_WNNM_BLOCK_EIGEN_GLSL

#if N != 32
#error block_eigen.glsl serves N = 32
#endif

const int kWarpEigen = 16;
const float kWarpEigenSettled = 1e-8f;
const float kEps = 1.2e-7f;

void sync() {
    // The divide and conquer's device scratch is workgroupcoherent (Vulkan
    // memory model): a workgroup barrier with acquire-release semantics on
    // buffer and shared memory makes its writes available and visible.
    controlBarrier(gl_ScopeWorkgroup, gl_ScopeWorkgroup, gl_StorageSemanticsBuffer | gl_StorageSemanticsShared,
                   gl_SemanticsAcquireRelease | gl_SemanticsMakeAvailable | gl_SemanticsMakeVisible);
}

float copysign_f(float x, float y) {
    return uintBitsToFloat((floatBitsToUint(x) & 0x7fffffffu) | (floatBitsToUint(y) & 0x80000000u));
}

// The optimized merge uses registers. Its leaves start from d and e
// and write s_g directly. Only the vectors (DV) remain in device
// scratch. The generic merge also uses two matrices
// (DM). Integers occupy float cells as raw bits. Workgroup coherence
// allows local caching under the Vulkan memory model.
uint64_t g_dc;
layout(buffer_reference, std430, buffer_reference_align = 4) workgroupcoherent buffer DcCells { float v[]; };
#if defined(G32_OPTIMIZED)
const int kDvBase = 0;
#else
const int kDvBase = 2 * N * N;
#endif
#define DM(i) DcCells(g_dc).v[(i)]
#define DV(i) DcCells(g_dc).v[kDvBase + (i)]
#define DVI(i) floatBitsToInt(DcCells(g_dc).v[kDvBase + (i)])
#define SET_DVI(i, value) DcCells(g_dc).v[kDvBase + (i)] = intBitsToFloat(value)

// ---------------------------------------------------------------- warp_eigen
// Cyclic Jacobi for one 16-by-16 tridiagonal leaf at offset lo on the
// warp, in registers (nss_cuda's warp_eigen, block_jacobi.cuh): the pairs of
// a round are (2j, 2j + 1), the indices move between rounds as in the circle
// method, lane (ja, jb) holds the rows of pair ja at the columns of pairs jb
// and jb + 4 of g and v. The eigenvectors go to rows of s_g and
// the eigenvalues at vb (in no order).

// The columns of pairs (jb, jb + 4) of one row move one step along the ring.
void warp_eigen_move_columns(inout float u0, inout float u1, inout float u2, inout float u3, int jb, int down, int up) {
    const float even0 = w_shfl_f(jb == 0 ? u1 : u0, down);
    const float even1 = w_shfl_f(jb == 3 ? u0 : u2, down);
    const float odd0 = w_shfl_f(jb == 0 ? u3 : u1, up);
    const float odd1 = w_shfl_f(u3, up);
    u0 = jb == 0 ? u0 : even0;
    u1 = odd0;
    u3 = jb == 3 ? u2 : odd1;
    u2 = even1;
}

void warp_eigen(int lo, int vb) {
    const int k = 16;
    const int lane = w_index() & 31;
    const int ja = lane & 7, jb = lane >> 3;
    const int r0 = 2 * ja;
    // Cell (dr, b), index dr * 4 + b: row r0 + dr, column 2 (jb + 4 (b >> 1)) + (b & 1).
    float x[8], y[8];
    float trace = 0.0f;
    for (int i = 0; i < k; ++i) trace += abs(s_slow[lo + i]);  // identical on every lane
    [[unroll]] for (int dr = 0; dr < 2; ++dr) {
        [[unroll]] for (int b = 0; b < 4; ++b) {
            const int r = r0 + dr, c = 2 * (jb + 4 * (b >> 1)) + (b & 1);
            x[dr * 4 + b] = r == c ? s_slow[lo + r] :
                                c == r + 1 ? s_slow[N + lo + r] :
                                r == c + 1 ? s_slow[N + lo + c] : 0.0f;
            y[dr * 4 + b] = r == c ? 1.0f : 0.0f;
        }
    }
    sync();
    const float tolerance = 1e-7f;
    const float floor_ = tolerance * trace / float(k);
    // The diagonal block of pair j is on lane j + 8 (j & 3), in its block j >> 2.
    const bool diagonal = jb == (ja & 3);
    const bool slot2 = (ja >> 2) != 0;  // slot = 2 (ja >> 2)
    const int from_a = ja + 8 * (ja & 3), from_b = 9 * jb, from_d = 9 * jb + 4;
    const int down = ja + 8 * ((jb + 3) & 3), up = ja + 8 * ((jb + 1) & 3);  // along jb
    const int before = (lane & ~7) | ((ja + 7) & 7), after = (lane & ~7) | ((ja + 1) & 7);  // along ja
    for (int sweep = 0; sweep < 30; ++sweep) {
        bool large = false;
        [[unroll]] for (int round = 0; round < kWarpEigen - 1; ++round) {
            float c = 1.0f, sn = 0.0f;
            if (diagonal) {
                const float app = slot2 ? x[2] : x[0], apq = slot2 ? x[3] : x[1], aqq = slot2 ? x[7] : x[5];
                if (apq * apq > tolerance * tolerance * abs(app * aqq) && abs(apq) > floor_) {
                    const float dx = aqq - app, dy = 2.0f * apq;
                    const float square = fma(dx, dx, dy * dy);
                    const float hyp = square * inversesqrt(square);
                    const float t = (copysign_f(dy, dx) * copysign_f(1.0f, dy)) / (abs(dx) + hyp);
                    const float one = fma(t, t, 1.0f);
                    float inverse = inversesqrt(one);
                    inverse = inverse * (1.5f - 0.5f * one * inverse * inverse);
                    c = inverse;
                    sn = t * inverse;
                    large = large || apq * apq > kWarpEigenSettled * abs(app * aqq);
                }
            }
            const float ca = w_shfl_f(c, from_a), sa = w_shfl_f(sn, from_a);
            const float cb = w_shfl_f(c, from_b), sb = w_shfl_f(sn, from_b);
            const float cd = w_shfl_f(c, from_d), sd = w_shfl_f(sn, from_d);
            // g: columns, then rows; v: columns.
            [[unroll]] for (int dr = 0; dr < 2; ++dr) {
                float p = x[dr * 4], q = x[dr * 4 + 1];
                x[dr * 4] = cb * p - sb * q;
                x[dr * 4 + 1] = sb * p + cb * q;
                p = x[dr * 4 + 2];
                q = x[dr * 4 + 3];
                x[dr * 4 + 2] = cd * p - sd * q;
                x[dr * 4 + 3] = sd * p + cd * q;
                p = y[dr * 4];
                q = y[dr * 4 + 1];
                y[dr * 4] = cb * p - sb * q;
                y[dr * 4 + 1] = sb * p + cb * q;
                p = y[dr * 4 + 2];
                q = y[dr * 4 + 3];
                y[dr * 4 + 2] = cd * p - sd * q;
                y[dr * 4 + 3] = sd * p + cd * q;
            }
            [[unroll]] for (int b = 0; b < 4; ++b) {
                const float p = x[b], q = x[4 + b];
                x[b] = ca * p - sa * q;
                x[4 + b] = sa * p + ca * q;
            }
            // The move: columns of g and v, then rows of g.
            warp_eigen_move_columns(x[0], x[1], x[2], x[3], jb, down, up);
            warp_eigen_move_columns(x[4], x[5], x[6], x[7], jb, down, up);
            warp_eigen_move_columns(y[0], y[1], y[2], y[3], jb, down, up);
            warp_eigen_move_columns(y[4], y[5], y[6], y[7], jb, down, up);
            [[unroll]] for (int b = 0; b < 4; ++b) {
                const float even = w_shfl_f(ja == 0 ? x[4 + b] : x[b], before);
                const float odd = w_shfl_f(x[4 + b], after);
                const float stay = x[b];
                x[b] = ja == 0 ? stay : even;
                x[4 + b] = ja == 7 ? stay : odd;
            }
        }
        // Converged after a sweep whose rotations were all small. An exact
        // count (not w_any, which the emulated layer answers true): the
        // sweeps taken change the bits.
        if (w_ballot(large) == 0u) break;
    }
    if (diagonal) {
        if (r0 < k) DV(vb + r0) = slot2 ? x[2] : x[0];
        if (r0 + 1 < k) DV(vb + r0 + 1) = slot2 ? x[7] : x[5];
    }
    [[unroll]] for (int dr = 0; dr < 2; ++dr) {
        [[unroll]] for (int b = 0; b < 4; ++b) {
            const int r = r0 + dr, c = 2 * (jb + 4 * (b >> 1)) + (b & 1);
            s_g[(lo + c) * N + lo + r] = y[dr * 4 + b];
        }
    }
    sync();
}

// ------------------------------------------------------------ block_eigen_dc
// The scratch's arrays (offsets in floats), as nss_cuda's.
const int kK = N, kK2 = N * N;
const int kU = 0, kTmp = kK2;  // DM
const int kLam = 0;            // DV from here
const int kDs = kLam + kK, kZs = kDs + kK, kKd = kZs + kK, kKz = kKd + kK, kDd = kKz + kK, kTau = kDd + kK;
const int kZh = kTau + kK, kInv = kZh + kK, kRc = kInv + kK, kNewlam = kRc + 2 * kK;
const int kSrc = kNewlam + kK, kKsrc = kSrc + kK, kDsrc = kKsrc + kK, kOrg = kDsrc + kK, kRr = kOrg + kK;
const int kCounts = kRr + 2 * kK;

// The reflectors are zero-padded once before the leaf solves.
#ifdef G32_FUSED
// As in block_tridiag.cuh, panel b packs four reflector tails for
// columns 4*b+1 .. N-1. The preceding panels span b*(N+1-2*b)
// quads. Keep explicit zeros within each quad, even for a missing row.
int panel_index(int j, int c) {
    const int b = j / 4;
    return 4 * (b * (N + 1 - 2 * b) + c - 4 * b - 1) + j % 4;
}
float reflector(int j, int c) { return s_v[panel_index(j, c)]; }
#else
float reflector(int j, int c) { return s_v[j * kK + c]; }
#endif

#if defined(G32_OPTIMIZED) && !WARP_EMULATED
// The two lanes owning a row are eight apart in the same half
// subgroup. Rotate the columns as in warp_eigen_move_columns.
void paired_move_columns(inout float v[16], int parity) {
    [[unroll]] for (int dr = 0; dr < 2; ++dr) {
        const int first = dr * 8;
        float tmp[8];
        [[unroll]] for (int i = 0; i < 8; i += 2) {
            const float even = i == 0 ? v[first + 1] : parity != 0 ? v[first + max(0, i - 2)] : v[first + i];
            const float odd = parity != 0 ? v[first + i + 1] : v[first + min(i + 3, 7)];
            tmp[i] = w_xor_f(even, 8);
            tmp[i + 1] = w_xor_f(odd, 8);
        }
        tmp[0] = parity == 0 ? v[first] : tmp[0];
        tmp[7] = parity == 1 ? v[first + 6] : tmp[7];
        [[unroll]] for (int i = 0; i < 8; ++i) v[first + i] = tmp[i];
    }
}

// One native subgroup holds two independent 16-row leaves. Each lane
// owns two rows (2*ja and 2*ja+1) of four column pairs of parity jb.
// Keep warp_eigen's rotation order and convergence test for each leaf.
void warp_eigen_pair(int vb) {
    const int k = kWarpEigen, lane = w_index();
    const int lo = lane & 16, ja = lane & 7, jb = (lane >> 3) & 1;
    const int from_a = lo + ja + 8 * (ja & 1);
    const int before = (lane & ~7) | ((ja + 7) & 7), after = (lane & ~7) | ((ja + 1) & 7);
    float x[16], y[16], trace = 0.0f;
    [[unroll]] for (int i = 0; i < k; ++i) trace += abs(s_slow[lo + i]);
    [[unroll]] for (int dr = 0; dr < 2; ++dr) {
        [[unroll]] for (int b = 0; b < 8; ++b) {
            const int r = 2 * ja + dr, c = 2 * (jb + (b & ~1)) + (b & 1);
            x[8 * dr + b] = r == c ? s_slow[lo + r] :
                            c == r + 1 ? s_slow[kK + lo + r] :
                            r == c + 1 ? s_slow[kK + lo + c] : 0.0f;
            y[8 * dr + b] = r == c ? 1.0f : 0.0f;
        }
    }
    sync();
    const float tolerance = 1e-7f, floor_ = tolerance * trace / float(k);
    bool solving = true;
    for (int sweep = 0; sweep < 30; ++sweep) {
        bool large = false;
        [[dont_unroll]] for (int round = 0; round < k - 1; ++round) {
            float c = 1.0f, sn = 0.0f;
            if (solving && jb == (ja & 1)) {
                // The diagonal 2x2 starts at column slot ja & 6.
                const float app = (ja & 4) == 0 ? ((ja & 2) == 0 ? x[0] : x[2]) : ((ja & 2) == 0 ? x[4] : x[6]);
                const float apq = (ja & 4) == 0 ? ((ja & 2) == 0 ? x[1] : x[3]) : ((ja & 2) == 0 ? x[5] : x[7]);
                const float aqq = (ja & 4) == 0 ? ((ja & 2) == 0 ? x[9] : x[11]) : ((ja & 2) == 0 ? x[13] : x[15]);
                if (apq * apq > tolerance * tolerance * abs(app * aqq) && abs(apq) > floor_) {
                    const float dx = aqq - app, dy = 2.0f * apq;
                    const float square = fma(dx, dx, dy * dy);
                    const float hyp = square * inversesqrt(square);
                    const float t = (copysign_f(dy, dx) * copysign_f(1.0f, dy)) / (abs(dx) + hyp);
                    const float one = fma(t, t, 1.0f);
                    float inverse = inversesqrt(one);
                    inverse = inverse * (1.5f - 0.5f * one * inverse * inverse);
                    c = inverse;
                    sn = t * inverse;
                    large = large || apq * apq > kWarpEigenSettled * abs(app * aqq);
                }
            }
            subgroupBarrier();
            const float ca = w_shfl_f(c, from_a), sa = w_shfl_f(sn, from_a);
            [[unroll]] for (int b = 0; b < 8; b += 2) {
                const float cb = w_shfl_f(c, lo + 9 * jb + b);
                const float sb = w_shfl_f(sn, lo + 9 * jb + b);
                [[unroll]] for (int dr = 0; dr < 2; ++dr) {
                    const int idx = 8 * dr + b;
                    const float p = x[idx], q = x[idx + 1], u = y[idx], v = y[idx + 1];
                    x[idx] = solving ? cb * p - sb * q : p;
                    x[idx + 1] = solving ? sb * p + cb * q : q;
                    y[idx] = solving ? cb * u - sb * v : u;
                    y[idx + 1] = solving ? sb * u + cb * v : v;
                }
            }
            [[unroll]] for (int b = 0; b < 8; ++b) {
                const float p = x[b], q = x[8 + b];
                x[b] = solving ? ca * p - sa * q : p;
                x[8 + b] = solving ? sa * p + ca * q : q;
            }
            subgroupBarrier();
            paired_move_columns(x, jb);
            paired_move_columns(y, jb);
            [[unroll]] for (int b = 0; b < 8; ++b) {
                const float even = w_shfl_f(ja == 0 ? x[8 + b] : x[b], before);
                const float odd = w_shfl_f(x[8 + b], after);
                const float stay = x[b];
                x[b] = ja == 0 ? stay : even;
                x[8 + b] = ja == 7 ? stay : odd;
            }
        }
        // A settled half still takes part in the shuffles. Its values
        // pass through unmodified and return to their original slots
        // after all 15 rounds, even if the other half needs more sweeps.
        const uint large_mask = w_ballot(large);
        solving = (large_mask & (0xffffu << uint(lo))) != 0u;
        if (large_mask == 0u) break;
    }
    [[unroll]] for (int dr = 0; dr < 2; ++dr) {
        [[unroll]] for (int b = 0; b < 8; ++b) {
            const int r = 2 * ja + dr, c = 2 * (jb + (b & ~1)) + (b & 1);
            if (r == c) DV(vb + lo + r) = x[dr * 8 + b];
            s_g[(lo + c) * N + lo + r] = y[dr * 8 + b];
        }
    }
}
#endif

// d (s_slow[0 .. k)), e (s_slow[k .. 2k)): the tridiagonal matrix; on return d
// holds the eigenvalues (no order) and s_g the vectors, one per row.
void block_eigen_dc() {
    const int k = kK, lane = w_index(), lanes = 32;
    // s_g's contents are not read: the vectors in the tridiagonal basis, rows.
    // This shader always solves a 32-by-32 matrix, including padded
    // short groups. The split is exactly two 16-by-16 leaves.
    const int leaves = 2;
    sync();
    // The tears: T = diag(T1 - |b| e_last e_last', T2 - |b| e_0 e_0') + |b| v v'.
    for (int p = 1 + lane; p < leaves; p += lanes) {
        const int s = p * kWarpEigen;
        const float b = abs(s_slow[k + s - 1]);
        s_slow[s - 1] -= b;
        s_slow[s] -= b;
    }
    for (int i = lane; i < k * k; i += lanes) s_g[i] = 0.0f;
    sync();
    // The two 16-by-16 leaves start directly from d/e and publish
    // their vectors to the disjoint diagonal blocks of the parent.
#if defined(G32_OPTIMIZED) && !WARP_EMULATED
    if (PAIR_LEAVES != 0) {
        warp_eigen_pair(kLam);
    } else
#endif
    {
        for (int lo = 0; lo < k; lo += kWarpEigen) {
            if (USED == kWarpEigen + 1 && lo == kWarpEigen) {
                // Only the first diagonal cell of the second leaf can be
                // nonzero. The tear was already applied to that cell.
                if (lane >= kWarpEigen) {
                    DV(kLam + lane) = s_slow[lane];
                    s_g[lane * k + lane] = 1.0f;
                }
            } else {
                warp_eigen(lo, kLam + lo);
            }
        }
    }
    sync();
    {
        // One merge, node 0, at the start of every work vector.
        const int p = 0, lo = 0, mid = kWarpEigen, n = k;
        // z' v in the children's vectors, over sqrt 2 (|v| = sqrt 2), by value.
        for (int j = lane; j < k; j += lanes) {
            const int t = j - lo;
            const float beta = s_slow[k + mid - 1];
            const float w = (j < mid ? s_g[j * k + mid - 1] : copysign_f(1.0f, beta) * s_g[j * k + mid]) * 0.70710678118654752f;
            const float mine = DV(kLam + j);
            int rank = 0;
            for (int q = 0; q < n; ++q) {
                const float other = DV(kLam + lo + q);
                rank += (other < mine || (other == mine && q < t)) ? 1 : 0;
            }
            DV(kDs + lo + rank) = mine;
            DV(kZs + lo + rank) = w;
            SET_DVI(kSrc + lo + rank, j);
        }
        sync();
        // Deflation, one invocation a node.
        if (lane == 0) {
            const float rho = 2.0f * abs(s_slow[k + mid - 1]);
            float dmax = 0.0f, zmax = 0.0f;
            for (int i = 0; i < n; ++i) dmax = max(dmax, abs(DV(kDs + lo + i))), zmax = max(zmax, abs(DV(kZs + lo + i)));
            // dlaed2's tolerance, on the scale of D + rho z z'.
            const float tol = 8.0f * kEps * max(dmax, rho * zmax);
            int kept = 0, dropped = 0, rotations = 0, prev = -1;
            for (int i = 0; i < n; ++i) {
                if (rho * abs(DV(kZs + lo + i)) <= tol) {
                    DV(kDd + lo + dropped) = DV(kDs + lo + i);
                    SET_DVI(kDsrc + lo + dropped, DVI(kSrc + lo + i));
                    ++dropped;
                    continue;
                }
                if (prev >= 0) {
                    const float zi = DV(kZs + lo + i), zp = DV(kZs + lo + prev);
                    const float h = sqrt(zi * zi + zp * zp);
                    const float c = zi / h, s = -zp / h;
                    const float di = DV(kDs + lo + i), dp = DV(kDs + lo + prev);
                    if (abs((di - dp) * c * s) <= tol) {
                        DV(kZs + lo + i) = h;
                        DV(kRc + 2 * (lo + rotations)) = c;
                        DV(kRc + 2 * (lo + rotations) + 1) = s;
                        SET_DVI(kRr + 2 * (lo + rotations), DVI(kSrc + lo + prev));
                        SET_DVI(kRr + 2 * (lo + rotations) + 1, DVI(kSrc + lo + i));
                        ++rotations;
                        const float low = dp * c * c + di * s * s;
                        DV(kDs + lo + i) = dp * s * s + di * c * c;
                        DV(kDd + lo + dropped) = low;
                        SET_DVI(kDsrc + lo + dropped, DVI(kSrc + lo + prev));
                        ++dropped;
                    } else {
                        DV(kKd + lo + kept) = dp;
                        DV(kKz + lo + kept) = zp;
                        SET_DVI(kKsrc + lo + kept, DVI(kSrc + lo + prev));
                        ++kept;
                    }
                }
                prev = i;
            }
            if (prev >= 0) {
                DV(kKd + lo + kept) = DV(kDs + lo + prev);
                DV(kKz + lo + kept) = DV(kZs + lo + prev);
                SET_DVI(kKsrc + lo + kept, DVI(kSrc + lo + prev));
                ++kept;
            }
            float total = 0.0f;
            // From here zs holds kz^2, and inv[lo] their sum until the norms.
            for (int i = 0; i < kept; ++i) {
                const float kz = DV(kKz + lo + i);
                DV(kZs + lo + i) = kz * kz;
                total += kz * kz;
            }
            SET_DVI(kCounts + 2 * p, kept);
            SET_DVI(kCounts + 2 * p + 1, rotations);
            DV(kInv + lo) = total;
        }
        sync();
        // The roots of 1 + rho sum kz^2 / (kd - x), one an invocation, as tau
        // from the nearer pole kd[o]; Newton on tau f(tau) inside a bracket.
        for (int j = lane; j < k; j += lanes) {
            const int t = j - lo, kept = DVI(kCounts + 2 * p);
            if (t >= kept) {
                DV(kNewlam + j) = DV(kDd + lo + t - kept);
                continue;
            }
            const float rho = 2.0f * abs(s_slow[k + mid - 1]);
            int o = t;
            float low = 0.0f, high = rho * DV(kInv + lo);
            if (t + 1 < kept) {
                const float half_ = (DV(kKd + lo + t + 1) - DV(kKd + lo + t)) / 2.0f;
                float f = 1.0f;
                for (int l = 0; l < kept; ++l) f += rho * DV(kZs + lo + l) * (1.0f / ((DV(kKd + lo + l) - DV(kKd + lo + t)) - half_));
                if (f >= 0.0f) {
                    high = half_;
                } else {
                    o = t + 1;
                    low = (DV(kKd + lo + t) - DV(kKd + lo + t + 1)) / 2.0f;
                    high = 0.0f;
                }
            }
            float x = (low + high) / 2.0f;
            const float wo = rho * DV(kZs + lo + o), origin = DV(kKd + lo + o);
            for (int iteration = 0; iteration < 60; ++iteration) {
                float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (int l = 0; l < kept; ++l) {
                    if (l == o) continue;
                    const float rr = 1.0f / ((DV(kKd + lo + l) - origin) - x), q = DV(kZs + lo + l) * rr;
                    s1 += q;
                    s2 += q * rr;
                    s3 += abs(q);
                }
                const float h = x * (1.0f + rho * s1) - wo;
                if (abs(h) <= 4.0f * kEps * (abs(x) * (1.0f + rho * s3) + wo)) break;
                if ((h > 0.0f) == (x > 0.0f)) {
                    high = x;
                } else {
                    low = x;
                }
                float next = x - h / (1.0f + rho * s1 + x * rho * s2);
                if (!(next > low && next < high)) next = (low + high) / 2.0f;
                if (next == x) break;
                x = next;
            }
            SET_DVI(kOrg + j, o);
            DV(kTau + j) = x;
            DV(kNewlam + j) = origin + x;
        }
        sync();
        // Weights consistent with the roots (Gu and Eisenstat); the deflating
        // rotations of the vectors, one column an invocation.
        for (int j = lane; j < k; j += lanes) {
            const int t = j - lo, kept = DVI(kCounts + 2 * p);
            if (t < kept) {
                const float rho = 2.0f * abs(s_slow[k + mid - 1]);
                const float kdt = DV(kKd + lo + t);
                float prod = -((kdt - DV(kKd + lo + DVI(kOrg + j))) - DV(kTau + j)) / rho;
                for (int q = 0; q < kept; ++q) {
                    if (q != t)
                        prod *= ((kdt - DV(kKd + lo + DVI(kOrg + lo + q))) - DV(kTau + lo + q)) * (1.0f / (kdt - DV(kKd + lo + q)));
                }
                DV(kZh + j) = copysign_f(sqrt(max(prod, 0.0f)), DV(kKz + j));
            }
            const int rotations = DVI(kCounts + 2 * p + 1);
            for (int r = 0; r < rotations; ++r) {
                const float cc = DV(kRc + 2 * (lo + r)), ss = DV(kRc + 2 * (lo + r) + 1);
                const int xi = DVI(kRr + 2 * (lo + r)) * k + j, yi = DVI(kRr + 2 * (lo + r) + 1) * k + j;
                const float px = s_g[xi], py = s_g[yi];
                s_g[xi] = cc * px + ss * py;
                s_g[yi] = cc * py - ss * px;
            }
        }
        sync();
#if defined(G32_OPTIMIZED)
        // Keep each new eigenvector in its owning invocation until every
        // invocation has consumed the old rows. Retain the original sum order.
        const int kept = DVI(kCounts);
        float merged[32];
        [[unroll]] for (int q = 0; q < 32; ++q) merged[q] = 0.0f;
        if (lane < kept) {
            const float origin = DV(kKd + DVI(kOrg + lane)), x = DV(kTau + lane);
            float norm = 0.0f;
            for (int i = 0; i < kept; ++i) {
                const float w = DV(kZh + i) * (1.0f / ((DV(kKd + i) - origin) - x));
                norm += w * w;
                const int from = DVI(kKsrc + i) * 32;
                [[unroll]] for (int q = 0; q < 32; ++q) merged[q] += w * s_g[from + q];
            }
            const float scale = inversesqrt(norm);
            [[unroll]] for (int q = 0; q < 32; ++q) merged[q] *= scale;
        } else {
            const int from = DVI(kDsrc + lane - kept) * 32;
            [[unroll]] for (int q = 0; q < 32; ++q) merged[q] = s_g[from + q];
        }
        sync();
        [[unroll]] for (int q = 0; q < 32; ++q) s_g[lane * 32 + q] = merged[q];
#else
        // The secular vectors, scaled to unit length in the product.
        for (int j = lane; j < k; j += lanes) {
            const int t = j - lo, kept = DVI(kCounts + 2 * p);
            if (t >= kept) continue;
            const int row = kU + lo * k + t * kept;
            const float origin = DV(kKd + lo + DVI(kOrg + j)), x = DV(kTau + j);
            float norm = 0.0f;
            for (int i = 0; i < kept; ++i) {
                const float v = DV(kZh + lo + i) * (1.0f / ((DV(kKd + lo + i) - origin) - x));
                DM(row + i) = v;
                norm += v * v;
            }
            DV(kInv + j) = inversesqrt(norm);
        }
        sync();
        // New rows: the kept vectors times the secular vectors, then the
        // deflated ones; four columns an item.
        const int width_quads = (k + 3) / 4 + 1;
        for (int item = lane; item < k * width_quads; item += lanes) {
            const int j = item / width_quads, c0 = (item % width_quads) * 4;
            const int t = j - lo, kept = DVI(kCounts + 2 * p);
            if (c0 >= n) continue;
            float acc[4] = float[4](0.0f, 0.0f, 0.0f, 0.0f);
            if (t < kept) {
                const int row = kU + lo * k + t * kept;
                for (int i = 0; i < kept; ++i) {
                    const float w = DM(row + i);
                    const int from = DVI(kKsrc + lo + i) * k + lo + c0;
                    [[unroll]] for (int q = 0; q < 4; ++q) {
                        if (c0 + q < n) acc[q] += w * s_g[from + q];
                    }
                }
                const float scale = DV(kInv + j);
                [[unroll]] for (int q = 0; q < 4; ++q) acc[q] *= scale;
            } else {
                const int from = DVI(kDsrc + lo + t - kept) * k + lo + c0;
                [[unroll]] for (int q = 0; q < 4; ++q) {
                    if (c0 + q < n) acc[q] = s_g[from + q];
                }
            }
            const int to = kTmp + lo * k + t * n + c0;
            [[unroll]] for (int q = 0; q < 4; ++q) {
                if (c0 + q < n) DM(to + q) = acc[q];
            }
        }
        sync();
        for (int j = 0; j < k; ++j) {  // a row a warp: every row in turn
            for (int c = lane & 31; c < n; c += 32) s_g[j * k + lo + c] = DM(kTmp + lo * k + (j - lo) * n + c);
        }
#endif
        for (int j = lane; j < k; j += lanes) DV(kLam + j) = DV(kNewlam + j);
        sync();
    }
    // a <- z Q^T = z H_{k - 3} ... H_0, four reflectors per step.
    // Only the leading USED columns can have nonzero components.
    // Keep all k eigenvectors and the physical k-column row stride.
    const int steps = (USED - 2 + 3) / 4;
    // Tau is still in s_fast. The merge is finished with d and e, so
    // s_slow has 64 free floats for up to 8 * 6 pairwise products.
    for (int i = lane; i < steps * 6; i += lanes) {
        // The pairs (m, o): (1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2).
        const int b = i / 6, pair = i % 6;
        const int m = pair < 1 ? 1 : pair < 3 ? 2 : 3, o = pair - (m * (m - 1)) / 2;
        float sum = 0.0f;
        for (int c = 4 * b + 1; c < USED; ++c) sum += reflector(4 * b + m, c) * reflector(4 * b + o, c);
        s_slow[i] = sum;
    }
    sync();
    {
        // Row by row: one invocation a row (k = 32 lanes), from a column
        // skewed by the row so that the rows read different banks.
        const int r = lane;
        const int rowb = r * k;
        // Every omitted reflector component is +0. Track its effect
        // on the sign of a zero once, then apply it to the whole suffix.
        float padding = -0.0f;
        for (int b = steps - 1; b >= 0; --b) {
            const int j = 4 * b, len = USED - j - 1;
            // The original cyclic walk starts modulo the full row. A
            // start in the padded suffix wraps to the first live term.
            const int start = r % (k - j - 1);
            const int skew = start < len ? start : 0;
            float dot[4] = float[4](0.0f, 0.0f, 0.0f, 0.0f);
            for (int t = 0, c = j + 1 + skew; t < len; ++t) {
                const float x = s_g[rowb + c];
                [[unroll]] for (int m = 0; m < 4; ++m) dot[m] += x * reflector(j + m, c);
                if (++c == USED) c = j + 1;
            }
            // H_{j + 3} first: each scale takes off what the ones before it
            // moved along its vector.
            const int f = 6 * b;
            const float s3 = s_fast[j + 3] * dot[3];
            const float s2 = s_fast[j + 2] * (dot[2] - s3 * s_slow[f + 5]);
            const float s1 = s_fast[j + 1] * (dot[1] - s3 * s_slow[f + 4] - s2 * s_slow[f + 2]);
            const float s0 = s_fast[j] * (dot[0] - s3 * s_slow[f + 3] - s2 * s_slow[f + 1] - s1 * s_slow[f]);
            if (USED < k) {
                padding = fma(-s3, 0.0f, padding);
                padding = fma(-s2, 0.0f, padding);
                padding = fma(-s1, 0.0f, padding);
                padding = fma(-s0, 0.0f, padding);
            }
            for (int t = 0, c = j + 1 + skew; t < len; ++t) {
                float x = s_g[rowb + c];
                x = fma(-s3, reflector(j + 3, c), x);
                x = fma(-s2, reflector(j + 2, c), x);
                x = fma(-s1, reflector(j + 1, c), x);
                x = fma(-s0, reflector(j, c), x);
                s_g[rowb + c] = x;
                if (++c == USED) c = j + 1;
            }
        }
        for (int c = USED; c < k; ++c) s_g[rowb + c] += padding;
    }
    sync();
    for (int i = lane; i < k; i += lanes) s_slow[i] = DV(kLam + i);
    // The following projection can now reuse this group's device scratch.
    sync();
}

// -------------------------------------------------------------- block_eigen
// s_g: symmetric 32 x 32 (row-major, both triangles); on return its
// eigenvectors, one per row, and the eigenvalues in s_slow[0 .. 32) (no
// order). s_v takes the reflectors. The divide-and-conquer branch of
// nss_cuda's block_eigen<float, true>: the rank-2 update only over the columns
// beyond j, with products that are not contracted, so that both triangles
// keep the same bits.
void block_eigen(uint64_t dc) {
    g_dc = dc;
    const int k = N, lane = w_index();
    const int row = lane;  // one invocation a row (32 lanes)
    for (int j = 0; j + 2 < USED; ++j) {
        const int x = j * k;  // row j of s_g
        float tau = 0.0f, alpha = 0.0f, u0 = 0.0f, mine = 0.0f, p = 0.0f;
        if (row >= j && row < USED) {
            // Keep the original traversal of each sum. The norm starts
            // at j + 2 and the independent row dot starts at its diagonal.
            const int mine_row = row * k;
            int col = row;
            float tail = 0.0f, row_dot = 0.0f;
            row_dot += s_g[mine_row + col] * s_g[x + col];
            for (int c = j + 2; c < USED; ++c) {
                if (++col == USED) col = j + 1;
                tail += s_g[x + c] * s_g[x + c];
                row_dot += s_g[mine_row + col] * s_g[x + col];
            }
            const float x0 = s_g[x + j + 1];
            const float norm = sqrt(tail + x0 * x0);
            const float h = tail + x0 * x0 + abs(x0) * norm;
            alpha = x0;
            u0 = x0;
            if (tail > 0.0f && h > 1e-30f) {
                alpha = x0 > 0.0f ? -norm : norm;
                u0 = x0 - alpha;
                tau = 1.0f / h;
            }
            if (row > j && tau != 0.0f) {
                mine = row == j + 1 ? u0 : s_g[x + row];
                float sum = row_dot;
                sum += s_g[mine_row + j + 1] * (u0 - x0);
                p = tau * sum;
            }
        }
#if !WARP_EMULATED
        subgroupBarrier();
#endif
        const float dot = w_sum_f(p * mine);
        barrier();  // the Householder phase exchanges only shared data
        if (row >= j && row < USED) {
            if (row > j) s_fast[row] = p - 0.5f * tau * dot * mine;
            if (row == j + 1) {
                s_g[x + j + 1] = u0;
                s_slow[k + j] = alpha;
            }
            if (row == j) {
                s_slow[j] = s_g[x + j];
                s_g[x + j] = tau;
            }
        }
        barrier();
        // Write a contiguous row across lanes. Both triangles still get
        // the same separately rounded products and sum.
        const int low = j + 1, high = USED;
        if (row > j && row < USED && s_g[x + j] != 0.0f) {
            const float ui = s_g[x + row], wi = s_fast[row];
            for (int c = low; c < high; ++c) {
                const float uc = s_g[x + c], wc = s_fast[c];
                precise float m1 = ui * wc;
                precise float m2 = wi * uc;
                precise float update = m1 + m2;
                precise float value = s_g[c * k + row] - update;
                s_g[c * k + row] = value;
            }
        }
        barrier();
    }
    // For the omitted zero-tail reflectors tau is zero. Retain
    // all 32 eigenvalues and the original split into two leaves.
    if (row >= USED - 2 && row < k - 2) {
        s_slow[row] = s_g[row * k + row];
        s_slow[row + k] = s_g[row * k + row + 1];
        s_g[row * k + row] = 0.0f;
    }
    barrier();
    // The rank-two updates are complete. Reuse s_fast for tau and
    // materialize zeros up to each pivot and for empty or absent rows.
    const float tau = row + 2 < k ? s_g[row * k + row] : 0.0f;
    s_fast[row] = tau;
    for (int t = 0, c = row; t < k; ++t) {
        const float value = s_g[row * k + c];
#ifdef G32_FUSED
        if (c > 4 * (row / 4)) s_v[panel_index(row, c)] = c > row && tau != 0.0f ? value : 0.0f;
#else
        s_v[row * k + c] = c > row && tau != 0.0f ? value : 0.0f;
#endif
        if (row + 2 >= k && c == row) {
            s_slow[row] = value;
            if (row + 1 == k) s_slow[k + row] = 0.0f;
        } else if (row + 2 >= k && c == row + 1) {
            s_slow[k + row] = value;
        }
        if (++c == k) c = 0;
    }
    barrier();
    block_eigen_dc();
}

#endif  // NSS_VK_WNNM_BLOCK_EIGEN_GLSL
