// SPDX-License-Identifier: GPL-2.0-only
#include "nss/avx2_policy.hpp"
#include "cpu/wnnm/jacobi8.hpp"
#include "cpu/wnnm/numerics.hpp"
#include "cpu/hwy_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "cpu/wnnm/jacobi8.cpp"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace nss {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

#if defined(NSS_WNNM_CROSS_JACOBI)
#if HWY_TARGET == HWY_AVX2
// GCC can otherwise reassociate the dot products and change the stopping
// sweep. Lambda bodies require the same flags as the enclosing function.
#pragma GCC push_options
#pragma GCC optimize("no-fast-math", "fp-contract=off")
template <int n>
void CrossJacobiImpl(float** R, float** U, float** S, float** Vt) {
    const hn::ScalableTag<float> d;
    using Vec = decltype(hn::Zero(d));
    Vec u[n][n], v[n][n], norm[n];
    const Vec zero = hn::Zero(d), one = hn::Set(d, 1.f);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            alignas(32) float t[8];
            for (int k = 0; k < 8; ++k) t[k] = R[k][j * n + i];
            u[j][i] = hn::Load(d, t);
            v[j][i] = i == j ? one : zero;
        }
    }
    // Each SIMD lane owns a different group. Reproduce the eight partial
    // sums and reduction tree of the original single-matrix AVX2 dot.
    auto dot = [&](const Vec* a, const Vec* b)
                   __attribute__((always_inline, optimize("no-fast-math", "fp-contract=off"))) {
                       Vec z[8];
                       for (int j = 0; j < 8; ++j) {
                           z[j] = hn::Mul(a[j], b[j]);
                           for (int i = j + 8; i < n; i += 8) z[j] = hn::MulAdd(a[i], b[i], z[j]);
                       }
                       for (int j = 0; j < 4; ++j) z[j] = hn::Add(z[j], z[j + 4]);
                       return hn::Add(hn::Add(z[0], z[3]), hn::Add(z[1], z[2]));
                   };
    Vec maximum = zero;
    for (int j = 0; j < n; ++j) {
        norm[j] = dot(u[j], u[j]);
        maximum = hn::Max(maximum, norm[j]);
    }
    const Vec floor = hn::Mul(maximum, hn::Set(d, detail::kSvdRankFloorSquared));
    auto live = hn::Eq(one, one);
    for (int sweep = 0; sweep < 32; ++sweep) {
        auto rotated = hn::Gt(zero, one);
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const Vec a = norm[p], b = norm[q];
                const auto valid = hn::And(live, hn::And(hn::Gt(a, floor), hn::Gt(b, floor)));
                if (hn::AllFalse(d, valid)) continue;
                const Vec ab = dot(u[p], u[q]);
                const auto mask = hn::And(
                    valid, hn::Gt(hn::Abs(ab),
                                  hn::Mul(hn::Set(d, detail::kJacobiCorrelationTolerance), hn::Sqrt(hn::Mul(a, b)))));
                if (hn::AllFalse(d, mask)) continue;
                rotated = hn::Or(rotated, mask);
                const Vec delta = hn::IfThenElse(mask, hn::Mul(hn::Sub(b, a), hn::Set(d, 0.5f)), one);
                const Vec cross = hn::IfThenElseZero(mask, ab);
                const Vec scale = hn::Max(hn::Abs(delta), hn::Abs(cross));
                const Vec x = hn::Div(delta, scale), y = hn::Div(cross, scale);
                const Vec len = hn::Sqrt(hn::MulAdd(x, x, hn::Mul(y, y)));
                const Vec t = hn::Div(y, hn::Add(x, hn::CopySign(len, x)));
                const Vec den = hn::MulAdd(t, t, one);
                // Match the reciprocal square root refinement in JacobiSvdN.
                const Vec r = hn::ApproximateReciprocalSqrt(den);
                const Vec cs = hn::IfThenElse(
                    mask, hn::Mul(hn::MulAdd(hn::Mul(den, r), r, hn::Set(d, -3.f)), hn::Mul(r, hn::Set(d, -0.5f))),
                    one);
                const Vec sn = hn::Mul(cs, t);
                auto rotate = [&](Vec* x0, Vec* x1)
                                  __attribute__((always_inline, optimize("no-fast-math", "fp-contract=off"))) {
                                      for (int i = 0; i < n; ++i) {
                                          const Vec l = x0[i], h = x1[i];
                                          x0[i] = hn::NegMulAdd(sn, h, hn::Mul(cs, l));
                                          x1[i] = hn::MulAdd(sn, l, hn::Mul(cs, h));
                                      }
                                  };
                rotate(u[p], u[q]);
                rotate(v[p], v[q]);
                const Vec cc = hn::Mul(cs, cs), ss = hn::Mul(sn, sn), sc = hn::Mul(cs, sn), twice = hn::Add(ab, ab);
                norm[p] = hn::Max(zero, hn::MulAdd(cc, a, hn::NegMulAdd(sc, twice, hn::Mul(ss, b))));
                norm[q] = hn::Max(zero, hn::MulAdd(ss, a, hn::MulAdd(sc, twice, hn::Mul(cc, b))));
            }
        }
        live = rotated;
        if (hn::AllFalse(d, live)) break;
        for (int j = 0; j < n; ++j) norm[j] = dot(u[j], u[j]);
    }
    alignas(32) float values[n][8];
    for (int j = 0; j < n; ++j) {
        const Vec s = hn::IfThenElseZero(hn::Gt(norm[j], floor), hn::Sqrt(norm[j]));
        hn::Store(s, d, values[j]);
        const auto active = hn::Gt(s, hn::Set(d, 1e-20f));
        const Vec inv = hn::IfThenElseZero(active, hn::Div(one, hn::IfThenElse(active, s, one)));
        for (auto& z : u[j]) z = hn::Mul(z, inv);
    }
    for (int k = 0; k < 8; ++k) {
        int order[n];
        for (int a = 0; a < n; ++a) order[a] = a;
        for (int a = 0; a < n; ++a) {
            int best = a;
            for (int b = a + 1; b < n; ++b)
                if (values[order[b]][k] > values[order[best]][k]) best = b;
            std::swap(order[a], order[best]);
            const int j = order[a];
            S[k][a] = values[j][k];
            for (int i = 0; i < n; ++i) {
                U[k][a * 64 + i] = hn::ExtractLane(u[j][i], k);
                Vt[k][i * n + a] = hn::ExtractLane(v[j][i], k);
            }
        }
    }
}
#pragma GCC pop_options
#endif

bool CrossJacobiAvailable() { return HWY_TARGET == HWY_AVX2; }

void CrossJacobi(int n, float** r, float** u, float** s, float** vt) {
#if HWY_TARGET == HWY_AVX2
    if (n == 16)
        CrossJacobiImpl<16>(r, u, s, vt);
    else
        CrossJacobiImpl<32>(r, u, s, vt);
#else
    (void)n;
    (void)r;
    (void)u;
    (void)s;
    (void)vt;
#endif
}
#endif

void JacobiSvd8(const float* A, int lda, float* U, int ldu, float* S, float* Vt, int ldvt, float* V) {
    alignas(32) float U8[64];
    alignas(32) float V8[64];
    if (lda == 8) {
        std::memcpy(U8, A, 64 * sizeof(float));
    } else {
        for (int j = 0; j < 8; ++j) {
            for (int i = 0; i < 8; ++i) {
                U8[i + j * 8] = A[i + j * lda];
            }
        }
    }
    std::memset(V8, 0, 64 * sizeof(float));
    for (int i = 0; i < 8; ++i) {
        V8[i + i * 8] = 1.f;
    }

    float max_norm = 0.f;
    for (int col = 0; col < 8; ++col) {
        float norm = 0.f;
        for (int row = 0; row < 8; ++row) norm += U8[row + col * 8] * U8[row + col * 8];
        max_norm = std::max(max_norm, norm);
    }
    const float rank_floor = max_norm * detail::kSvdRankFloorSquared;
#if HWY_MAX_BYTES >= 32
    {
        const hn::FixedTag<float, 8> d;
        using VW = hn::Vec<hn::FixedTag<float, 8>>;
        VW u[8];
        VW vv[8];
        float nrm[8];
        const hn::FixedTag<float, 4> d4;
        auto hsum8 = [&](VW vec) {
            auto x = hn::Add(hn::LowerHalf(d4, vec), hn::UpperHalf(d4, vec));
            x = hn::Add(x, hn::Reverse2(d4, x));
            x = hn::Add(x, hn::Reverse(d4, x));
            return hn::GetLane(x);
        };
        for (int j = 0; j < 8; ++j) {
            u[j] = hn::Load(d, U8 + j * 8);
            vv[j] = hn::Load(d, V8 + j * 8);
            nrm[j] = hsum8(hn::Mul(u[j], u[j]));
        }
        static constexpr int kPair[7][4][2] = {
            {{0, 1}, {2, 3}, {4, 5}, {6, 7}}, {{0, 2}, {1, 3}, {4, 6}, {5, 7}}, {{0, 3}, {1, 2}, {4, 7}, {5, 6}},
            {{0, 4}, {1, 5}, {2, 6}, {3, 7}}, {{0, 5}, {1, 4}, {2, 7}, {3, 6}}, {{0, 6}, {1, 7}, {2, 4}, {3, 5}},
            {{0, 7}, {1, 6}, {2, 5}, {3, 4}},
        };
        for (int sweep = 0; sweep < 32; ++sweep) {
            bool rotated = false;
            for (int rnd = 0; rnd < 7; ++rnd) {
                VW upv[4];
                VW uqv[4];
                float apq[4];
                float app[4];
                float aqq[4];
                int pidx[4];
                int qidx[4];
                for (int k = 0; k < 4; ++k) {
                    const int p = kPair[rnd][k][0];
                    const int q = kPair[rnd][k][1];
                    pidx[k] = p;
                    qidx[k] = q;
                    upv[k] = u[p];
                    uqv[k] = u[q];
                    app[k] = nrm[p];
                    aqq[k] = nrm[q];
                    apq[k] = hsum8(hn::Mul(upv[k], uqv[k]));
                }
                for (int k = 0; k < 4; ++k) {
                    if (app[k] <= rank_floor || aqq[k] <= rank_floor || std::fabs(apq[k]) <= detail::kJacobiCorrelationTolerance * std::sqrt(app[k] * aqq[k])) {
                        continue;
                    }
                    const int p = pidx[k];
                    const int q = qidx[k];
                    rotated = true;
                    const float t = detail::jacobi_tangent(app[k], aqq[k], apq[k]);
                    const float cs = 1.f / std::sqrt(1.f + t * t);
                    const float sn = cs * t;
                    const auto vcs = hn::Set(d, cs);
                    const auto vsn = hn::Set(d, sn);
                    u[p] = hn::Sub(hn::Mul(vcs, upv[k]), hn::Mul(vsn, uqv[k]));
                    u[q] = hn::Add(hn::Mul(vsn, upv[k]), hn::Mul(vcs, uqv[k]));
                    const VW vp = vv[p];
                    const VW vq = vv[q];
                    vv[p] = hn::Sub(hn::Mul(vcs, vp), hn::Mul(vsn, vq));
                    vv[q] = hn::Add(hn::Mul(vsn, vp), hn::Mul(vcs, vq));
                    // Orthogonal rotation: update the two squared norms in
                    // closed form (as the batched WNNM/NCSR Jacobi does). The
                    // sweep-end refresh below absorbs cancellation for
                    // rank-deficient groups.
                    const float c2 = cs * cs, s2 = sn * sn, cs2 = 2.f * cs * sn;
                    nrm[p] = std::max(c2 * app[k] - cs2 * apq[k] + s2 * aqq[k], 0.f);
                    nrm[q] = std::max(s2 * app[k] + cs2 * apq[k] + c2 * aqq[k], 0.f);
                }
            }
            for (int j = 0; j < 8; ++j) {
                nrm[j] = hsum8(hn::Mul(u[j], u[j]));
            }
            if (!rotated) {
                break;
            }
        }
        for (int j = 0; j < 8; ++j) {
            const float nrmj = nrm[j] > rank_floor ? std::sqrt(nrm[j]) : 0.f;
            S[j] = nrmj;
            if (nrmj > 1e-20f) {
                u[j] = hn::Mul(u[j], hn::Set(d, 1.f / nrmj));
            } else {
                u[j] = hn::Zero(d);
            }
            hn::Store(u[j], d, U8 + j * 8);
            hn::Store(vv[j], d, V8 + j * 8);
        }
    }
#elif HWY_TARGET == HWY_NEON || HWY_TARGET == HWY_NEON_WITHOUT_AES
    const hn::CappedTag<float, 4> d4;
    for (int sweep = 0; sweep < 32; ++sweep) {
        bool rotated = false;
        for (int p = 0; p < 7; ++p) {
            for (int q = p + 1; q < 8; ++q) {
                const auto p0 = hn::LoadU(d4, U8 + p * 8);
                const auto p1 = hn::LoadU(d4, U8 + p * 8 + 4);
                const auto q0 = hn::LoadU(d4, U8 + q * 8);
                const auto q1 = hn::LoadU(d4, U8 + q * 8 + 4);
                const float app = hn::ReduceSum(d4, hn::Add(hn::Mul(p0, p0), hn::Mul(p1, p1)));
                const float aqq = hn::ReduceSum(d4, hn::Add(hn::Mul(q0, q0), hn::Mul(q1, q1)));
                const float apq = hn::ReduceSum(d4, hn::Add(hn::Mul(p0, q0), hn::Mul(p1, q1)));
                if (app <= rank_floor || aqq <= rank_floor || std::fabs(apq) <= detail::kJacobiCorrelationTolerance * std::sqrt(app * aqq)) {
                    continue;
                }
                rotated = true;
                const float t = detail::jacobi_tangent(app, aqq, apq);
                const float cs = 1.f / std::sqrt(1.f + t * t);
                const float sn = cs * t;
                const auto vcs = hn::Set(d4, cs), vsn = hn::Set(d4, sn);
                for (int i = 0; i < 8; i += 4) {
                    const auto up = hn::LoadU(d4, U8 + i + p * 8);
                    const auto uq = hn::LoadU(d4, U8 + i + q * 8);
                    hn::StoreU(hn::Sub(hn::Mul(vcs, up), hn::Mul(vsn, uq)), d4, U8 + i + p * 8);
                    hn::StoreU(hn::Add(hn::Mul(vsn, up), hn::Mul(vcs, uq)), d4, U8 + i + q * 8);
                    const auto vp = hn::LoadU(d4, V8 + i + p * 8);
                    const auto vq = hn::LoadU(d4, V8 + i + q * 8);
                    hn::StoreU(hn::Sub(hn::Mul(vcs, vp), hn::Mul(vsn, vq)), d4, V8 + i + p * 8);
                    hn::StoreU(hn::Add(hn::Mul(vsn, vp), hn::Mul(vcs, vq)), d4, V8 + i + q * 8);
                }
            }
        }
        if (!rotated) {
            break;
        }
    }
    for (int j = 0; j < 8; ++j) {
        float nrm = 0.f;
        for (int i = 0; i < 8; ++i) {
            nrm += U8[i + j * 8] * U8[i + j * 8];
        }
        nrm = nrm > rank_floor ? std::sqrt(nrm) : 0.f;
        S[j] = nrm;
        if (nrm > 1e-20f) {
            const float inv = 1.f / nrm;
            for (int i = 0; i < 8; ++i) {
                U8[i + j * 8] *= inv;
            }
        } else {
            for (int i = 0; i < 8; ++i) U8[i + j * 8] = 0.f;
        }
    }
#else
    for (int sweep = 0; sweep < 32; ++sweep) {
        bool rotated = false;
        for (int p = 0; p < 7; ++p) {
            for (int q = p + 1; q < 8; ++q) {
                float app = 0.f, aqq = 0.f, apq = 0.f;
                for (int i = 0; i < 8; ++i) {
                    const float up = U8[i + p * 8];
                    const float uq = U8[i + q * 8];
                    app += up * up;
                    aqq += uq * uq;
                    apq += up * uq;
                }
                if (app <= rank_floor || aqq <= rank_floor || std::fabs(apq) <= detail::kJacobiCorrelationTolerance * std::sqrt(app * aqq)) {
                    continue;
                }
                rotated = true;
                const float t = detail::jacobi_tangent(app, aqq, apq);
                const float cs = 1.f / std::sqrt(1.f + t * t);
                const float sn = cs * t;
                for (int i = 0; i < 8; ++i) {
                    const float up = U8[i + p * 8];
                    const float uq = U8[i + q * 8];
                    U8[i + p * 8] = cs * up - sn * uq;
                    U8[i + q * 8] = sn * up + cs * uq;
                    const float vp = V8[i + p * 8];
                    const float vq = V8[i + q * 8];
                    V8[i + p * 8] = cs * vp - sn * vq;
                    V8[i + q * 8] = sn * vp + cs * vq;
                }
            }
        }
        if (!rotated) {
            break;
        }
    }
    for (int j = 0; j < 8; ++j) {
        float nrm = 0.f;
        for (int i = 0; i < 8; ++i) {
            nrm += U8[i + j * 8] * U8[i + j * 8];
        }
        nrm = nrm > rank_floor ? std::sqrt(nrm) : 0.f;
        S[j] = nrm;
        if (nrm > 1e-20f) {
            const float inv = 1.f / nrm;
            for (int i = 0; i < 8; ++i) {
                U8[i + j * 8] *= inv;
            }
        } else {
            for (int i = 0; i < 8; ++i) U8[i + j * 8] = 0.f;
        }
    }
#endif

    for (int a = 0; a < 8; ++a) {
        int best = a;
        for (int b = a + 1; b < 8; ++b) {
            if (S[b] > S[best]) {
                best = b;
            }
        }
        if (best != a) {
            std::swap(S[a], S[best]);
            float tmp[8];
            std::memcpy(tmp, U8 + a * 8, 8 * sizeof(float));
            std::memcpy(U8 + a * 8, U8 + best * 8, 8 * sizeof(float));
            std::memcpy(U8 + best * 8, tmp, 8 * sizeof(float));
            std::memcpy(tmp, V8 + a * 8, 8 * sizeof(float));
            std::memcpy(V8 + a * 8, V8 + best * 8, 8 * sizeof(float));
            std::memcpy(V8 + best * 8, tmp, 8 * sizeof(float));
        }
    }

    if (ldu == 8) {
        std::memcpy(U, U8, 64 * sizeof(float));
    } else {
        for (int j = 0; j < 8; ++j) {
            for (int i = 0; i < 8; ++i) {
                U[i + j * ldu] = U8[i + j * 8];
            }
        }
    }
    std::memcpy(V, V8, 64 * sizeof(float));
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            Vt[i + j * ldvt] = V8[j + i * 8];
        }
    }
}

static float DotN(const float* a, const float* b, int n) {
    const hn::ScalableTag<float> d;
    const int N = static_cast<int>(hn::Lanes(d));
    auto acc0 = hn::Zero(d);
    auto acc1 = hn::Zero(d);
    auto acc2 = hn::Zero(d);
    auto acc3 = hn::Zero(d);
    int i = 0;
    for (; i + 4 * N <= n; i += 4 * N) {
        acc0 = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), acc0);
        acc1 = hn::MulAdd(hn::LoadU(d, a + i + N), hn::LoadU(d, b + i + N), acc1);
        acc2 = hn::MulAdd(hn::LoadU(d, a + i + 2 * N), hn::LoadU(d, b + i + 2 * N), acc2);
        acc3 = hn::MulAdd(hn::LoadU(d, a + i + 3 * N), hn::LoadU(d, b + i + 3 * N), acc3);
    }
    auto acc = hn::Add(hn::Add(acc0, acc1), hn::Add(acc2, acc3));
    for (; i + N <= n; i += N) {
        acc = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), acc);
    }
    float s = hn::ReduceSum(d, acc);
    for (; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

static void AxpyN(float* y, const float* x, float a, int n) {
    const hn::ScalableTag<float> d;
    const int N = static_cast<int>(hn::Lanes(d));
    const auto va = hn::Set(d, a);
    int i = 0;
    for (; i + 4 * N <= n; i += 4 * N) {
        hn::StoreU(hn::MulAdd(va, hn::LoadU(d, x + i), hn::LoadU(d, y + i)), d, y + i);
        hn::StoreU(hn::MulAdd(va, hn::LoadU(d, x + i + N), hn::LoadU(d, y + i + N)), d, y + i + N);
        hn::StoreU(hn::MulAdd(va, hn::LoadU(d, x + i + 2 * N), hn::LoadU(d, y + i + 2 * N)), d, y + i + 2 * N);
        hn::StoreU(hn::MulAdd(va, hn::LoadU(d, x + i + 3 * N), hn::LoadU(d, y + i + 3 * N)), d, y + i + 3 * N);
    }
    for (; i + N <= n; i += N) {
        hn::StoreU(hn::MulAdd(va, hn::LoadU(d, x + i), hn::LoadU(d, y + i)), d, y + i);
    }
    for (; i < n; ++i) {
        y[i] += a * x[i];
    }
}

static void ApplyHouseholderCols(float* col0, int ld, int ncols, const float* v, int len, float b) {
    if (ncols < 1 || len < 1) {
        return;
    }
    const hn::ScalableTag<float> dd;
    const int NN = static_cast<int>(hn::Lanes(dd));
    int j0 = 0;
    while (j0 < ncols) {
        const int nc = ncols - j0 < 8 ? ncols - j0 : 8;
        if (len >= 8) {
            hn::Vec<hn::ScalableTag<float>> acc[8];
            float dots[8];
            for (int j = 0; j < nc; ++j) {
                acc[j] = hn::Zero(dd);
            }
            int i = 0;
            for (; i + NN <= len; i += NN) {
                const auto vv = hn::LoadU(dd, v + i);
                for (int j = 0; j < nc; ++j) {
                    acc[j] = hn::MulAdd(vv, hn::LoadU(dd, col0 + (j0 + j) * ld + i), acc[j]);
                }
            }
            for (int j = 0; j < nc; ++j) {
                float s = hn::ReduceSum(dd, acc[j]);
                for (int t = i; t < len; ++t) {
                    s += v[t] * col0[(j0 + j) * ld + t];
                }
                dots[j] = b * s;
            }
            i = 0;
            for (; i + NN <= len; i += NN) {
                const auto vv = hn::LoadU(dd, v + i);
                for (int j = 0; j < nc; ++j) {
                    float* wj = col0 + (j0 + j) * ld + i;
                    hn::StoreU(hn::MulAdd(hn::Set(dd, -dots[j]), vv, hn::LoadU(dd, wj)), dd, wj);
                }
            }
            for (int t = i; t < len; ++t) {
                for (int j = 0; j < nc; ++j) {
                    col0[(j0 + j) * ld + t] -= dots[j] * v[t];
                }
            }
        } else {
            for (int j = 0; j < nc; ++j) {
                float* wj = col0 + (j0 + j) * ld;
                const float f = b * DotN(v, wj, len);
                AxpyN(wj, v, -f, len);
            }
        }
        j0 += nc;
    }
}

// One-sided Jacobi SVD of an n x n matrix (9 <= n <= kSvdMaxN) with the scalar
// jacobi_svd_n's cyclic pair order, tolerance, rank floor, sweep limit,
// normalization and descending sort; the column dot products and rotations
// run along the column in vectors (columns zero-padded to a multiple of the
// vector, which no rotation changes), and the squared norms follow each
// rotation in closed form within a sweep (as JacobiSvd8). The order inside
// the dot products and the norms differ from the scalar loops
// (numeric-equivalent track).
void JacobiSvdN(int n, const float* A, int lda, float* U, int ldu, float* S, float* Vt, int ldvt) {
    const hn::ScalableTag<float> d;
    const int N = static_cast<int>(hn::Lanes(d));
    const int P = (n + N - 1) / N * N;
    constexpr int kMaxP = kSvdMaxN + 64;  // the widest vector rounds n up by at most a vector
    HWY_ALIGN float Up[kSvdMaxN * kMaxP];
    HWY_ALIGN float Vp[kSvdMaxN * kMaxP];
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < P; ++i) {
            Up[i + j * P] = i < n ? A[i + j * lda] : 0.f;
            Vp[i + j * P] = i == j ? 1.f : 0.f;
        }
    }
    const auto dot = [&](const float* a, const float* b) {
        auto acc = hn::Zero(d);
        for (int i = 0; i < P; i += N) acc = hn::MulAdd(hn::Load(d, a + i), hn::Load(d, b + i), acc);
        return hn::ReduceSum(d, acc);
    };
    // Squared column norms, kept in closed form across a sweep's rotations
    // and recomputed at its end (as JacobiSvd8 and the batched Jacobi do).
    float nrm[kSvdMaxN];
    float max_norm = 0.f;
    for (int col = 0; col < n; ++col) {
        nrm[col] = dot(Up + col * P, Up + col * P);
        max_norm = std::max(max_norm, nrm[col]);
    }
    const float rank_floor = max_norm * detail::kSvdRankFloorSquared;
    for (int sweep = 0; sweep < 32; ++sweep) {
        bool rotated = false;
        for (int p = 0; p < n - 1; ++p) {
            float* const up = Up + p * P;
            float* const vp = Vp + p * P;
            for (int q = p + 1; q < n; ++q) {
                float* const uq = Up + q * P;
                const float app = nrm[p], aqq = nrm[q], apq = dot(up, uq);
                if (app <= rank_floor || aqq <= rank_floor ||
                    std::fabs(apq) <= detail::kJacobiCorrelationTolerance * std::sqrt(app * aqq)) {
                    continue;
                }
                rotated = true;
                const float t = detail::jacobi_tangent(app, aqq, apq);
                const float cs = 1.f / std::sqrt(1.f + t * t);
                const float sn = cs * t;
                const auto c = hn::Set(d, cs), s = hn::Set(d, sn);
                float* const vq = Vp + q * P;
                for (int i = 0; i < P; i += N) {
                    const auto a = hn::Load(d, up + i), b = hn::Load(d, uq + i);
                    hn::Store(hn::NegMulAdd(s, b, hn::Mul(c, a)), d, up + i);
                    hn::Store(hn::MulAdd(s, a, hn::Mul(c, b)), d, uq + i);
                    const auto x = hn::Load(d, vp + i), y = hn::Load(d, vq + i);
                    hn::Store(hn::NegMulAdd(s, y, hn::Mul(c, x)), d, vp + i);
                    hn::Store(hn::MulAdd(s, x, hn::Mul(c, y)), d, vq + i);
                }
                const float c2 = cs * cs, s2 = sn * sn, cs2 = 2.f * cs * sn;
                nrm[p] = std::max(c2 * app - cs2 * apq + s2 * aqq, 0.f);
                nrm[q] = std::max(s2 * app + cs2 * apq + c2 * aqq, 0.f);
            }
        }
        for (int col = 0; col < n; ++col) nrm[col] = dot(Up + col * P, Up + col * P);
        if (!rotated) break;
    }
    for (int j = 0; j < n; ++j) {
        float* const col = Up + j * P;
        float nrm = dot(col, col);
        nrm = nrm > rank_floor ? std::sqrt(nrm) : 0.f;
        S[j] = nrm;
        const auto scale = hn::Set(d, nrm > 1e-20f ? 1.f / nrm : 0.f);
        for (int i = 0; i < P; i += N) hn::Store(hn::Mul(hn::Load(d, col + i), scale), d, col + i);
    }
    int order[kSvdMaxN];
    for (int a = 0; a < n; ++a) order[a] = a;
    for (int a = 0; a < n; ++a) {
        int best = a;
        for (int b = a + 1; b < n; ++b) {
            if (S[order[b]] > S[order[best]]) best = b;
        }
        std::swap(order[a], order[best]);
    }
    float sorted[kSvdMaxN];
    for (int a = 0; a < n; ++a) sorted[a] = S[order[a]];
    for (int a = 0; a < n; ++a) {
        S[a] = sorted[a];
        const float* const u = Up + order[a] * P;
        const float* const v = Vp + order[a] * P;
        for (int i = 0; i < n; ++i) {
            U[i + a * ldu] = u[i];
            Vt[a + i * ldvt] = v[i];
        }
    }
}

int HouseholderQR(int m, int n, const float* A, int lda, float* Q, int ldq, float* R, int ldr, float* W, float* Vh,
                  float* beta, bool form_q) {
    if (m < n || n <= 0) {
        return -1;
    }
    const int ldw = m;
    for (int j = 0; j < n; ++j) {
        if (lda == m) {
            std::memcpy(W + j * ldw, A + j * lda, static_cast<size_t>(m) * sizeof(float));
        } else {
            for (int i = 0; i < m; ++i) {
                W[i + j * ldw] = A[i + j * lda];
            }
        }
    }
    std::memset(Vh, 0, static_cast<size_t>(m * n) * sizeof(float));
    std::memset(beta, 0, static_cast<size_t>(n) * sizeof(float));
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            R[i + j * ldr] = 0.f;
        }
    }

    for (int k = 0; k < n; ++k) {
        const int len = m - k;
        float* wcol = W + k + k * ldw;
        const float norm2 = DotN(wcol, wcol, len);
        const float norm = std::sqrt(norm2);
        if (norm < 1e-20f) {
            // A zero pivot column does not imply a zero row in later columns.
            // With no reflector, that row passes through unchanged into R.
            for (int j = k; j < n; ++j) R[k + j * ldr] = W[k + j * ldw];
            continue;
        }
        const float x0 = wcol[0];
        const float sign = (x0 >= 0.f) ? 1.f : -1.f;
        float* vcol = Vh + k + k * m;
        vcol[0] = x0 + sign * norm;
        if (len > 1) {
            std::memcpy(vcol + 1, wcol + 1, static_cast<size_t>(len - 1) * sizeof(float));
        }
        const float vtv = DotN(vcol, vcol, len);
        if (vtv < 1e-30f) {
            for (int j = k; j < n; ++j) R[k + j * ldr] = W[k + j * ldw];
            continue;
        }
        beta[k] = 2.f / vtv;
        const float b = beta[k];
        ApplyHouseholderCols(W + k + k * ldw, ldw, n - k, vcol, len, b);
        R[k + k * ldr] = -sign * norm;
        for (int j = k + 1; j < n; ++j) {
            R[k + j * ldr] = W[k + j * ldw];
        }
    }

    if (form_q && Q) {
        if (ldq == m) {
            std::memset(Q, 0, static_cast<size_t>(m * n) * sizeof(float));
        } else {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < m; ++i) {
                    Q[i + j * ldq] = 0.f;
                }
            }
        }
        for (int i = 0; i < n; ++i) {
            Q[i + i * ldq] = 1.f;
        }
        for (int k = n - 1; k >= 0; --k) {
            const float b = beta[k];
            if (b == 0.f) {
                continue;
            }
            const int len = m - k;
            float* vcol = Vh + k + k * m;
            ApplyHouseholderCols(Q + k + k * ldq, ldq, n - k, vcol, len, b);
        }
    }
    return 0;
}

void ApplyHouseholder(float* matrix, int ld, int ncols, const float* v, int len, float beta) {
    ApplyHouseholderCols(matrix, ld, ncols, v, len, beta);
}

void GemmNN(int m, int n, int k, const float* A, int lda, const float* B, int ldb, float* C, int ldc, bool avx2_enabled) {
    if (m < 1 || n < 1 || k < 0) {
        return;
    }
    // This is an overwrite product, including the empty inner dimension.
    // Do not touch A/B or output padding when reconstruction has zero rank.
    if (k == 0) {
        for (int col = 0; col < n; ++col) {
            std::fill_n(C + static_cast<std::size_t>(col) * ldc, m, 0.f);
        }
        return;
    }
    const hn::ScalableTag<float> d;
    const int N = static_cast<int>(hn::Lanes(d));
    const int mr = 4 * N;
    int j0 = 0;
    if (N == 16) {
        const int wide_mr = 2 * N;
        for (; j0 + 8 <= n && wide_mr <= m; j0 += 8) {
            for (int i0 = 0; i0 + wide_mr <= m; i0 += wide_mr) {
                auto c00 = hn::Zero(d), c01 = hn::Zero(d);
                auto c10 = hn::Zero(d), c11 = hn::Zero(d);
                auto c20 = hn::Zero(d), c21 = hn::Zero(d);
                auto c30 = hn::Zero(d), c31 = hn::Zero(d);
                auto c40 = hn::Zero(d), c41 = hn::Zero(d);
                auto c50 = hn::Zero(d), c51 = hn::Zero(d);
                auto c60 = hn::Zero(d), c61 = hn::Zero(d);
                auto c70 = hn::Zero(d), c71 = hn::Zero(d);
                for (int t = 0; t < k; ++t) {
                    const float* at = A + t * lda + i0;
                    const auto a0 = hn::LoadU(d, at);
                    const auto a1 = hn::LoadU(d, at + N);
                    const auto b0 = hn::Set(d, B[t + j0 * ldb]);
                    c00 = hn::MulAdd(a0, b0, c00);
                    c01 = hn::MulAdd(a1, b0, c01);
                    const auto b1 = hn::Set(d, B[t + (j0 + 1) * ldb]);
                    c10 = hn::MulAdd(a0, b1, c10);
                    c11 = hn::MulAdd(a1, b1, c11);
                    const auto b2 = hn::Set(d, B[t + (j0 + 2) * ldb]);
                    c20 = hn::MulAdd(a0, b2, c20);
                    c21 = hn::MulAdd(a1, b2, c21);
                    const auto b3 = hn::Set(d, B[t + (j0 + 3) * ldb]);
                    c30 = hn::MulAdd(a0, b3, c30);
                    c31 = hn::MulAdd(a1, b3, c31);
                    const auto b4 = hn::Set(d, B[t + (j0 + 4) * ldb]);
                    c40 = hn::MulAdd(a0, b4, c40);
                    c41 = hn::MulAdd(a1, b4, c41);
                    const auto b5 = hn::Set(d, B[t + (j0 + 5) * ldb]);
                    c50 = hn::MulAdd(a0, b5, c50);
                    c51 = hn::MulAdd(a1, b5, c51);
                    const auto b6 = hn::Set(d, B[t + (j0 + 6) * ldb]);
                    c60 = hn::MulAdd(a0, b6, c60);
                    c61 = hn::MulAdd(a1, b6, c61);
                    const auto b7 = hn::Set(d, B[t + (j0 + 7) * ldb]);
                    c70 = hn::MulAdd(a0, b7, c70);
                    c71 = hn::MulAdd(a1, b7, c71);
                }
                float* c0 = C + j0 * ldc + i0;
                float* c1 = C + (j0 + 1) * ldc + i0;
                float* c2 = C + (j0 + 2) * ldc + i0;
                float* c3 = C + (j0 + 3) * ldc + i0;
                float* c4 = C + (j0 + 4) * ldc + i0;
                float* c5 = C + (j0 + 5) * ldc + i0;
                float* c6 = C + (j0 + 6) * ldc + i0;
                float* c7 = C + (j0 + 7) * ldc + i0;
                hn::StoreU(c00, d, c0);
                hn::StoreU(c01, d, c0 + N);
                hn::StoreU(c10, d, c1);
                hn::StoreU(c11, d, c1 + N);
                hn::StoreU(c20, d, c2);
                hn::StoreU(c21, d, c2 + N);
                hn::StoreU(c30, d, c3);
                hn::StoreU(c31, d, c3 + N);
                hn::StoreU(c40, d, c4);
                hn::StoreU(c41, d, c4 + N);
                hn::StoreU(c50, d, c5);
                hn::StoreU(c51, d, c5 + N);
                hn::StoreU(c60, d, c6);
                hn::StoreU(c61, d, c6 + N);
                hn::StoreU(c70, d, c7);
                hn::StoreU(c71, d, c7 + N);
            }
            const int tail = (m / wide_mr) * wide_mr;
            for (int j = j0; j < j0 + 8; ++j) {
                const float* bj = B + j * ldb;
                float* cj = C + j * ldc;
                int i = tail;
                for (; i + N <= m; i += N) {
                    auto acc = hn::Zero(d);
                    for (int t = 0; t < k; ++t) {
                        acc = hn::MulAdd(hn::Set(d, bj[t]), hn::LoadU(d, A + t * lda + i), acc);
                    }
                    hn::StoreU(acc, d, cj + i);
                }
                for (; i < m; ++i) {
                    float sum = 0.f;
                    for (int t = 0; t < k; ++t) {
                        sum += A[i + t * lda] * bj[t];
                    }
                    cj[i] = sum;
                }
            }
        }
    }
#if HWY_TARGET == HWY_AVX2 && (NSS_AVX2_EXPERIMENT & 1024)
    // AVX2 has 16 vector registers. Two row vectors across four columns keep
    // eight accumulators live instead of the generic panel's sixteen.
    const int avx2_mr = 2 * N;
    for (; avx2_enabled && j0 + 4 <= n && avx2_mr <= m; j0 += 4) {
        int i0 = 0;
        for (; i0 + avx2_mr <= m; i0 += avx2_mr) {
            auto c00 = hn::Zero(d), c01 = hn::Zero(d);
            auto c10 = hn::Zero(d), c11 = hn::Zero(d);
            auto c20 = hn::Zero(d), c21 = hn::Zero(d);
            auto c30 = hn::Zero(d), c31 = hn::Zero(d);
            for (int t = 0; t < k; ++t) {
                const float* at = A + t * lda + i0;
                const auto a0 = hn::LoadU(d, at);
                const auto a1 = hn::LoadU(d, at + N);
                const auto b0 = hn::Set(d, B[t + j0 * ldb]);
                c00 = hn::MulAdd(a0, b0, c00);
                c01 = hn::MulAdd(a1, b0, c01);
                const auto b1 = hn::Set(d, B[t + (j0 + 1) * ldb]);
                c10 = hn::MulAdd(a0, b1, c10);
                c11 = hn::MulAdd(a1, b1, c11);
                const auto b2 = hn::Set(d, B[t + (j0 + 2) * ldb]);
                c20 = hn::MulAdd(a0, b2, c20);
                c21 = hn::MulAdd(a1, b2, c21);
                const auto b3 = hn::Set(d, B[t + (j0 + 3) * ldb]);
                c30 = hn::MulAdd(a0, b3, c30);
                c31 = hn::MulAdd(a1, b3, c31);
            }
            hn::StoreU(c00, d, C + j0 * ldc + i0);
            hn::StoreU(c01, d, C + j0 * ldc + i0 + N);
            hn::StoreU(c10, d, C + (j0 + 1) * ldc + i0);
            hn::StoreU(c11, d, C + (j0 + 1) * ldc + i0 + N);
            hn::StoreU(c20, d, C + (j0 + 2) * ldc + i0);
            hn::StoreU(c21, d, C + (j0 + 2) * ldc + i0 + N);
            hn::StoreU(c30, d, C + (j0 + 3) * ldc + i0);
            hn::StoreU(c31, d, C + (j0 + 3) * ldc + i0 + N);
        }
        // Preserve the existing vector/scalar tail arithmetic, including
        // non-contiguous leading dimensions and incomplete row panels.
        for (int j = j0; j < j0 + 4; ++j) {
            const float* bj = B + j * ldb;
            float* cj = C + j * ldc;
            int i = i0;
            for (; i + N <= m; i += N) {
                auto acc = hn::Zero(d);
                for (int t = 0; t < k; ++t) {
                    acc = hn::MulAdd(hn::Set(d, bj[t]), hn::LoadU(d, A + t * lda + i), acc);
                }
                hn::StoreU(acc, d, cj + i);
            }
            for (; i < m; ++i) {
                float sum = 0.f;
                for (int t = 0; t < k; ++t) {
                    sum += A[i + t * lda] * bj[t];
                }
                cj[i] = sum;
            }
        }
    }
#endif
    for (; j0 + 4 <= n && mr <= m; j0 += 4) {
        for (int i0 = 0; i0 + mr <= m; i0 += mr) {
            auto c00 = hn::Zero(d), c01 = hn::Zero(d), c02 = hn::Zero(d), c03 = hn::Zero(d);
            auto c10 = hn::Zero(d), c11 = hn::Zero(d), c12 = hn::Zero(d), c13 = hn::Zero(d);
            auto c20 = hn::Zero(d), c21 = hn::Zero(d), c22 = hn::Zero(d), c23 = hn::Zero(d);
            auto c30 = hn::Zero(d), c31 = hn::Zero(d), c32 = hn::Zero(d), c33 = hn::Zero(d);
            for (int t = 0; t < k; ++t) {
                const float* at = A + t * lda + i0;
                const auto a0 = hn::LoadU(d, at);
                const auto a1 = hn::LoadU(d, at + N);
                const auto a2 = hn::LoadU(d, at + 2 * N);
                const auto a3 = hn::LoadU(d, at + 3 * N);
                const auto b0 = hn::Set(d, B[t + j0 * ldb]);
                const auto b1 = hn::Set(d, B[t + (j0 + 1) * ldb]);
                const auto b2 = hn::Set(d, B[t + (j0 + 2) * ldb]);
                const auto b3 = hn::Set(d, B[t + (j0 + 3) * ldb]);
                c00 = hn::MulAdd(a0, b0, c00);
                c01 = hn::MulAdd(a1, b0, c01);
                c02 = hn::MulAdd(a2, b0, c02);
                c03 = hn::MulAdd(a3, b0, c03);
                c10 = hn::MulAdd(a0, b1, c10);
                c11 = hn::MulAdd(a1, b1, c11);
                c12 = hn::MulAdd(a2, b1, c12);
                c13 = hn::MulAdd(a3, b1, c13);
                c20 = hn::MulAdd(a0, b2, c20);
                c21 = hn::MulAdd(a1, b2, c21);
                c22 = hn::MulAdd(a2, b2, c22);
                c23 = hn::MulAdd(a3, b2, c23);
                c30 = hn::MulAdd(a0, b3, c30);
                c31 = hn::MulAdd(a1, b3, c31);
                c32 = hn::MulAdd(a2, b3, c32);
                c33 = hn::MulAdd(a3, b3, c33);
            }
            float* c0 = C + j0 * ldc + i0;
            float* c1 = C + (j0 + 1) * ldc + i0;
            float* c2 = C + (j0 + 2) * ldc + i0;
            float* c3 = C + (j0 + 3) * ldc + i0;
            hn::StoreU(c00, d, c0);
            hn::StoreU(c01, d, c0 + N);
            hn::StoreU(c02, d, c0 + 2 * N);
            hn::StoreU(c03, d, c0 + 3 * N);
            hn::StoreU(c10, d, c1);
            hn::StoreU(c11, d, c1 + N);
            hn::StoreU(c12, d, c1 + 2 * N);
            hn::StoreU(c13, d, c1 + 3 * N);
            hn::StoreU(c20, d, c2);
            hn::StoreU(c21, d, c2 + N);
            hn::StoreU(c22, d, c2 + 2 * N);
            hn::StoreU(c23, d, c2 + 3 * N);
            hn::StoreU(c30, d, c3);
            hn::StoreU(c31, d, c3 + N);
            hn::StoreU(c32, d, c3 + 2 * N);
            hn::StoreU(c33, d, c3 + 3 * N);
        }
        // The panel kernel only covers complete mr-row tiles.  Finish the
        // final partial tile so every row is written when m is not a multiple
        // of mr (for example MCWNNM's 3*4*4 = 48 rows on AVX2).
        const int tail = (m / mr) * mr;
        for (int j = j0; j < j0 + 4; ++j) {
            const float* bj = B + j * ldb;
            float* cj = C + j * ldc;
            int i = tail;
            for (; i + N <= m; i += N) {
                auto acc = hn::Zero(d);
                for (int t = 0; t < k; ++t) {
                    acc = hn::MulAdd(hn::Set(d, bj[t]), hn::LoadU(d, A + t * lda + i), acc);
                }
                hn::StoreU(acc, d, cj + i);
            }
            for (; i < m; ++i) {
                float s = 0.f;
                for (int t = 0; t < k; ++t) {
                    s += A[i + t * lda] * bj[t];
                }
                cj[i] = s;
            }
        }
    }
    for (int j = j0; j < n; ++j) {
        const float* bj = B + j * ldb;
        float* cj = C + j * ldc;
        int i0 = 0;
        for (; i0 + mr <= m; i0 += mr) {
            auto a0 = hn::Zero(d);
            auto a1 = hn::Zero(d);
            auto a2 = hn::Zero(d);
            auto a3 = hn::Zero(d);
            for (int t = 0; t < k; ++t) {
                const auto bt = hn::Set(d, bj[t]);
                const float* at = A + t * lda + i0;
                a0 = hn::MulAdd(bt, hn::LoadU(d, at), a0);
                a1 = hn::MulAdd(bt, hn::LoadU(d, at + N), a1);
                a2 = hn::MulAdd(bt, hn::LoadU(d, at + 2 * N), a2);
                a3 = hn::MulAdd(bt, hn::LoadU(d, at + 3 * N), a3);
            }
            hn::StoreU(a0, d, cj + i0);
            hn::StoreU(a1, d, cj + i0 + N);
            hn::StoreU(a2, d, cj + i0 + 2 * N);
            hn::StoreU(a3, d, cj + i0 + 3 * N);
        }
        for (; i0 + N <= m; i0 += N) {
            auto acc = hn::Zero(d);
            for (int t = 0; t < k; ++t) {
                acc = hn::MulAdd(hn::Set(d, bj[t]), hn::LoadU(d, A + t * lda + i0), acc);
            }
            hn::StoreU(acc, d, cj + i0);
        }
        for (; i0 < m; ++i0) {
            float s = 0.f;
            for (int t = 0; t < k; ++t) {
                s += A[i0 + t * lda] * bj[t];
            }
            cj[i0] = s;
        }
    }
}

void GemmTN(int m, int n, int k, const float* A, int lda, const float* B, int ldb, float* C, int ldc) {
    if (m < 1 || n < 1 || k < 1) {
        return;
    }
    const hn::ScalableTag<float> d;
    const int N = static_cast<int>(hn::Lanes(d));
    for (int j = 0; j < n; ++j) {
        const float* bj = B + j * ldb;
        float* cj = C + j * ldc;
        int t = 0;
        for (; t + 4 <= k; t += 4) {
            auto acc0 = hn::Zero(d);
            auto acc1 = hn::Zero(d);
            auto acc2 = hn::Zero(d);
            auto acc3 = hn::Zero(d);
            const float* a0 = A + t * lda;
            const float* a1 = A + (t + 1) * lda;
            const float* a2 = A + (t + 2) * lda;
            const float* a3 = A + (t + 3) * lda;
            int i = 0;
            for (; i + N <= m; i += N) {
                const auto bv = hn::LoadU(d, bj + i);
                acc0 = hn::MulAdd(hn::LoadU(d, a0 + i), bv, acc0);
                acc1 = hn::MulAdd(hn::LoadU(d, a1 + i), bv, acc1);
                acc2 = hn::MulAdd(hn::LoadU(d, a2 + i), bv, acc2);
                acc3 = hn::MulAdd(hn::LoadU(d, a3 + i), bv, acc3);
            }
            float s0 = hn::ReduceSum(d, acc0);
            float s1 = hn::ReduceSum(d, acc1);
            float s2 = hn::ReduceSum(d, acc2);
            float s3 = hn::ReduceSum(d, acc3);
            for (; i < m; ++i) {
                const float bv = bj[i];
                s0 += a0[i] * bv;
                s1 += a1[i] * bv;
                s2 += a2[i] * bv;
                s3 += a3[i] * bv;
            }
            cj[t] = s0;
            cj[t + 1] = s1;
            cj[t + 2] = s2;
            cj[t + 3] = s3;
        }
        for (; t < k; ++t) {
            cj[t] = DotN(A + t * lda, bj, m);
        }
    }
}

}  // namespace HWY_NAMESPACE
}  // namespace nss
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace nss {
#if defined(NSS_WNNM_CROSS_JACOBI)
HWY_EXPORT(CrossJacobiAvailable);
HWY_EXPORT(CrossJacobi);
bool wnnm_cross_jacobi_available() { return HWY_DYNAMIC_DISPATCH(CrossJacobiAvailable)(); }
void wnnm_cross_jacobi(int n, float** r, float** u, float** s, float** vt) {
    HWY_DYNAMIC_DISPATCH(CrossJacobi)(n, r, u, s, vt);
}
#endif
HWY_EXPORT(JacobiSvd8);
HWY_EXPORT(JacobiSvdN);
HWY_EXPORT(HouseholderQR);
HWY_EXPORT(ApplyHouseholder);
HWY_EXPORT(GemmNN);
HWY_EXPORT(GemmTN);

void jacobi_svd_8(const float* A, int lda, float* U, int ldu, float* S, float* Vt, int ldvt, float* V) {
    HWY_DYNAMIC_DISPATCH(JacobiSvd8)(A, lda, U, ldu, S, Vt, ldvt, V);
}

void jacobi_svd_n_hwy(int n, const float* A, int lda, float* U, int ldu, float* S, float* Vt, int ldvt) {
    HWY_DYNAMIC_DISPATCH(JacobiSvdN)(n, A, lda, U, ldu, S, Vt, ldvt);
}

int householder_qr_hwy(int m, int n, const float* A, int lda, float* Q, int ldq, float* R, int ldr, float* W, float* Vh,
                       float* beta, bool form_q) {
    return HWY_DYNAMIC_DISPATCH(HouseholderQR)(m, n, A, lda, Q, ldq, R, ldr, W, Vh, beta, form_q);
}
void apply_householder_hwy(float* matrix, int ld, int ncols, const float* v, int len, float beta) {
    HWY_DYNAMIC_DISPATCH(ApplyHouseholder)(matrix, ld, ncols, v, len, beta);
}

void gemm_nn_hwy(int m, int n, int k, const float* A, int lda, const float* B, int ldb, float* C, int ldc, bool avx2_enabled) {
    HWY_DYNAMIC_DISPATCH(GemmNN)(m, n, k, A, lda, B, ldb, C, ldc, avx2_enabled || (NSS_AVX2_REQUESTED & 1024));
}

void gemm_tn_hwy(int m, int n, int k, const float* A, int lda, const float* B, int ldb, float* C, int ldc) {
    HWY_DYNAMIC_DISPATCH(GemmTN)(m, n, k, A, lda, B, ldb, C, ldc);
}

}  // namespace nss
#endif
