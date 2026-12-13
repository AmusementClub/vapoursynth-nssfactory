// SPDX-License-Identifier: GPL-2.0-only
#include "nss/resources.hpp"
#include "nss/cpu_batch.hpp"

#include "nss/cpu_api.hpp"
#include "nss/cpu_common.hpp"
#include "nss/cpu_ncsr.hpp"
#include "nss/cpu_nlh.hpp"
#include "nss/cpu_mcwnnm.hpp"
#include "nss/cpu_twsc.hpp"
#include "cpu/batch_contract.hpp"
#include "cpu/bm/matcher.hpp"
#include "cpu/wnnm/jacobi8.hpp"
#include "cpu/wnnm/numerics.hpp"
#include "cpu/finishers.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace nss {
namespace {

template <typename Item>
inline void set_status(Item& item, int value) noexcept {
    if (item.status) {
        *item.status = value;
    }
}

template <typename Item, typename Less>
nss::ResourceVector<int> bucket_order(const Item* items, int count, Less less) {
    nss::ResourceVector<int> order(static_cast<std::size_t>(count));
    std::iota(order.begin(), order.end(), 0);
#if NSS_BM_HOMOGENEOUS
    bool homogeneous=true;
    for(int i=1;i<count;++i)if(less(items[0],items[i])||less(items[i],items[0])){homogeneous=false;break;}
    if(homogeneous)return order;
#endif
    // Original input indices provide a total order, so no stable-sort heap
    // buffer is needed beyond the explicitly budgeted index vector.
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (less(items[a], items[b])) {
            return true;
        }
        if (less(items[b], items[a])) {
            return false;
        }
        return a < b;
    });
    return order;
}

bool finite_singular_values(const float* values, int count) {
    if (!values || count < 1) {
        return false;
    }
    for (int i = 0; i < count; ++i) {
        if (!is_finite_bits(values[i]) || values[i] < 0.f) {
            return false;
        }
    }
    return true;
}

void finish_ncsr_batch_item(NcsrFilterBatchItem& item) {
    const int m = item.m;
    const int n = item.n;
    const int r = std::min(m, n);
    float* U = item.work;
    float* S = U + m * n;
    float* mean = S + n;
    float* B = mean + m;
    // Row-major codes pipeline (ncsr/centralize.cpp): bit-identical to the
    // column-major gemm_tn_hwy + finish_ncsr_codes + finish_pca_reconstruction
    // composition it replaces, with contiguous code rows and fused passes.
    ncsr_project_rm(U, item.group, m, n, item.lda, B);
    ncsr_finish_codes_rm(B, r, n, item.sigma, item.col_dist, item.group, m, item.lda);
    ncsr_reconstruct_rm(item.group, m, n, item.lda, U, B, mean);
}

}  // namespace

namespace {

// Marks the items that the block-8 square matcher served: consecutive items of
// group >= 16 on one row with x stepping by 4, none clamped. Other items, and
// runs with a nonfinite distance, are left to the per-reference matcher.
nss::ResourceVector<char> square_runs8(const float* ref, int stride, int width, int height, const MatchBatchItem* items,
                               int count, Match* matches, int match_stride, int* counts) {
    nss::ResourceVector<char> served;
#if NSS_BM_EXPERIMENT != 0
    constexpr int kQ = 4, kB = 8;
    for (int k = 0; k < count;) {
        const auto& a = items[k];
        int n = 1;
        if (a.block != kB || a.group < 16 || a.bx < 0 || a.by < 0 || a.by > height - kB ||
            !detail::match_capacity_valid(a.group, match_stride)) {
            ++k;
            continue;
        }
        while (k + n < count && n < detail::kSquareMaxRun) {
            const auto& b = items[k + n];
            if (b.block != kB || b.by != a.by || b.bm_range != a.bm_range || b.group != a.group ||
                b.bx != a.bx + kQ * n || b.bx > width - kB) {
                break;
            }
            ++n;
        }
        if (n >= 2 && a.bx + kQ * (n - 1) <= width - kB &&
            detail::spatial_square_run8(ref, stride, width, height, a.bx, a.by, n, a.bm_range, a.group,
                                        matches + static_cast<std::size_t>(k) * match_stride, match_stride,
                                        counts + k) == 0) {
            if (served.empty()) served.assign(static_cast<std::size_t>(count), 0);
            std::fill_n(served.begin() + k, n, 1);
        }
        k += n;
    }
#else
    (void)ref, (void)stride, (void)width, (void)height, (void)items, (void)count, (void)matches, (void)match_stride,
        (void)counts;
#endif
    return served;
}

}  // namespace

int spatial_match_batch(const float* ref, int stride, int width, int height, const MatchBatchItem* items, int count,
                        Match* matches, int match_stride, int* counts, bool square_runs) {
    if (count == 0) {
        return 0;
    }
    if (!ref || !items || !matches || !counts || count < 0 || match_stride < 1) {
        return -1;
    }
    const auto order = bucket_order(items, count, [](const MatchBatchItem& a, const MatchBatchItem& b) {
        if (a.block != b.block) {
            return a.block < b.block;
        }
        if (a.group != b.group) {
            return a.group < b.group;
        }
        if (a.bm_range != b.bm_range) {
            return a.bm_range < b.bm_range;
        }
        return false;
    });
    int first_error = 0;
    const auto served = square_runs ? square_runs8(ref, stride, width, height, items, count, matches, match_stride, counts)
                                    : nss::ResourceVector<char>{};
    for (int index : order) {
        const auto& item = items[index];
        if (!served.empty() && served[static_cast<std::size_t>(index)]) {
            continue;
        }
        if (!detail::match_capacity_valid(item.group, match_stride)) {
            counts[index] = 0;
            detail::record_batch_failure(index, first_error);
            continue;
        }
        counts[index] = spatial_match(ref, stride, width, height, item.bx, item.by, item.block, item.bm_range,
                                      item.group, matches + static_cast<std::size_t>(index) * match_stride, item.avx2_features);
        if (counts[index] <= 0) {
            detail::record_batch_failure(index, first_error);
        }
    }
    return first_error;
}

int spatial_match_nch_batch(const float* const* refs, const int* strides, int nch, int width, int height,
                            const MatchBatchItem* items, int count, Match* matches, int match_stride, int* counts) {
    if (count == 0) {
        return 0;
    }
    if (!refs || !strides || !items || !matches || !counts || count < 0 || match_stride < 1) {
        return -1;
    }
    const auto order = bucket_order(items, count, [](const MatchBatchItem& a, const MatchBatchItem& b) {
        if (a.block != b.block) {
            return a.block < b.block;
        }
        if (a.group != b.group) {
            return a.group < b.group;
        }
        return a.bm_range < b.bm_range;
    });
    int first_error = 0;
    for (int index : order) {
        const auto& item = items[index];
        if (!detail::match_capacity_valid(item.group, match_stride)) {
            counts[index] = 0;
            detail::record_batch_failure(index, first_error);
            continue;
        }
        counts[index] = spatial_match_nch(refs, strides, nch, width, height, item.bx, item.by, item.block,
                                          item.bm_range, item.group, matches + static_cast<std::size_t>(index) * match_stride);
        if (counts[index] <= 0) {
            detail::record_batch_failure(index, first_error);
        }
    }
    return first_error;
}

int predictive_match_batch(const float* const* refs, const int* strides, int ntemp, int width, int height, int t0,
                           const SearchConfig& cfg, const MatchBatchItem* items, int count, Match* matches,
                           int match_stride, int* counts) {
    if (count == 0) {
        return 0;
    }
    if (!refs || !strides || !items || !matches || !counts || count < 0 || match_stride < 1) {
        return -1;
    }
    const auto order = bucket_order(items, count, [](const MatchBatchItem& a, const MatchBatchItem& b) {
        if (a.block != b.block) {
            return a.block < b.block;
        }
        if (a.group != b.group) {
            return a.group < b.group;
        }
        return a.bm_range < b.bm_range;
    });
    int first_error = 0;
    for (int index : order) {
        const auto& item = items[index];
        if (!detail::match_capacity_valid(item.group, match_stride)) {
            counts[index] = 0;
            detail::record_batch_failure(index, first_error);
            continue;
        }
        SearchConfig local = cfg;
        local.block = item.block;
        local.group = item.group;
        local.bm_range = item.bm_range;
        counts[index] = predictive_match(refs, strides, ntemp, width, height, item.bx, item.by, t0, local,
                                         matches + static_cast<std::size_t>(index) * match_stride, item.avx2_features);
        if (counts[index] <= 0) {
            detail::record_batch_failure(index, first_error);
        }
    }
    return first_error;
}

int predictive_match_nch_batch(const float* const* refs, const int* strides, int nch, int ntemp, int width, int height,
                               int t0, const SearchConfig& cfg, const MatchBatchItem* items, int count, Match* matches,
                               int match_stride, int* counts) {
    if (count == 0) {
        return 0;
    }
    if (!refs || !strides || !items || !matches || !counts || count < 0 || match_stride < 1) {
        return -1;
    }
    const auto order = bucket_order(items, count, [](const MatchBatchItem& a, const MatchBatchItem& b) {
        if (a.block != b.block) {
            return a.block < b.block;
        }
        if (a.group != b.group) {
            return a.group < b.group;
        }
        return a.bm_range < b.bm_range;
    });
    int first_error = 0;
    for (int index : order) {
        const auto& item = items[index];
        if (!detail::match_capacity_valid(item.group, match_stride)) {
            counts[index] = 0;
            detail::record_batch_failure(index, first_error);
            continue;
        }
        SearchConfig local = cfg;
        local.block = item.block;
        local.group = item.group;
        local.bm_range = item.bm_range;
        counts[index] = predictive_match_nch(refs, strides, nch, ntemp, width, height, item.bx, item.by, t0, local,
                                             matches + static_cast<std::size_t>(index) * match_stride);
        if (counts[index] <= 0) {
            detail::record_batch_failure(index, first_error);
        }
    }
    return first_error;
}

int svd_economy_batch(SvdBatchItem* items, int count) {
    if (count == 0) {
        return 0;
    }
    if (!items || count < 0) {
        return -1;
    }
    for (int i = 0; i < count; ++i) {
        set_status(items[i], 0);
    }
    const auto order = bucket_order(items, count, [](const SvdBatchItem& a, const SvdBatchItem& b) {
        if (a.m != b.m) {
            return a.m < b.m;
        }
        return a.n < b.n;
    });
    int first_error = 0;
    for (int begin = 0; begin < count;) {
        int end = begin + 1;
        while (end < count && items[order[end]].m == items[order[begin]].m &&
               items[order[end]].n == items[order[begin]].n) {
            ++end;
        }

        const int m = items[order[begin]].m;
        const int n = items[order[begin]].n;
        nss::ResourceVector<int> batch_indices;
        batch_indices.reserve(static_cast<std::size_t>(end - begin));
        for (int pos = begin; pos < end; ++pos) {
            const int index = order[pos];
            const auto& item = items[index];
            if (n == 8 && m >= 8 && m <= kSvdBatch8MaxM && item.A && item.U && item.S && item.Vt && item.lda >= m &&
                item.ldu >= m && item.ldvt >= 8) {
                batch_indices.push_back(index);
                continue;
            }
            if (svd_economy(item.m, item.n, item.A, item.lda, item.U, item.ldu, item.S, item.Vt, item.ldvt,
                            item.work, item.work_floats) != 0) {
                detail::record_batch_failure(index, first_error);
            } else {
                set_status(items[index], 1);
            }
        }

        if (batch_indices.size() == 1) {
            const int index = batch_indices.front();
            const auto& item = items[index];
            if (svd_economy(item.m, item.n, item.A, item.lda, item.U, item.ldu, item.S, item.Vt, item.ldvt,
                            item.work, item.work_floats) != 0) {
                detail::record_batch_failure(index, first_error);
            } else {
                set_status(items[index], 1);
            }
        } else if (!batch_indices.empty()) {
            const std::size_t size = batch_indices.size();
            nss::ResourceVector<const float*> a(size);
            nss::ResourceVector<int> lda(size);
            nss::ResourceVector<float*> u(size);
            nss::ResourceVector<int> ldu(size);
            nss::ResourceVector<float*> s(size);
            nss::ResourceVector<float*> vt(size);
            nss::ResourceVector<int> ldvt(size);
            for (std::size_t i = 0; i < size; ++i) {
                const auto& item = items[batch_indices[i]];
                a[i] = item.A;
                lda[i] = item.lda;
                u[i] = item.U;
                ldu[i] = item.ldu;
                s[i] = item.S;
                vt[i] = item.Vt;
                ldvt[i] = item.ldvt;
            }
            if (svd_economy_8_batch_hwy(m, a.data(), lda.data(), u.data(), ldu.data(), s.data(), vt.data(),
                                        ldvt.data(), static_cast<int>(size)) != 0) {
                // A batch-level failure must not poison the whole bucket: retry
                // each matrix through the scalar guarded path before failing it.
                for (int index : batch_indices) {
                    const auto& item = items[index];
                    if (svd_economy(item.m, item.n, item.A, item.lda, item.U, item.ldu, item.S, item.Vt, item.ldvt,
                                    item.work, item.work_floats) != 0) {
                        detail::record_batch_failure(index, first_error);
                    } else {
                        set_status(items[index], 1);
                    }
                }
            } else {
                for (int index : batch_indices) {
                    auto& item = items[index];
                    // AVX-512 -ffast-math can amplify a near-zero QR
                    // remainder for an exactly rank-deficient matrix. Keep
                    // the common 16-lane path, but fail closed per matrix.
                    if (!finite_singular_values(item.S, item.n) &&
                        svd_economy(item.m, item.n, item.A, item.lda, item.U, item.ldu, item.S, item.Vt, item.ldvt,
                                    item.work, item.work_floats) != 0) {
                        detail::record_batch_failure(index, first_error);
                        continue;
                    }
                    set_status(item, 1);
                }
            }
        }
        begin = end;
    }
    return first_error;
}

void gemm_nn_batch(GemmNNBatchItem* items, int count) {
    if (!items || count <= 0) {
        return;
    }
    const auto order = bucket_order(items, count, [](const GemmNNBatchItem& a, const GemmNNBatchItem& b) {
        if (a.m != b.m) {
            return a.m < b.m;
        }
        if (a.n != b.n) {
            return a.n < b.n;
        }
        return a.k < b.k;
    });
    for (int index : order) {
        const auto& item = items[index];
        gemm_nn_hwy(item.m, item.n, item.k, item.A, item.lda, item.B, item.ldb, item.C, item.ldc);
    }
}

int bm3d_filter_group_batch(Bm3dFilterBatchItem* items, int count) {
    if (count == 0) {
        return 0;
    }
    if (!items || count < 0) {
        return -1;
    }
    for (int i = 0; i < count; ++i) {
        set_status(items[i], 0);
    }
#if NSS_BM_HOMOGENEOUS
    bool homogeneous=count>0;
    for(int i=0;i<count;++i){const auto& p=items[i];const auto& q=items[0];
        if(!p.patches||!p.weight||!p.work||!bm_allowed_block(p.block)||!bm_allowed_group(p.group)||p.k<1||p.k>p.group||p.lda<p.block*p.block||(p.wiener&&!p.ref_patches)||p.block!=q.block||p.group!=q.group||p.wiener!=q.wiener)homogeneous=false;
    }
    if(homogeneous){bm3d_filter_homogeneous_batch(items,count);return 0;}
#endif
    const auto order = bucket_order(items, count, [](const Bm3dFilterBatchItem& a, const Bm3dFilterBatchItem& b) {
        if (a.block != b.block) {
            return a.block < b.block;
        }
        if (a.group != b.group) {
            return a.group < b.group;
        }
        if (a.k != b.k) {
            return a.k < b.k;
        }
        return a.wiener < b.wiener;
    });
    int first_error = 0;
    for (int index : order) {
        auto& item = items[index];
        if (item.k == 0) {
            set_status(item, 1);
            continue;
        }
        if (!item.patches || !item.weight || !item.work || !bm_allowed_block(item.block) ||
            !bm_allowed_group(item.group) || item.lda < item.block * item.block ||
            item.k < 1 || item.k > item.group || item.block < 1) {
            detail::record_batch_failure(index, first_error);
            continue;
        }
        if (item.wiener && !item.ref_patches) {
            detail::record_batch_failure(index, first_error);
            continue;
        }
#if NSS_BM_EXPERIMENT & 128
        bm3d_filter_group_keyed(item.patches, item.lda, item.group, item.k, item.block, item.sigma, item.wiener,
                          item.wiener ? item.ref_patches : nullptr, item.weight, item.work,item.keys,item.ref_keys);
#else
        bm3d_filter_group(item.patches, item.lda, item.group, item.k, item.block, item.sigma, item.wiener,
                          item.wiener ? item.ref_patches : nullptr, item.weight, item.work);
#endif
        set_status(item, 1);
    }
    return first_error;
}

#if defined(NSS_WNNM_CROSS_JACOBI)
// Use the normal shrink workspace. Stage centered samples there so any
// failure can retry the whole tile with the scalar status/error contract.
static bool try_wnnm_cross(WnnmShrinkBatchItem* const* items, int n) {
    constexpr int m = 64;
    float *r[8], *u[8], *s[8], *vt[8], *vh[8], *beta[8], scales[8];
    for (int k = 0; k < 8; ++k) {
        auto& item = *items[k];
        if (!item.group || item.lda < m || !item.work || item.work_floats < wnnm_shrink_work_floats(m, n))
            return false;
        u[k] = item.work;
        s[k] = u[k] + m * n;
        vt[k] = s[k] + n;
        float* mean = vt[k] + n * n;
        r[k] = mean + m;
        vh[k] = r[k] + n * n;
        beta[k] = vh[k] + m * n;
        float* a = beta[k] + n;
        for (int j = 0; j < n; ++j)
            std::copy_n(item.group + static_cast<std::size_t>(j) * item.lda, m, a + j * m);
        if (item.residual) group_center_sub(a, m, n, m, mean);
        std::uint32_t maximum = 0;
        for (int i = 0; i < m * n; ++i) maximum = std::max(maximum, detail::svd_magnitude_bits(a[i]));
        if (maximum >= 0x7f800000u) return false;
        scales[k] = detail::svd_input_scale(maximum);
        if (scales[k] != 1.f)
            for (int i = 0; i < m * n; ++i) a[i] *= scales[k];
        if (householder_qr_hwy(m, n, a, m, nullptr, 0, r[k], n, a + m * n, vh[k], beta[k], false)) return false;
    }
    wnnm_cross_jacobi(n, r, u, s, vt);
    for (int k = 0; k < 8; ++k) {
        for (int j = 0; j < n; ++j) {
            std::fill_n(u[k] + j * m + n, m - n, 0.f);
            s[k][j] /= scales[k];
            if (detail::svd_magnitude_bits(s[k][j]) >= 0x7f800000u) return false;
        }
        for (int j = n - 1; j >= 0; --j)
            if (beta[k][j] != 0.f)
                apply_householder_hwy(u[k] + j, m, n, vh[k] + j + j * m, m - j, beta[k][j]);
    }
    return true;
}
#endif

int wnnm_shrink_batch(WnnmShrinkBatchItem* items, int count) {
    if (count == 0) {
        return 0;
    }
    if (!items || count < 0) {
        return -1;
    }
    for (int i = 0; i < count; ++i) {
        set_status(items[i], 0);
    }
    const auto order = bucket_order(items, count, [](const WnnmShrinkBatchItem& a, const WnnmShrinkBatchItem& b) {
        if (a.m != b.m) {
            return a.m < b.m;
        }
        if (a.n != b.n) {
            return a.n < b.n;
        }
        if (a.residual != b.residual) {
            return a.residual < b.residual;
        }
        return a.adaptive < b.adaptive;
    });
    auto fail = [&](int index, int& first_error) {
        detail::record_batch_failure(index, first_error);
    };
    // Batched n=8 path: WNNM only needs X = U_k S'_k V_k^T. With U = A V S^-1
    // this is A * (V_k diag(S'_k / S_k) V_k^T), so the SVD skips the Q replay
    // and U entirely. sv_shrink keeps S'/S in (0.5, 1], so the ratio is bounded.
    auto finish_sv = [](WnnmShrinkBatchItem& item) {
        const int m = item.m;
        const int n = item.n;
        float* scratch = item.work;
        float* S = scratch + m * n;
        float* Vt = S + n;
        float* mean = Vt + n * n;
        float original[kSvdMaxN];
        std::copy_n(S, n, original);
        const float constant = 8.f * std::sqrt(2.f * static_cast<float>(n)) * item.sigma * item.sigma;
        const int kept = sv_shrink(S, n, constant, item.residual ? 0 : 1);
        if (item.adaptive_weight) {
            *item.adaptive_weight = item.adaptive && kept > 0 ? 1.f / static_cast<float>(kept) : 1.f;
        }
        float W[kSvdMaxN * kSvdMaxN] = {};
        for (int i = 0; i < kept; ++i) {
            const float ratio = original[i] > 0.f ? S[i] / original[i] : 0.f;
            for (int b = 0; b < n; ++b) {
                const float vb = ratio * Vt[i + b * n];
                for (int a = 0; a < n; ++a) W[a + b * n] += Vt[i + a * n] * vb;
            }
        }
        gemm_nn_hwy(m, n, n, item.group, item.lda, W, n, scratch, m);
        for (int col = 0; col < n; ++col) {
            std::copy_n(scratch + col * m, m, item.group + static_cast<std::size_t>(col) * item.lda);
        }
        if (item.residual) group_center_add(item.group, m, n, item.lda, mean);
    };
    auto finish = [](WnnmShrinkBatchItem& item) {
        const int m = item.m;
        const int n = item.n;
        float* U = item.work;
        float* S = U + m * n;
        float* Vt = S + n;
        float* mean = Vt + n * n;
        detail::finish_wnnm(item.group, m, n, item.lda, item.sigma, item.residual, item.adaptive,
                            item.adaptive_weight, U, S, Vt, mean);
    };

    int first_error = 0;
    for (int begin = 0; begin < count;) {
        int end = begin + 1;
        const auto& first = items[order[begin]];
        while (end < count) {
            const auto& next = items[order[end]];
            if (next.m != first.m || next.n != first.n || next.residual != first.residual ||
                next.adaptive != first.adaptive) {
                break;
            }
            ++end;
        }

#if defined(NSS_WNNM_CROSS_JACOBI)
        if (first.m == 64 && (first.n == 16 || first.n == 32) && wnnm_cross_jacobi_available()) {
            while (end - begin >= 8) {
                WnnmShrinkBatchItem* group[8];
                for (int k = 0; k < 8; ++k) group[k] = &items[order[begin + k]];
                if (!try_wnnm_cross(group, first.n)) break;
                for (auto* item : group) {
                    finish(*item);
                    set_status(*item, 1);
                }
                begin += 8;
            }
            if (begin == end) continue;
        }
#endif
        nss::ResourceVector<int> batch_indices;
        batch_indices.reserve(static_cast<std::size_t>(end - begin));
        for (int pos = begin; pos < end; ++pos) {
            const int index = order[pos];
            auto& item = items[index];
            if (!item.group || item.m < 1 || item.n < 1 || item.lda < item.m || !item.work || item.work_floats < 1) {
                fail(index, first_error);
                continue;
            }
            if (item.n == 8 && item.m >= 8 && item.m <= kSvdBatch8MaxM &&
                item.work_floats >= wnnm_shrink_work_floats(item.m, item.n)) {
                batch_indices.push_back(index);
                continue;
            }
            if (wnnm_shrink(item.group, item.m, item.n, item.lda, item.sigma, item.residual, item.adaptive,
                            item.adaptive_weight, item.work, item.work_floats) != 0) {
                fail(index, first_error);
            } else {
                set_status(item, 1);
            }
        }

        if (batch_indices.size() == 1) {
            const int index = batch_indices.front();
            auto& item = items[index];
            if (wnnm_shrink(item.group, item.m, item.n, item.lda, item.sigma, item.residual, item.adaptive,
                            item.adaptive_weight, item.work, item.work_floats) != 0) {
                fail(index, first_error);
            } else {
                set_status(item, 1);
            }
        } else if (!batch_indices.empty()) {
            const std::size_t size = batch_indices.size();
            nss::ResourceVector<const float*> a(size);
            nss::ResourceVector<int> lda(size);
            nss::ResourceVector<float*> u(size);
            nss::ResourceVector<int> ldu(size);
            nss::ResourceVector<float*> s(size);
            nss::ResourceVector<float*> vt(size);
            nss::ResourceVector<int> ldvt(size, 8);
            for (std::size_t pos = 0; pos < size; ++pos) {
                auto& item = items[batch_indices[pos]];
                float* U = item.work;
                float* S = U + item.m * item.n;
                float* Vt = S + item.n;
                float* mean = Vt + item.n * item.n;
                if (item.residual) {
                    group_center_sub(item.group, item.m, item.n, item.lda, mean);
                }
                a[pos] = item.group;
                lda[pos] = item.lda;
                u[pos] = U;
                ldu[pos] = item.m;
                s[pos] = S;
                vt[pos] = Vt;
            }
            if (svd_economy_8_batch_sv_hwy(first.m, a.data(), lda.data(), s.data(), vt.data(), ldvt.data(),
                                           static_cast<int>(size)) != 0) {
                // A batch-level failure must not poison the whole bucket: retry
                // each matrix through the scalar guarded path, then finish.
                for (int index : batch_indices) {
                    auto& item = items[index];
                    float* U = item.work;
                    float* S = U + item.m * item.n;
                    float* Vt = S + item.n;
                    float* mean = Vt + item.n * item.n;
                    float* svd_work = mean + item.m;
                    const int svd_cap = item.work_floats - (item.m * item.n + item.n + item.n * item.n + item.m);
                    if (svd_economy(item.m, item.n, item.group, item.lda, U, item.m, S, Vt, item.n, svd_work,
                                    svd_cap) != 0) {
                        if (item.residual) {
                            group_center_add(item.group, item.m, item.n, item.lda, mean);
                        }
                        fail(index, first_error);
                        continue;
                    }
                    finish(item);
                    set_status(item, 1);
                }
            } else {
                for (int index : batch_indices) {
                    auto& item = items[index];
                    float* U = item.work;
                    float* S = U + item.m * item.n;
                    float* Vt = S + item.n;
                    float* mean = Vt + item.n * item.n;
                    float* svd_work = mean + item.m;
                    const int svd_cap = item.work_floats - (item.m * item.n + item.n + item.n * item.n + item.m);
                    if (finite_singular_values(S, item.n)) {
                        finish_sv(item);
                        set_status(item, 1);
                        continue;
                    }
                    if (svd_economy(item.m, item.n, item.group, item.lda, U, item.m, S, Vt, item.n, svd_work,
                                    svd_cap) != 0) {
                        if (item.residual) {
                            group_center_add(item.group, item.m, item.n, item.lda, mean);
                        }
                        fail(index, first_error);
                        continue;
                    }
                    finish(item);
                    set_status(item, 1);
                }
            }
        }
        begin = end;
    }
    return first_error;
}

int mcwnnm_filter_group_batch(McwnnmFilterBatchItem* items, int count) {
    if (count == 0) {
        return 0;
    }
    if (!items || count < 0) {
        return -1;
    }
    for (int i = 0; i < count; ++i) {
        set_status(items[i], 0);
    }
    const auto order = bucket_order(items, count, [](const McwnnmFilterBatchItem& a, const McwnnmFilterBatchItem& b) {
        if (a.m != b.m) {
            return a.m < b.m;
        }
        if (a.n != b.n) {
            return a.n < b.n;
        }
        return a.residual < b.residual;
    });
    int first_error = 0;
    for (int index : order) {
        auto& item = items[index];
        if (item.m < 1 || item.n < 1 || !item.group || !item.sigma || !item.work || item.work_floats < 1) {
            detail::record_batch_failure(index, first_error);
            continue;
        }
        if (mcwnnm_filter_group(item.group, item.m, item.n, item.lda, item.nch, item.sigma, item.admm_iter, item.rho,
                                item.mu, item.residual, item.adaptive, item.adaptive_weight, item.work,
                                item.work_floats, item.avx2_gemm) != 0) {
            detail::record_batch_failure(index, first_error);
            continue;
        }
        set_status(item, 1);
    }
    return first_error;
}

// NCSR group filter over a batch: items are bucketed by shape (see
// bucket_order) and each group is centralized, coded and reconstructed; every
// item gets a status. Returns 0, or nonzero on failure (batch_contract.hpp).
int ncsr_filter_group_batch(NcsrFilterBatchItem* items, int count) {
    if (count == 0) {
        return 0;
    }
    if (!items || count < 0) {
        return -1;
    }
    for (int i = 0; i < count; ++i) {
        set_status(items[i], 0);
    }
    const auto order = bucket_order(items, count, [](const NcsrFilterBatchItem& a, const NcsrFilterBatchItem& b) {
        if (a.m != b.m) {
            return a.m < b.m;
        }
        return a.n < b.n;
    });
    int first_error = 0;
    for (int begin = 0; begin < count;) {
        int end = begin + 1;
        while (end < count && items[order[end]].m == items[order[begin]].m &&
               items[order[end]].n == items[order[begin]].n) {
            ++end;
        }
        const int m = items[order[begin]].m;
        const int n = items[order[begin]].n;
        nss::ResourceVector<int> batch_indices;
        batch_indices.reserve(static_cast<std::size_t>(end - begin));
        for (int pos = begin; pos < end; ++pos) {
            const int index = order[pos];
            auto& item = items[index];
            if (!item.group || !item.work || item.m < 1 || item.n < 1 || item.lda < item.m ||
                item.work_floats < 1) {
                detail::record_batch_failure(index, first_error);
                continue;
            }
            if (n == 8 && m >= 8 && m <= kSvdBatch8MaxM &&
                item.work_floats >= ncsr_filter_work_floats(item.m, item.n)) {
                batch_indices.push_back(index);
            } else if (ncsr_filter_group(item.group, item.m, item.n, item.lda, item.sigma, item.col_dist, item.work,
                                         item.work_floats) != 0) {
                detail::record_batch_failure(index, first_error);
            } else {
                set_status(item, 1);
            }
        }

        if (batch_indices.size() < 2) {
            for (int index : batch_indices) {
                auto& item = items[index];
                if (ncsr_filter_group(item.group, item.m, item.n, item.lda, item.sigma, item.col_dist, item.work,
                                      item.work_floats) != 0) {
                    detail::record_batch_failure(index, first_error);
                } else {
                    set_status(item, 1);
                }
            }
            begin = end;
            continue;
        }

        const std::size_t size = batch_indices.size();
        nss::ResourceVector<const float*> a(size);
        nss::ResourceVector<int> lda(size);
        nss::ResourceVector<float*> u(size);
        nss::ResourceVector<int> ldu(size, m);
        nss::ResourceVector<float*> s(size);
        for (std::size_t pos = 0; pos < size; ++pos) {
            auto& item = items[batch_indices[pos]];
            float* U = item.work;
            float* S = U + m * n;
            float* mean = S + n;
            group_center_sub(item.group, m, n, item.lda, mean);
            a[pos] = item.group;
            lda[pos] = item.lda;
            u[pos] = U;
            s[pos] = S;
        }
        const bool batch_ok = svd_economy_8_batch_u_compat_hwy(
                                  m, a.data(), lda.data(), u.data(), ldu.data(), s.data(), nullptr, nullptr,
                                  static_cast<int>(size)) == 0;
        for (int index : batch_indices) {
            auto& item = items[index];
            float* U = item.work;
            float* S = U + m * n;
            float* mean = S + n;
            float* B = mean + m;
            float* Vt = B + m * n;
            float* svd_work = Vt + n * n;
            const int svd_cap = item.work_floats - static_cast<int>(svd_work - item.work);
            if ((!batch_ok || !finite_singular_values(S, n)) &&
                svd_economy(m, n, item.group, item.lda, U, m, S, Vt, n, svd_work, svd_cap) != 0) {
                group_center_add(item.group, m, n, item.lda, mean);
                detail::record_batch_failure(index, first_error);
                continue;
            }
            finish_ncsr_batch_item(item);
            set_status(item, 1);
        }
        begin = end;
    }
    return first_error;
}


}  // namespace nss
