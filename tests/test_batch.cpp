// SPDX-License-Identifier: GPL-2.0-only
#include "nss/cpu_batch.hpp"
#include "hq_test_target.hpp"
#include "nss/cpu_api.hpp"
#include "nss/cpu_mcwnnm.hpp"
#include "nss/cpu_ncsr.hpp"
#include "nss/cpu_nlh.hpp"
#include "nss/cpu_twsc_full.hpp"
#include "nss/cpu_nlh_full.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace {

bool close_float(float a, float b, float tol = 3e-5f) {
    const float scale = std::max({1.f, std::fabs(a), std::fabs(b)});
    return std::fabs(a - b) <= tol * scale;
}

bool compare_array(const float* a, const float* b, std::size_t n, float tol = 3e-5f) {
    for (std::size_t i = 0; i < n; ++i) {
        if (!close_float(a[i], b[i], tol)) {
            std::fprintf(stderr, "batch value mismatch at %zu: %.9g != %.9g\n", i, a[i], b[i]);
            return false;
        }
    }
    return true;
}

bool compare_matches(const nss::Match* a, const nss::Match* b, int n) {
    for (int i = 0; i < n; ++i) {
        if (a[i].x != b[i].x || a[i].y != b[i].y || a[i].t != b[i].t || a[i].ordinal != b[i].ordinal ||
            !close_float(a[i].dist, b[i].dist, 2e-5f)) {
            std::fprintf(stderr, "batch match mismatch at %d\n", i);
            return false;
        }
    }
    return true;
}

double svd_reconstruction_error(const std::vector<float>& a, int m, int lda, const std::vector<float>& u, int ldu,
                                const std::vector<float>& s, const std::vector<float>& vt, int ldvt) {
    double error2 = 0.0;
    double norm2 = 0.0;
    for (int col = 0; col < 8; ++col) {
        for (int row = 0; row < m; ++row) {
            double value = 0.0;
            for (int k = 0; k < 8; ++k) {
                value += static_cast<double>(u[static_cast<std::size_t>(row + k * ldu)]) * s[k] *
                         vt[static_cast<std::size_t>(k + col * ldvt)];
            }
            const double original = a[static_cast<std::size_t>(row + col * lda)];
            const double delta = value - original;
            error2 += delta * delta;
            norm2 += original * original;
        }
    }
    return std::sqrt(error2) / (std::sqrt(norm2) + 1e-30);
}

bool check_svd_lane_batches() {
    struct Buffers {
        int m = 0;
        int lda = 0;
        int ldu = 0;
        int ldvt = 0;
        std::vector<float> a;
        std::vector<float> scalar_u;
        std::vector<float> scalar_s;
        std::vector<float> scalar_vt;
        std::vector<float> batch_u;
        std::vector<float> batch_s;
        std::vector<float> batch_vt;
        std::vector<float> repeat_u;
        std::vector<float> repeat_s;
        std::vector<float> repeat_vt;
        std::vector<float> work;
        int status = 0;
    };

    constexpr int counts[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33};
    constexpr int rows[] = {8, 16, 48, 64, 65, 128, 256};
    for (int m : rows) {
        for (int count : counts) {
            std::vector<Buffers> matrices(static_cast<std::size_t>(count));
            std::vector<nss::SvdBatchItem> items(static_cast<std::size_t>(count));
            std::vector<nss::SvdBatchItem> repeats(static_cast<std::size_t>(count));
            for (int index = 0; index < count; ++index) {
                auto& b = matrices[static_cast<std::size_t>(index)];
                b.m = m;
                b.lda = m + index % 3;
                b.ldu = m + index % 2;
                b.ldvt = 8 + index % 3;
                b.a.assign(static_cast<std::size_t>(b.lda * 8), 0.f);
                for (int col = 0; col < 8; ++col) {
                    for (int row = 0; row < m; ++row) {
                        float value = std::sin(static_cast<float>((index + 3) * (row + 1) * (col + 2)) * 0.071f);
                        if (index % 5 == 1) {
                            value = static_cast<float>(row + 1) * static_cast<float>((col % 3) + 1) * 0.01f;
                        } else if (index % 5 == 2) {
                            value = row == col ? std::pow(10.f, -static_cast<float>(col)) : 0.f;
                        } else if (index % 5 == 3) {
                            value = (row == col ? 1.f : 0.f) + (row == 0 && col == 2 ? 1.f : 0.f);
                        }
                        b.a[static_cast<std::size_t>(row + col * b.lda)] = value;
                    }
                }
                b.scalar_u.assign(static_cast<std::size_t>(b.ldu * 8), 0.f);
                b.scalar_s.assign(8, 0.f);
                b.scalar_vt.assign(static_cast<std::size_t>(b.ldvt * 8), 0.f);
                b.batch_u.assign(static_cast<std::size_t>(b.ldu * 8), 0.f);
                b.batch_s.assign(8, 0.f);
                b.batch_vt.assign(static_cast<std::size_t>(b.ldvt * 8), 0.f);
                b.repeat_u.assign(static_cast<std::size_t>(b.ldu * 8), 0.f);
                b.repeat_s.assign(8, 0.f);
                b.repeat_vt.assign(static_cast<std::size_t>(b.ldvt * 8), 0.f);
                b.work.assign(static_cast<std::size_t>(m * 8 * 6 + 8 * 8 * 8 + 8 + 256), 0.f);
                if (nss::svd_economy(m, 8, b.a.data(), b.lda, b.scalar_u.data(), b.ldu, b.scalar_s.data(),
                                     b.scalar_vt.data(), b.ldvt, b.work.data(), static_cast<int>(b.work.size())) != 0) {
                    std::fprintf(stderr, "scalar SVD fixture failed for m=%d count=%d item=%d\n", m, count, index);
                    return false;
                }
                items[static_cast<std::size_t>(index)] =
                    nss::SvdBatchItem{m, 8, b.a.data(), b.lda, b.batch_u.data(), b.ldu, b.batch_s.data(),
                                      b.batch_vt.data(), b.ldvt, b.work.data(), static_cast<int>(b.work.size()), &b.status};
                repeats[static_cast<std::size_t>(index)] =
                    nss::SvdBatchItem{m, 8, b.a.data(), b.lda, b.repeat_u.data(), b.ldu, b.repeat_s.data(),
                                      b.repeat_vt.data(), b.ldvt, b.work.data(), static_cast<int>(b.work.size()), nullptr};
            }

            if (nss::svd_economy_batch(items.data(), count) != 0 || nss::svd_economy_batch(repeats.data(), count) != 0) {
                std::fprintf(stderr, "lane SVD batch failed for m=%d count=%d\n", m, count);
                return false;
            }
            for (int index = 0; index < count; ++index) {
                const auto& b = matrices[static_cast<std::size_t>(index)];
                if (b.status != 1 || !compare_array(b.scalar_s.data(), b.batch_s.data(), 8, 8e-4f)) {
                    std::fprintf(stderr, "lane SVD singular mismatch for m=%d count=%d item=%d\n", m, count, index);
                    return false;
                }
                const double residual =
                    svd_reconstruction_error(b.a, m, b.lda, b.batch_u, b.ldu, b.batch_s, b.batch_vt, b.ldvt);
                if (!(residual < 8e-4)) {
                    std::fprintf(stderr, "lane SVD residual %.9g for m=%d count=%d item=%d\n", residual, m, count,
                                 index);
                    return false;
                }
                if (std::memcmp(b.batch_u.data(), b.repeat_u.data(), b.batch_u.size() * sizeof(float)) != 0 ||
                    std::memcmp(b.batch_s.data(), b.repeat_s.data(), b.batch_s.size() * sizeof(float)) != 0 ||
                    std::memcmp(b.batch_vt.data(), b.repeat_vt.data(), b.batch_vt.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "lane SVD is not deterministic for m=%d count=%d item=%d\n", m, count,
                                 index);
                    return false;
                }
            }
        }
    }
    return true;
}

// Eight independent 64-row groups fit one cross-Jacobi tile. Include a
// partial tail and a tile with one bad item, where every neighbor must
// still produce the same centered result and status as a separate call.
bool check_wnnm_large_batches() {
    constexpr int m = 64, ld = 67, count = 19;
    std::mt19937 rng(794);
    std::uniform_real_distribution<float> sample(-1.f, 1.f);
    for (int n : {16, 32}) {
        const int cap = nss::wnnm_shrink_work_floats(m, n);
        const int size = ld * n;
        std::vector<float> work(count * cap), scratch(cap), a(count * size);
        for (int residual : {0, 1}) {
            for (int bad : {-1, 5}) {
                nss::WnnmShrinkBatchItem batch[count]{};
                float weight[count]{};
                int status[count]{};
                for (int k = 0; k < count; ++k) {
                    float* group = a.data() + k * size;
                    for (int i = 0; i < size; ++i) {
                        const float x = sample(rng);
                        group[i] = k == 1 ? 0.f : k == 2 ? 0.45f : std::ldexp(x, k == 3 ? -32 : k == 4 ? 32 : 0);
                    }
                    batch[k] = {k == bad ? nullptr : group, m, n, ld, 0.01f, residual, 1, &weight[k],
                                work.data() + k * cap, cap, &status[k]};
                }
                auto ref = a;
                if (nss::wnnm_shrink_batch(batch, count) != bad + 1) return false;
                for (int k = 0; k < count; ++k) {
                    if (status[k] != (k != bad)) return false;
                    if (k == bad) continue;
                    float expected = 0;
                    if (nss::wnnm_shrink(ref.data() + k * size, m, n, ld, 0.01f, residual, 1, &expected,
                                        scratch.data(), cap) || weight[k] != expected) return false;
                }
                if (std::memcmp(a.data(), ref.data(), a.size() * sizeof(float))) return false;
            }
        }
    }
    return true;
}

bool check_wnnm_lane_batches() {
    struct Buffers {
        int m = 0;
        int lda = 0;
        std::vector<float> scalar;
        std::vector<float> batch;
        std::vector<float> repeat;
        std::vector<float> scalar_work;
        std::vector<float> batch_work;
        std::vector<float> repeat_work;
        float scalar_weight = 1.f;
        float batch_weight = 1.f;
        float repeat_weight = 1.f;
        int status = 0;
    };

    constexpr int counts[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33};
    for (int m : {16, 64, 65, 256}) {
        for (int residual : {0, 1}) {
            for (int count : counts) {
                std::vector<Buffers> groups(static_cast<std::size_t>(count));
                std::vector<nss::WnnmShrinkBatchItem> items(static_cast<std::size_t>(count));
                std::vector<nss::WnnmShrinkBatchItem> repeats(static_cast<std::size_t>(count));
                for (int index = 0; index < count; ++index) {
                    auto& b = groups[static_cast<std::size_t>(index)];
                    b.m = m;
                    b.lda = m + index % 3;
                    b.scalar.assign(static_cast<std::size_t>(b.lda * 8), 0.f);
                    for (int col = 0; col < 8; ++col) {
                        for (int row = 0; row < m; ++row) {
                            b.scalar[static_cast<std::size_t>(row + col * b.lda)] =
                                0.25f * std::sin(static_cast<float>((index + 2) * (row + 3) * (col + 1)) * 0.037f) +
                                (row == col ? 0.2f : 0.f);
                        }
                    }
                    b.batch = b.scalar;
                    b.repeat = b.scalar;
                    const int work_floats = nss::wnnm_shrink_work_floats(m, 8);
                    b.scalar_work.assign(static_cast<std::size_t>(work_floats), 0.f);
                    b.batch_work.assign(static_cast<std::size_t>(work_floats), 0.f);
                    b.repeat_work.assign(static_cast<std::size_t>(work_floats), 0.f);
                    const float sigma = 0.01f + static_cast<float>(index % 4) * 0.001f;
                    if (nss::wnnm_shrink(b.scalar.data(), m, 8, b.lda, sigma, residual, 1, &b.scalar_weight,
                                         b.scalar_work.data(), work_floats) != 0) {
                        std::fprintf(stderr, "scalar WNNM fixture failed for m=%d count=%d item=%d\n", m, count,
                                     index);
                        return false;
                    }
                    items[static_cast<std::size_t>(index)] = nss::WnnmShrinkBatchItem{
                        b.batch.data(), m, 8, b.lda, sigma, residual, 1, &b.batch_weight, b.batch_work.data(),
                        work_floats, &b.status};
                    repeats[static_cast<std::size_t>(index)] = nss::WnnmShrinkBatchItem{
                        b.repeat.data(), m, 8, b.lda, sigma, residual, 1, &b.repeat_weight, b.repeat_work.data(),
                        work_floats, nullptr};
                }
                if (nss::wnnm_shrink_batch(items.data(), count) != 0 ||
                    nss::wnnm_shrink_batch(repeats.data(), count) != 0) {
                    std::fprintf(stderr, "lane WNNM batch failed for m=%d count=%d residual=%d\n", m, count,
                                 residual);
                    return false;
                }
                for (int index = 0; index < count; ++index) {
                    const auto& b = groups[static_cast<std::size_t>(index)];
                    if (b.status != 1 || !compare_array(b.scalar.data(), b.batch.data(), b.scalar.size(), 2e-3f) ||
                        !close_float(b.scalar_weight, b.batch_weight, 2e-3f)) {
                        std::fprintf(stderr, "lane WNNM mismatch for m=%d count=%d residual=%d item=%d\n", m,
                                     count, residual, index);
                        return false;
                    }
                    if (std::memcmp(b.batch.data(), b.repeat.data(), b.batch.size() * sizeof(float)) != 0 ||
                        b.batch_weight != b.repeat_weight) {
                        std::fprintf(stderr, "lane WNNM is not deterministic for m=%d count=%d residual=%d item=%d\n",
                                     m, count, residual, index);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

bool check_twsc_lane_batches() {
    struct Buffers {
        int lda=0;
        std::vector<float> scalar,batch,repeat,rows;
        std::array<float,8> columns{},sw{},bw{},rw{};
        nss::TwscWorkspace scalar_work,batch_work,repeat_work;
    };
    const nss::TwscSolverOptions options{};
    for (int m : {16,64,192}) for (int count : {1,3,16,17,33}) {
        std::vector<Buffers> buffers(count);
        std::vector<nss::TwscFullBatchItem> items(count),repeats(count);
        for (int k=0;k<count;++k) {
            auto& b=buffers[k];b.lda=m+3;b.scalar.assign(b.lda*8,-987);b.rows.resize(m);
            for(int i=0;i<m;++i) b.rows[i]=.01f+float(i%3)*.02f;
            for(int j=0;j<8;++j) {
                b.columns[j]=.01f+.002f*j;
                for(int i=0;i<m;++i) b.scalar[i+j*b.lda]=float(.2*std::sin((k+1)*(i+2)*(j+3)*.029));
            }
            b.batch=b.scalar;b.repeat=b.scalar;
            nss::twsc_filter_full(b.scalar.data(),m,8,b.lda,b.rows.data(),b.columns.data(),b.sw.data(),options,b.scalar_work);
            items[k]={b.batch.data(),m,8,b.lda,b.rows.data(),b.columns.data(),b.bw.data(),&options,&b.batch_work,nullptr};
            repeats[k]={b.repeat.data(),m,8,b.lda,b.rows.data(),b.columns.data(),b.rw.data(),&options,&b.repeat_work,nullptr};
        }
        nss::twsc_filter_full_batch(items.data(),count);
        nss::twsc_filter_full_batch(repeats.data(),count);
        for(std::size_t index=0;index<buffers.size();++index) {
            const auto& b=buffers[index];
            if(!compare_array(b.scalar.data(),b.batch.data(),b.scalar.size(),2e-4f) || b.batch!=b.repeat || b.sw!=b.bw || b.bw!=b.rw) {
                std::fprintf(stderr,"full TWSC batch mismatch m=%d count=%d item=%zu\n",m,count,index);
                for(int k=0;k<8;++k) std::fprintf(stderr,"s%d scalar=%.12g batch=%.12g\n",k,b.scalar_work.singular[k],b.batch_work.singular[k]);
                return false;
            }
        }
    }
    return true;
}

bool check_twsc_large_batches() {
    const nss::TwscSolverOptions options{};
    for (const auto [m,n] : {std::pair{1,64}, {49,70}, {192,90}, {81,140}, {768,256}}) {
        const int count = n == 256 ? 3 : 17;
        std::vector<nss::TwscWorkspace> scalar(count),batch(count),single(count);
        std::vector<std::vector<float>> values(count),outputs(count),again(count),row(count),col(count);
        std::vector<nss::TwscFullBatchItem> items(count),repeats(count);
        for (int k=0;k<count;++k) {
            values[k].resize(m*n); row[k].assign(m,.04f);col[k].assign(n,.04f);
            for (int j=0;j<n;++j) for(int i=0;i<m;++i)
                values[k][i+j*m]=k==0 ? .3f : float(.2+.09*std::sin((i+1)*(j+3)*(k+1)*.071));
            outputs[k]=values[k];again[k]=values[k];
            nss::twsc_filter_full(values[k].data(),m,n,m,row[k].data(),col[k].data(),nullptr,options,scalar[k]);
            items[k]={outputs[k].data(),m,n,m,row[k].data(),col[k].data(),nullptr,&options,&batch[k],nullptr};
            repeats[k]={again[k].data(),m,n,m,row[k].data(),col[k].data(),nullptr,&options,&single[k],nullptr};
        }
        for(int start=0;start<count;start+=16) {
            const int size=std::min(16,count-start);
            std::array<nss::TwscWorkspace*,16> prepared{};
            for(int k=0;k<size;++k) {
                auto& item=items[start+k];
                nss::twsc_prepare_group(item.group,m,n,m,*item.work);prepared[k]=item.work;
            }
            nss::twsc_svd64_batch(prepared.data(),m,n,size);
            for(int k=0;k<size;++k) {
                const auto& got=*prepared[k];const auto& expected=scalar[start+k];
                if(!nss::twsc_valid_svd(got.input.data(),m,n,m,got) || got.dictionary!=expected.dictionary || got.vt!=expected.vt) {
                    std::fprintf(stderr,"large TWSC decomposition mismatch %dx%d group %d\\n",m,n,start+k);return false;
                }
            }
        }
        nss::twsc_filter_full_batch(items.data(),count);
        for(int k=0;k<count;++k) nss::twsc_filter_full_batch(&repeats[k],1);
        for(int k=0;k<count;++k) {
            if(values[k]!=outputs[k] || outputs[k]!=again[k]) {
                std::fprintf(stderr,"large TWSC lane mismatch %dx%d group %d\n",m,n,k);return false;
            }
        }
    }
    return true;
}

bool check_ncsr_lane_batches() {
    struct Buffers {
        int m = 0;
        int lda = 0;
        std::vector<float> scalar;
        std::vector<float> batch;
        std::vector<float> repeat;
        std::vector<float> scalar_work;
        std::vector<float> batch_work;
        std::vector<float> repeat_work;
        std::array<float, 8> distances{};
        int status = 0;
    };

    constexpr int counts[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33};
    for (int m : {16, 64, 65, 256}) {
        for (int count : counts) {
            std::vector<Buffers> groups(static_cast<std::size_t>(count));
            std::vector<nss::NcsrFilterBatchItem> items(static_cast<std::size_t>(count));
            std::vector<nss::NcsrFilterBatchItem> repeats(static_cast<std::size_t>(count));
            for (int index = 0; index < count; ++index) {
                auto& b = groups[static_cast<std::size_t>(index)];
                b.m = m;
                b.lda = m + index % 3;
                b.scalar.assign(static_cast<std::size_t>(b.lda * 8), 0.f);
                for (int col = 0; col < 8; ++col) {
                    b.distances[static_cast<std::size_t>(col)] = 0.03f * static_cast<float>((col + index) % 5);
                    for (int row = 0; row < m; ++row) {
                        b.scalar[static_cast<std::size_t>(row + col * b.lda)] =
                            0.22f * std::sin(static_cast<float>((index + 4) * (row + 1) * (col + 2)) * 0.023f) +
                            (row == col ? 0.12f : 0.f);
                    }
                }
                b.batch = b.scalar;
                b.repeat = b.scalar;
                const int work_floats = nss::ncsr_filter_work_floats(m, 8);
                b.scalar_work.assign(static_cast<std::size_t>(work_floats), 0.f);
                b.batch_work.assign(static_cast<std::size_t>(work_floats), 0.f);
                b.repeat_work.assign(static_cast<std::size_t>(work_floats), 0.f);
                const float* distances = index % 2 == 0 ? b.distances.data() : nullptr;
                if (nss::ncsr_filter_group(b.scalar.data(), m, 8, b.lda, 0.01f, distances, b.scalar_work.data(),
                                           work_floats) != 0) {
                    std::fprintf(stderr, "scalar NCSR fixture failed for m=%d count=%d item=%d\n", m, count, index);
                    return false;
                }
                items[static_cast<std::size_t>(index)] = nss::NcsrFilterBatchItem{
                    b.batch.data(), m, 8, b.lda, 0.01f, distances, b.batch_work.data(), work_floats, &b.status};
                repeats[static_cast<std::size_t>(index)] = nss::NcsrFilterBatchItem{
                    b.repeat.data(), m, 8, b.lda, 0.01f, distances, b.repeat_work.data(), work_floats, nullptr};
            }
            if (nss::ncsr_filter_group_batch(items.data(), count) != 0 ||
                nss::ncsr_filter_group_batch(repeats.data(), count) != 0) {
                std::fprintf(stderr, "lane NCSR batch failed for m=%d count=%d\n", m, count);
                return false;
            }
            for (int index = 0; index < count; ++index) {
                const auto& b = groups[static_cast<std::size_t>(index)];
                if (b.status != 1 || !compare_array(b.scalar.data(), b.batch.data(), b.scalar.size(), 4e-3f)) {
                    std::fprintf(stderr, "lane NCSR mismatch for m=%d count=%d item=%d\n", m, count, index);
                    return false;
                }
                if (std::memcmp(b.batch.data(), b.repeat.data(), b.batch.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "lane NCSR is not deterministic for m=%d count=%d item=%d\n", m, count,
                                 index);
                    return false;
                }
            }
        }
    }
    return true;
}

bool check_ordered_queue() {
    nss::GroupKey a{64, 8, 1, nss::GroupAlgorithm::WNNM, false, false};
    nss::GroupKey b{64, 8, 1, nss::GroupAlgorithm::BM3D, true, false};
    std::vector<nss::GroupJob> jobs{{3, 3, 0, 0, a}, {1, 1, 0, 0, b}, {2, 2, 0, 0, a}};
    nss::bucket_group_jobs(jobs);
    if (jobs[0].key != b || jobs[1].key != a || jobs[2].ordinal != 3) {
        std::fprintf(stderr, "group bucketing is not key-stable\n");
        return false;
    }

    nss::OrderedCommitQueue<int> queue(0, 2);
    queue.push(2, 20);
    queue.push(0, 0);
    std::vector<int> committed;
    queue.drain([&](int value) { committed.push_back(value); });
    if (committed != std::vector<int>({0}) || queue.next_ordinal() != 1) {
        std::fprintf(stderr, "ordered drain violated raster order\n");
        return false;
    }
    queue.push(1, 10);
    queue.drain([&](int value) { committed.push_back(value); });
    if (committed != std::vector<int>({0, 10, 20}) || queue.next_ordinal() != 3) {
        std::fprintf(stderr, "ordered gap fill violated raster order\n");
        return false;
    }
    queue.push(3, 30);
    queue.push(4, 40);
    queue.finish([&](int value) { committed.push_back(value); });
    if (committed != std::vector<int>({0, 10, 20, 30, 40}) || queue.pending() != 0) {
        std::fprintf(stderr, "ordered finish violated raster order\n");
        return false;
    }

    nss::OrderedCommitQueue<int> bounded(10, 2);
    if (!bounded.push(12, 12) || bounded.push(12, 99) || bounded.push(9, 9) || bounded.push(13, 13)) {
        std::fprintf(stderr, "ordered queue did not reject duplicate/old/out-of-window ordinal\n");
        return false;
    }
    bounded.finish([&](int) {});
    if (bounded.complete() || bounded.next_ordinal() != 10 || bounded.pending() != 1) {
        std::fprintf(stderr, "ordered finish crossed a missing ordinal\n");
        return false;
    }
    if (!bounded.push(10, 10) || bounded.drain([&](int value) { committed.push_back(value); }) != 1 ||
        !bounded.push(11, 11) || bounded.drain([&](int) {}) != 2 || !bounded.complete()) {
        std::fprintf(stderr, "ordered queue did not recover after filling a gap\n");
        return false;
    }
    return true;
}

bool check_match_batches() {
    constexpr int width = 23;
    constexpr int height = 19;
    constexpr int stride = 32;
    constexpr int frames = 3;
    std::mt19937 rng(20260831u);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<std::vector<float>> planes(static_cast<std::size_t>(frames),
                                           std::vector<float>(static_cast<std::size_t>(stride * height)));
    for (auto& plane : planes) {
        for (float& value : plane) {
            value = dist(rng);
        }
    }
    const float* refs[frames] = {planes[0].data(), planes[1].data(), planes[2].data()};
    int strides[frames] = {stride, stride, stride};
    const nss::MatchBatchItem items[]{{0, 0, 1, 5, 1}, {4, 3, 4, 4, 4}, {7, 7, 8, 7, 8},
                                      {19, 15, 2, 3, 2}, {8, 7, 8, 6, 8}};
    constexpr int count = static_cast<int>(std::size(items));
    std::array<nss::Match, count * nss::kBmMaxGroup> batch{};
    std::array<int, count> counts{};
    if (nss::spatial_match_batch(refs[0], stride, width, height, items, count, batch.data(), nss::kBmMaxGroup,
                                 counts.data()) != 0) {
        std::fprintf(stderr, "spatial match batch returned an error\n");
        return false;
    }
    for (int i = 0; i < count; ++i) {
        nss::Match scalar[nss::kBmMaxGroup]{};
        const int n = nss::spatial_match(refs[0], stride, width, height, items[i].bx, items[i].by, items[i].block,
                                         items[i].bm_range, items[i].group, scalar);
        if (counts[i] != n || !compare_matches(batch.data() + static_cast<std::size_t>(i) * nss::kBmMaxGroup, scalar, n)) {
            std::fprintf(stderr, "spatial item %d mismatch batch_n=%d scalar_n=%d\n", i, counts[i], n);
            return false;
        }
    }

    nss::SearchConfig cfg;
    cfg.block = 4;
    cfg.step = 2;
    cfg.group = 8;
    cfg.bm_range = 4;
    cfg.radius = 1;
    cfg.ps_num = 2;
    cfg.ps_range = 3;
    const nss::MatchBatchItem temporal_items[]{{2, 2, 4, 4, 8}, {11, 7, 4, 3, 4}, {16, 11, 2, 3, 2}};
    constexpr int temporal_count = static_cast<int>(std::size(temporal_items));
    std::array<nss::Match, temporal_count * nss::kBmMaxGroup> temporal_batch{};
    std::array<int, temporal_count> temporal_counts{};
    if (nss::predictive_match_batch(refs, strides, frames, width, height, 1, cfg, temporal_items, temporal_count,
                                    temporal_batch.data(), nss::kBmMaxGroup, temporal_counts.data()) != 0) {
        std::fprintf(stderr, "predictive match batch returned an error\n");
        return false;
    }
    for (int i = 0; i < temporal_count; ++i) {
        nss::Match scalar[nss::kBmMaxGroup]{};
        nss::SearchConfig local = cfg;
        local.block = temporal_items[i].block;
        local.group = temporal_items[i].group;
        local.bm_range = temporal_items[i].bm_range;
        const int n = nss::predictive_match(refs, strides, frames, width, height, temporal_items[i].bx,
                                             temporal_items[i].by, 1, local, scalar);
        if (temporal_counts[i] != n ||
            !compare_matches(temporal_batch.data() + static_cast<std::size_t>(i) * nss::kBmMaxGroup, scalar, n)) {
            std::fprintf(stderr, "temporal item %d mismatch batch_n=%d scalar_n=%d\n", i, temporal_counts[i], n);
            return false;
        }
    }
    return true;
}

bool check_batch_contracts() {
    struct GuardedMatches {
        nss::Match value[1]{};
        std::uint64_t canary = 0x1122334455667788ULL;
        std::uint8_t padding[512]{};
    };
    constexpr int width = 32;
    constexpr int height = 32;
    std::vector<float> plane(static_cast<std::size_t>(width * height), 0.f);

    // Both entries are invalid only because the output leading dimension is
    // too small. Shape bucketing visits item 1 first, but the API must report
    // the smallest original input index and must not enter a matcher kernel.
    const nss::MatchBatchItem items[]{{8, 8, 8, 7, 8}, {8, 8, 8, 7, 4}};
    GuardedMatches guarded;
    int counts[2] = {-1, -1};
    const int rc = nss::spatial_match_batch(plane.data(), width, width, height, items, 2, guarded.value, 1, counts);
    if (rc != 1 || counts[0] != 0 || counts[1] != 0 || guarded.canary != 0x1122334455667788ULL) {
        std::fprintf(stderr, "matcher admission contract failed rc=%d counts=%d,%d canary=0x%llx\n", rc,
                     counts[0], counts[1], static_cast<unsigned long long>(guarded.canary));
        return false;
    }

    GuardedMatches nlh_guarded;
    int nlh_count = -1;
    const nss::MatchBatchItem nlh_item{8, 8, 8, 7, 16};
    const int nlh_rc = nss::nlh_spatial_match_batch(plane.data(), width, width, height, &nlh_item, 1,
                                                     nlh_guarded.value, 1, &nlh_count);
    if (nlh_rc != 1 || nlh_count != 0 || nlh_guarded.canary != 0x1122334455667788ULL) {
        std::fprintf(stderr, "NLH matcher admission contract failed rc=%d count=%d canary=0x%llx\n", nlh_rc,
                     nlh_count, static_cast<unsigned long long>(nlh_guarded.canary));
        return false;
    }

    const float* refs[] = {plane.data()};
    const int strides[] = {width};
    nss::SearchConfig cfg;
    cfg.block = 8;
    cfg.group = 8;
    cfg.bm_range = 7;
    const auto check_rejected = [&](const char* name, int result, const GuardedMatches& value, int count) {
        if (result != 1 || count != 0 || value.canary != 0x1122334455667788ULL) {
            std::fprintf(stderr, "%s admission contract failed rc=%d count=%d canary=0x%llx\n", name, result,
                         count, static_cast<unsigned long long>(value.canary));
            return false;
        }
        return true;
    };
    GuardedMatches nch_guarded;
    int nch_count = -1;
    const int nch_rc = nss::spatial_match_nch_batch(refs, strides, 1, width, height, &items[0], 1,
                                                    nch_guarded.value, 1, &nch_count);
    if (!check_rejected("NCH matcher", nch_rc, nch_guarded, nch_count))
        return false;
    GuardedMatches temporal_guarded;
    int temporal_count = -1;
    const int temporal_rc = nss::predictive_match_batch(refs, strides, 1, width, height, 0, cfg, &items[0], 1,
                                                        temporal_guarded.value, 1, &temporal_count);
    if (!check_rejected("temporal matcher", temporal_rc, temporal_guarded, temporal_count))
        return false;
    GuardedMatches temporal_nch_guarded;
    int temporal_nch_count = -1;
    const int temporal_nch_rc = nss::predictive_match_nch_batch(
        refs, strides, 1, 1, width, height, 0, cfg, &items[0], 1, temporal_nch_guarded.value, 1,
        &temporal_nch_count);
    if (!check_rejected("temporal NCH matcher", temporal_nch_rc, temporal_nch_guarded, temporal_nch_count))
        return false;
    GuardedMatches joint_guarded;
    int joint_count = -1;
    const nss::MatchBatchItem joint_item{8, 8, 6, 7, 8};
    const int joint_rc = nss::spatial_match_joint(plane.data(), width, width, height, &joint_item, 1,
                                                  joint_guarded.value, 1, &joint_count);
    if (!check_rejected("joint matcher", joint_rc, joint_guarded, joint_count))
        return false;

    // SVD and BM3D use different dimension buckets; failure reporting must
    // still use the original input order.
    nss::SvdBatchItem svd_items[2]{};
    svd_items[0].m = 16;
    svd_items[0].n = 8;
    svd_items[1].m = 8;
    svd_items[1].n = 8;
    if (nss::svd_economy_batch(svd_items, 2) != 1) {
        std::fprintf(stderr, "SVD first-failure index was not restored to input order\n");
        return false;
    }
    nss::Bm3dFilterBatchItem bm_items[2]{};
    bm_items[0].block = 8;
    bm_items[0].group = 8;
    bm_items[0].k = 1;
    bm_items[1].block = 4;
    bm_items[1].group = 8;
    bm_items[1].k = 1;
    if (nss::bm3d_filter_group_batch(bm_items, 2) != 1) {
        std::fprintf(stderr, "BM3D first-failure index was not restored to input order\n");
        return false;
    }
    return true;
}

template <typename Fill>
std::vector<float> make_values(std::size_t n, Fill&& fill) {
    std::vector<float> values(n);
    for (std::size_t i = 0; i < n; ++i) {
        values[i] = static_cast<float>(fill(i));
    }
    return values;
}

bool check_filter_batches() {
    std::mt19937 rng(911u);
    std::uniform_real_distribution<float> random(-0.6f, 0.6f);
    auto fill_random = [&](std::vector<float>& values) {
        for (float& value : values) {
            value = random(rng);
        }
    };

    {
        const int block = 4, area = 16, group = 4, k = 3, lda = 20;
        const int work_n = nss::bm3d_filter_work_floats(group, block);
        std::vector<float> scalar(static_cast<std::size_t>(lda * group));
        std::vector<float> batch = scalar;
        std::vector<float> ref(static_cast<std::size_t>(lda * group));
        fill_random(scalar);
        fill_random(ref);
        batch = scalar;
        std::vector<float> sw(static_cast<std::size_t>(work_n));
        std::vector<float> bw(static_cast<std::size_t>(work_n));
        float sweight = 1.f, bweight = 1.f;
        nss::bm3d_filter_group(scalar.data(), lda, group, k, block, 0.025f, true, ref.data(), &sweight, sw.data());
        nss::Bm3dFilterBatchItem item{batch.data(), lda, group, k, block, 0.025f, true, ref.data(), &bweight,
                                      bw.data()};
        if (nss::bm3d_filter_group_batch(&item, 1) != 0 || !compare_array(scalar.data(), batch.data(), scalar.size()) ||
            !close_float(sweight, bweight)) {
            std::fprintf(stderr, "BM3D scalar/batch mismatch\n");
            return false;
        }
        (void)area;
    }

    {
        const int m = 16, n = 4, lda = 20;
        const int work_n = nss::wnnm_shrink_work_floats(m, n);
        std::vector<float> scalar(static_cast<std::size_t>(lda * n));
        fill_random(scalar);
        std::vector<float> batch = scalar;
        std::vector<float> sw(static_cast<std::size_t>(work_n));
        std::vector<float> bw(static_cast<std::size_t>(work_n));
        float sweight = 1.f, bweight = 1.f;
        nss::wnnm_shrink(scalar.data(), m, n, lda, 0.03f, 1, 1, &sweight, sw.data(), work_n);
        nss::WnnmShrinkBatchItem item{batch.data(), m, n, lda, 0.03f, 1, 1, &bweight, bw.data(), work_n};
        if (nss::wnnm_shrink_batch(&item, 1) != 0 || !compare_array(scalar.data(), batch.data(), scalar.size()) ||
            !close_float(sweight, bweight)) {
            std::fprintf(stderr, "WNNM scalar/batch mismatch\n");
            return false;
        }
    }

    {
        const int m = 48, n = 4, lda = 64, nch = 3;
        const int work_n = nss::mcwnnm_filter_work_floats(m, n);
        const float sigma[3] = {0.02f, 0.025f, 0.03f};
        std::vector<float> scalar(static_cast<std::size_t>(lda * n));
        fill_random(scalar);
        std::vector<float> batch = scalar;
        std::vector<float> sw(static_cast<std::size_t>(work_n));
        std::vector<float> bw(static_cast<std::size_t>(work_n));
        float sweight = 1.f, bweight = 1.f;
        nss::mcwnnm_filter_group(scalar.data(), m, n, lda, nch, sigma, 3, 1.1f, 1.01f, 1, 1, &sweight, sw.data(),
                                 work_n);
        nss::McwnnmFilterBatchItem item{batch.data(), m, n, lda, nch, sigma, 3, 1.1f, 1.01f, 1, 1, &bweight,
                                        bw.data(), work_n};
        if (nss::mcwnnm_filter_group_batch(&item, 1) != 0 || !compare_array(scalar.data(), batch.data(), scalar.size(), 2e-4f) ||
            !close_float(sweight, bweight, 2e-4f)) {
            std::fprintf(stderr, "MCWNNM scalar/batch mismatch\n");
            return false;
        }
    }


    {
        const int m = 16, n = 4, lda = 20;
        const int work_n = nss::ncsr_filter_work_floats(m, n);
        const float distances[4] = {0.f, 0.2f, 0.4f, 0.1f};
        std::vector<float> scalar(static_cast<std::size_t>(lda * n));
        fill_random(scalar);
        std::vector<float> batch = scalar;
        std::vector<float> sw(static_cast<std::size_t>(work_n));
        std::vector<float> bw(static_cast<std::size_t>(work_n));
        nss::ncsr_filter_group(scalar.data(), m, n, lda, 0.025f, distances, sw.data(), work_n);
        nss::NcsrFilterBatchItem item{batch.data(), m, n, lda, 0.025f, distances, bw.data(), work_n};
        if (nss::ncsr_filter_group_batch(&item, 1) != 0 || !compare_array(scalar.data(), batch.data(), scalar.size(), 2e-4f)) {
            std::fprintf(stderr, "NCSR scalar/batch mismatch\n");
            return false;
        }
    }

    {
        const int m=16,n=4,lda=20;
        std::vector<float> input(lda*n),reference(lda*n);
        fill_random(input);fill_random(reference);
        nss::NlhWorkspace scalar,batch;
        const nss::NlhGroupOptions options{4,.025,true,1,2,.5};
        nss::nlh_filter_full(input.data(),reference.data(),m,n,lda,options,nullptr,scalar);
        nss::NlhFullBatchItem item{input.data(),reference.data(),m,n,lda,&options,nullptr,&batch};
        nss::nlh_filter_full_batch(&item,1);
        if(scalar.numerator!=batch.numerator || scalar.denominator!=batch.denominator) {
            std::fprintf(stderr,"full NLH batch mismatch\n");return false;
        }
    }
    return true;
}

bool check_batch_failure_continues() {
    // A malformed item must be reported without preventing a later bucket from
    // completing. This is the contract host filters use for short/invalid
    // groups discovered in one matcher window.
    constexpr int m = 4;
    constexpr int n = 2;
    constexpr int lda = 4;
    std::vector<float> good(static_cast<std::size_t>(lda * n));
    for (std::size_t i = 0; i < good.size(); ++i) {
        good[i] = 0.1f + static_cast<float>(i) * 0.03f;
    }
    const std::vector<float> before = good;
    std::vector<float> work(static_cast<std::size_t>(nss::wnnm_shrink_work_floats(m, n)));
    int bad_status = -1;
    int good_status = -1;
    nss::WnnmShrinkBatchItem items[2]{};
    items[0] = nss::WnnmShrinkBatchItem{nullptr, m, n, lda, 0.03f, 0, 0, nullptr, work.data(),
                                       static_cast<int>(work.size()), &bad_status};
    items[1] = nss::WnnmShrinkBatchItem{good.data(), m, n, lda, 0.03f, 0, 0, nullptr, work.data(),
                                       static_cast<int>(work.size()), &good_status};
    const int rc = nss::wnnm_shrink_batch(items, 2);
    if (rc != 1 || bad_status != 0 || good_status != 1) {
        std::fprintf(stderr, "batch failure did not preserve per-item progress (rc=%d bad=%d good=%d)\n", rc,
                     bad_status, good_status);
        return false;
    }
    for (float value : good) {
        if (!std::isfinite(value)) {
            std::fprintf(stderr, "successful batch item produced a non-finite value\n");
            return false;
        }
    }
    if (good == before) {
        std::fprintf(stderr, "successful batch item was not processed after a failure\n");
        return false;
    }
    return true;
}

}  // namespace

// Runs of block-8 items at step 4 (square_runs = true) against spatial_match per
// item: exact on dyadic data, within a distance band (near ties only) on random
// data, and per-reference on nonfinite data or shapes outside the admission.
bool check_square_runs() {
    constexpr int width = 157;
    constexpr int height = 29;
    constexpr int stride = 160;
    std::mt19937 rng(20261110u);
    std::uniform_int_distribution<int> level(-32, 32);
    std::uniform_real_distribution<float> uniform(-1.f, 1.f);
    std::vector<float> dyadic(static_cast<std::size_t>(stride * height), 0.f);
    std::vector<float> random(dyadic.size(), 0.f);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            dyadic[static_cast<std::size_t>(y * stride + x)] = static_cast<float>(level(rng)) / 32.f;
            random[static_cast<std::size_t>(y * stride + x)] = uniform(rng);
        }
    }
    // Rows of items: a 37-item run (split at 32), runs that reach the left and
    // right edges, a clamped last item, a lone item, and group 8 (never served).
    std::vector<nss::MatchBatchItem> items;
    auto row = [&](int x0, int y, int n, int range, int group, int step = 4) {
        for (int i = 0; i < n; ++i) items.push_back(nss::MatchBatchItem{x0 + step * i, y, 8, range, group, 0});
    };
    row(0, 0, 37, 7, 16);
    row(2, 9, 6, 11, 32);
    row(121, 21, 10, 7, 16);  // the last item's x is clamped
    row(60, 4, 1, 7, 16);
    row(16, 12, 5, 7, 8);
    row(40, 12, 5, 7, 64);
    row(100, 3, 4, 40, 16);  // the window covers the whole image
    row(8, 17, 4, 7, 16, 8);
    const int count = static_cast<int>(items.size());
    auto check = [&](const std::vector<float>& plane, bool exact, const char* name) {
        std::vector<nss::Match> batch(static_cast<std::size_t>(count) * nss::kBmMaxGroup);
        std::vector<int> counts(static_cast<std::size_t>(count), 0);
        if (nss::spatial_match_batch(plane.data(), stride, width, height, items.data(), count, batch.data(),
                                     nss::kBmMaxGroup, counts.data(), true) != 0) {
            std::fprintf(stderr, "%s: square batch returned an error\n", name);
            return false;
        }
        for (int i = 0; i < count; ++i) {
            const auto& item = items[static_cast<std::size_t>(i)];
            nss::Match scalar[nss::kBmMaxGroup]{};
            const int n = nss::spatial_match(plane.data(), stride, width, height, item.bx, item.by, item.block,
                                             item.bm_range, item.group, scalar);
            const nss::Match* got = batch.data() + static_cast<std::size_t>(i) * nss::kBmMaxGroup;
            if (counts[static_cast<std::size_t>(i)] != n) {
                std::fprintf(stderr, "%s: item %d count %d != %d\n", name, i, counts[static_cast<std::size_t>(i)], n);
                return false;
            }
            for (int j = 0; j < n; ++j) {
                const bool same = got[j].x == scalar[j].x && got[j].y == scalar[j].y && got[j].t == scalar[j].t &&
                                  got[j].ordinal == scalar[j].ordinal;
                const float band = 4e-6f * std::max(1.f, scalar[j].dist);
                const bool dist_ok = exact ? std::memcmp(&got[j].dist, &scalar[j].dist, sizeof(float)) == 0
                                           : std::fabs(got[j].dist - scalar[j].dist) <= band;
                // Off dyadic data only a near tie (within the band) may swap two candidates.
                if (!dist_ok || (!same && exact)) {
                    std::fprintf(stderr, "%s: item %d rank %d (%d,%d %.9g) != (%d,%d %.9g)\n", name, i, j, got[j].x,
                                 got[j].y, got[j].dist, scalar[j].x, scalar[j].y, scalar[j].dist);
                    return false;
                }
            }
        }
        return true;
    };
    if (!check(dyadic, true, "dyadic") || !check(random, false, "random")) {
        return false;
    }
    // A nonfinite value sends each run it reaches to the per-reference matcher.
    auto nonfinite = dyadic;
    nonfinite[static_cast<std::size_t>(5 * stride + 30)] = std::numeric_limits<float>::infinity();
    nonfinite[static_cast<std::size_t>(14 * stride + 7)] = std::numeric_limits<float>::quiet_NaN();
    if (!check(nonfinite, true, "nonfinite")) {
        return false;
    }
    std::printf("square run matcher checks complete\n");
    return true;
}

int main(int argc, char** argv) {
    if (!hq_test_target(argc, argv)) return 77;
    if (!check_ordered_queue()) {
        return 1;
    }
    if (!check_match_batches() || !check_square_runs()) {
        return 1;
    }
    if (!check_batch_contracts()) {
        return 1;
    }
    if (!check_svd_lane_batches()) {
        return 1;
    }
    if (!check_wnnm_large_batches()) {
        std::fprintf(stderr, "WNNM large-group batch mismatch\n");
        return 1;
    }
    if (!check_wnnm_lane_batches()) {
        return 1;
    }
    if (!check_twsc_lane_batches()) {
        return 1;
    }
    if (!check_twsc_large_batches() || !check_ncsr_lane_batches()) {
        return 1;
    }
    if (!check_filter_batches()) {
        return 1;
    }
    if (!check_batch_failure_continues()) {
        return 1;
    }

    constexpr int width = 12;
    constexpr int height = 12;
    constexpr int stride = 16;
    std::vector<float> plane(static_cast<std::size_t>(stride * height), 0.f);
    nss::MatchBatchItem items[2]{{0, 0, 2, 2, 4}, {8, 8, 4, 2, 4}};
    nss::Match matches[2 * 4]{};
    int counts[2]{};
    if (nss::spatial_match_batch(plane.data(), stride, width, height, items, 2, matches, 4, counts) != 0 ||
        counts[0] != 4 || counts[1] != 4) {
        std::fprintf(stderr, "batched matcher failed\n");
        return 1;
    }

    float a0[8] = {1.f, 0.f, 0.f, 1.f, 2.f, 0.f, 0.f, 2.f};
    float a1[8] = {2.f, 0.f, 0.f, 2.f, 1.f, 0.f, 0.f, 1.f};
    float u0[8]{}, u1[8]{}, s0[2]{}, s1[2]{}, vt0[4]{}, vt1[4]{};
    nss::SvdBatchItem svd_items[2]{{4, 2, a0, 4, u0, 4, s0, vt0, 2, nullptr, 0},
                                   {4, 2, a1, 4, u1, 4, s1, vt1, 2, nullptr, 0}};
    if (nss::svd_economy_batch(svd_items, 2) != 0 || !(s0[0] >= s0[1]) || !(s1[0] >= s1[1])) {
        std::fprintf(stderr, "batched SVD failed\n");
        return 1;
    }
    float g0[4]{}, g1[4]{};
    nss::GemmNNBatchItem gemm_items[2]{{2, 2, 2, a0, 2, a0, 2, g0, 2},
                                       {2, 2, 2, a1, 2, a1, 2, g1, 2}};
    nss::gemm_nn_batch(gemm_items, 2);
    if (!std::isfinite(g0[0]) || !std::isfinite(g1[0])) {
        std::fprintf(stderr, "batched GEMM failed\n");
        return 1;
    }
    std::printf("batch scheduler ordering checks complete\n");
    return 0;
}
