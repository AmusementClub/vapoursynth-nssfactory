// SPDX-License-Identifier: GPL-2.0-only
// Group kernel shell for filters whose result is the (optionally row-centered)
// m x n group matrix A times an n x n matrix M derived from the Gram matrix
// A^T A (WNNM: singular-value shrinkage; NCSR: centralized code shrinkage).
//
// Columns beyond the group's actual count are zero and contribute zero
// singular values. Every step has a fixed order, so the result is run-to-run
// identical. The image rows are streamed twice (Gram, then reconstruction).
//
// With GramGroupArgs::fused the kernels add their weighted patches to the
// fixed-point accumulators themselves (exact integer sums, any order) and
// write neither values nor patch records.
//
// Up to 8 columns (the default group size): three kernels (below), the
// eigen step one thread per group with the Gram matrix and eigenvectors in
// registers and a cyclic Jacobi sweep.
// Above 8: N threads per group (two groups to a block of 32 at N = 16), with
// the two N x N matrices in shared memory and the round-robin parallel Jacobi
// of block_jacobi.cuh, or at N = 32 for a model with kDivideAndConquer,
// block_eigen's divide and conquer (block_tridiag.cuh).
// Thread j owns Gram row j and output column j. (One thread per group does
// not scale there: registers cannot hold the matrices, a per-thread stack
// frame of that size makes the driver reserve unbudgeted device memory, and
// per-thread shared memory caps a block at a handful of threads.)
//
// Model requirements (a trivially copyable struct passed to the kernel):
//   bool center() const;  // subtract each row's mean over the group
//   template <int N> float finish(float* g, const float* v, const DeviceMatch* matches, int n, int area,
//                                 bool codes) const;
//     on entry g carries the Gram matrix's eigenvalues on its diagonal and v
//     the eigenvectors (column i for eigenvalue i); on return g holds M
//     (X = A M, row-vector convention: x_c = sum_k a_k M[k * N + c]), or with
//     `codes` the factor C of M = V C, which the block kernel multiplies out
//     across its threads; the return value is the aggregation weight of the
//     group's patches.
//   Optionally, for the block kernels (lane 0 runs `finish` otherwise):
//   template <int N> float finish_lane(float* g, const float* v, const DeviceMatch* matches, int n, int area,
//                                      int lane) const;
//     `finish` with `codes` on the group's N threads, thread `lane` writing
//     row `lane` of C; every thread of the block calls it (it holds a barrier
//     between reading the eigenvalues and writing C).
//   static constexpr int kLaneFinishMax = 16;
//     finish_lane only up to that N (lane 0 runs `finish` above it).
//   static constexpr bool kWarpPolicy = true;
//     at N=32, row_gains(values, gains, n, area, lane) writes the spectral
//     gains directly and returns the weight. The eigenvectors stay in rows.
//   static constexpr bool kDivideAndConquer = true;
//     groups of 17 to 32 take Householder tridiagonalization and divide and
//     conquer for the eigen step (a third of the Jacobi's time on 32 x 32
//     Gram matrices) and need gram_scratch_floats(group, true). Its accuracy
//     is absolute (about eps |G|) where the Jacobi's is relative: right for
//     centred groups (NCSR: closer to the CPU in every case measured), not for
//     uncentred ones with one dominant eigenvalue, where the small values lose
//     relative accuracy (WNNM, which takes it anyway: 76 to 101 dB against the
//     CPU where the Jacobi kept 95 or more, the same against the clean image).
#pragma once

#include "cuda/common/aggregate.hpp"
#include "cuda/common/block_jacobi.cuh"
#include "cuda/common/block_tridiag.cuh"
#include "cuda/common/fixed_accumulate.cuh"
#include "cuda/common/gram_group.hpp"
#include "cuda/common/gram_shrink.cuh"
#include "cuda/common/match.hpp"
#include "cuda/runtime/error.hpp"

#include <cuda_runtime.h>
#if NSS_CUDA_SOLVERDX
#include <cusolverdx.hpp>
#endif

#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace nss_cuda {

struct GramGroupArgs {
    const float* const* src;    // device array of per-frame plane pointers (DeviceMatch::t)
    int pitch;
    const DeviceMatch* matches; // batch * group (group-strided)
    const int* counts;
    int batch;
    int block;
    int group;                  // <= 32
    float* values;              // batch * group * block^2
    AggregatePatch* patches;    // batch * group
    FixedTarget fused{};        // with num set: aggregate here; values and patches are unused
    float* scratch = nullptr;   // batch * gram_scratch_floats(group)
};
static_assert(kGramDcFloats == block_eigen_dc_reals(32), "gram_scratch_floats");


template <class Model, class = void>
struct GramDivide : std::false_type {};
template <class Model>
struct GramDivide<Model, std::void_t<decltype(Model::kDivideAndConquer)>>
    : std::bool_constant<Model::kDivideAndConquer> {};

template <class Model, class = void>
struct GramWarpPolicy : std::false_type {};
template <class Model>
struct GramWarpPolicy<Model, std::void_t<decltype(Model::kWarpPolicy)>> : std::bool_constant<Model::kWarpPolicy> {};

template <class Model, class = void>
struct GramLaneFinish : std::false_type {};
template <class Model>
struct GramLaneFinish<Model, std::void_t<decltype(&Model::template finish_lane<16>)>> : std::true_type {};
template <class Model, class = void>
struct GramLaneFinishMax : std::integral_constant<int, 32> {};
template <class Model>
struct GramLaneFinishMax<Model, std::void_t<decltype(Model::kLaneFinishMax)>>
    : std::integral_constant<int, Model::kLaneFinishMax> {};

// N threads per group and 32 / N groups per block, so that the warp is full
// (a block's groups share the barriers and nothing else). A block's last
// groups may lie beyond the batch: they run as empty groups and store nothing.
template <int N, class Model, bool Broadcast = false, int Active = N, bool Paired = false>
__device__ __forceinline__ void gram_block(const GramGroupArgs& a, const Model& model) {
    static_assert(Active > 0 && Active <= N, "group capacity exceeds the physical matrix");
    constexpr int kGroups = 32 / N;
    constexpr bool tuned = GramWarpPolicy<Model>::value;
    constexpr bool direct = tuned && N == 32;
    // Offset the second half warp's banks for the two 16-column groups.
    constexpr int stride = N * N + (tuned && N == 16 ? 12 : 0);
    // The direct path uses v for aligned reflector panels, then N gains.
    // cuSolverDx also needs a complete backup for non-convergence.
#if NSS_CUDA_SOLVERDX
    constexpr int v_stride = stride;
#else
    constexpr int v_stride = direct ? block_eigen_panel_reals(Active) : stride;
#endif
    static_assert(!direct || (GramDivide<Model>::value && v_stride >= N));
    __shared__ __align__(direct ? 16 : alignof(float)) float g_all[kGroups][stride], v_all[kGroups][v_stride],
        cs_all[kGroups][N + 2], weight_all[kGroups];
    [[maybe_unused]] __shared__ int flag;  // block_jacobi's (not NCSR's divide and conquer)
    const int slot = threadIdx.x / N, lane = threadIdx.x % N;
    float* const g = g_all[slot];
    float* const v = v_all[slot];
    [[maybe_unused]] float* const cs = cs_all[slot];
    float& weight = weight_all[slot];
    const bool live = static_cast<int>(blockIdx.x) * kGroups + slot < a.batch;
    const int r = live ? blockIdx.x * kGroups + slot : a.batch - 1;
    const int area = a.block * a.block;
    const int n = live ? min(a.counts[r], a.group) : 0;
    const DeviceMatch* m = a.matches + static_cast<long long>(r) * a.group;
    float* x = a.values + static_cast<long long>(r) * a.group * area;
    const float* col[Broadcast ? 1 : N];
#pragma unroll
    for (int j = 0; !Broadcast && j < N; ++j) {
        const DeviceMatch& mj = m[j < n ? j : 0];
        col[j] = a.src[mj.t] + static_cast<long long>(mj.y) * a.pitch + mj.x;
    }
    // One source address per lane. All lanes participate, even for a
    // partial group or a discarded rolling slice. Each half warp handles
    // its own matrix at N=16. Keep both sum and product order unchanged.
    const DeviceMatch& own_match = m[lane < n ? lane : 0];
    const float* const own = a.src[own_match.t] + static_cast<long long>(own_match.y) * a.pitch + own_match.x;
    const bool center = model.center();
    // Gram row `lane`. The pixel's offset advances by a column counter: no
    // division by the run-time block size (two nested loops lost more, 0.93,
    // than the division cost).
    float acc[N];
#pragma unroll
    for (int k = 0; k < N; ++k) acc[k] = 0.f;
    // Each lane owns the positive cyclic diagonals up to N/2. Only
    // the first half owns the diameter. Each coefficient retains its
    // pixel order and is written once to both symmetric positions.
    if (Broadcast && (N == 16 || N == 32) && !center) {
        float triangle[N / 2 + 1] = {};
        constexpr int pixels_per_step = direct ? 4 : 2;
#pragma unroll pixels_per_step
        for (int p = 0, c = 0, offset = 0; p < area; ++p) {
            const float mine = lane < n ? own[offset] : 0.f;
            triangle[0] = fmaf(mine, mine, triangle[0]);
#pragma unroll
            for (int d = 1; d < N / 2; ++d) {
                const float other = __shfl_sync(0xffffffffu, mine, (lane + d) & (N - 1), N);
                triangle[d] = fmaf(mine, other, triangle[d]);
            }
            const float opposite = __shfl_sync(0xffffffffu, mine, (lane + N / 2) & (N - 1), N);
            if (lane < N / 2) triangle[N / 2] = fmaf(mine, opposite, triangle[N / 2]);
            if (++c == a.block) c = 0, offset += a.pitch - a.block;
            ++offset;
        }
        g[lane * N + lane] = triangle[0];
#pragma unroll
        for (int d = 1; d < N / 2; ++d) {
            const int column = (lane + d) & (N - 1);
            g[lane * N + column] = triangle[d];
            g[column * N + lane] = triangle[d];
        }
        if (lane < N / 2) {
            g[lane * N + lane + N / 2] = triangle[N / 2];
            g[(lane + N / 2) * N + lane] = triangle[N / 2];
        }
    } else {
        for (int p = 0, c = 0, offset = 0; p < area; ++p) {
            float mine = lane < n ? own[offset] : 0.f;
            float row[N];
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < N; ++j) {
                if constexpr (Broadcast)
                    row[j] = __shfl_sync(0xffffffffu, mine, j, N);
                else
                    row[j] = j < n ? col[j][offset] : 0.f;
                sum += row[j];
            }
            if (center) {
                const float mu = sum / static_cast<float>(Broadcast ? max(n, 1) : n);
#pragma unroll
                for (int j = 0; j < N; ++j) row[j] = j < n ? row[j] - mu : 0.f;
                mine = lane < n ? mine - mu : 0.f;
            }
#pragma unroll
            for (int k = 0; k < N; ++k) acc[k] = fmaf(mine, row[k], acc[k]);
            if (++c == a.block) c = 0, offset += a.pitch - a.block;
            ++offset;
        }
#pragma unroll
        for (int k = 0; k < N; ++k) g[lane * N + k] = acc[k];
    }
    __syncthreads();
    if constexpr (N == 32 && GramDivide<Model>::value) {
        // Householder tridiagonalization and divide and conquer (one group
        // a block of 32; eig_bench.cu: 0.14 against 0.47 ms per 1000
        // matrices). The reflectors take v until the vectors are ready
        // in the rows of g and the eigenvalues are in values.
        constexpr int dc_stride = direct ? kGramLeafFloats : kGramDcFloats;
        __shared__ float fast[block_eigen_fast_reals(N)], values[block_eigen_slow_reals(N)];
#if NSS_CUDA_SOLVERDX && defined(__CUDA_ARCH__)
        // cuSolverDx heev (QR algorithm, absolute accuracy like divide and
        // conquer; 1.5x it on 32 x 32 matrices alone): column-major with the
        // vectors over the input, so vector j is g[j * N .. j * N + N), the
        // layout block_eigen leaves. A group it does not converge on takes
        // the divide and conquer from the copy in v.
        using Heev = decltype(cusolverdx::Size<N>() + cusolverdx::Precision<float>() +
                              cusolverdx::Type<cusolverdx::type::real>() + cusolverdx::Function<cusolverdx::heev>() +
                              cusolverdx::FillMode<cusolverdx::fill_mode::lower>() +
                              cusolverdx::Arrangement<cusolverdx::arrangement::col_major>() +
                              cusolverdx::Job<cusolverdx::job::overwrite_vectors>() + cusolverdx::SM<__CUDA_ARCH__>() +
                              cusolverdx::Block() + cusolverdx::BlockDim<N>());
        __shared__ float heev_work[Heev::workspace_size > 0 ? Heev::workspace_size : 1];
        __shared__ typename Heev::status_type heev_info;
        for (int e = lane; e < N * N; e += N) v[e] = g[e];
        __syncthreads();
        Heev().execute(g, values, heev_work, &heev_info);
        __syncthreads();
        if (heev_info != 0) {
            for (int e = lane; e < N * N; e += N) g[e] = v[e];
            __syncthreads();
            block_eigen<float, true, Model::kSharedDc32, Broadcast, direct, Active, Paired>(
                g, v, N, fast, values, a.scratch + static_cast<long long>(blockIdx.x) * dc_stride);
        }
#else
        block_eigen<float, true, Model::kSharedDc32, Broadcast, direct, Active, Paired>(
            g, v, N, fast, values, a.scratch + static_cast<long long>(blockIdx.x) * dc_stride);
#endif
        __syncthreads();
        if constexpr (direct) {
            const float w = model.row_gains(values, v, n, area, lane);
            if (lane == 0) weight = w;
        } else {
            // Restore block_jacobi's column and diagonal layout.
            for (int e = lane; e < N * N; e += N) v[e] = g[(e % N) * N + e / N];
            __syncthreads();
            for (int e = lane; e < N * N; e += N) g[e] = e / N == e % N ? values[e / N] : 0.f;
            __syncthreads();
        }
    } else {
        // N=16 has exactly two matrices in one full 32-thread CTA.
        block_jacobi<float, N, N == 16 && Model::kWarpJacobi16, tuned && N == 16, tuned && N == 16>(
            g, v, cs, &flag, true, lane);
    }
    if constexpr (!direct) {
        if constexpr (GramLaneFinish<Model>::value && N <= GramLaneFinishMax<Model>::value) {
            const float w = model.template finish_lane<N>(g, v, m, n, area, lane);
            if (lane == 0 && live) weight = w;
        } else if (lane == 0 && live) {
            weight = model.template finish<N>(g, v, m, n, area, true);
        }
    }
    __syncthreads();
    const bool fused = a.fused.num != nullptr;
    const long long cell =
        fused && lane < n ? fixed_patch_cell(a.fused, m[lane].t, m[lane].y, m[lane].x) : -1;
    // X = A M: output column `lane`, with that column of M = V C.
    const bool write = lane < n && (!fused || cell >= 0);
    // Broadcast sources must remain active even when their output is discarded.
    if (Broadcast || write) {
        if constexpr (direct) {
            // Round each C[i,lane] as when it was stored in shared memory.
            // Use all 32 eigenvectors and retain the FMA order for each k.
#pragma unroll
            for (int i = 0; i < N; ++i) {
                const float coeff = __fmul_rn(v[i], g[i * N + lane]);
#pragma unroll
                for (int k = 0; k < Active; ++k)
                    acc[k] = fmaf(g[i * N + k], coeff, i == 0 ? 0.f : acc[k]);
            }
        } else {
#pragma unroll
            for (int k = 0; k < Active; ++k) {
                float sum = 0.f;
#pragma unroll
                for (int i = 0; i < N; ++i) sum = fmaf(v[k * N + i], g[i * N + lane], sum);
                acc[k] = sum;
            }
        }
        // Four independent dot products hide the latency of the ordered
        // FMAs. Padded input lanes already broadcast zero. The block width
        // must contain whole runs, so no run crosses a patch-row boundary.
        constexpr int run = 4;
        if (tuned && Broadcast && fused && !center && a.block % run == 0) {
            for (int p = 0, c = 0, offset = 0, target = 0; p < area; p += run) {
                float mine[run], value[run] = {};
#pragma unroll
                for (int i = 0; i < run; ++i) mine[i] = lane < n ? own[offset + i] : 0.f;
#pragma unroll
                for (int j = 0; j < Active; ++j) {
#pragma unroll
                    for (int i = 0; i < run; ++i)
                        value[i] = fmaf(__shfl_sync(0xffffffffu, mine[i], j, N), acc[j], value[i]);
                }
                if (write) {
#pragma unroll
                    for (int i = 0; i < run; ++i) fixed_add(a.fused.num, cell + target + i, weight * value[i]);
                }
                c += run;
                if (c == a.block) c = 0, offset += a.pitch - a.block, target += a.fused.pitch - a.block;
                offset += run, target += run;
            }
        } else {
            for (int p = 0, c = 0, offset = 0, target = 0; p < area; ++p) {
                const float mine = lane < n ? own[offset] : 0.f;
                float row[N];
                float sum = 0.f;
#pragma unroll
                for (int j = 0; j < Active; ++j) {
                    if constexpr (Broadcast)
                        row[j] = __shfl_sync(0xffffffffu, mine, j, N);
                    else
                        row[j] = j < n ? col[j][offset] : 0.f;
                    sum += row[j];
                }
                const float mu = center ? sum / static_cast<float>(Broadcast ? max(n, 1) : n) : 0.f;
                float out = 0.f;
#pragma unroll
                for (int k = 0; k < Active; ++k) out = fmaf(k < n ? row[k] - mu : 0.f, acc[k], out);
                if (write && fused) {
                    fixed_add(a.fused.num, cell + target, weight * (out + mu));
                } else if (write) {
                    x[lane * area + p] = out + mu;
                }
                if (++c == a.block) c = 0, offset += a.pitch - a.block, target += a.fused.pitch - a.block;
                ++offset, ++target;
            }
        }
        if (write && fused) fixed_add(a.fused.den, cell, weight);
    }
    if (fused || !live) return;
    for (int j = lane; j < a.group; j += N) {
        a.patches[static_cast<long long>(r) * a.group + j] =
            j < n ? AggregatePatch{m[j].x, m[j].y, m[j].t, weight} : AggregatePatch{0, 0, -1, 0.f};
    }
}

template <int N, class Model, bool Broadcast = false>
__global__ void gram_block_kernel(GramGroupArgs a, Model model) {
    gram_block<N, Model, Broadcast>(a, model);
}
// With divide and conquer at N = 32 a launch bound keeps three one-warp
// blocks a scheduler (168 registers; 185 left two: NCSR groups of 32 1.13x,
// stack unchanged). WNNM's kernel has 168 without one, and any bound changed
// its code: 0.91.
template <int N, class Model, bool Broadcast = false, int Active = N>
__global__ void __launch_bounds__(32, 12) gram_block_bounded_kernel(GramGroupArgs a, Model model) {
    gram_block<N, Model, Broadcast, Active>(a, model);
}

template <class Model, int Active>
__global__ void __launch_bounds__(32, 12) gram_paired_leaves_kernel(GramGroupArgs a, Model model) {
    gram_block<32, Model, true, Active, true>(a, model);
}

// Up to 8 columns: three kernels, so that the eigen step runs in registers
// without waiting on memory and the image is read as consecutive words (one
// kernel with a thread per group read a word per thread and request: WNNM
// 764 fps against 795, radius 1 543 against 651, block_step 4 404 against 517).
// - gram_rows_kernel: 8 threads per group, thread l taking the pixels of
//   column l (l + 8, ...) of every patch; a row of a patch is then one
//   request of the group's threads. Each thread sums its pixels' products and
//   a shuffle tree adds the 8 partial Gram matrices.
// - gram_solve_kernel: one thread per group, Gram matrix to M.
// - gram_apply_kernel: the layout of the first again, X = A M pixel by pixel.
// The scratch is interleaved over chunks of 64 groups (element e of group r
// at e * width + r % 64, width the groups of the chunk), so the solve
// kernel's warps and the 8-thread groups both touch consecutive words.
constexpr int kGramChunk = 64, kGramLanes = 8, kGramWarps = 4;

__device__ __forceinline__ float* gram_split_at(const GramGroupArgs& a, int r) {
    const int chunk = r / kGramChunk;
    return a.scratch + static_cast<long long>(chunk) * kGramChunk * kGramSplitFloats + r % kGramChunk;
}
__device__ __forceinline__ int gram_split_width(const GramGroupArgs& a, int r) {
    return min(kGramChunk, a.batch - r / kGramChunk * kGramChunk);
}

// The centered pixel p = (row, c) of the group's patches and its mean.
__device__ __forceinline__ float gram_pixel(const float* const* col, int offset, int n, bool center, float* value) {
    constexpr int N = 8;
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        value[j] = j < n ? col[j][offset] : 0.f;
        sum += value[j];
    }
    const float mu = center ? sum / static_cast<float>(n) : 0.f;
#pragma unroll
    for (int j = 0; j < N; ++j) value[j] = j < n ? value[j] - mu : 0.f;
    return mu;
}

template <class Model>
__global__ void gram_rows_kernel(GramGroupArgs a, Model model) {
    constexpr int N = 8;
    const int lane = threadIdx.x % kGramLanes;
    const int slot = (blockIdx.x * blockDim.x + threadIdx.x) / kGramLanes;
    const bool live = slot < a.batch;
    const int r = live ? slot : a.batch - 1;  // idle groups mirror the last one and store nothing
    const int n = min(a.counts[r], a.group);
    const DeviceMatch* m = a.matches + static_cast<long long>(r) * a.group;
    const float* col[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const DeviceMatch& mj = m[j < n ? j : 0];
        col[j] = a.src[mj.t] + static_cast<long long>(mj.y) * a.pitch + mj.x;
    }
    const bool center = model.center();
    float g[kGramSplitGram];
#pragma unroll
    for (int e = 0; e < kGramSplitGram; ++e) g[e] = 0.f;
    for (int row = 0; row < a.block; ++row) {
        for (int c = lane; c < a.block; c += kGramLanes) {
            float value[N];
            gram_pixel(col, row * a.pitch + c, n, center, value);
#pragma unroll
            for (int j = 0; j < N; ++j) {
#pragma unroll
                for (int k = 0; k <= j; ++k) g[j * (j + 1) / 2 + k] = fmaf(value[j], value[k], g[j * (j + 1) / 2 + k]);
            }
        }
    }
    float* const out = gram_split_at(a, r);
    const int width = gram_split_width(a, r);
#pragma unroll
    for (int e = 0; e < kGramSplitGram; ++e) {
        float sum = g[e];
#pragma unroll
        for (int offset = 1; offset < kGramLanes; offset <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        if (live && e % kGramLanes == lane) out[e * width] = sum;
    }
}

template <class Model>
__global__ void gram_solve_kernel(GramGroupArgs a, Model model) {
    constexpr int N = 8;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= a.batch) return;
    const int n = min(a.counts[r], a.group);
    const DeviceMatch* m = a.matches + static_cast<long long>(r) * a.group;
    float* const at = gram_split_at(a, r);
    const int width = gram_split_width(a, r);
    float g[N * N], v[N * N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
#pragma unroll
        for (int k = 0; k <= j; ++k) {
            const float value = at[(j * (j + 1) / 2 + k) * width];
            g[j * N + k] = value;
            g[k * N + j] = value;
        }
    }
    jacobi_eigen<N>(g, v);
    const float weight = model.template finish<N>(g, v, m, n, a.block * a.block, false);
#pragma unroll
    for (int e = 0; e < N * N; ++e) at[(kGramSplitGram + e) * width] = g[e];
    at[(kGramSplitGram + N * N) * width] = weight;
}

template <class Model>
__global__ void gram_apply_kernel(GramGroupArgs a, Model model) {
    constexpr int N = 8;
    const int lane = threadIdx.x % kGramLanes;
    const int slot = (blockIdx.x * blockDim.x + threadIdx.x) / kGramLanes;
    if (slot >= a.batch) return;  // no shuffles or barriers below
    const int r = slot;
    const int area = a.block * a.block;
    const int n = min(a.counts[r], a.group);
    const DeviceMatch* m = a.matches + static_cast<long long>(r) * a.group;
    const float* col[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const DeviceMatch& mj = m[j < n ? j : 0];
        col[j] = a.src[mj.t] + static_cast<long long>(mj.y) * a.pitch + mj.x;
    }
    const float* const at = gram_split_at(a, r);
    const int width = gram_split_width(a, r);
    float g[N * N];
#pragma unroll
    for (int e = 0; e < N * N; ++e) g[e] = at[(kGramSplitGram + e) * width];
    const float weight = at[(kGramSplitGram + N * N) * width];
    const bool center = model.center();
    const bool fused = a.fused.num != nullptr;
    long long cell[N];
#pragma unroll
    for (int j = 0; j < N; ++j) cell[j] = fused && j < n ? fixed_patch_cell(a.fused, m[j].t, m[j].y, m[j].x) : -1;
    float* const x = a.values + static_cast<long long>(r) * a.group * area;
    for (int row = 0; row < a.block; ++row) {
        for (int c = lane; c < a.block; c += kGramLanes) {
            float value[N];
            const float mu = gram_pixel(col, row * a.pitch + c, n, center, value);
            const int target = row * a.fused.pitch + c;
#pragma unroll
            for (int j = 0; j < N; ++j) {
                float acc = 0.f;
#pragma unroll
                for (int k = 0; k < N; ++k) acc = fmaf(value[k], g[k * N + j], acc);
                if (fused) {
                    if (cell[j] >= 0) fixed_add(a.fused.num, cell[j] + target, weight * (acc + mu));
                } else if (j < n) {
                    x[j * area + row * a.block + c] = acc + mu;
                }
            }
        }
    }
    if (lane != 0) return;
    if (fused) {
        // The den once per patch, at its first cell: the finish box-sums it.
#pragma unroll
        for (int j = 0; j < N; ++j) {
            if (cell[j] >= 0) fixed_add(a.fused.den, cell[j], weight);
        }
        return;
    }
    for (int j = 0; j < a.group; ++j) {
        a.patches[static_cast<long long>(r) * a.group + j] =
            j < n ? AggregatePatch{m[j].x, m[j].y, m[j].t, weight} : AggregatePatch{0, 0, -1, 0.f};
    }
}

template <class Model>
void launch_gram_blocks(const GramGroupArgs& args, const Model& model, cudaStream_t stream) {
    if (args.batch <= 0) return;
    const unsigned batch = static_cast<unsigned>(args.batch);
    if (args.group <= 16) {
        gram_block_kernel<16, Model, Model::kBroadcastGram16><<<(batch + 1) / 2, 32, 0, stream>>>(args, model);
    } else {
        if constexpr (GramDivide<Model>::value) {
            if (!args.scratch) throw std::logic_error("nss_cuda: groups above 16 need the eigen scratch");
            // Skip only known zero-padded rows. The solver keeps both
            // 16-wide leaves, the 32-lane reductions, and all spectral gains.
            if constexpr (GramWarpPolicy<Model>::value) {
                if (args.group <= 18)
                    gram_block_bounded_kernel<32, Model, true, 18><<<batch, 32, 0, stream>>>(args, model);
                else if (args.group <= 20)
                    gram_block_bounded_kernel<32, Model, true, 20><<<batch, 32, 0, stream>>>(args, model);
                else if (args.group <= 24)
                    gram_block_bounded_kernel<32, Model, true, 24><<<batch, 32, 0, stream>>>(args, model);
                // Split the warp between the two 16-row subproblems
                // when the second one has enough active columns.
                else if (args.group <= 28)
                    gram_paired_leaves_kernel<Model, 28><<<batch, 32, 0, stream>>>(args, model);
                else
                    gram_paired_leaves_kernel<Model, 32><<<batch, 32, 0, stream>>>(args, model);
            } else {
                gram_block_bounded_kernel<32, Model, true><<<batch, 32, 0, stream>>>(args, model);
            }
        } else {
            gram_block_kernel<32, Model, true><<<batch, 32, 0, stream>>>(args, model);
        }
    }
    NSS_CUDA_CHECK_LAUNCH();
}

template <class Model>
void launch_gram_groups(const GramGroupArgs& args, const Model& model, cudaStream_t stream) {
    if (args.batch <= 0) return;
    const unsigned batch = static_cast<unsigned>(args.batch);
    if (args.group <= 8) {
        if (!args.scratch) throw std::logic_error("nss_cuda: groups of up to 8 need the Gram scratch");
        const unsigned per_block = kGramWarps * 32 / kGramLanes;
        gram_rows_kernel<Model><<<(batch + per_block - 1) / per_block, kGramWarps * 32, 0, stream>>>(args, model);
        NSS_CUDA_CHECK_LAUNCH();
        gram_solve_kernel<Model><<<(batch + kGramChunk - 1) / kGramChunk, kGramChunk, 0, stream>>>(args, model);
        NSS_CUDA_CHECK_LAUNCH();
        gram_apply_kernel<Model><<<(batch + per_block - 1) / per_block, kGramWarps * 32, 0, stream>>>(args, model);
        NSS_CUDA_CHECK_LAUNCH();
    } else {
        launch_gram_blocks(args, model, stream);
    }
}

}  // namespace nss_cuda
