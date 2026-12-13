// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include "nss/cpu_api.hpp"
#include "nss/cpu_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace nss::detail {

int spatial_match4_fast(const float* ref, int stride, int width, int height, int cx, int cy, int bm_range, int group,
                        Match* out, bool avx2_enabled = true);
int spatial_match12_fast(const float* ref, int stride, int width, int height, int cx, int cy, int bm_range, int group,
                         Match* out, bool avx2_enabled = true);
int spatial_match16_fast(const float* ref, int stride, int width, int height, int cx, int cy, int bm_range, int group,
                         Match* out, bool avx2_enabled = true);

inline bool finite_distance(float value) noexcept {
    return is_finite_bits(value);
}

// Match ordering is part of the denoiser contract: equal distances must not
// depend on the implementation's container or SIMD lane order.
inline bool match_tie_less(const Match& a, const Match& b) noexcept {
    // The reference patch is part of every group and remains first even when
    // another patch has the same distance (the historical BM contract).
    const bool a_self = a.ordinal == 0;
    const bool b_self = b.ordinal == 0;
    if (a_self != b_self) {
        return a_self;
    }
    if (a.t != b.t) {
        return a.t < b.t;
    }
    if (a.y != b.y) {
        return a.y < b.y;
    }
    if (a.x != b.x) {
        return a.x < b.x;
    }
    return a.ordinal < b.ordinal;
}

inline bool match_less(const Match& a, const Match& b) noexcept {
    const bool a_finite = finite_distance(a.dist);
    const bool b_finite = finite_distance(b.dist);
    if (a_finite != b_finite) {
        return a_finite;
    }
    if (a_finite && a.dist != b.dist) {
        return a.dist < b.dist;
    }
    return match_tie_less(a, b);
}

class StableTopK {
public:
    StableTopK(Match* storage, int capacity) : storage_(storage), capacity_(capacity) {}

    void add(Match candidate) noexcept {
        if (!storage_ || capacity_ <= 0) {
            return;
        }
        if (size_ < capacity_) {
            storage_[size_++] = candidate;
            return;
        }
        int worst = 0;
        for (int i = 1; i < size_; ++i) {
            if (match_less(storage_[worst], storage_[i])) {
                worst = i;
            }
        }
        if (match_less(candidate, storage_[worst])) {
            storage_[worst] = candidate;
        }
    }

    int finish() noexcept {
        if (size_ > 1) {
            std::sort(storage_, storage_ + size_, match_less);
        }
        return size_;
    }

    int size() const noexcept { return size_; }

    // Treat storage[0, already) as already inserted. used by temporal merge so
    // the reference-frame matches seed the same top-k that later candidates enter.
    void adopt(int already) noexcept {
        if (!storage_ || capacity_ <= 0) {
            size_ = 0;
            return;
        }
        if (already < 0) {
            size_ = 0;
            return;
        }
        size_ = already > capacity_ ? capacity_ : already;
    }

private:
    Match* storage_ = nullptr;
    int capacity_ = 0;
    int size_ = 0;
};

// Maintain the retained set in ascending order. This makes the common reject
// path one comparison instead of rescanning the full retained set for every
// candidate. Match's deterministic tie keys preserve StableTopK semantics.
class SortedTopK {
public:
    SortedTopK(Match* storage, int capacity) : storage_(storage), capacity_(capacity) {}

    void add(Match candidate) noexcept {
        if (!storage_ || capacity_ <= 0) {
            return;
        }
        if (size_ < capacity_) {
            storage_[size_++] = candidate;
            if (size_ == capacity_) {
                std::sort(storage_, storage_ + size_, match_less);
            }
            return;
        }
        if (!match_less(candidate, storage_[size_ - 1])) {
            return;
        }
        int pos = size_ - 1;
        while (pos > 0 && match_less(candidate, storage_[pos - 1])) {
            storage_[pos] = storage_[pos - 1];
            --pos;
        }
        storage_[pos] = candidate;
    }

    int finish() noexcept {
        if (size_ > 1 && size_ < capacity_) {
            std::sort(storage_, storage_ + size_, match_less);
        }
        return size_;
    }

    // Once full, a finite candidate strictly farther than this distance is
    // rejected by add(); callers may skip constructing it. Equal distances
    // still need add() for the ordinal tie rule.
    bool full() const noexcept { return storage_ && capacity_ > 0 && size_ == capacity_; }
    float worst_distance() const noexcept { return storage_[size_ - 1].dist; }

private:
    Match* storage_ = nullptr;
    int capacity_ = 0;
    int size_ = 0;
};

class CachedWorstTopK {
public:
    CachedWorstTopK(Match* p, int cap) : p_(p), cap_(cap) {}

    void add(Match m) {
        if (cap_ <= 0) return;
        if (n_ < cap_) {
            p_[n_++] = m;
            if (n_ == cap_) scan();
            return;
        }
        if (match_less(m, p_[worst_])) {
            p_[worst_] = m;
            scan();
        }
    }

    void adopt(int n) {
        n_ = std::clamp(n, 0, cap_);
        if (n_) scan();
    }

    int finish() {
        std::sort(p_, p_ + n_, match_less);
        return n_;
    }

private:
    void scan() {
        worst_ = 0;
        for (int i = 1; i < n_; ++i) {
            if (match_less(p_[worst_], p_[i])) worst_ = i;
        }
    }
    Match* p_;
    int cap_, n_ = 0, worst_ = 0;
};

// Keep this policy separate from the established SortedTopK used by the
// independent 4/12/16 TUs. Sharing its add() through the temporal fallback
// changed GCC's inlining decisions in those otherwise unchanged hot loops.
class SpatialSortedTopK {
public:
    SpatialSortedTopK(Match* storage, int capacity) : storage_(storage), capacity_(capacity) {}

#if defined(__GNUC__) || defined(__clang__)
    __attribute__((always_inline))
#endif
    void add(Match candidate) noexcept {
        if (!storage_ || capacity_ <= 0) return;
        if (size_ < capacity_) {
            storage_[size_++] = candidate;
            if (size_ == capacity_) sort_initial();
            return;
        }
        if (!match_less(candidate, storage_[size_ - 1])) return;
        int pos = size_ - 1;
        while (pos > 0 && match_less(candidate, storage_[pos - 1])) {
            storage_[pos] = storage_[pos - 1];
            --pos;
        }
        storage_[pos] = candidate;
    }

    int finish() noexcept {
        if (size_ > 1 && size_ < capacity_) sort_initial();
        return size_;
    }

private:
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#endif
    void sort_initial() noexcept { std::sort(storage_, storage_ + size_, match_less); }
    Match* storage_;
    int capacity_, size_ = 0;
};

// Cached-worst remains a separate broad opt-in. The revised sorted candidate
// is selected only by SpatialMatch8Ssd for the measured group>=16 crossover.
#if NSS_BM_EXPERIMENT & 2
using CandidateTopK = CachedWorstTopK;
#else
using CandidateTopK = StableTopK;
#endif


template <typename DistanceFn>
int collect_spatial_coords(int width, int height, int bx, int by, int block, int bm_range, int group, Match* out,
                           DistanceFn&& distance) {
    if (!out || width < 1 || height < 1 || block < 1 || width < block || height < block || group < 1) {
        return 0;
    }
    const int wanted = std::min(group, kBmMaxGroup);
    const int max_x = width - block;
    const int max_y = height - block;
    const int cx = std::clamp(bx, 0, max_x);
    const int cy = std::clamp(by, 0, max_y);
    const int range = std::max(bm_range, 0);
    const int top = std::max(cy - range, 0);
    const int bottom = std::min(cy + range, max_y);
    const int left = std::max(cx - range, 0);
    const int right = std::min(cx + range, max_x);

    out[0] = Match{cx, cy, 0, 0.f, 0};
    if (wanted == 1) {
        return 1;
    }
#if defined(__aarch64__) || defined(_M_ARM64)
    SpatialSortedTopK topk(out + 1, wanted - 1);
#else
    CandidateTopK topk(out + 1, wanted - 1);
#endif
    std::uint32_t ordinal = 1;
    for (int y = top; y <= bottom; ++y) {
        for (int x = left; x <= right; ++x, ++ordinal) {
            if (x == cx && y == cy) {
                continue;
            }
            const float dist = distance(cx, cy, x, y);
            topk.add(Match{x, y, 0, dist, ordinal});
        }
    }
    return 1 + topk.finish();
}

template <typename DistanceFn>
int collect_spatial(const float* ref, int stride, int width, int height, int bx, int by, int block, int bm_range,
                    int group, Match* out, DistanceFn&& distance) {
    if (!ref || stride < width || width < 1 || height < 1) {
        return 0;
    }
    return collect_spatial_coords(width, height, bx, by, block, bm_range, group, out,
                                  [&](int cx, int cy, int x, int y) {
                                      return distance(ref + cy * stride + cx, ref + y * stride + x, stride, block);
                                  });
}

inline void assign_temporal_order(Match* matches, int count, int t, int reference_t,
                                  std::uint32_t& next_ordinal) noexcept {
    // Preserve each spatial matcher ordinal while adding a frame component.
    // Time and coordinates remain earlier keys; the ordinal only resolves an
    // otherwise identical candidate deterministically.
    constexpr std::uint32_t kFrameStride = 1u << 20;
    for (int i = 0; i < count; ++i) {
        const std::uint32_t local = matches[i].ordinal;
        matches[i].t = t;
        if (t == reference_t && local == 0) {
            matches[i].ordinal = 0;
        } else {
            const std::uint32_t frame = static_cast<std::uint32_t>(std::max(t, 0) + 1);
            matches[i].ordinal = frame * kFrameStride + local;
        }
        next_ordinal = std::max(next_ordinal, matches[i].ordinal + 1u);
    }
}

// Distinct candidates arrive in raster order within one temporal layer.
// A later tie cannot win. Unordered comparisons go through match_less.
template <int K>
class SeedTopK {
    static_assert(K == 1 || K == 2);

public:
    SeedTopK(Match* storage, int) : best_(storage) {}

    void add(const Match& m) noexcept {
        if (size_ == K && m.dist >= best_[K - 1].dist) return;
        if (size_ == 0) {
            best_[0] = m;
            size_ = 1;
        } else if (match_less(m, best_[0])) {
            if constexpr (K == 2) best_[1] = best_[0];
            best_[0] = m;
            size_ = K;
        } else if constexpr (K == 2) {
            if (size_ == 1 || match_less(m, best_[1])) {
                best_[1] = m;
                size_ = 2;
            }
        }
    }

    int finish() const noexcept { return size_; }

private:
    Match* best_;
    int size_ = 0;
};

// Shared predictive control flow. Each layer scans the raster-ordered union
// of its windows: overlap cannot duplicate a candidate or depend on ps order.
template <int RowSeeds = 0, typename DistanceFn>
int collect_temporal(int width, int height, int t0, int ntemp, const SearchConfig& cfg,
                     Match* out, int n, DistanceFn&& distance) {
    std::uint32_t ordinal = 0;
    assign_temporal_order(out, n, t0, t0, ordinal);
    if (n <= 0 || cfg.radius == 0 || ntemp == 1 || cfg.group == 1) return n;
    constexpr int max_seeds = RowSeeds ? RowSeeds : kBmMaxGroup;
    using LayerTopK = std::conditional_t<(RowSeeds > 0), SeedTopK<RowSeeds>, CandidateTopK>;
    Match seeds[max_seeds];
    const int seed_count = std::min({n, cfg.ps_num, max_seeds});
    std::copy_n(out, seed_count, seeds);
    // The true reference must remain in every group, including nonfinite tests.
    CandidateTopK global(out + 1, cfg.group - 1);
    global.adopt(n - 1);
    const int first = std::max(0, cfg.valid_t_begin);
    const int last = cfg.valid_t_end < 0 ? ntemp : std::min(ntemp, cfg.valid_t_end);
    for (int sign : {-1, 1}) {
        Match centers[max_seeds];
        std::copy_n(seeds, seed_count, centers);
        int nc = seed_count;
        for (int dt = 1; dt <= cfg.radius; ++dt) {
            const int t = t0 + sign * dt;
            if (t < first || t >= last) break;
            Match local[max_seeds];
            LayerTopK top(local, std::min(cfg.ps_num, cfg.group));
            int ymin = height, ymax = -1;
            for (int i = 0; i < nc; ++i) {
                ymin = std::min(ymin, std::max(0, centers[i].y - cfg.ps_range));
                ymax = std::max(ymax, std::min(height - cfg.block, centers[i].y + cfg.ps_range));
            }
            std::uint32_t visit = 1;
            for (int y = ymin; y <= ymax; ++y) {
                std::pair<int,int> intervals[max_seeds];
                int ni = 0;
                for (int i = 0; i < nc; ++i) {
                    if (std::abs(y - centers[i].y) <= cfg.ps_range)
                        intervals[ni++] = {std::max(0, centers[i].x - cfg.ps_range),
                                          std::min(width - cfg.block, centers[i].x + cfg.ps_range)};
                }
                if constexpr (RowSeeds == 2) {
                    if (ni == 2) {
                        if (intervals[1] < intervals[0]) std::swap(intervals[0], intervals[1]);
                        // A single scan across touching windows avoids a second
                        // dispatch, anchor reload and scalar tail.
                        if (intervals[1].first <= intervals[0].second + 1) {
                            intervals[0].second = std::max(intervals[0].second, intervals[1].second);
                            ni = 1;
                        }
                    }
                } else if constexpr (RowSeeds == 0) {
                    std::sort(intervals, intervals + ni);
                }
                int done = -1;
                for (int i = 0; i < ni; ++i) {
                    const int left = std::max(done + 1, intervals[i].first);
                    const int right = intervals[i].second;
                    if (left > right) continue;
                    // Each contributing window is at most 2 * ps_range + 1 wide.
                    float distances[RowSeeds ? RowSeeds * (2 * kBmMaxRange + 1) : 1];
                    if constexpr (RowSeeds > 0) distance(t, left, y, right - left + 1, distances);
                    for (int x = left; x <= right; ++x) {
                        float d;
                        if constexpr (RowSeeds > 0) d = distances[x - left];
                        else d = distance(t, x, y);
                        Match m{x, y, t, d, visit++};
                        assign_temporal_order(&m, 1, t, t0, ordinal);
                        top.add(m);
                    }
                    done = std::max(done, intervals[i].second);
                }
            }
            nc = top.finish();
            for (int i = 0; i < nc; ++i) global.add(local[i]);
            std::copy_n(local, nc, centers);
            if (nc == 0) break;
        }
    }
    return 1 + global.finish();
}

// Block 8 square matcher for a run of references at step 4 on one row (ssd.cpp).
inline constexpr int kSquareMaxRun = 32;
int spatial_square_run8(const float* ref, int stride, int width, int height, int x0, int y, int n, int bm_range,
                        int group, Match* out, int os, int* counts);

}  // namespace nss::detail
