// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include <cstdint>

namespace nss_vk {

// Zero lanes means no warp operations. Zero invocations uses the
// default workgroup for the segment size.
struct WnnmShader {
    const char* name;
    int lanes;
    std::uint32_t invocations = 0;
    bool solve32 = false;
};

inline constexpr WnnmShader kGramRows{"wnnm_gram_rows", 8};
inline constexpr WnnmShader kGramSolve{"wnnm_gram_solve", 0};
inline constexpr WnnmShader kGramApply{"wnnm_gram_apply", 0};
inline constexpr WnnmShader kGramBlock16{"wnnm_gram_block_n16", 16};
inline constexpr WnnmShader kGramWarp16{"wnnm_gram_warp_n16", 16};
inline constexpr WnnmShader kGramBlock32{"wnnm_gram_block_g32", 32, 0, true};
inline constexpr WnnmShader kGramFused32{"wnnm_gram_fused_g32", 32, 0, true};
inline constexpr WnnmShader kGramApply32{"wnnm_gram_apply_g32", 32, 128};

// The vote spans both G16 matrices. The fused G32 solve exchanges all columns.
constexpr bool wnnm_warp_solve(bool nvidia, std::uint32_t width) { return nvidia && width == 32; }

// The solver and apply shader must use the same column count even if
// one of them emulates its subgroup. Only a native solver can pair leaves.
struct WnnmGramSchedule {
    int columns;
    bool paired;
};

constexpr WnnmGramSchedule wnnm_gram_schedule(const WnnmShader& shader, int group, bool nvidia, std::uint32_t width) {
    const int columns = nvidia && shader.lanes == 32 ? group : 32;
    return {columns, nvidia && shader.solve32 && width == 32 && group >= 24};
}

}  // namespace nss_vk
