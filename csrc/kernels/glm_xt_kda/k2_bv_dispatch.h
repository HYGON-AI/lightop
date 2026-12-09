// SPDX-License-Identifier: MIT
// Copyright (c) 2026 MoonshotAI
// GLM-XT upstream/flashkda/csrc/gfx936/k2_bv_dispatch.h
// Original SHA256: 2c8bbf510bd8ddb546f88610e0b2f7330457218cec65f8cb9b79bd879c31fab6
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace lightop::glm_xt_kda_detail {
namespace k2_dispatch {

constexpr int kBV128 = 128;
constexpr int kBV64 = 64;
constexpr int kBV32 = 32;
constexpr int kBV16 = 16;
constexpr int kTargetCUs = 80;
constexpr const char* kTableId = "gfx936_80cu";
constexpr const char* kGfx93872TableId = "gfx938_72cu";

enum class HardwareProfile {
    Generic,
    Gfx93872Cu,
};

enum class Policy {
    Auto,
    ForceBV128,
    ForceBV64,
    ForceBV32,
    ForceBV16,
    Invalid,
};

struct Shape {
    int64_t total_tokens;
    int64_t heads;
    int64_t sequences;
    bool is_varlen;
};

struct Rule {
    int64_t min_sequences;
    int64_t max_sequences;
    int64_t min_heads;
    int64_t max_heads;
    int64_t min_base_blocks;
    int64_t max_base_blocks;
    int64_t min_avg_tiles;
    int64_t max_avg_tiles;
    int bv;
    const char* id;
};

struct Decision {
    int bv;
    int64_t base_blocks;
    int64_t launch_blocks;
    int64_t avg_tiles;
    Policy policy;
    const char* rule_id;
    const char* table_id;
};

// Rules are ordered and use first-match semantics. A shape that matches no
// rule falls back to BV128 (unreachable with the current tables, whose last
// rule matches every shape).
//
// The v5 tables (2026-10-22, BV16 with VGPR state and BV64 v3) dispatch
// only on base_blocks = N*H and choose between BV16 and BV64 only.
//
// BV16 launches 8 CTAs per (sequence, head) and is the fastest kernel while
// all of them run concurrently: on the 80-CU gfx936 two BV16 CTAs per CU run
// at full speed (32 KiB LDS each), so BV16 wins up to 8*N*H <= 160, i.e.
// N*H <= 20 (11-31 % faster than BV64), and is 1.5-1.7x slower from N*H = 21.
// The cutover was the same for fixed/varlen, B > 1, BF16/FP16/FP32 state,
// FP16 compute and intermediate dumps, at T = 1K..16K per sequence.
// BV32 was never the fastest (>= 1.58x the best) and BV128 is 1.9-2.9x slower
// than BV64, so neither is chosen automatically; FLASH_KDA_K2_BV=32/128 still
// forces them.
// Varlen batches with very uneven lengths can favour BV16 slightly beyond the
// cutover (fewer sequences stay active), uniform ones do not; N*H cannot tell
// them apart, so the boundary keeps the safer BV64.
// Fixed/varlen keep separate arrays so rule ids stay distinct; predicates are
// identical. This is also the fallback for unprofiled devices.
constexpr Rule kFixedRules[] = {
    {1, std::numeric_limits<int64_t>::max(), 1,
     std::numeric_limits<int64_t>::max(), 1, 20, 1,
     std::numeric_limits<int64_t>::max(), kBV16,
     "fixed_small_grid_bv16"},
    {1, std::numeric_limits<int64_t>::max(), 1,
     std::numeric_limits<int64_t>::max(), 1,
     std::numeric_limits<int64_t>::max(), 1,
     std::numeric_limits<int64_t>::max(), kBV64,
     "fixed_large_grid_bv64"},
};

constexpr Rule kVarlenRules[] = {
    {1, std::numeric_limits<int64_t>::max(), 1,
     std::numeric_limits<int64_t>::max(), 1, 20, 1,
     std::numeric_limits<int64_t>::max(), kBV16,
     "varlen_small_grid_bv16"},
    {1, std::numeric_limits<int64_t>::max(), 1,
     std::numeric_limits<int64_t>::max(), 1,
     std::numeric_limits<int64_t>::max(), 1,
     std::numeric_limits<int64_t>::max(), kBV64,
     "varlen_large_grid_bv64"},
};

// BW1100 (gfx938, 72 CU). BV64 v3 is relatively faster on gfx938, so BV16
// wins only while every CTA has a CU of its own: 8*N*H <= 72, i.e. N*H <= 9
// (4-10 % faster; FP32 state ties). From N*H = 10 BV16 is 6-18 % slower and
// from N*H = 19 about 2x slower than BV64.
constexpr Rule kGfx93872Rules[] = {
    {1, std::numeric_limits<int64_t>::max(), 1,
     std::numeric_limits<int64_t>::max(), 1, 9, 1,
     std::numeric_limits<int64_t>::max(), kBV16,
     "gfx938_72cu_small_grid_bv16"},
    {1, std::numeric_limits<int64_t>::max(), 1,
     std::numeric_limits<int64_t>::max(), 1,
     std::numeric_limits<int64_t>::max(), 1,
     std::numeric_limits<int64_t>::max(), kBV64,
     "gfx938_72cu_large_grid_bv64"},
};

inline Policy get_policy_from_env(const char* value = std::getenv("FLASH_KDA_K2_BV")) {
    if (value == nullptr || std::strcmp(value, "auto") == 0) {
        return Policy::Auto;
    }
    if (std::strcmp(value, "128") == 0) {
        return Policy::ForceBV128;
    }
    if (std::strcmp(value, "64") == 0) {
        return Policy::ForceBV64;
    }
    if (std::strcmp(value, "32") == 0) {
        return Policy::ForceBV32;
    }
    if (std::strcmp(value, "16") == 0) {
        return Policy::ForceBV16;
    }
    return Policy::Invalid;
}

inline const char* policy_name(Policy policy) {
    switch (policy) {
        case Policy::Auto: return "auto";
        case Policy::ForceBV128: return "forced_128";
        case Policy::ForceBV64: return "forced_64";
        case Policy::ForceBV32: return "forced_32";
        case Policy::ForceBV16: return "forced_16";
        case Policy::Invalid: return "invalid";
    }
    return "invalid";
}

inline int forced_bv(Policy policy) {
    switch (policy) {
        case Policy::ForceBV128: return kBV128;
        case Policy::ForceBV64: return kBV64;
        case Policy::ForceBV32: return kBV32;
        case Policy::ForceBV16: return kBV16;
        default: return 0;
    }
}

inline int split_count(int bv) {
    return kBV128 / bv;
}

inline int64_t ceil_div(int64_t value, int64_t divisor) {
    return (value + divisor - 1) / divisor;
}

inline bool matches(
    const Rule& rule,
    const Shape& shape,
    int64_t base_blocks,
    int64_t avg_tiles) {
    return shape.sequences >= rule.min_sequences &&
           shape.sequences <= rule.max_sequences &&
           shape.heads >= rule.min_heads &&
           shape.heads <= rule.max_heads &&
           base_blocks >= rule.min_base_blocks &&
           base_blocks <= rule.max_base_blocks &&
           avg_tiles >= rule.min_avg_tiles &&
           avg_tiles <= rule.max_avg_tiles;
}

template <std::size_t N>
inline const Rule* first_match(
    const Rule (&rules)[N],
    const Shape& shape,
    int64_t base_blocks,
    int64_t avg_tiles) {
    for (const Rule& rule : rules) {
        if (matches(rule, shape, base_blocks, avg_tiles)) {
            return &rule;
        }
    }
    return nullptr;
}

inline HardwareProfile profile_from_device(
    const char* gcn_arch_name, int compute_units) {
    const bool is_gfx938 =
        gcn_arch_name != nullptr && std::strncmp(gcn_arch_name, "gfx938", 6) == 0;
    return is_gfx938 && compute_units == 72
        ? HardwareProfile::Gfx93872Cu
        : HardwareProfile::Generic;
}

inline const char* profile_name(HardwareProfile profile) {
    switch (profile) {
        case HardwareProfile::Generic: return "generic";
        case HardwareProfile::Gfx93872Cu: return "gfx938_72cu";
    }
    return "generic";
}

inline Decision select(
    const Shape& shape, Policy policy,
    HardwareProfile profile = HardwareProfile::Generic) {
    const int64_t base_blocks = shape.sequences * shape.heads;
    const int64_t avg_tiles = ceil_div(
        shape.total_tokens, shape.sequences * int64_t{16});

    int bv = forced_bv(policy);
    const char* rule_id = policy_name(policy);
    const char* table_id = kTableId;
    if (policy == Policy::Auto) {
        const Rule* rule = nullptr;
        if (profile == HardwareProfile::Gfx93872Cu) {
            rule = first_match(kGfx93872Rules, shape, base_blocks, avg_tiles);
            if (rule != nullptr) {
                table_id = kGfx93872TableId;
            }
        }
        if (rule == nullptr) {
            rule = shape.is_varlen
                ? first_match(kVarlenRules, shape, base_blocks, avg_tiles)
                : first_match(kFixedRules, shape, base_blocks, avg_tiles);
        }
        if (rule != nullptr) {
            bv = rule->bv;
            rule_id = rule->id;
        } else {
            bv = kBV128;
            rule_id = shape.is_varlen
                ? "varlen_fallback_bv128"
                : "fixed_fallback_bv128";
        }
    }

    return Decision{
        bv,
        base_blocks,
        base_blocks * split_count(bv),
        avg_tiles,
        policy,
        rule_id,
        table_id,
    };
}

}  // namespace k2_dispatch
}  // namespace gfx936
