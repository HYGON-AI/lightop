// SPDX-License-Identifier: Apache-2.0
// Included inside lightop::deep_gemm while the MLS wait macros are defined.
// verify: two queries share K, with independent visible lengths.
#pragma once
#if defined(__gfx946__) && __has_builtin(__builtin_hcu_permlane16_swap_b32) && \
    __has_builtin(__builtin_hcu_permlane32_swap_b32)
#define LIGHTOP_MQA_HAS_LANE_SWAP
#endif
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__) || defined(__gfx946__)
template <int Off>
__device__ __forceinline__ void paged_mqa_read_k_pair(unsigned char *ptr,
                                               f8x16_t *out) {
  using LDS = int __attribute__((address_space(3)));
  auto *addr = reinterpret_cast<LDS *>(static_cast<uintptr_t>(
      static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ptr))));
  *reinterpret_cast<v4i *>(&out[0]) = __builtin_bit_cast(
      v4i, __builtin_hcu_ds_read_matrix_trans_format_i8(addr, Off, 3, 1, 0));
  *reinterpret_cast<v4i *>(&out[1]) = __builtin_bit_cast(
      v4i,
      __builtin_hcu_ds_read_matrix_trans_format_i8(addr, Off + kMlsSecondFragment, 3, 1, 0));
}
// BW1100 MTP6, 64 FP8 indexer heads of dimension 128, 64 compressed keys per
// page. Included in LightOp's gfx938 namespace after its MLS / MMAC primitives.
// SPDX-License-Identifier: Apache-2.0
// MTP6 scorer. A pair of queries shares each K fragment; each row keeps its
// own causal length, per-head coefficients and FP32 reduction.
// With t=1 and r=0 the MLS immediate selects a row at the descriptor stride.
template <int RowOffset>
__device__ __forceinline__ void paged_mqa_issue_page_fragment(v4u descriptor,
                                                       uint32_t lds) {
  asm volatile(
      "s_nop 4\n\tmatrix_load_128x16_b8 %0, %1, moffset:%2 t lds" ::"s"(
          descriptor),
      "s"(lds), "n"(RowOffset)
      : "memory");
}

// Both instructions use the same descriptor. Allow the SGPR inputs to
// settle once before issuing the two independent loads to disjoint banks.
template <int Start>
__device__ __forceinline__ void paged_mqa_issue_pair(
    v4u descriptor, uint32_t dst, uint32_t dst2) {
  asm volatile("s_nop 4\n\t"
               "matrix_load_128x16_b8 %0, %1, moffset:%3 t lds\n\t"
               "matrix_load_128x16_b8 %0, %2, moffset:%4 t lds"
               :: "s"(descriptor), "s"(dst), "s"(dst2), "n"(Start), "n"(Start + 16)
               : "memory");
}

#include "paged_mqa_pair_work.hpp"

enum class VerifyPlan { Default, Direct, Tail, Deferred, Lane, Persistent, Balanced, Contiguous, DrainHeads };

// Each lane loads a 16-byte segment from each D64 half. Swap the inner
// eight bytes across lane bit 4 to recover the two D32 operands used by
// matrix_load_128x16_b8 + ds_read_matrix_trans_format_i8.
__device__ __forceinline__ void paged_mqa_direct_k(
    const unsigned char* base, int fragment, int lane, f8x16_t* kr) {
  const bool odd = lane & 16;
  const int offset = (16 * fragment + (lane & 15)) * 128 + 32 * int(odd) + 16 * (lane >> 5);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    v4i v, assembled;
    __builtin_memcpy(&v, base + offset + half * 64, sizeof(v));
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int peer = __shfl_xor(odd ? v[j] : v[j + 2], 16, 64);
      assembled[j] = odd ? peer : v[j];
      assembled[j + 2] = odd ? v[j + 2] : peer;
    }
    kr[half] = __builtin_bit_cast(f8x16_t, assembled);
  }
}

template <int Groups>
__device__ __forceinline__ void paged_mqa_fill_pair(
    float *output, int row, int width, int group, int stride) {
  constexpr int Tile = 4 * 64;
  const int r = (threadIdx.x / 64) & 1;
  const int col = (threadIdx.x % 64) * 4;
  const fp32x4 empty = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
#pragma unroll
  for (int begin = 0; begin < Groups; begin += 2) {
    const int part = begin + threadIdx.x / 128;
    const int key = (group + part * stride) * Tile + col;
    if (part < Groups && key < width)
      *reinterpret_cast<fp32x4 *>(output + int64_t(row + r) * width + key) =
          empty;
  }
}

template <int Groups, bool PageOffsets = false, bool Pipeline = false,
          bool PackedReduction = false, bool AdjacentPages = false,
          bool MixRequests = false, bool EarlyPages = false,
          bool OverlapFragments = false, bool BufferScoreStore = false, int ContextPages = 801,
          VerifyPlan Plan = VerifyPlan::Default>
__device__ __forceinline__ void paged_mqa_verify_tile(
    const unsigned char *q, const unsigned char *cache, const float *weights,
    const int *lengths, const int *page_table, float *output, int pages,
    int req, int pair, int logical_group) {
  if constexpr (AdjacentPages) pages = ContextPages;
  static_assert(Groups > 0 && Groups <= 16);
  constexpr int Page = 64, Waves = 4, Tile = Page * Waves, MlsBytes = 2048,
                PageBytes = 8448;
  constexpr int Rows = 2;
#if defined(__gfx946__)
  constexpr bool lane_pages = Groups == 8 && MixRequests && EarlyPages && ContextPages == 1025;
#else
  constexpr bool lane_pages = false;
#endif
  constexpr bool lane_lookup = lane_pages || Plan == VerifyPlan::Lane;
  const int row = req * 6 + pair * Rows;
  const int width = pages * Page;
  extern __shared__ __align__(1024) unsigned char scratch[];
  f8x16_t qr[Rows][4][2];
  fp32x4 gate[Rows][4];
  // On the optional gfx946 path Q and K each own 16 KiB. Store the two
  // shared vectors of 64 gate coefficients above both tiles.
  constexpr bool share_weights = Plan == VerifyPlan::DrainHeads && lane_pages &&
                                 Pipeline && EarlyPages && OverlapFragments &&
                                 PackedReduction && BufferScoreStore;
  int wave = share_weights ? __builtin_amdgcn_readfirstlane(threadIdx.x / 64) : 0;
  int lane = share_weights ? threadIdx.x % 64 : 0;
  auto stage_query = [&](int r, int slot) {
    const auto desc = make_mls_128x16_b8_srsrc(
        q + int64_t(row + r) * 8192 + wave * MlsBytes, 128, 0);
    matrix_load_128x16_b8_t(scratch + slot * 8192 + wave * kMlsWaveStride, desc);
  };
  // A folded group covers exactly 32 of the first 1024 table entries.
  // Stage page numbers with scalar loads. The length check below masks
  // unused entries before any cache access. The tail page stays separate.
  // Each wave owns two runs of four consecutive page-table entries.
  // Use the same within-CTA permutation for the address, bounds and
  // output. The separate page after the first 1024 keeps its own index.
  constexpr int Panel = 4;
  auto page_in_cta = [&](int j) {
    return wave * Panel + (j / Panel) * (Panel * Waves) + j % Panel;
  };
  int staged_ids[Groups];
  if constexpr (share_weights) {
    const int start = logical_group * Groups * Waves + wave * Panel;
    const int *ids = page_table + int64_t(req) * pages + start;
#pragma unroll
    for (int j = 0; j < Groups; ++j)
      staged_ids[j] = ids[(j / Panel) * Panel * Waves + j % Panel];
  }
  float gate_a = 0.f, gate_b = 0.f;
  if constexpr (share_weights) {
    __builtin_amdgcn_sched_barrier(0);
    gate_a = weights[row * 64 + lane];
    gate_b = weights[(row + 1) * 64 + lane];
  }
  int lengths_here[Rows];
  // All folded group bounds end before the physical pitch. The two
  // lengths alone determine whether the entire wave can run unmasked.
  int minimum = share_weights ? 0x7fffffff : width, maximum = 0;
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    lengths_here[r] = lengths[row + r];
    minimum = min(minimum, lengths_here[r]);
    maximum = max(maximum, lengths_here[r]);
  }
  // Both mixed-length plans use contiguous groups even for short rows.
  // Other plans retain striped short prefixes.
  constexpr bool use_compact =
      lane_pages && (Plan == VerifyPlan::Balanced || Plan == VerifyPlan::Contiguous) &&
      Pipeline && OverlapFragments && PackedReduction && BufferScoreStore && AdjacentPages;
  constexpr bool folded = Plan == VerifyPlan::DrainHeads && lane_pages;
  const bool adjacent = AdjacentPages && (folded || use_compact || maximum >= 4096);
  const int group = adjacent ? logical_group * Groups : logical_group;
  const int stride = adjacent ? 1 : ceil_div(pages, Groups * Waves);
  if constexpr (share_weights) {
#pragma unroll
    for (int r = 0; r < Rows; ++r)
      stage_query(r, r);
  }
  if constexpr (PageOffsets) {
    // The first K tile is the lowest one this CTA owns for both verify rows.
    if (group * Tile >= maximum) {
      if constexpr (share_weights) PAGED_MQA_FP8_WAIT_VMCNT_0();
      paged_mqa_fill_pair<Groups>(output, row, width, group, stride);
      if constexpr (folded) {
        if (logical_group == 0 && threadIdx.x < Page) {
#pragma unroll
          for (int r = 0; r < Rows; ++r)
            output[int64_t(row + r) * width + width - Page + threadIdx.x] = -INFINITY;
        }
      }
      return;
    }
  }
  // maximum starts at zero. In the folded path unsigned arithmetic keeps
  // ceil(maximum / Page) to one add and shift in the integrated binary.
  const int valid_pages = folded
      ? int((static_cast<unsigned>(maximum) + (Page - 1)) / Page)
      : Plan == VerifyPlan::Contiguous
            ? int(static_cast<unsigned>(maximum + (Page - 1)) / Page)
            : ceil_div(Plan == VerifyPlan::Balanced ? min(maximum, width) : maximum, Page);
  if constexpr (!share_weights) {
    wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    lane = threadIdx.x % 64;
  }
  int early_ids[Groups];
  bool all_present = true;
  // Distribute page-table lookups across lanes before staging Q. Only the
  // first Groups lanes issue loads. Invalid pages keep the masked path.
  int page_lane = -1;
  if constexpr (share_weights) {
    const int first = group * Waves;
#pragma unroll
    for (int j = 0; j < Groups; ++j) {
      early_ids[j] = first + page_in_cta(j) < valid_pages ? staged_ids[j] : -1;
      all_present &= staged_ids[j] >= 0;
    }
    all_present &= first + page_in_cta(Groups - 1) < valid_pages;
  } else if constexpr (lane_lookup) {
    const int logical = (group + lane * stride) * Waves + wave;
    if (lane < Groups && logical < valid_pages)
      page_lane = page_table[int64_t(req) * pages + logical];
    constexpr unsigned long long present_mask = (1ull << Groups) - 1;
    all_present = (__ballot(page_lane >= 0) & present_mask) == present_mask;
  } else if constexpr (EarlyPages) {
#pragma unroll
    for (int part = 0; part < Groups; ++part) {
      const int logical = (group + part * stride) * Waves + wave;
      const int physical = logical < valid_pages
          ? page_table[int64_t(req) * pages + logical] : -1;
      early_ids[part] = physical;
      all_present &= physical >= 0;
    }
  }
  bool safe = true;
  bool safe_weights = false;
  auto check_weight_range = [&]() {
    // Each lane checks one of the 64 heads for both proposal rows.
    const unsigned a =
        __float_as_uint(share_weights ? gate_a : weights[int64_t(row) * 64 + lane]) & 0x7fffffffU;
    const unsigned b =
        __float_as_uint(share_weights ? gate_b : weights[int64_t(row + 1) * 64 + lane]) & 0x7fffffffU;
    return __ballot(max(a, b) > __float_as_uint(0x1.fffffep102f)) == 0;
  };
  if constexpr (Pipeline && !EarlyPages) safe_weights = check_weight_range();
  if constexpr (!share_weights) {
#pragma unroll
    for (int r = 0; r < Rows; ++r)
      stage_query(r, r);
  }
  if constexpr (Pipeline && EarlyPages) safe_weights = check_weight_range();
  float *shared_gate = reinterpret_cast<float *>(scratch + (share_weights ? 32768 : 0));
  if constexpr (share_weights) {
    // Each wave makes the same range decision. Only wave 0 publishes
    // the two sets of coefficients for the CTA. Keep unsafe weights raw.
    if (safe_weights) {
      gate_a *= 0x1p25f;
      gate_b *= 0x1p25f;
    }
    if (wave == 0) {
      shared_gate[lane] = gate_a;
      shared_gate[64 + lane] = gate_b;
    }
    PAGED_MQA_FP8_WAIT_LGKMCNT_0();
  }
  PAGED_MQA_FP8_WAIT_VMCNT_0();
  PAGED_MQA_FP8_CTA_BARRIER();
  // On full pages the address is wave-uniform. Keep only the per-token
  // offset in a VGPR. Tie the result to the VM wait before its first use.
  auto staged_scale = [&](const unsigned char *page) {
    float val;
    asm volatile("global_load_dword %0, %1, %2"
                 : "=v"(val) : "v"(8192 + 4 * lane), "s"(uint64_t(page)) : "memory");
    return val;
  };
  float first_scale = 0.f;
  if constexpr (share_weights) {
    // K and Q are disjoint. Start K before the Q and gate reads,
    // only on the full, safe path with all pages present.
    if (safe_weights && all_present &&
        group * Tile + (page_in_cta(Groups - 1) + 1) * Page <= minimum) {
      // On gfx946 favor the first and last sets of CTAs for a few
      // pages. No ordering is required. Restore priority in the fully
      // unrolled path below, before processing the separate tail page.
      if (blockIdx.y >= 28 || blockIdx.y < 4)
        asm volatile("s_setprio 1" ::: "memory");
      const int first = early_ids[0];
      const auto *page = cache + int64_t(first) * PageBytes;
      const auto d = make_mls_128x16_b8_srsrc(page, 128, 0);
      const v4u dd = {uint32_t(__builtin_amdgcn_readfirstlane(d[0])),
                      uint32_t(__builtin_amdgcn_readfirstlane(d[1])), 128, 0};
      const uint32_t dest = uint32_t(__builtin_amdgcn_readfirstlane(
          int(reinterpret_cast<uintptr_t>(scratch + 16384 + wave * kMlsWaveStride)))) | 0x80000000u;
      first_scale = reinterpret_cast<const float *>(page + 8192)[lane];
      paged_mqa_issue_pair<0>(dd, dest, dest + 8192);
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    unsigned char *src = scratch + r * 8192;
    paged_mqa_read_k_pair<0>(src, qr[r][0]);
    paged_mqa_read_k_pair<1 * kMlsWaveStride>(src, qr[r][1]);
    paged_mqa_read_k_pair<2 * kMlsWaveStride>(src, qr[r][2]);
    paged_mqa_read_k_pair<3 * kMlsWaveStride>(src, qr[r][3]);
    if constexpr (!share_weights) {
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        gate[r][h] = *reinterpret_cast<const fp32x4 *>(weights + (row + r) * 64 +
                                                       h * 16 + (lane / 16) * 4);
        if constexpr (!Pipeline)
#pragma unroll
          for (int c = 0; c < 4; ++c)
            safe = safe && __builtin_fabsf(gate[r][h][c]) <= 0x1.fffffep102f;
      }
    }
  }

  if constexpr (!share_weights) {
    PAGED_MQA_FP8_WAIT_LGKMCNT_0();
    PAGED_MQA_FP8_CTA_BARRIER();
  }
  if constexpr (!Pipeline)
    safe_weights = __ballot(!safe) == 0;
  if constexpr (share_weights) {
#pragma unroll
    for (int r = 0; r < Rows; ++r)
#pragma unroll
      for (int h = 0; h < 4; ++h)
        gate[r][h] = *reinterpret_cast<const fp32x4 *>(
            shared_gate + r * 64 + h * 16 + (lane / 16) * 4);
  } else if (safe_weights) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
      for (int h = 0; h < 4; ++h)
        gate[r][h] *= 0x1p25f;
    }
  }
  // The first Groups lanes each fetch the physical page for one loop iteration.
  int gathered = -1;
  if constexpr (!EarlyPages) {
    const int probe = (group + (lane % Groups) * stride) * Waves + wave;
    gathered = (lane < Groups && probe < valid_pages)
                   ? page_table[int64_t(req) * pages + probe] : -1;
    constexpr unsigned long long lane_mask = (1ull << Groups) - 1;
    all_present = (__ballot(gathered >= 0) & lane_mask) == lane_mask;
  }
  auto physical_page = [&](int part) {
    if constexpr (share_weights) return early_ids[part];
    else if constexpr (lane_lookup) return __builtin_amdgcn_readlane(page_lane, part);
    else if constexpr (EarlyPages) return early_ids[part];
    return __builtin_amdgcn_readlane(gathered, part);
  };
  const bool full_range =
      share_weights
          ? group * Tile + (page_in_cta(Groups - 1) + 1) * Page <= minimum
          : (group + (Groups - 1) * stride) * Tile + (wave + 1) * Page <= minimum;
  // LastPage is a partial, non-ring page with a separate physical index.
  struct LastPage : std::false_type {};
  auto score_pages = [&](auto tag, auto fast_tag, auto masked_tag) {
    constexpr bool Last = std::is_same_v<decltype(tag), LastPage>;
    constexpr int Steps = Last ? 1 : Groups;
  v4u out_desc{}, second_desc{};
  if constexpr (BufferScoreStore) {
    // Each MTP row gets its own base address. Lane offsets are within the row.
    const uint64_t out_addr = uint64_t(output + int64_t(row) * width);
    const uint64_t second_addr = out_addr + uint64_t(width) * sizeof(float);
    out_desc = {uint32_t(out_addr), uint32_t(out_addr >> 32), 0xffffffffu, 0x00020000u};
    second_desc = {uint32_t(second_addr), uint32_t(second_addr >> 32), 0xffffffffu, 0x00020000u};
  }
    constexpr bool Masked = decltype(masked_tag)::value;
    constexpr bool Full = decltype(tag)::value;
    // A fully present set of pages permits lookahead across the page boundary.
    // The partial path keeps per-page bounds checks and the original first
    // load.
    constexpr bool Direct = Plan == VerifyPlan::Direct || (Plan == VerifyPlan::Tail && !Full);
    constexpr bool Ring = Full && Pipeline && !Direct;
    // Only the gfx946 G8 fast path has two guaranteed valid LDS banks
    // and an even number of full pages. Retain single-fragment scheduling
    // for masked or incomplete groups and the large-weight fallback.
    constexpr bool dual = lane_pages && Ring && !Masked && OverlapFragments &&
                          PackedReduction && BufferScoreStore && decltype(fast_tag)::value;
    static_assert(!Pipeline || PageOffsets);
    using Payload = float __attribute__((ext_vector_type(2)));
    Payload buffered[Groups];
    Payload carry_lo{}, carry_hi{};
    float carry_scale = 0.f;
#if defined(LIGHTOP_MQA_HAS_LANE_SWAP)
    // For the 16-lane exchange, swap the odd rows of a with the even
    // rows of b. Each lane then owns two terms for its own output key.
    // Repeat at distance 32 to combine the two pairs of head groups.
    // All 64 lanes are live on the unmasked path.
    auto swap_sum = [](Payload a, Payload b, auto wide) {
      Payload left, right, sum;
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        unsigned x = __float_as_uint(a[r]), y = __float_as_uint(b[r]);
        auto pair = decltype(wide)::value
            ? __builtin_hcu_permlane32_swap_b32(x, y, false, false)
            : __builtin_hcu_permlane16_swap_b32(x, y, false, false);
        left[r] = __uint_as_float(pair[0]);
        right[r] = __uint_as_float(pair[1]);
      }
      asm("v_pk_add_f32 %0,%1,%2" : "=v"(sum) : "v"(left), "v"(right));
      return sum;
    };
#endif
    auto finish_page = [&](Payload lower, Payload upper, float scale) {
      using F2 = Payload;
      F2 result;
#if defined(LIGHTOP_MQA_HAS_LANE_SWAP)
      if constexpr (dual && Plan == VerifyPlan::DrainHeads) {
        result = swap_sum(lower, upper, std::true_type{});
      } else
#endif
      {
        const bool high = lane & 32;
        const F2 source = high ? lower : upper;
        F2 peer;
#pragma unroll
        for (int r = 0; r < 2; ++r)
          peer[r] = __int_as_float(__builtin_amdgcn_ds_permute(
              (lane ^ 32) * 4, __float_as_int(source[r])));
        asm("v_pk_add_f32 %0,%1,%2" : "=v"(result) : "v"(high ? upper : lower), "v"(peer));
      }
      if constexpr (dual && Plan == VerifyPlan::DrainHeads) {
        // Both rows use the low component of the scale operand.
        const F2 scales = {scale, 0.f};
        asm("v_pk_mul_f32 %0,%0,%1 op_sel_hi:[1,0]" : "+v"(result) : "v"(scales));
      } else {
        const F2 scales = {scale, scale};
        asm("v_pk_mul_f32 %0,%0,%1" : "+v"(result) : "v"(scales));
      }
      return result;
    };
    float ahead_scale = 0.f;
    int id = Last ? (valid_pages >= ContextPages
                         ? page_table[int64_t(req) * pages + (ContextPages - 1)] : -1)
                  : physical_page(0);
    // Each wave owns two K banks. Except for the initial read, fetch
    // both fragments before reducing the preceding pair of fragments.
    f8x16_t prefetched_k[2][2] = {};
    constexpr int Unroll = Plan == VerifyPlan::DrainHeads && !dual ? 1 : Groups;
#pragma clang loop unroll_count(Unroll)
    for (int part = 0; part < Steps; ++part) {
      const int tile = Last ? (ContextPages - 1) / Waves : group + part * stride;
      const int token_base = (share_weights && !Last)
          ? group * Tile + page_in_cta(part) * Page : tile * Tile;
      const int key = token_base + (share_weights && !Last ? lane : int(threadIdx.x));
      if constexpr (!Full) {
        // CTA synchronization has completed. A wave outside the
        // physical pitch owns no output lanes and can now leave.
        if (token_base + (Direct ? wave * Page : 0) >= width)
          break;
        if (token_base >= valid_pages * Page) {
          if (key < width)
            for (int r = 0; r < Rows; ++r)
              output[int64_t(row + r) * width + key] = -INFINITY;
          continue;
        }
      }
      const int current = id;
      if constexpr (!Last) id = physical_page((part + 1) % Groups);
      const bool valid = (Full && !Masked) || current >= 0;
      const unsigned char *base =
          valid ? cache + int64_t(current) * PageBytes : cache;
      const float scale =
          Ring && part
              ? ahead_scale
              : (share_weights && dual) ? first_scale
              : (valid ? reinterpret_cast<const float *>(base + 8192)[lane]
                       : 0.f);
      auto *tile_lds = scratch + (share_weights ? 16384 : 0) + wave * kMlsWaveStride;
      const auto page_desc = make_mls_128x16_b8_srsrc(base, 128, 0);
      v4u uniform_desc{};
      uint32_t destination = 0;
      if constexpr (PageOffsets) {
        uniform_desc = {uint32_t(__builtin_amdgcn_readfirstlane(page_desc[0])),
                        uint32_t(__builtin_amdgcn_readfirstlane(page_desc[1])),
                        128, 0};
        destination = uint32_t(__builtin_amdgcn_readfirstlane(
                          int(reinterpret_cast<uintptr_t>(tile_lds)))) |
                      0x80000000u;
      }
      const uint32_t second = destination + 8192;
      v4u next_desc{};
      if constexpr (Ring) {
        if (part == 0 && (!Masked || current >= 0)) {
          if constexpr (!(share_weights && dual)) {
            paged_mqa_issue_page_fragment<0>(uniform_desc, destination);
            paged_mqa_issue_page_fragment<16>(uniform_desc, second);
          }
          // Fragment 16 was issued after fragment 0; only 0 is consumed first.
          if constexpr (OverlapFragments && !Masked && !dual)
            asm volatile("s_waitcnt vmcnt(1)" ::: "memory");
          else if constexpr (dual && Plan == VerifyPlan::DrainHeads) {
            __builtin_amdgcn_sched_barrier(0);
            // Wait for the first pair of MLS operations and first_scale.
            // Let the scheduler see vmcnt(0) before the lookahead load.
            __builtin_amdgcn_s_waitcnt(0x0f70);
            __builtin_amdgcn_sched_barrier(0);
          } else
            PAGED_MQA_FP8_WAIT_VMCNT_0();
        }
        if (part + 1 < Groups) {
          const auto *next = cache + int64_t(Masked ? max(id, 0) : id) * PageBytes;
          const auto desc = make_mls_128x16_b8_srsrc(next, 128, 0);
          next_desc = {uint32_t(__builtin_amdgcn_readfirstlane(desc[0])),
                       uint32_t(__builtin_amdgcn_readfirstlane(desc[1])), 128,
                       0};
          if constexpr (!(dual && Plan == VerifyPlan::DrainHeads))
            ahead_scale = (!Masked || id >= 0) ? reinterpret_cast<const float *>(next + 8192)[lane] : 0.f;
        }
      } else if constexpr (!Direct) {
        if (valid) {
          if constexpr (PageOffsets)
            paged_mqa_issue_page_fragment<0>(uniform_desc, destination);
          else
            matrix_load_128x16_b8_t(tile_lds, page_desc);
        }
        PAGED_MQA_FP8_WAIT_VMCNT_0();
      }
      if constexpr (Masked) {
        // No dot product is needed for a missing page. Restart the two-bank
        // prefetch at the next valid page before leaving this iteration.
        if (current < 0) {
          if (!Direct && part + 1 < Groups && id >= 0) {
            paged_mqa_issue_page_fragment<0>(next_desc, destination);
            paged_mqa_issue_page_fragment<16>(next_desc, second);
            PAGED_MQA_FP8_WAIT_VMCNT_0();
          }
          if (key < width) {
#pragma unroll
            for (int r = 0; r < Rows; ++r)
              output[int64_t(row + r) * width + key] =
                  key < lengths_here[r] ? 0.f : -INFINITY;
          }
          continue;
        }
      }
      Payload lower_pair;
      float local[Rows][4] = {};
      f8x16_t pending[2];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if constexpr (Last || (Plan == VerifyPlan::Tail && !Full)) {
          // Keep the whole wave for the final XOR16/32 exchange. Inactive
          // fragments contribute zero, then each row applies its own mask.
          if (!valid || tile * Tile + wave * Page + 16 * i >= maximum) break;
        }
        f8x16_t kr[2] = {};
        if constexpr (Direct) {
          if (valid) paged_mqa_direct_k(base, i, lane, kr);
        } else if constexpr (dual) {
          // Read both banks before refilling them. Each wave owns disjoint LDS.
          if ((i & 1) == 0) {
            if (Plan == VerifyPlan::DrainHeads && (part > 0 || i == 2)) {
              kr[0] = prefetched_k[0][0];
              kr[1] = prefetched_k[0][1];
              pending[0] = prefetched_k[1][0];
              pending[1] = prefetched_k[1][1];
            } else {
              paged_mqa_read_k_pair<0>(tile_lds, kr);
              paged_mqa_read_k_pair<0>(tile_lds + 8192, pending);
            }
            // lgkmcnt(0) before either LDS bank can be overwritten.
            // Express the wait to the scheduler as well as the hardware.
            __builtin_amdgcn_sched_barrier(0);
            __builtin_amdgcn_s_waitcnt(0xc07f);
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (Plan == VerifyPlan::DrainHeads)
              if (i == 0 && part + 1 < Groups)
                ahead_scale = staged_scale(cache + int64_t(id) * PageBytes);
            if (i == 0) {
              paged_mqa_issue_pair<32>(uniform_desc, destination, second);
            } else if (part + 1 < Groups) {
              paged_mqa_issue_pair<0>(next_desc, destination, second);
            }
          } else {
            kr[0] = pending[0];
            kr[1] = pending[1];
          }
        } else {
          if (valid) {
            paged_mqa_read_k_pair<0>(tile_lds + (Ring ? (i & 1) * 8192 : 0), kr);
          }
          PAGED_MQA_FP8_WAIT_LGKMCNT_0();
          if constexpr (Ring) {
            // The LDS read has retired. Refill that bank while the other bank is
            // consumed.
            if (i == 0)
              paged_mqa_issue_page_fragment<32>(uniform_desc, destination);
            if (i == 1)
              paged_mqa_issue_page_fragment<48>(uniform_desc, second);
            if (part + 1 < Groups && (!Masked || id >= 0) && i == 2)
              paged_mqa_issue_page_fragment<0>(next_desc, destination);
            if (part + 1 < Groups && (!Masked || id >= 0) && i == 3)
              paged_mqa_issue_page_fragment<16>(next_desc, second);
          } else if (i < 3 && valid &&
                     (!Last || tile * Tile + 16 * (i + 1) < maximum)) {
            if constexpr (PageOffsets) {
              if (i == 0)
                paged_mqa_issue_page_fragment<16>(uniform_desc, destination);
              if (i == 1)
                paged_mqa_issue_page_fragment<32>(uniform_desc, destination);
              if (i == 2)
                paged_mqa_issue_page_fragment<48>(uniform_desc, destination);
            } else {
              matrix_load_128x16_b8_t(
                  tile_lds,
                  make_mls_128x16_b8_srsrc(base + (i + 1) * MlsBytes, 128, 0));
            }
          }
        }
        if constexpr (dual && Plan == VerifyPlan::DrainHeads) {
          // Both K fragments are already live. Interleave independent rows
          // and keys while keeping the original D32 and head order.
          if ((i & 1) == 0) {
            using F2 = float __attribute__((ext_vector_type(2)));
            const F2 down = {0x1p-25f, 0x1p-25f};
            if (part == 5 && i == 0)
              asm volatile("s_setprio 0" ::: "memory");
            if (part == 4 && i == 0 && blockIdx.y < 28)
              asm volatile("s_setprio 0" ::: "memory");
            F2 lo[2][Rows] = {}, hi[2][Rows] = {};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
              // Alternate the first row for each head group to interleave independent partial sums.
              fp32x4 dot[2][Rows] = {};
#pragma unroll
              for (int half = 0; half < 2; ++half) {
#pragma unroll
                for (int pos = 0; pos < Rows; ++pos) {
                  const int r = pos ^ (h & 1);
                  builtin_fp8_mmac_mls<true>(kr[half].front, qr[r][h][half].front, dot[0][r]);
                  builtin_fp8_mmac_mls<true>(pending[half].front, qr[r][h][half].front, dot[1][r]);
                }
#pragma unroll
                for (int pos = 0; pos < Rows; ++pos) {
                  const int r = pos ^ (h & 1);
                  builtin_fp8_mmac_mls<true>(kr[half].rear, qr[r][h][half].rear, dot[0][r]);
                  builtin_fp8_mmac_mls<true>(pending[half].rear, qr[r][h][half].rear, dot[1][r]);
                }
                __builtin_amdgcn_sched_barrier(0);
              }
              F2 left[2][Rows], right[2][Rows];
#pragma unroll
              for (int pos = 0; pos < Rows; ++pos) {
                const int r = pos ^ (h & 1);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                  asm("v_pk_mul_f32 %0,%1,%2 clamp"
                      : "=v"(left[j][r]) : "v"(dot[j][r].xy), "v"(down));
                  asm("v_pk_mul_f32 %0,%1,%2 clamp"
                      : "=v"(right[j][r]) : "v"(dot[j][r].zw), "v"(down));
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                  asm("v_pk_fma_f32 %0,%1,%2,%3"
                      : "=v"(lo[j][r]) : "v"(left[j][r]), "v"(gate[r][h].xy), "v"(lo[j][r]));
                  asm("v_pk_fma_f32 %0,%1,%2,%3"
                      : "=v"(hi[j][r]) : "v"(right[j][r]), "v"(gate[r][h].zw), "v"(hi[j][r]));
                }
              }
              __builtin_amdgcn_sched_barrier(0);
            }
            // The next MLS pair targets these same banks. Drain VM first,
            // then overlap the LDS reads with independent register work.
            // The lgkmcnt(0) above protects the refill on the next step.
            if (i == 0 || part + 1 < Groups) {
              // This wait also retires the next page's scale load.
              if (i == 0 && part + 1 < Groups)
                asm volatile("s_waitcnt vmcnt(0)" : "+v"(ahead_scale) :: "memory");
              else
                PAGED_MQA_FP8_WAIT_VMCNT_0();
              paged_mqa_read_k_pair<0>(tile_lds, prefetched_k[0]);
              paged_mqa_read_k_pair<0>(tile_lds + 8192, prefetched_k[1]);
              __builtin_amdgcn_sched_barrier(0);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
              for (int r = 0; r < Rows; ++r) {
                F2 sum;
                asm("v_pk_add_f32 %0,%1,%2" : "=v"(sum) : "v"(lo[j][r]), "v"(hi[j][r]));
                asm("v_add_f32 %0,%1,%2" : "=v"(local[r][i + j]) : "v"(sum[0]), "v"(sum[1]));
              }
            }
          }
        } else if constexpr (Pipeline && decltype(fast_tag)::value) {
          using F2 = float __attribute__((ext_vector_type(2)));
          const F2 down = {0x1p-25f, 0x1p-25f};
          F2 lo[Rows] = {}, hi[Rows] = {};
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            fp32x4 dot[Rows] = {};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
#pragma unroll
              for (int r = 0; r < Rows; ++r)
                builtin_fp8_mmac_mls<true>(kr[half].front, qr[r][h][half].front,
                                           dot[r]);
#pragma unroll
              for (int r = 0; r < Rows; ++r)
                builtin_fp8_mmac_mls<true>(kr[half].rear, qr[r][h][half].rear,
                                           dot[r]);
            }
            F2 left[Rows], right[Rows];
            if constexpr (lane_pages) {
              // The accumulator is an independent input. This lets the
              // first four FMAs share zero without copying it per result.
#pragma unroll
              for (int r = 0; r < Rows; ++r)
                asm("v_pk_mul_f32 %0,%1,%2 clamp"
                    : "=v"(left[r]) : "v"(dot[r].xy), "v"(down));
#pragma unroll
              for (int r = 0; r < Rows; ++r)
                asm("v_pk_mul_f32 %0,%1,%2 clamp"
                    : "=v"(right[r]) : "v"(dot[r].zw), "v"(down));
#pragma unroll
              for (int r = 0; r < Rows; ++r)
                asm("v_pk_fma_f32 %0,%1,%2,%3"
                    : "=v"(lo[r]) : "v"(left[r]), "v"(gate[r][h].xy), "v"(lo[r]));
#pragma unroll
              for (int r = 0; r < Rows; ++r)
                asm("v_pk_fma_f32 %0,%1,%2,%3"
                    : "=v"(hi[r]) : "v"(right[r]), "v"(gate[r][h].zw), "v"(hi[r]));
            } else {
#pragma unroll
              for (int r = 0; r < Rows; ++r)
                asm volatile("v_pk_mul_f32 %0,%1,%2 clamp"
                             : "=v"(left[r])
                             : "v"(dot[r].xy), "v"(down));
#pragma unroll
              for (int r = 0; r < Rows; ++r)
                asm volatile("v_pk_mul_f32 %0,%1,%2 clamp"
                             : "=v"(right[r])
                             : "v"(dot[r].zw), "v"(down));
#pragma unroll
              for (int r = 0; r < Rows; ++r)
                asm volatile("v_pk_fma_f32 %0,%1,%2,%0"
                             : "+v"(lo[r])
                             : "v"(left[r]), "v"(gate[r][h].xy));
#pragma unroll
              for (int r = 0; r < Rows; ++r)
                asm volatile("v_pk_fma_f32 %0,%1,%2,%0"
                             : "+v"(hi[r])
                             : "v"(right[r]), "v"(gate[r][h].zw));
            }
          }
#pragma unroll
          for (int r = 0; r < Rows; ++r) {
            if constexpr (lane_pages) {
              F2 sum;
              asm("v_pk_add_f32 %0,%1,%2" : "=v"(sum) : "v"(lo[r]), "v"(hi[r]));
              asm("v_add_f32 %0,%1,%2" : "=v"(local[r][i]) : "v"(sum[0]), "v"(sum[1]));
            } else if constexpr (OverlapFragments) {
              F2 sum;
              asm volatile("v_pk_add_f32 %0,%1,%2"
                           : "=v"(sum) : "v"(lo[r]), "v"(hi[r]));
              local[r][i] = sum[0] + sum[1];
            } else {
              local[r][i] = (lo[r][0] + hi[r][0]) + (lo[r][1] + hi[r][1]);
            }
          }
        } else {
#pragma unroll
          for (int r = 0; r < Rows; ++r) {
            fp32x4 dots[4] = {};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
              builtin_fp8_mmac_mls<true>(kr[0].front, qr[r][h][0].front,
                                         dots[h]);
              builtin_fp8_mmac_mls<true>(kr[0].rear, qr[r][h][0].rear, dots[h]);
              builtin_fp8_mmac_mls<true>(kr[1].front, qr[r][h][1].front,
                                         dots[h]);
              builtin_fp8_mmac_mls<true>(kr[1].rear, qr[r][h][1].rear, dots[h]);
            }
            using F2 = float __attribute__((ext_vector_type(2)));
            F2 lo = {}, hi = {};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
              F2 a, b, wa, wb;
              if constexpr (decltype(fast_tag)::value) {
                const F2 down = {0x1p-25f, 0x1p-25f};
                F2 x = {dots[h][0], dots[h][1]}, y = {dots[h][2], dots[h][3]};
                asm("v_pk_mul_f32 %0,%1,%2 clamp"
                    : "=v"(a)
                    : "v"(x), "v"(down));
                asm("v_pk_mul_f32 %0,%1,%2 clamp"
                    : "=v"(b)
                    : "v"(y), "v"(down));
                wa = {gate[r][h][0], gate[r][h][1]};
                wb = {gate[r][h][2], gate[r][h][3]};
              } else {
                fp32x4 pos;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                  float x;
                  asm("v_max_f32 %0,0,%1" : "=v"(x) : "v"(dots[h][c]));
                  pos[c] = x;
                }
                a = {pos[0], pos[1]};
                b = {pos[2], pos[3]};
                wa = {gate[r][h][0], gate[r][h][1]};
                wb = {gate[r][h][2], gate[r][h][3]};
              }
              asm("v_pk_fma_f32 %0,%1,%2,%0" : "+v"(lo) : "v"(a), "v"(wa));
              asm("v_pk_fma_f32 %0,%1,%2,%0" : "+v"(hi) : "v"(b), "v"(wb));
            }
            float sum = (lo[0] + hi[0]) + (lo[1] + hi[1]);
            local[r][i] = sum;
          }
        }
        if constexpr (dual && (Plan == VerifyPlan::Deferred || use_compact)) {
          // Finish the preceding page after the first MMACs of this one.
          if (i == 0 && part > 0) {
            __builtin_amdgcn_sched_barrier(0);
            buffered[part - 1] = finish_page(carry_lo, carry_hi, carry_scale);
          }
        }
        if constexpr (dual) {
          // Start the XOR16 exchange as soon as fragments 0 and 1 are ready.
          if (i == 1) {
            const bool odd = (lane & 16) != 0;
            using F2 = Payload;
            const F2 a = {local[0][0], local[1][0]};
            const F2 b = {local[0][1], local[1][1]};
#if defined(LIGHTOP_MQA_HAS_LANE_SWAP)
            if constexpr (dual && Plan == VerifyPlan::DrainHeads) {
              lower_pair = swap_sum(a, b, std::false_type{});
            } else
#endif
            {
              const F2 src = odd ? a : b;
              F2 peer;
#pragma unroll
              for (int r = 0; r < Rows; ++r)
                peer[r] = __int_as_float(__builtin_amdgcn_ds_swizzle(
                    __float_as_int(src[r]), 0x401f));
              asm("v_pk_add_f32 %0,%1,%2"
                  : "=v"(lower_pair) : "v"(odd ? b : a), "v"(peer));
            }
            __builtin_amdgcn_sched_barrier(0);
          }
        }
        if constexpr (Ring) {
          if constexpr (OverlapFragments && !Masked && !dual) {
            // Two banks alternate. The next read can begin with one newer MLS
            // outstanding. The last fragment has no younger load behind it.
            if (i == 2 && part + 1 == Groups)
              PAGED_MQA_FP8_WAIT_VMCNT_0();
            else if (i < 3 || part + 1 < Groups)
              asm volatile("s_waitcnt vmcnt(1)" ::: "memory");
          } else if ((i & 1) && !(dual && Plan == VerifyPlan::DrainHeads)) {
            // The unmasked DrainHeads path already waited before prefetch.
            PAGED_MQA_FP8_WAIT_VMCNT_0();
          }
        } else if (!Direct && i < 3) {
          PAGED_MQA_FP8_WAIT_VMCNT_0();
        }
      }
      // Each group of 16 lanes will write a distinct K fragment.
      // Exchange only the partial sum needed by the receiving lanes.
      const bool odd = (lane & 16) != 0, high = (lane & 32) != 0;
      if constexpr (PackedReduction) {
        using F2 = float __attribute__((ext_vector_type(2)));
        auto add_pair = [](F2 a, F2 b) {
          F2 sum;
          asm("v_pk_add_f32 %0,%1,%2" : "=v"(sum) : "v"(a), "v"(b));
          return sum;
        };
        // Both verify rows use the same lane permutation and K scale.
        auto fold_pair = [&](F2 a, F2 b) {
#if defined(LIGHTOP_MQA_HAS_LANE_SWAP)
          if constexpr (dual && Plan == VerifyPlan::DrainHeads) {
            return swap_sum(a, b, std::false_type{});
          } else
#endif
          {
            const F2 source = odd ? a : b;
            F2 peer;
#pragma unroll
            for (int r = 0; r < 2; ++r)
              peer[r] = __int_as_float(__builtin_amdgcn_ds_swizzle(
                  __float_as_int(source[r]), 0x401f));
            return add_pair(odd ? b : a, peer);
          }
        };
        F2 partial[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          partial[i] = F2{local[0][i], local[1][i]};
        const F2 lower = dual ? lower_pair : fold_pair(partial[0], partial[1]);
        const F2 upper = fold_pair(partial[2], partial[3]);
        if constexpr (dual && (Plan == VerifyPlan::Deferred || use_compact)) {
          carry_lo = lower;
          carry_hi = upper;
          carry_scale = scale;
          if (part + 1 < Groups) continue;
        }
        const F2 result = finish_page(lower, upper, scale);
        // Hold the page group in registers so the intervening MLS waits
        // do not have to drain a new pair of stores after each page.
        // The two-head schedule stores the completed page directly. Draining
        // it here shortens output live ranges before the next pair of loads.
        if constexpr (dual && Plan != VerifyPlan::DrainHeads) {
          buffered[part] = result;
          if (part == Groups - 1) {
            // The uniform path still needs no per-lane length comparisons.
            auto write_scores = [&](auto complete) {
#pragma unroll
              for (int n = 0; n < Groups; ++n) {
                const int loc = key - (Groups - 1 - n) * Tile * stride;
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                  const auto& desc = r == 0 ? out_desc : second_desc;
                  const float value = (decltype(complete)::value || loc < lengths_here[r])
                                          ? buffered[n][r] : -INFINITY;
                  asm volatile("buffer_store_dword %0,%1,%2,0 offen slc"
                               :: "v"(value), "v"(loc * int(sizeof(float))), "s"(desc) : "memory");
                }
              }
            };
            if (!use_compact || full_range) write_scores(std::true_type{});
            else write_scores(std::false_type{});
          }
        } else if ((Full && !Masked) || key < width) {
#pragma unroll
          for (int r = 0; r < Rows; ++r)
            if constexpr (BufferScoreStore) {
              const float value = ((Full && !Masked) || key < lengths_here[r]) ? result[r] : -INFINITY;
              const auto& desc = r == 0 ? out_desc : second_desc;
              asm volatile("buffer_store_dword %0,%1,%2,0 offen slc"
                           :: "v"(value), "v"(key * int(sizeof(float))), "s"(desc) : "memory");
            } else {
              output[int64_t(row + r) * width + key] =
                  ((Full && !Masked) || key < lengths_here[r]) ? result[r] : -INFINITY;
            }
        }
      } else {
        auto fold16 = [&](float even_key, float odd_key) {
          float peer_value = odd ? even_key : odd_key;
          float peer = __int_as_float(
              __builtin_amdgcn_ds_swizzle(__float_as_int(peer_value), 0x401f));
          return (odd ? odd_key : even_key) + peer;
        };
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          float low_pair = fold16(local[r][0], local[r][1]);
          float high_pair = fold16(local[r][2], local[r][3]);
          float peer = __shfl_xor(high ? low_pair : high_pair, 32, 64);
          float result = (high ? high_pair : low_pair) + peer;
          if ((Full && !Masked) || key < width)
            output[int64_t(row + r) * width + key] =
                ((Full && !Masked) || key < lengths_here[r]) ? result * scale : -INFINITY;
        }
      }
    }
  };
  auto dispatch = [&](auto full) {
    if (safe_weights)
      score_pages(full, std::true_type{}, std::false_type{});
    else
      score_pages(full, std::false_type{}, std::false_type{});
  };
  // Each live physical page contains all 64 tokens. When only one row
  // reaches the last page, rely on the independent store masks above.
  // Restrict this to the double-buffered G8 path and safe weights.
  if constexpr (use_compact) {
    if (!safe_weights)
      score_pages(std::false_type{}, std::false_type{}, std::false_type{});
    else if (all_present)
      score_pages(std::true_type{}, std::true_type{}, std::false_type{});
    else
      score_pages(std::true_type{}, std::true_type{}, std::true_type{});
  } else if (full_range && all_present)
    dispatch(std::true_type{});
  else if constexpr (AdjacentPages) {
    if (safe_weights && (full_range || (group + Groups - 1) * Tile < minimum))
      score_pages(std::true_type{}, std::true_type{}, std::true_type{});
    else
      dispatch(std::false_type{});
  } else {
    dispatch(std::false_type{});
  }
  if constexpr (folded) {
    // The first wave of logical group zero owns the only page past
    // the 32 complete groups. It reuses its Q and its private K banks.
    static_assert(ContextPages == 1025 && Groups == 8 && Waves == 4);
    if (logical_group == 0 && wave == 0) {
      if (safe_weights)
        score_pages(LastPage{}, std::true_type{}, std::false_type{});
      else
        score_pages(LastPage{}, std::false_type{}, std::false_type{});
    }
  }
}

template <int Groups, bool PageOffsets = false, bool Pipeline = false,
          bool PackedReduction = false, bool AdjacentPages = false,
          bool MixRequests = false, bool EarlyPages = false,
          bool OverlapFragments = false, bool BufferScoreStore = false, int ContextPages = 801,
          VerifyPlan Plan = VerifyPlan::Default>
__attribute__((amdgpu_flat_work_group_size(256, 256),
               amdgpu_waves_per_eu(1, 2))) __global__ void
paged_mqa_verify_pair_pages(const unsigned char *q, const unsigned char *cache,
                     const float *weights, const int *lengths,
                     const int *page_table, float *output, int pages) {
  constexpr int Rows = 2, Page = 64, Waves = 4;
  int req = blockIdx.y;
  int logical_group = blockIdx.x / (6 / Rows);
  // The launcher selects G8 only for gfx946, B=8, N=6. Keep requests
  // interleaved and start with the final (usually partial) group. The cyclic
  // shift is independent of lengths and still visits every tile exactly once.
#if defined(__gfx946__)
  constexpr bool lane_pages = Groups == 8 && MixRequests && EarlyPages && ContextPages == 1025;
#else
  constexpr bool lane_pages = false;
#endif
  int pair_index = blockIdx.x % (6 / Rows);
  if constexpr (lane_pages) {
    req = blockIdx.x / (6 / Rows);
    logical_group = blockIdx.y;
    if constexpr (Plan == VerifyPlan::DrainHeads)
      logical_group = (static_cast<unsigned>(logical_group) + 24) & 31u;
    else
      logical_group = logical_group == 0 ? int(gridDim.y) - 1 : logical_group - 1;
    if constexpr (Plan == VerifyPlan::Balanced) {
      // One lane per pair. All waves independently obtain the same prefix
      // from live lengths. No host synchronization or persistent scratch.
      const int lane_id = threadIdx.x % 64;
      const int pairs = gridDim.x;
      constexpr int n = (ContextPages + Groups * Waves - 1) / (Groups * Waves);
      if (pairs <= 32) {
        const int2 ab = lane_id < pairs
            ? make_int2(lengths[2 * lane_id], lengths[2 * lane_id + 1])
            : make_int2(0, 0);
        constexpr int tile = Groups * Waves * Page;
        const int len = min(ContextPages * Page, max(0, max(ab.x, ab.y)));
        const int count = (len + tile - 1) / tile;
        // Keep the original request triplets and tail-first order for
        // dense batches with at most one empty group per query pair.
        if (__ballot(lane_id < pairs && count < n - 1)) {
          int end = count;
#pragma unroll
          for (int shift = 1; shift < 32; shift <<= 1) {
            const int prev = __shfl_up(end, shift, 64);
            if (lane_id >= shift) end += prev;
          }
          // Concatenate live groups, followed by the complementary fill
          // groups. This is a permutation of the original rectangular grid.
          const int cursor = blockIdx.y * pairs + blockIdx.x;
          const int total = __builtin_amdgcn_readlane(end, 31);
          const bool live = cursor < total;
          const int rank = live ? cursor : cursor - total;
          const int stop = live ? end : (lane_id + 1) * n - end;
          const int owner = __builtin_ctzll(__ballot(lane_id < pairs && stop > rank));
          // For fill work, subtracting this offset both removes previous
          // empty groups and skips the owner's leading live groups.
          const int start = live ? end - count : lane_id * n - end;
          req = owner / kVerifyPairs;
          pair_index = owner % kVerifyPairs;
          logical_group = rank - __builtin_amdgcn_readlane(start, owner);
        }
      }
    }
  } else if constexpr (MixRequests) {
    // All CTAs must make the same choice: this changes visitation order only.
    // Dispatch allows at most 32 requests here. One lane samples each
    // request's first length; visibility still uses the two actual query lengths.
    const int batch = gridDim.x / (6 / Rows);
    const int lane_id = threadIdx.x % 64;
    const int sample = lane_id < batch ? lengths[lane_id * 6] : (ContextPages - 1) * Page;
    const bool all_long = __ballot(sample < (ContextPages - 33) * Page) == 0;
    const bool all_short = __ballot(lane_id < batch && sample > 4096) == 0;
    const int flat = blockIdx.y * batch + blockIdx.x / (6 / Rows);
    constexpr int group_count = (ContextPages + Groups * Waves - 1) / (Groups * Waves);
    if (all_long || all_short) {
      req = blockIdx.x / (6 / Rows);
      logical_group = blockIdx.y;
      // A partly visible final tile can take longer than its neighbors. Start
      // halfway round the page groups so later complete tiles can overlap it.
      if (all_long && __ballot(sample < (ContextPages - 1) * Page) != 0) {
        logical_group += group_count / 2;
        if (logical_group >= group_count) logical_group -= group_count;
      }
    } else {
      req = flat / group_count;
      logical_group = flat % group_count;
    }
  }
  paged_mqa_verify_tile<Groups, PageOffsets, Pipeline, PackedReduction,
      AdjacentPages, MixRequests, EarlyPages, OverlapFragments, BufferScoreStore,
      ContextPages, Plan>(q, cache, weights, lengths, page_table, output,
                          pages, req, pair_index, logical_group);
}

template <int Groups, int ContextPages>
__attribute__((amdgpu_flat_work_group_size(256, 256),
               amdgpu_waves_per_eu(1, 2))) __global__ void
paged_mqa_persistent_pairs(const unsigned char *q, const unsigned char *cache,
                           const float *weights, const int *lengths,
                           const int *table, float *out, int batch) {
  using Work = PagedMqaPairWork<Groups, ContextPages>;
  // A disjoint set of vector stores handles the empty groups. No global
  // prefill or host-side lengths snapshot is needed for Graph replay.
  for (int slot = blockIdx.x; slot < batch * 3 * Work::GroupCount; slot += gridDim.x) {
    const int row = 2 * (slot / Work::GroupCount);
    const int g = slot % Work::GroupCount;
    const int a = lengths[row], b = lengths[row + 1];
    if (g >= Work::tasks(a, b)) {
      const bool adjacent = max(a, b) >= 4096;
      paged_mqa_fill_pair<Groups>(out, row, ContextPages * 64,
          adjacent ? g * Groups : g, adjacent ? 1 : Work::GroupCount);
    }
  }
  Work work(lengths, batch);
  int req, pair, group;
  while (work.next(req, pair, group)) {
    paged_mqa_verify_tile<Groups, true, true, true, true, true, true, true, true,
        ContextPages, VerifyPlan::Persistent>(
        q, cache, weights, lengths, table, out, ContextPages, req, pair, group);
    // The next pair will reuse all four waves' LDS for Q.
    PAGED_MQA_FP8_WAIT_VMCNT_0();
    PAGED_MQA_FP8_WAIT_LGKMCNT_0();
    PAGED_MQA_FP8_CTA_BARRIER();
  }
}

template <int Groups, bool PageOffsets = false, bool Pipeline = false,
          bool PackedReduction = false, bool AdjacentPages = false,
          bool MixRequests = false, bool EarlyPages = false,
          bool OverlapFragments = false, bool BufferScoreStore = false, int ContextPages = 801,
          VerifyPlan Plan = VerifyPlan::Default>
void paged_mqa_launch_pair_pages(const unsigned char *q, const unsigned char *cache,
                          const float *weights, const int *lengths,
                          const int *table, float *out, int batch, int pages,
                          hipStream_t stream, unsigned xccs = 0) {
  constexpr bool folded = Plan == VerifyPlan::DrainHeads && Groups == 8 &&
                          MixRequests && EarlyPages && ContextPages == 1025;
  const unsigned tiles = folded ? 32 : ceil_div(pages, Groups * 4);
  const dim3 grid = MixRequests ? dim3(kVerifyPairs * batch, tiles)
                                : dim3(kVerifyPairs * tiles, batch);
  constexpr auto kernel = paged_mqa_verify_pair_pages<
      Groups, PageOffsets, Pipeline, PackedReduction, AdjacentPages, MixRequests,
      EarlyPages, OverlapFragments, BufferScoreStore, ContextPages, Plan>;
  constexpr unsigned threads = 256;
  constexpr unsigned shared = 16384 +
      (Plan == VerifyPlan::DrainHeads ? 16384 + 2 * 64 * sizeof(float) : 0);
#if defined(LIGHTOP_HAS_MULTIDIE_BLOCK_LAUNCH)
  const unsigned width = verify_block_width(batch, xccs, MixRequests);
  if (width) {
    // HIP graph replay may outlive the stack frame. Use separate, never
    // modified descriptors so concurrent captures cannot change each other.
    static hipLaunchMultiDieConfig one = {{hipDispatchBlockMode, hipDieAll, kVerifyPairs, 1}};
    static hipLaunchMultiDieConfig two = {{hipDispatchBlockMode, hipDieAll, 2 * kVerifyPairs, 1}};
    void* args[] = {&q, &cache, &weights, &lengths, &table, &out, &pages};
    const auto rc = hipLaunchKernelMultiDie(reinterpret_cast<const void*>(kernel),
        grid, threads, args, shared, stream, width == kVerifyPairs ? &one : &two);
    TORCH_CHECK(rc == hipSuccess, "FP8 verify MultiDie launch failed: ", hipGetErrorString(rc));
    return;
  }
#endif
  kernel<<<grid, threads, shared, stream>>>(q, cache, weights, lengths, table, out, pages);
}

// Keep the tuned default and all existing guards until measurements justify
// a change. Only gfx946 with mixed request grids may opt in to a trial.
template <int Groups, bool Mix>
void paged_mqa_select_pair_plan(
    VerifyPlan plan, const unsigned char *q, const unsigned char *cache,
    const float *weights, const int *lengths, const int *table, float *out,
    int batch, hipStream_t stream, unsigned xccs, int cus) {
  constexpr int Pages = 1025;
  auto launch = [&](auto tag) {
    paged_mqa_launch_pair_pages<Groups, true, true, true, true, Mix, true,
        true, true, Pages, decltype(tag)::value>(
        q, cache, weights, lengths, table, out, batch, Pages, stream, xccs);
  };
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx946__)
  if constexpr (Mix) {
    if (plan == VerifyPlan::Persistent && cus > 0 && batch > 0 && batch <= 32) {
      constexpr int groups = PagedMqaPairWork<Groups, Pages>::GroupCount;
      const int total = batch * int(kVerifyPairs) * groups;
      const int workers = total < 2 * cus ? total : 2 * cus;
      paged_mqa_persistent_pairs<Groups, Pages><<<workers, 256, 16384, stream>>>(
          q, cache, weights, lengths, table, out, batch);
      return;
    }
    if constexpr (Groups == 8) {
      if (plan == VerifyPlan::Direct)
        return launch(std::integral_constant<VerifyPlan, VerifyPlan::Direct>{});
      if (plan == VerifyPlan::Tail)
        return launch(std::integral_constant<VerifyPlan, VerifyPlan::Tail>{});
      if (plan == VerifyPlan::Contiguous)
        return launch(std::integral_constant<VerifyPlan, VerifyPlan::Contiguous>{});
      if (plan == VerifyPlan::Balanced)
        return launch(std::integral_constant<VerifyPlan, VerifyPlan::Balanced>{});
      if (plan == VerifyPlan::DrainHeads && batch == 8 && xccs == 2)
        return launch(std::integral_constant<VerifyPlan, VerifyPlan::DrainHeads>{});
      if (plan == VerifyPlan::Deferred)
        return launch(std::integral_constant<VerifyPlan, VerifyPlan::Deferred>{});
    } else if (plan == VerifyPlan::Lane) {
      return launch(std::integral_constant<VerifyPlan, VerifyPlan::Lane>{});
    }
  }
#endif
  launch(std::integral_constant<VerifyPlan, VerifyPlan::Default>{});
}

#endif

#ifdef LIGHTOP_MQA_HAS_LANE_SWAP
#undef LIGHTOP_MQA_HAS_LANE_SWAP
#endif
