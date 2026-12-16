// SPDX-License-Identifier: Apache-2.0
// Included inside lightop::deep_gemm while the MLS wait macros are defined.
// verify: two queries share K, with independent visible lengths.
#pragma once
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

template <int Groups, bool PageOffsets = false, bool Pipeline = false,
          bool PackedReduction = false, bool AdjacentPages = false,
          bool MixRequests = false, bool EarlyPages = false,
          bool OverlapFragments = false, bool BufferScoreStore = false, int ContextPages = 801>
__attribute__((amdgpu_flat_work_group_size(256, 256),
               amdgpu_waves_per_eu(1, 2))) __global__ void
paged_mqa_verify_pair_pages(const unsigned char *q, const unsigned char *cache,
                     const float *weights, const int *lengths,
                     const int *page_table, float *output, int pages) {
  if constexpr (AdjacentPages) pages = ContextPages;
  static_assert(Groups > 0 && Groups <= 16);
  constexpr int Page = 64, Waves = 4, Tile = Page * Waves, MlsBytes = 2048,
                PageBytes = 8448;
  constexpr int Rows = 2;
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
  if constexpr (lane_pages) {
    req = blockIdx.x / (6 / Rows);
    logical_group = blockIdx.y;
    logical_group = logical_group == 0 ? int(gridDim.y) - 1 : logical_group - 1;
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
  const int row = req * 6 + (blockIdx.x % (6 / Rows)) * Rows;
  const int width = pages * Page;
  int lengths_here[Rows], minimum = width, maximum = 0;
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    lengths_here[r] = lengths[row + r];
    minimum = min(minimum, lengths_here[r]);
    maximum = max(maximum, lengths_here[r]);
  }
  // A short prefix needs enough independent CTAs to cover its few live pages.
  // Long prefixes group adjacent tiles so only the final group crosses the boundary.
  const bool adjacent = AdjacentPages && maximum >= 4096;
  const int group = adjacent ? logical_group * Groups : logical_group;
  const int stride = adjacent ? 1 : ceil_div(pages, Groups * Waves);
  if constexpr (PageOffsets) {
    // The first K tile is the lowest one this CTA owns for both verify rows.
    if (group * Tile >= maximum) {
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
      return;
    }
  }
  const int valid_pages = ceil_div(maximum, Page);
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
  const int lane = threadIdx.x % 64;
  // The full wave uses the same physical page. Fetch its page numbers before
  // the two Q tiles enter LDS so the address loads can overlap query staging.
  int early_ids[Groups];
  bool all_present = true;
  // Distribute page-table lookups across lanes before staging Q. Only the
  // first Groups lanes issue loads. Invalid pages keep the masked path.
  int page_lane = -1;
  if constexpr (lane_pages) {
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
  extern __shared__ __align__(1024) unsigned char scratch[];
  f8x16_t qr[Rows][4][2];
  fp32x4 gate[Rows][4];
  bool safe = true;
  bool safe_weights = false;
  auto check_weight_range = [&]() {
    // Each lane checks one of the 64 heads for both proposal rows.
    const unsigned a =
        __float_as_uint(weights[int64_t(row) * 64 + lane]) & 0x7fffffffU;
    const unsigned b =
        __float_as_uint(weights[int64_t(row + 1) * 64 + lane]) & 0x7fffffffU;
    return __ballot(max(a, b) > __float_as_uint(0x1.fffffep102f)) == 0;
  };
  if constexpr (Pipeline && !EarlyPages) safe_weights = check_weight_range();
  auto stage_query = [&](int r, int slot) {
    const auto desc = make_mls_128x16_b8_srsrc(
        q + int64_t(row + r) * 8192 + wave * MlsBytes, 128, 0);
    matrix_load_128x16_b8_t(scratch + slot * 8192 + wave * kMlsWaveStride, desc);
  };
// Each query has its own 8 KiB Q tile. All four waves publish both tiles
// before reading register fragments used across the K-page loop.
#pragma unroll
  for (int r = 0; r < Rows; ++r)
    stage_query(r, r);
  if constexpr (Pipeline && EarlyPages) safe_weights = check_weight_range();
  PAGED_MQA_FP8_WAIT_VMCNT_0();
  PAGED_MQA_FP8_CTA_BARRIER();
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    unsigned char *src = scratch + r * 8192;
    paged_mqa_read_k_pair<0>(src, qr[r][0]);
    paged_mqa_read_k_pair<1 * kMlsWaveStride>(src, qr[r][1]);
    paged_mqa_read_k_pair<2 * kMlsWaveStride>(src, qr[r][2]);
    paged_mqa_read_k_pair<3 * kMlsWaveStride>(src, qr[r][3]);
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
  PAGED_MQA_FP8_WAIT_LGKMCNT_0();
  PAGED_MQA_FP8_CTA_BARRIER();
  if constexpr (!Pipeline)
    safe_weights = __ballot(!safe) == 0;
  if (safe_weights) {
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
    if constexpr (lane_pages) return __builtin_amdgcn_readlane(page_lane, part);
    else if constexpr (EarlyPages) return early_ids[part];
    return __builtin_amdgcn_readlane(gathered, part);
  };
  const bool full_range =
      (group + (Groups - 1) * stride) * Tile + (wave + 1) * Page <= minimum;
  auto score_pages = [&](auto tag, auto fast_tag, auto masked_tag) {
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
    constexpr bool Ring = Full && Pipeline;
    // Only the gfx946 G8 fast path has two guaranteed valid LDS banks
    // and an even number of full pages. Retain single-fragment scheduling
    // for masked or incomplete groups and the large-weight fallback.
    constexpr bool dual = lane_pages && Ring && !Masked && OverlapFragments &&
                          PackedReduction && BufferScoreStore && decltype(fast_tag)::value;
    static_assert(!Pipeline || PageOffsets);
    using Payload = float __attribute__((ext_vector_type(2)));
    Payload buffered[Groups];
    float ahead_scale = 0.f;
    int id = physical_page(0);
#pragma unroll
    for (int part = 0; part < Groups; ++part) {
      const int tile = group + part * stride;
      const int key = tile * Tile + threadIdx.x;
      if constexpr (!Full) {
        if (tile * Tile >= width)
          break;
        if (tile * Tile >= valid_pages * Page) {
          if (key < width)
            for (int r = 0; r < Rows; ++r)
              output[int64_t(row + r) * width + key] = -INFINITY;
          continue;
        }
      }
      const int current = id;
      id = physical_page((part + 1) % Groups);
      const bool valid = (Full && !Masked) || current >= 0;
      const unsigned char *base =
          valid ? cache + int64_t(current) * PageBytes : cache;
      const float scale =
          Ring && part
              ? ahead_scale
              : (valid ? reinterpret_cast<const float *>(base + 8192)[lane]
                       : 0.f);
      auto *tile_lds = scratch + wave * kMlsWaveStride;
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
          paged_mqa_issue_page_fragment<0>(uniform_desc, destination);
          paged_mqa_issue_page_fragment<16>(uniform_desc, second);
          // Fragment 16 was issued after fragment 0; only 0 is consumed first.
          if constexpr (OverlapFragments && !Masked && !dual)
            asm volatile("s_waitcnt vmcnt(1)" ::: "memory");
          else
            PAGED_MQA_FP8_WAIT_VMCNT_0();
        }
        if (part + 1 < Groups) {
          const auto *next = cache + int64_t(Masked ? max(id, 0) : id) * PageBytes;
          const auto desc = make_mls_128x16_b8_srsrc(next, 128, 0);
          next_desc = {uint32_t(__builtin_amdgcn_readfirstlane(desc[0])),
                       uint32_t(__builtin_amdgcn_readfirstlane(desc[1])), 128,
                       0};
          ahead_scale = (!Masked || id >= 0) ? reinterpret_cast<const float *>(next + 8192)[lane] : 0.f;
        }
      } else {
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
          if (part + 1 < Groups && id >= 0) {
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
      float local[Rows][4];
      f8x16_t pending[2];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        f8x16_t kr[2] = {};
        if constexpr (dual) {
          // Read both banks before refilling them. Each wave owns disjoint LDS.
          if ((i & 1) == 0) {
            paged_mqa_read_k_pair<0>(tile_lds, kr);
            paged_mqa_read_k_pair<0>(tile_lds + 8192, pending);
            // lgkmcnt(0) before either LDS bank can be overwritten.
            // Express the wait to the scheduler as well as the hardware.
            __builtin_amdgcn_sched_barrier(0);
            __builtin_amdgcn_s_waitcnt(0xc07f);
            __builtin_amdgcn_sched_barrier(0);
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
          } else if (i < 3 && valid) {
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
        if constexpr (Pipeline && decltype(fast_tag)::value) {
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
        if constexpr (dual) {
          // Start the XOR16 exchange as soon as fragments 0 and 1 are ready.
          if (i == 1) {
            const bool odd = (lane & 16) != 0;
            using F2 = Payload;
            const F2 a = {local[0][0], local[1][0]};
            const F2 b = {local[0][1], local[1][1]};
            const F2 src = odd ? a : b;
            F2 peer;
#pragma unroll
            for (int r = 0; r < Rows; ++r)
              peer[r] = __int_as_float(__builtin_amdgcn_ds_swizzle(
                  __float_as_int(src[r]), 0x401f));
            asm("v_pk_add_f32 %0,%1,%2"
                : "=v"(lower_pair) : "v"(odd ? b : a), "v"(peer));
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
          } else if (i & 1) {
            PAGED_MQA_FP8_WAIT_VMCNT_0();
          }
        } else if (i < 3) {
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
          const F2 source = odd ? a : b;
          F2 peer;
#pragma unroll
          for (int r = 0; r < 2; ++r)
            peer[r] = __int_as_float(__builtin_amdgcn_ds_swizzle(
                __float_as_int(source[r]), 0x401f));
          return add_pair(odd ? b : a, peer);
        };
        F2 partial[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          partial[i] = F2{local[0][i], local[1][i]};
        const F2 lower = dual ? lower_pair : fold_pair(partial[0], partial[1]);
        const F2 upper = fold_pair(partial[2], partial[3]);
        const F2 source = high ? lower : upper;
        F2 peer;
#pragma unroll
        for (int r = 0; r < 2; ++r)
          peer[r] = __int_as_float(__builtin_amdgcn_ds_permute(
              (lane ^ 32) * 4, __float_as_int(source[r])));
        F2 result = add_pair(high ? upper : lower, peer);
        const F2 scales = {scale, scale};
        asm("v_pk_mul_f32 %0,%0,%1" : "+v"(result) : "v"(scales));
        // Hold the page group in registers so the intervening MLS waits
        // do not have to drain a new pair of stores after each page.
        if constexpr (dual) {
          buffered[part] = result;
          if (part == Groups - 1) {
#pragma unroll
            for (int n = 0; n < Groups; ++n) {
              const int loc = key - (Groups - 1 - n) * Tile * stride;
#pragma unroll
              for (int r = 0; r < Rows; ++r) {
                const auto& desc = r == 0 ? out_desc : second_desc;
                asm volatile("buffer_store_dword %0,%1,%2,0 offen slc"
                             :: "v"(buffered[n][r]), "v"(loc * int(sizeof(float))), "s"(desc) : "memory");
              }
            }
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
  if (full_range && all_present)
    dispatch(std::true_type{});
  else if constexpr (AdjacentPages) {
    if (safe_weights && (full_range || (group + Groups - 1) * Tile < minimum))
      score_pages(std::true_type{}, std::true_type{}, std::true_type{});
    else
      dispatch(std::false_type{});
  } else {
    dispatch(std::false_type{});
  }
}

template <int Groups, bool PageOffsets = false, bool Pipeline = false,
          bool PackedReduction = false, bool AdjacentPages = false,
          bool MixRequests = false, bool EarlyPages = false,
          bool OverlapFragments = false, bool BufferScoreStore = false, int ContextPages = 801>
void paged_mqa_launch_pair_pages(const unsigned char *q, const unsigned char *cache,
                          const float *weights, const int *lengths,
                          const int *table, float *out, int batch, int pages,
                          hipStream_t stream) {
  dim3 grid(ceil_div(pages, Groups * 4) * 3, batch);
  if constexpr (MixRequests)
    grid = dim3(3 * batch, ceil_div(pages, Groups * 4));
  paged_mqa_verify_pair_pages<Groups, PageOffsets, Pipeline, PackedReduction, AdjacentPages, MixRequests, EarlyPages, OverlapFragments, BufferScoreStore, ContextPages>
      <<<grid, 256, 16384, stream>>>(q, cache, weights, lengths, table, out,
                                     pages);
}

#endif
