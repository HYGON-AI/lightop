// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Fused EPLB dynamic logical->physical expert remap, pad-row masking,
// pad-row weight zeroing (in-place), and int64 cast HIP kernel for gfx938.
//
// Invalid live routes (lid < 0, lid >= num_logical, num_valid[lid] <= 0, or
// num_valid[lid] > max_replicas) are guarded before any table load: their
// weight is zeroed in-place and their output ID is set to fill_value (when
// fill_value < 0) or -1.

#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

__device__ __forceinline__ int64_t load_index(const void *ptr, int64_t offset,
                                              bool is_i64) {
  return is_i64
             ? static_cast<const int64_t *>(ptr)[offset]
             : static_cast<int64_t>(static_cast<const int32_t *>(ptr)[offset]);
}

template <int FixedK, bool HasPad>
__global__ __launch_bounds__(256) void eplb_dynamic_postprocess_kernel(
    const void *__restrict__ ids_in, float *__restrict__ weights_inout,
    int64_t *__restrict__ out_ids64, const void *__restrict__ num_valid,
    const void *__restrict__ log2phy, const void *__restrict__ non_padded,
    int64_t total_elems, int K, int64_t num_logical, int64_t max_replicas,
    int64_t map_stride, int64_t source_rank_offset, int64_t fill_value,
    int dtype_flags) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elems) {
    return;
  }

  const bool ids_i64 = (dtype_flags & 1) != 0;
  const bool log2phy_i64 = (dtype_flags & 2) != 0;
  const bool num_valid_i64 = (dtype_flags & 4) != 0;
  const bool non_padded_i64 = (dtype_flags & 8) != 0;

  int64_t row;
  if constexpr (FixedK == 8) {
    row = idx >> 3;
  } else {
    row = (total_elems <= 0x7fffffffLL)
              ? static_cast<int64_t>(static_cast<uint32_t>(idx) /
                                     static_cast<uint32_t>(K))
              : (idx / K);
  }

  int64_t lid = load_index(ids_in, idx, ids_i64);
  const int64_t invalid_id = (fill_value < 0) ? fill_value : -1LL;

  if constexpr (HasPad) {
    const int64_t valid = load_index(non_padded, 0, non_padded_i64);
    if (row >= valid) {
      weights_inout[idx] = 0.0f;
      if (fill_value < 0) {
        out_ids64[idx] = fill_value;
        return;
      }
      lid = fill_value;
    }
  }

  // Guard num_valid load against out-of-range logical IDs.
  if (lid < 0 || lid >= num_logical) {
    weights_inout[idx] = 0.0f;
    out_ids64[idx] = invalid_id;
    return;
  }

  const int64_t nv = load_index(num_valid, lid, num_valid_i64);
  // Guard log2phy load against non-positive or oversized replica counts.
  if (nv <= 0 || nv > max_replicas) {
    weights_inout[idx] = 0.0f;
    out_ids64[idx] = invalid_id;
    return;
  }

  const int64_t row_idx = row + source_rank_offset;
  int64_t chosen;
  if (row_idx >= 0 && row_idx <= 0x7fffffffLL && nv <= 0x7fffffffLL) {
    chosen = static_cast<int64_t>(static_cast<uint32_t>(row_idx) %
                                  static_cast<uint32_t>(nv));
  } else {
    chosen = row_idx % nv;
    if (chosen < 0) {
      chosen += nv;
    }
  }
  out_ids64[idx] = load_index(log2phy, lid * map_stride + chosen, log2phy_i64);
}

template <int FixedK>
inline int launch_pad(
    const void *ids_in, float *weights_inout, int64_t *out_ids64,
    const void *num_valid, const void *log2phy, const void *non_padded,
    unsigned int blocks, int64_t total_elems, int K, int64_t num_logical,
    int64_t max_replicas, int64_t map_stride, int64_t source_rank_offset,
    int64_t fill_value, int dtype_flags, hipStream_t stream) {
  if (non_padded != nullptr) {
    eplb_dynamic_postprocess_kernel<FixedK, true><<<blocks, 256, 0, stream>>>(
        ids_in, weights_inout, out_ids64, num_valid, log2phy, non_padded,
        total_elems, K, num_logical, max_replicas, map_stride,
        source_rank_offset, fill_value, dtype_flags);
  } else {
    eplb_dynamic_postprocess_kernel<FixedK, false><<<blocks, 256, 0, stream>>>(
        ids_in, weights_inout, out_ids64, num_valid, log2phy, non_padded,
        total_elems, K, num_logical, max_replicas, map_stride,
        source_rank_offset, fill_value, dtype_flags);
  }
  return static_cast<int>(hipGetLastError());
}

}  // namespace

extern "C" int launch_eplb_dynamic_postprocess(
    const void *ids_in, float *weights_inout, int64_t *out_ids64,
    const void *num_valid, const void *log2phy, const void *non_padded,
    int64_t M, int K, int64_t num_logical, int64_t max_replicas,
    int64_t map_stride, int64_t source_rank_offset, int64_t fill_value,
    int dtype_flags, hipStream_t stream) {
  if (M <= 0 || K <= 0) {
    return 0;
  }
  if (num_logical <= 0 || max_replicas <= 0 ||
      (num_logical > 1 && map_stride < max_replicas)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  const int64_t total_elems = M * static_cast<int64_t>(K);
  constexpr int kThreads = 256;
  const int64_t blocks = (total_elems + kThreads - 1) / kThreads;
  if (blocks > 0x7fffffffLL) {
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (K == 8) {
    return launch_pad<8>(ids_in, weights_inout, out_ids64, num_valid, log2phy,
                         non_padded, static_cast<unsigned int>(blocks),
                         total_elems, K, num_logical, max_replicas, map_stride,
                         source_rank_offset, fill_value, dtype_flags, stream);
  }
  return launch_pad<0>(ids_in, weights_inout, out_ids64, num_valid, log2phy,
                       non_padded, static_cast<unsigned int>(blocks),
                       total_elems, K, num_logical, max_replicas, map_stride,
                       source_rank_offset, fill_value, dtype_flags, stream);
}
