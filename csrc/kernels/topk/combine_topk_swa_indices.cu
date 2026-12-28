// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// HIP equivalent of dsv4.sparse_prefill_kernels._combine_topk_swa_indices_kernel.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/all.h>

#include <limits>
#include <optional>

namespace at {
namespace native {
namespace {

template <bool EXPLICIT_SWA, bool SWA_ONLY = false>
__global__ void combine_topk_swa_indices_kernel(
    const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ query_pos,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ gather_lens,
    const int32_t* __restrict__ compressed_base,
    const int32_t* __restrict__ swa_base,
    int32_t* __restrict__ out_indices,
    int32_t* __restrict__ out_lens,
    int64_t topk_stride,
    int64_t out_stride,
    int64_t num_reqs,
    int64_t window_size,
    int64_t compress_ratio,
    int64_t topk,
    const int32_t* __restrict__ swa_indices,
    const int32_t* __restrict__ swa_lengths,
    int64_t swa_indices_stride,
    int64_t swa_lengths_stride,
    int64_t width,
    int64_t rows) {
  if constexpr (SWA_ONLY) {
    // Four independent wave64 rows per block: no cross-wave data or barrier.
    const int lane = threadIdx.x & 63;
    const int64_t token = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 6);
    if (token >= rows) return;
    int32_t length = 0;
    int32_t base = 0;
    if (lane == 0) {
      const int64_t global_token = token + query_start_loc[0];
      int64_t lo = 0, hi = num_reqs;
      while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (query_start_loc[mid + 1] <= global_token)
          lo = mid + 1;
        else
          hi = mid;
      }
      if (lo < num_reqs && query_pos[token] >= 0) {
        length = swa_lengths[token * swa_lengths_stride];
        base = swa_base[lo];
      }
      out_lens[token] = length;
    }
    length = __shfl(length, 0, 64);
    base = __shfl(base, 0, 64);
    for (int64_t col = lane; col < width; col += 64) {
      int32_t value = -1;
      if (col < length) {
        const int32_t raw = swa_indices[token * swa_indices_stride + col];
        value = raw >= 0 ? static_cast<int32_t>(static_cast<int64_t>(raw) + base) : -1;
      }
      out_indices[token * out_stride + col] = value;
    }
  } else {
    const int64_t token = blockIdx.x;
    // Resolve a chunk-local row to its request without any host readback. upper_bound
    // handles empty requests and query_start_loc's cross-chunk starting offset.
    __shared__ int64_t topk_len, swa_len, compressed_offset, swa_start;
    if (threadIdx.x == 0) {
      const int64_t global_token = token + query_start_loc[0];
      int64_t lo = 0, hi = num_reqs;
      while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (query_start_loc[mid + 1] <= global_token)
          lo = mid + 1;
        else
          hi = mid;
      }
      const int64_t pos = query_pos[token];
      const int64_t compressed_len = (pos + 1) / compress_ratio;
      if constexpr (EXPLICIT_SWA) {
        const bool owned = lo < num_reqs && pos >= 0;
        topk_len = owned ? (compressed_len < topk ? compressed_len : topk) : 0;
        swa_len = owned ? swa_lengths[token * swa_lengths_stride] : 0;
        compressed_offset = owned ? compressed_base[lo] : 0;
        swa_start = owned ? swa_base[lo] : 0;
      } else {
        topk_len = compressed_len < topk ? compressed_len : topk;
        swa_len = pos + 1 < window_size ? pos + 1 : window_size;
        compressed_offset = compressed_base[lo];
        const int64_t gather_start = static_cast<int64_t>(seq_lens[lo]) - gather_lens[lo];
        swa_start = static_cast<int64_t>(swa_base[lo]) + pos - swa_len + 1 - gather_start;
      }
      out_lens[token] = static_cast<int32_t>(topk_len + swa_len);
    }
    __syncthreads();
    const int64_t write_width = EXPLICIT_SWA ? width : topk_len + swa_len;
    for (int64_t col = threadIdx.x; col < write_width; col += blockDim.x) {
      int32_t value = -1;
      if (col < topk_len) {
        const int32_t raw = topk_indices[token * topk_stride + col];
        value = raw >= 0 ? static_cast<int32_t>(raw + compressed_offset) : -1;
      } else if (col < topk_len + swa_len) {
        if constexpr (EXPLICIT_SWA) {
          const int32_t raw = swa_indices[token * swa_indices_stride + col - topk_len];
          value = raw >= 0 ? static_cast<int32_t>(raw + swa_start) : -1;
        } else {
          value = static_cast<int32_t>(swa_start + col - topk_len);
        }
      }
      out_indices[token * out_stride + col] = value;
    }
  }
}

void check_vector(const at::Tensor& t, const at::Tensor& ref, int64_t size, const char* name) {
  TORCH_CHECK(t.device() == ref.device(), name, " must be on the same device as topk_indices");
  TORCH_CHECK(t.scalar_type() == at::kInt, name, " must be int32");
  TORCH_CHECK(t.dim() == 1 && t.numel() == size && t.is_contiguous(), name, " has invalid shape or stride");
}

}  // namespace

void combine_topk_swa_indices_hcu(
    const at::Tensor& topk_indices,
    const at::Tensor& query_start_loc,
    const at::Tensor& query_pos,
    const at::Tensor& seq_lens,
    const at::Tensor& gather_lens,
    const at::Tensor& compressed_base,
    const at::Tensor& swa_base,
    at::Tensor& out_indices,
    at::Tensor& out_lens,
    int64_t window_size,
    int64_t compress_ratio,
    int64_t topk,
    const std::optional<at::Tensor>& swa_indices,
    const std::optional<at::Tensor>& swa_lengths) {
  TORCH_CHECK(topk_indices.is_cuda() && topk_indices.scalar_type() == at::kInt, "topk_indices must be device int32");
  TORCH_CHECK(topk_indices.dim() == 2 && topk_indices.stride(1) == 1, "topk_indices must have unit column stride");
  TORCH_CHECK(topk >= 0 && topk <= topk_indices.size(1), "invalid topk");
  TORCH_CHECK(compress_ratio >= 1 && window_size >= 0, "invalid compress_ratio or window_size");
  TORCH_CHECK(window_size <= std::numeric_limits<int32_t>::max() - topk - 127, "combined width is too large");
  const int64_t rows = topk_indices.size(0);
  const int64_t width = ((topk + window_size + 127) / 128) * 128;
  TORCH_CHECK(seq_lens.dim() == 1, "seq_lens must be one-dimensional");
  const int64_t num_reqs = seq_lens.numel();
  check_vector(seq_lens, topk_indices, num_reqs, "seq_lens");
  check_vector(query_start_loc, topk_indices, num_reqs + 1, "query_start_loc");
  check_vector(query_pos, topk_indices, rows, "query_pos");
  check_vector(gather_lens, topk_indices, num_reqs, "gather_lens");
  check_vector(compressed_base, topk_indices, num_reqs, "compressed_base");
  check_vector(swa_base, topk_indices, num_reqs, "swa_base");
  check_vector(out_lens, topk_indices, rows, "out_lens");
  TORCH_CHECK(out_indices.device() == topk_indices.device() && out_indices.scalar_type() == at::kInt,
              "out_indices must be int32 on the same device as topk_indices");
  TORCH_CHECK(out_indices.dim() == 2 && out_indices.size(0) == rows && out_indices.size(1) == width &&
                  out_indices.stride(1) == 1 && (rows <= 1 || out_indices.stride(0) >= width),
              "out_indices has invalid shape or stride");
  TORCH_CHECK(num_reqs > 0 || rows == 0, "nonempty rows require requests");
  TORCH_CHECK(rows <= std::numeric_limits<int32_t>::max(), "too many rows");
  TORCH_CHECK(swa_indices.has_value() == swa_lengths.has_value(),
              "swa_indices and swa_lengths must be provided together");
  const bool explicit_swa = swa_indices.has_value();
  if (explicit_swa) {
    const auto& indices = *swa_indices;
    const auto& lengths = *swa_lengths;
    TORCH_CHECK(indices.device() == topk_indices.device() && indices.scalar_type() == at::kInt,
                "swa_indices must be int32 on the same device as topk_indices");
    TORCH_CHECK(indices.dim() == 2 && indices.size(0) == rows && indices.size(1) == window_size &&
                    indices.stride(1) == 1 && indices.stride(0) >= 0,
                "swa_indices must have shape [rows, window_size] and unit column stride");
    TORCH_CHECK(lengths.device() == topk_indices.device() && lengths.scalar_type() == at::kInt &&
                    lengths.dim() == 1 && lengths.numel() == rows && lengths.stride(0) >= 0,
                "swa_lengths must be int32 [rows] on the same device as topk_indices");
    // The read-side CP views may be strided; no hidden contiguous copy/readback.
    for (const auto& input : {topk_indices, query_start_loc, query_pos, seq_lens,
                              gather_lens, compressed_base, swa_base, indices, lengths}) {
      TORCH_CHECK(!out_indices.is_alias_of(input) && !out_lens.is_alias_of(input),
                  "explicit SWA outputs must not alias inputs");
    }
    TORCH_CHECK(!out_indices.is_alias_of(out_lens), "explicit SWA outputs must not alias");
  }
  if (rows == 0) return;

  const c10::cuda::CUDAGuard device_guard(topk_indices.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (explicit_swa && topk == 0 && window_size <= 128 &&
      at::cuda::getCurrentDeviceProperties()->warpSize == 64) {
    combine_topk_swa_indices_kernel<true, true><<<(rows + 3) / 4, 256, 0, stream>>>(
        topk_indices.data_ptr<int32_t>(), query_start_loc.data_ptr<int32_t>(), query_pos.data_ptr<int32_t>(),
        seq_lens.data_ptr<int32_t>(), gather_lens.data_ptr<int32_t>(), compressed_base.data_ptr<int32_t>(),
        swa_base.data_ptr<int32_t>(), out_indices.data_ptr<int32_t>(), out_lens.data_ptr<int32_t>(),
        topk_indices.stride(0), out_indices.stride(0), num_reqs, window_size, compress_ratio, topk,
        swa_indices->data_ptr<int32_t>(), swa_lengths->data_ptr<int32_t>(),
        swa_indices->stride(0), swa_lengths->stride(0), width, rows);
  } else if (explicit_swa) {
    const int threads = width <= 128 ? 64 : 256;
    combine_topk_swa_indices_kernel<true><<<rows, threads, 0, stream>>>(
        topk_indices.data_ptr<int32_t>(), query_start_loc.data_ptr<int32_t>(), query_pos.data_ptr<int32_t>(),
        seq_lens.data_ptr<int32_t>(), gather_lens.data_ptr<int32_t>(), compressed_base.data_ptr<int32_t>(),
        swa_base.data_ptr<int32_t>(), out_indices.data_ptr<int32_t>(), out_lens.data_ptr<int32_t>(),
        topk_indices.stride(0), out_indices.stride(0), num_reqs, window_size, compress_ratio, topk,
        swa_indices->data_ptr<int32_t>(), swa_lengths->data_ptr<int32_t>(),
        swa_indices->stride(0), swa_lengths->stride(0), width, rows);
  } else {
    combine_topk_swa_indices_kernel<false><<<rows, 256, 0, stream>>>(
        topk_indices.data_ptr<int32_t>(), query_start_loc.data_ptr<int32_t>(), query_pos.data_ptr<int32_t>(),
        seq_lens.data_ptr<int32_t>(), gather_lens.data_ptr<int32_t>(), compressed_base.data_ptr<int32_t>(),
        swa_base.data_ptr<int32_t>(), out_indices.data_ptr<int32_t>(), out_lens.data_ptr<int32_t>(),
        topk_indices.stride(0), out_indices.stride(0), num_reqs, window_size, compress_ratio, topk, nullptr, nullptr, 0, 0, width, rows);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
template<bool Reuse, bool SwaOnly, bool Csa2>
__global__ void interleaved_prefill_indices_kernel(
    const int64_t* selection, const int64_t* positions, const int64_t* request,
    const int64_t* prefix, const bool* valid, const int64_t* floor,
    const int32_t* table, const int32_t* saved, int32_t* output,
    int requests, int columns, int main_base, int swa_base, int scratch_base,
    int cp_rank, int cp_size) {
  constexpr int SparseN = Csa2 ? 512 : 1024;
  constexpr int OutW = SwaOnly ? 128 : (128 + SparseN);
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  int32_t* dest = output + static_cast<int64_t>(row) * OutW;
  const int64_t req = request[row];
  if (lane < 128) {
    const int64_t delta = lane - 127;
    const int64_t p = positions[row] + delta;
    const int64_t address = p >= prefix[row]
        ? scratch_base + static_cast<int64_t>(row) * cp_size + cp_rank + delta
        : swa_base + req * 256 + (p & 255);
    dest[lane] = valid[row] && p >= 0 && p >= floor[row] ? static_cast<int32_t>(address) : -1;
  }
  if constexpr (SwaOnly) return;
  if constexpr (Reuse) {
    for (int i = lane; i < SparseN; i += blockDim.x)
      dest[128 + i] = saved[static_cast<int64_t>(row) * OutW + 128 + i];
  } else if constexpr (Csa2) {
    for (int i = lane; i < 512; i += blockDim.x) {
      const int64_t choice = selection[static_cast<int64_t>(row) * 512 + i];
      int32_t result = -1;
      if (valid[row] && req >= 0 && req < requests && choice >= 0 && choice < columns) {
        const int32_t slot = table[req * columns + choice];
        if (slot >= 0) result = static_cast<int32_t>(static_cast<int64_t>(slot) + main_base);
      }
      dest[128 + i] = result;
    }
  } else {
    for (int i = lane; i < 1024; i += blockDim.x) {
      const int64_t choice = selection[static_cast<int64_t>(row) * 256 + i / 4];
      int32_t result = -1;
      if (valid[row] && req >= 0 && req < requests && choice >= 0 && choice < columns / 4) {
        const int32_t slot = table[req * columns + choice * 4 + (i & 3)];
        if (slot >= 0) result = static_cast<int32_t>(static_cast<int64_t>(slot) + main_base);
      }
      dest[128 + i] = result;
    }
  }
}
}

at::Tensor build_interleaved_prefill_indices(
    const at::Tensor& selection, const at::Tensor& positions, const at::Tensor& request,
    const at::Tensor& prefix, const at::Tensor& valid, const at::Tensor& floor,
    const at::Tensor& table, const std::optional<at::Tensor>& saved,
    int64_t main_base, int64_t swa_base, int64_t scratch_base, int64_t cp_rank, int64_t cp_size) {
  const auto sel_cols = selection.size(1);
  TORCH_CHECK(selection.is_cuda() && selection.scalar_type() == at::kLong &&
      selection.dim() == 2 && (sel_cols == 0 || sel_cols == 256 || sel_cols == 512) && selection.is_contiguous(),
      "expected contiguous int64 selections with 0, 256 or 512 columns");
  const auto rows = selection.size(0);
  for (const auto* v : {&positions, &request, &prefix, &floor, &valid}) {
    TORCH_CHECK(v->device() == selection.device() && v->dim() == 1 &&
        v->numel() == rows && v->is_contiguous() &&
        v->scalar_type() == (v == &valid ? at::kBool : at::kLong), "invalid query metadata");
  }
  constexpr auto imax = std::numeric_limits<int32_t>::max();
  TORCH_CHECK(table.device() == selection.device() && table.scalar_type() == at::kInt &&
      table.dim() == 2 && table.is_contiguous() && table.size(0) <= imax &&
      table.size(1) <= imax && table.size(1) % 4 == 0, "invalid physical token table");
  const bool swa_only = sel_cols == 0;
  const bool csa2 = sel_cols == 512;
  const int64_t out_cols = swa_only ? 128 : (csa2 ? 640 : 1152);
  TORCH_CHECK(rows <= imax / out_cols && cp_size > 0 && cp_size <= imax && cp_rank >= 0 && cp_rank < cp_size &&
      main_base >= 0 && main_base <= imax && swa_base >= 0 && swa_base + table.size(0) * 256 <= imax &&
      scratch_base >= 0 && scratch_base <= imax - rows * cp_size, "invalid physical layout");
  if (saved) {
    TORCH_CHECK(!swa_only, "SWA-only indices have no shared selection");
    TORCH_CHECK(saved->device() == selection.device() && saved->scalar_type() == at::kInt &&
        saved->dim() == 2 && saved->size(0) == rows && saved->size(1) == out_cols &&
        saved->is_contiguous(), "invalid shared selection addresses");
  }
  const c10::cuda::CUDAGuard guard(selection.device());
  auto out = at::empty({rows, out_cols}, table.options());
  if (!rows) return out;
  auto launch = [&](auto reuse, auto swa, auto is_csa2) {
    interleaved_prefill_indices_kernel<decltype(reuse)::value, decltype(swa)::value, decltype(is_csa2)::value>
        <<<rows, swa_only ? 128 : 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        selection.data_ptr<int64_t>(), positions.data_ptr<int64_t>(), request.data_ptr<int64_t>(),
        prefix.data_ptr<int64_t>(), valid.data_ptr<bool>(), floor.data_ptr<int64_t>(), table.data_ptr<int32_t>(),
        saved ? saved->data_ptr<int32_t>() : nullptr, out.data_ptr<int32_t>(),
        table.size(0), table.size(1), main_base, swa_base, scratch_base, cp_rank, cp_size);
  };
  if (swa_only) launch(std::false_type{}, std::true_type{}, std::false_type{});
  else if (csa2) {
    if (saved) launch(std::true_type{}, std::false_type{}, std::true_type{});
    else launch(std::false_type{}, std::false_type{}, std::true_type{});
  } else {
    if (saved) launch(std::true_type{}, std::false_type{}, std::false_type{});
    else launch(std::false_type{}, std::false_type{}, std::false_type{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace native
}  // namespace at

