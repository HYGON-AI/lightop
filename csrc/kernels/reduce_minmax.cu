// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <cstring>
#include <optional>
#include <tuple>

#ifdef USE_ROCM
#include <hipcub/hipcub.hpp>
#endif

namespace at::native {
namespace {
#ifdef USE_ROCM
constexpr int block_size = 128;
constexpr int vector_size = 4;
using Float4 = at::native::memory::aligned_vector<float, vector_size>;

struct ValueIndex {
  float value;
  int index;
};

template <bool Max>
struct SelectExtreme {
  __device__ ValueIndex operator()(ValueIndex a, ValueIndex b) const {
    const bool a_nan = __builtin_isnan(a.value);
    const bool b_nan = __builtin_isnan(b.value);
    if (a_nan != b_nan) return a_nan ? a : b;
    if (a_nan || a.value == b.value) return a.index < b.index ? a : b;
    const bool a_wins = Max ? a.value > b.value : a.value < b.value;
    return a_wins ? a : b;
  }
};

template <bool Max, int Width>
__global__ void reduce_extreme_rows(const float* input, float* values, int64_t* indices) {
  const int row = blockIdx.x;
  const float* row_data = input + static_cast<int64_t>(row) * Width;
  const auto* vectors = reinterpret_cast<const Float4*>(row_data);
  const int lane = threadIdx.x;
  const auto compare = SelectExtreme<Max>{};
  const Float4 initial = vectors[lane];
  ValueIndex extreme{initial.val[0], lane * vector_size};
  #pragma unroll
  for (int j = 1; j < vector_size; ++j) {
    extreme = compare(extreme, {initial.val[j], lane * vector_size + j});
  }
  for (int i = lane + block_size; i < Width / vector_size; i += block_size) {
    const Float4 vector = vectors[i];
    #pragma unroll
    for (int j = 0; j < vector_size; ++j) {
      extreme = compare(extreme, {vector.val[j], i * vector_size + j});
    }
  }

  using Reduce = hipcub::BlockReduce<ValueIndex, block_size>;
  __shared__ typename Reduce::TempStorage storage;
  const ValueIndex result = Reduce(storage).Reduce(extreme, compare);
  if (lane == 0) {
    values[row] = row_data[result.index];
    indices[row] = result.index;
  }
}
#endif
} // namespace

std::tuple<Tensor, Tensor> try_reduce_minmax_gfx936(const Tensor& input, bool max,
    const std::optional<Tensor>& values_out, const std::optional<Tensor>& indices_out) {
#ifdef USE_ROCM
  if (!input.is_cuda() || input.scalar_type() != at::kFloat || input.dim() != 2 ||
      !input.is_contiguous() || input.requires_grad() || input.size(0) != 1024 ||
      input.size(1) != 16384 ||
      reinterpret_cast<uintptr_t>(input.data_ptr()) % alignof(Float4) != 0 ||
      std::strncmp(at::cuda::getDeviceProperties(input.get_device())->gcnArchName,
                   "gfx936", 6) != 0) {
    return {};
  }
  const int64_t rows = input.size(0);
  auto valid_output = [&](const Tensor& output, ScalarType dtype) {
    return output.device() == input.device() && output.scalar_type() == dtype &&
           output.dim() == 1 && output.size(0) == rows && output.is_contiguous() &&
           !output.requires_grad() && (c10::InferenceMode::is_enabled() || !output.is_inference());
  };
  if (static_cast<bool>(values_out) != static_cast<bool>(indices_out) ||
      (values_out && (!valid_output(*values_out, at::kFloat) || !valid_output(*indices_out, at::kLong)))) {
    return {};
  }
  const c10::cuda::CUDAGuard guard(input.device());
  Tensor values = values_out ? *values_out : at::empty({rows}, input.options());
  Tensor indices = indices_out ? *indices_out : at::empty({rows}, input.options().dtype(at::kLong));
  if (values_out) {
    at::assert_no_overlap(values, input);
    at::assert_no_overlap(indices, input);
    at::assert_no_overlap(values, indices);
  }
  const auto* source = input.data_ptr<float>();
  auto* results = values.data_ptr<float>();
  auto* positions = indices.data_ptr<int64_t>();
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (max) {
    reduce_extreme_rows<true, 16384><<<rows, block_size, 0, stream>>>(source, results, positions);
  } else {
    reduce_extreme_rows<false, 16384><<<rows, block_size, 0, stream>>>(source, results, positions);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (values_out) {
    values.unsafeGetTensorImpl()->bump_version();
    indices.unsafeGetTensorImpl()->bump_version();
  }
  return {values, indices};
#else
  return {};
#endif
}
} // namespace at::native
