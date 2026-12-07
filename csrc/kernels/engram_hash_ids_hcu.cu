// Copyright 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/all.h>

#include <optional>
#include <climits>
#include <c10/util/Float8_e4m3fn.h>
#include <c10/util/BFloat16.h>

namespace at {
namespace native {
namespace {

struct IntegerInput {
  const void* data;
  bool wide;

  __device__ __forceinline__ int64_t operator[](int64_t i) const {
    return wide ? static_cast<const int64_t*>(data)[i] : static_cast<const int32_t*>(data)[i];
  }
};

IntegerInput integer_input(const Tensor& x) {
  return {x.data_ptr(), x.scalar_type() == at::kLong};
}

// Eight heads for each of two Engram tables. A lane computes all three
// n-gram hashes, reusing its predecessor IDs and rolling XOR.
// kVerify: fixed-block target-verify layout; request = t / block,
// offset = t % block, row/starts are not read.
template <bool kVerify>
__global__ void engram_hash_ids_hcu_kernel(
    IntegerInput input_ids, IntegerInput positions, IntegerInput history,
    const int64_t* __restrict__ row, const int64_t* __restrict__ starts,
    const int64_t* __restrict__ token_map, const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ primes, const int64_t* __restrict__ offsets,
    int64_t* __restrict__ hashes, int64_t* __restrict__ tokens,
    int64_t num_tokens, int64_t num_real, int64_t pad_id,
    int64_t image_token_id, int64_t mm_pad_shift, int64_t block) {
  const int head = threadIdx.x % 8;
  const int layer = (threadIdx.x / 8) % 2;
  for (int64_t t = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 16;
       t < num_tokens; t += int64_t(gridDim.x) * blockDim.x / 16) {
    const bool live = t < num_real;
    const int64_t request = live ? (kVerify ? t / block : row[t]) : 0;
    const int64_t offset = live ? (kVerify ? t % block : t - starts[request]) : 0;
    const int64_t position = live ? positions[t] : 0;
    bool image_seen = false;
    int64_t rolling = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      int64_t token = 0;
      if (live) {
        token = s <= offset ? input_ids[t - s] : history[request * 3 + 3 + offset - s];
      }
      if (image_token_id >= 0) {
        if (token >= mm_pad_shift) token = image_token_id;
        image_seen |= token == image_token_id;
      }
      if (layer == 0 && head == 0) tokens[t * 4 + s] = token;
      const bool blocked = !live || position < s || image_seen;
      const int64_t compressed = blocked ? pad_id : token_map[token];
      rolling ^= compressed * multipliers[layer * 4 + s];
      if (s > 0) {
        const int column = layer * 24 + (s - 1) * 8 + head;
        hashes[t * 48 + column] = rolling % primes[column] + offsets[column];
      }
    }
  }
}

template <typename Index>
__global__ void gather_owned(const uint8_t* weights, const uint8_t* scales,
    const Index* ids, uint16_t* dst, int n, int columns, int stride,
    int64_t row_lo, int64_t row_hi) {
    constexpr int Lanes = 16;
    constexpr int values = 16;
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = thread / Lanes;
    const int lane = threadIdx.x % Lanes;
    if (row >= n) return;
    const int64_t id = ids[int64_t(row / columns) * stride + row % columns];
    const bool owned = id >= row_lo && id < row_hi;
    const int64_t local = owned ? id - row_lo : 0;
    alignas(16) uint16_t result[values] = {};
    if (owned) {
        const uint8_t exponent = scales[local * 8 + lane * values / 32];
        const float scale = __uint_as_float(uint32_t(exponent) << 23);
        alignas(16) uint8_t packed[values];
        *reinterpret_cast<uint4*>(packed) = *reinterpret_cast<const uint4*>(weights + local * 256 + lane * values);
        #pragma unroll
        for (int j=0;j<values;++j) {
            const float value = static_cast<float>(c10::Float8_e4m3fn(packed[j],c10::Float8_e4m3fn::from_bits()));
            const float scaled = value * scale;
            const unsigned bits = __float_as_uint(scaled);
            result[j] = (bits & 0x7fffffffu) > 0x7f800000u ? 0x7fffu : c10::BFloat16(scaled).x;
        }
    }
    #pragma unroll
    for (int j=0;j<values/8;++j)
        reinterpret_cast<uint4*>(dst + int64_t(row)*256 + lane*values)[j] = reinterpret_cast<const uint4*>(result)[j];
}
}  // namespace
Tensor engram_gather_owned_fp8(const Tensor& ids, int64_t weight_address,
                               int64_t scale_address, int64_t row_lo, int64_t row_hi) {
  TORCH_CHECK(ids.is_cuda() && ids.dim() == 2 && ids.stride(1) == 1 &&
              (ids.scalar_type() == kLong || ids.scalar_type() == kInt),
              "expected 2-D int32 or int64 IDs with contiguous columns");
  TORCH_CHECK(row_lo >= 0 && row_hi >= row_lo && row_hi - row_lo <= INT64_MAX / 256 &&
              weight_address > 0 && weight_address % 16 == 0 && scale_address > 0,
              "invalid registered Engram table");
  TORCH_CHECK(ids.numel() <= INT_MAX / 16 && ids.stride(0) <= INT_MAX &&
              ids.size(1) <= INT_MAX, "lookup exceeds launch dimensions");
  c10::cuda::CUDAGuard guard(ids.device());
  auto out = at::empty({ids.size(0), ids.size(1), 256}, ids.options().dtype(kBFloat16));
  if (!ids.numel()) return out;
  const int blocks = (ids.numel() * 16 + 255) / 256;
  auto launch = [&](auto index) {
    using I = decltype(index);
    gather_owned<I><<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint8_t*>(weight_address), reinterpret_cast<const uint8_t*>(scale_address),
        ids.data_ptr<I>(), reinterpret_cast<uint16_t*>(out.data_ptr<at::BFloat16>()),
        ids.numel(), ids.size(1), ids.stride(0), row_lo, row_hi);
  };
  if (ids.scalar_type() == kLong) launch(int64_t{}); else launch(int32_t{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::vector<Tensor> engram_hash_ids_hcu(
    const Tensor& input_ids, const Tensor& positions, const Tensor& history,
    const std::optional<Tensor>& row, const std::optional<Tensor>& starts,
    const Tensor& token_map, const Tensor& multipliers, const Tensor& primes,
    const Tensor& offsets, int64_t num_real, int64_t pad_id,
    int64_t image_token_id, int64_t mm_pad_shift, int64_t block) {
  TORCH_CHECK(block >= 0, "block must be non-negative");
  const bool verify = block > 0;
  if (!verify) {
    TORCH_CHECK(row.has_value() && starts.has_value(),
                "row and starts are required when block == 0");
  }
  for (const auto* x : {&input_ids, &positions, &history, &token_map,
                        &multipliers, &primes, &offsets}) {
    TORCH_CHECK(x->is_cuda() && x->device() == input_ids.device() &&
                    x->is_contiguous() && !x->is_neg(),
                "Engram inputs must be contiguous tensors on one GPU");
  }
  if (!verify) {
    for (const auto* x : {&row.value(), &starts.value()}) {
      TORCH_CHECK(x->is_cuda() && x->device() == input_ids.device() &&
                      x->is_contiguous() && !x->is_neg(),
                  "Engram inputs must be contiguous tensors on one GPU");
    }
  }
  for (const auto* x : {&input_ids, &positions, &history}) {
    TORCH_CHECK(x->scalar_type() == at::kInt || x->scalar_type() == at::kLong,
                "IDs, positions and history must be int32 or int64");
  }
  for (const auto* x : {&token_map, &multipliers, &primes, &offsets}) {
    TORCH_CHECK(x->scalar_type() == at::kLong, "Engram hash metadata must be int64");
  }
  if (!verify) {
    for (const auto* x : {&row.value(), &starts.value()}) {
      TORCH_CHECK(x->scalar_type() == at::kLong, "Engram hash metadata must be int64");
    }
  }
  TORCH_CHECK(input_ids.dim() == 1 && positions.sizes() == input_ids.sizes(),
              "IDs and positions must be [T]");
  TORCH_CHECK(num_real >= 0 && num_real <= input_ids.numel(),
              "num_real must be within [0, T]");
  TORCH_CHECK(history.dim() == 2 && history.size(1) == 3, "history must be [B,3]");
  if (verify) {
    TORCH_CHECK(input_ids.numel() % block == 0,
                "verify block must divide the token count");
    TORCH_CHECK(history.size(0) == input_ids.numel() / block,
                "verify history must be [T/block,3]");
  } else {
    TORCH_CHECK(row.value().dim() == 1 && row.value().numel() == num_real,
                "row must cover exactly the real token prefix");
    TORCH_CHECK(starts.value().dim() == 1 &&
                    starts.value().numel() == history.size(0) &&
                    (num_real == 0 || starts.value().numel() > 0),
                "starts must be [B]");
  }
  TORCH_CHECK(multipliers.sizes() == at::IntArrayRef({2, 4}) &&
                  primes.sizes() == at::IntArrayRef({2, 3, 8}) &&
                  offsets.sizes() == at::IntArrayRef({2, 24}),
              "Engram HCU hash supports two tables, 4-grams and eight heads");
  TORCH_CHECK(token_map.dim() == 1 && token_map.numel() > 0 && pad_id >= 0 &&
                  image_token_id >= -1 && image_token_id < token_map.numel(),
              "invalid token map or padding/image ID");
  const c10::cuda::CUDAGuard guard(input_ids.device());
  const auto options = input_ids.options().dtype(at::kLong);
  auto hashes = at::empty({input_ids.numel(), 2, 24}, options);
  auto tokens = at::empty({input_ids.numel(), 4}, options);
  if (input_ids.numel() == 0) return {hashes, tokens};
  const int blocks = std::min<int64_t>((input_ids.numel() + 15) / 16, 65535);
  const int64_t* row_ptr = verify ? nullptr : row->data_ptr<int64_t>();
  const int64_t* starts_ptr = verify ? nullptr : starts->data_ptr<int64_t>();
  if (verify) {
    engram_hash_ids_hcu_kernel<true><<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        integer_input(input_ids), integer_input(positions), integer_input(history),
        row_ptr, starts_ptr, token_map.data_ptr<int64_t>(),
        multipliers.data_ptr<int64_t>(), primes.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(),
        hashes.data_ptr<int64_t>(), tokens.data_ptr<int64_t>(), input_ids.numel(), num_real,
        pad_id, image_token_id, mm_pad_shift, block);
  } else {
    engram_hash_ids_hcu_kernel<false><<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        integer_input(input_ids), integer_input(positions), integer_input(history),
        row_ptr, starts_ptr, token_map.data_ptr<int64_t>(),
        multipliers.data_ptr<int64_t>(), primes.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(),
        hashes.data_ptr<int64_t>(), tokens.data_ptr<int64_t>(), input_ids.numel(), num_real,
        pad_id, image_token_id, mm_pad_shift, 0);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {hashes, tokens};
}

namespace {
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
__device__ __forceinline__ float sum_engram_wave(float (&parts)[4]) {
  float value = ((parts[0] + parts[1]) + parts[2]) + parts[3];
#pragma unroll
  for (int delta = 1; delta < 64; delta *= 2) {
    value += __shfl_down(value, delta, 64);
  }
  return __shfl(value, 0, 64);
}

__device__ __forceinline__ float engram_inverse_rms(float (&parts)[4]) {
  const float mean = sum_engram_wave(parts) * (1.f / 4096.f) + 1.e-20f;
  return static_cast<float>(1.0 / ::sqrt(static_cast<double>(mean)));
}

struct EngramWeightView {
  const void* data;
  bool fp32;
  __device__ __forceinline__ float operator[](int column) const {
    return fp32 ? static_cast<const float*>(data)[column]
                : float(static_cast<const c10::BFloat16*>(data)[column]);
  }
};

__global__ void engram_gated_residual_kernel(
    const c10::BFloat16* x, const c10::BFloat16* kv, EngramWeightView qw,
    EngramWeightView kw, EngramWeightView gw, c10::BFloat16* output, int rows) {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
  const int lane = threadIdx.x % 64;
  const int row = blockIdx.x * 4 + threadIdx.x / 64;
  if (row >= rows) return;
  const int head = row % 4;
  x += int64_t(row) * 4096;
  output += int64_t(row) * 4096;
  const auto* keys = kv + int64_t(row / 4) * 20480 + head * 4096;
  const auto* values = kv + int64_t(row / 4) * 20480 + 16384;
  float qsum[4] = {}, ksum[4] = {};
  for (int col = lane * 4; col < 4096; col += 256) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float q = float(x[col + j]), k = float(keys[col + j]);
      qsum[j] += q * q;
      ksum[j] += k * k;
    }
  }
  const float qi = engram_inverse_rms(qsum);
  const float ki = engram_inverse_rms(ksum);
  float partial[4] = {};
  for (int col = lane * 4; col < 4096; col += 256) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = col + j, w = head * 4096 + c;
      const float q = float(x[c]) * qi * qw[w], k = float(keys[c]) * ki * kw[w];
      partial[j] += q * k;
    }
  }
  const float dot = sum_engram_wave(partial) * 0.015625f;
  const float signed_root = copysignf(sqrtf(fabsf(dot) < 1.e-6f ? 1.e-6f : fabsf(dot)), dot);
  const float gate = __fdiv_rn(1.f, 1.f + expf(-signed_root));
  float vsum[4] = {};
  for (int col = lane * 4; col < 4096; col += 256) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float v = float(values[col + j]) * gate;
      vsum[j] += v * v;
    }
  }
  const float vi = engram_inverse_rms(vsum);
  for (int col = lane * 4; col < 4096; col += 256) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = col + j;
      const float v = float(values[c]) * gate;
      const float val = v * vi * gw[head * 4096 + c];
      output[c] = c10::BFloat16((float(x[c]) + v) + __fdiv_rn(val, 1.f + expf(-val)));
    }
  }
}

#endif

__device__ __forceinline__ int engram_owner_column(int64_t key, int total, int column, int& owner) {
  if (key < 0 || key >= total) return -1;
  owner = int(((key + 1) * 8 - 1) / total);
  const int first = (owner == 0 ? 0 : (owner == 7 ? 19 : owner * 3 - 1));
  return column - first;
}

template <class Index>
__global__ void engram_check_columns_kernel(const Index* ids, int n, int total, int32_t* flags) {
  int bad = 0;
  for (int i = int(blockIdx.x) * 1024 + threadIdx.x;
       i < n && i < int(blockIdx.x + 1) * 1024; i += blockDim.x) {
    int owner = 0;
    const int col = engram_owner_column(ids[i], total, i % 24, owner);
    bad |= col < 0 || col >= 5;
  }
  const int result = __syncthreads_or(bad);
  if (threadIdx.x == 0) flags[blockIdx.x] = result;
}

template <class Index>
__global__ void engram_unpack_columns_kernel(const Index* ids, const uint4* packed, uint4* out,
                                              int tokens, int total) {
  const int vec = int(blockIdx.x) * blockDim.x + threadIdx.x;
  const int row = vec / 32;
  if (row >= tokens * 24) return;
  int owner = 0;
  const int col = engram_owner_column(ids[row], total, row % 24, owner);
  uint4 data{};
  if (col >= 0 && col < 5) {
    data = packed[((int64_t(owner) * tokens + row / 24) * 5 + col) * 32 + vec % 32];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      auto& component = reinterpret_cast<uint16_t*>(&data)[j];
      if (component == 0x8000) component = 0;
    }
  }
  out[vec] = data;
}
}

Tensor engram_gated_residual(const Tensor& x, const Tensor& kv, const Tensor& qw,
                             const Tensor& kw, const Tensor& gw) {
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
  TORCH_CHECK(x.is_cuda() && x.dim() == 3 && x.size(1) == 4 && x.size(2) == 4096 &&
              x.is_contiguous() && x.scalar_type() == kBFloat16 && x.size(0) <= INT_MAX / 4,
              "expected contiguous BF16 [tokens,4,4096]");
  TORCH_CHECK(kv.device() == x.device() && kv.scalar_type() == kBFloat16 && kv.is_contiguous() &&
              kv.sizes() == at::IntArrayRef({x.size(0),20480}), "invalid Engram KV layout");
  auto weight = [&](const Tensor& w) {
    TORCH_CHECK(w.device() == x.device() && w.numel() == 16384 && w.is_contiguous() &&
                (w.scalar_type() == kFloat || w.scalar_type() == kBFloat16), "invalid Engram norm weight");
    return EngramWeightView{w.data_ptr(), w.scalar_type() == kFloat};
  };
  const auto q = weight(qw), k = weight(kw), g = weight(gw);
  c10::cuda::CUDAGuard guard(x.device());
  auto out = at::empty_like(x);
  if (!x.numel()) return out;
  TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->warpSize == 64, "requires 64-lane wavefronts");
  engram_gated_residual_kernel<<<x.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<c10::BFloat16>(), kv.data_ptr<c10::BFloat16>(), q, k, g,
      out.data_ptr<c10::BFloat16>(), int(x.size(0) * 4));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
#else
  TORCH_CHECK(false, "Engram gated residual requires HCU");
#endif
}

static void check_engram_columns(const Tensor& ids, int64_t total) {
  TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && ids.dim() == 2 && ids.size(1) == 24 &&
              (ids.scalar_type() == kLong || ids.scalar_type() == kInt) &&
              ids.numel() <= INT_MAX / 32 && total > 0 && total <= INT_MAX, "invalid Engram IDs or table size");
}

Tensor engram_check_columns(const Tensor& ids, int64_t total) {
  check_engram_columns(ids, total);
  c10::cuda::CUDAGuard guard(ids.device());
  const int blocks = (ids.numel() + 1023) / 1024;
  auto flags = at::empty({blocks}, ids.options().dtype(kInt));
  if (!blocks) return flags;
  AT_DISPATCH_INDEX_TYPES(ids.scalar_type(), "engram_check_columns", [&] {
    engram_check_columns_kernel<index_t><<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        ids.data_ptr<index_t>(), ids.numel(), total, flags.data_ptr<int32_t>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return flags;
}

Tensor engram_unpack_columns(const Tensor& ids, const Tensor& received, int64_t total) {
  check_engram_columns(ids, total);
  const int tokens = ids.size(0);
  TORCH_CHECK(received.device() == ids.device() && received.is_contiguous() && received.scalar_type() == kBFloat16 &&
              received.sizes() == at::IntArrayRef({8 * tokens,5,256}) &&
              reinterpret_cast<uintptr_t>(received.data_ptr()) % 16 == 0, "invalid Engram exchange buffer");
  c10::cuda::CUDAGuard guard(ids.device());
  auto out = at::empty({tokens,24,256}, received.options());
  if (!tokens) return out;
  AT_DISPATCH_INDEX_TYPES(ids.scalar_type(), "engram_unpack_columns", [&] {
    engram_unpack_columns_kernel<index_t><<<(ids.numel() * 32 + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        ids.data_ptr<index_t>(), reinterpret_cast<const uint4*>(received.data_ptr()),
        reinterpret_cast<uint4*>(out.data_ptr()), tokens, total);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace native
}  // namespace at
