// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// vLLM/FlashAttention KV-cache writer (`reshape_and_cache_flash`).
//
// Cache layout is the stride-aware NHD view used by the HCU FlashAttention
// backend: key/value are logical [num_blocks, page_size, num_heads,
// head_size] tensors (K and V are two unbind() views of one fused cache), so
// one token's slice of each cache is num_heads*head_size contiguous elements.
// For the packed case the writer is a 16-byte vector copy with an optional
// fused fp8 conversion; anything else falls back to a stride-aware scalar
// writer that keeps the upstream semantics.

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>

#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace at::native {

namespace {

enum class FlashKvDtype { kAuto = 0, kE4M3 = 1, kE5M2 = 2 };

template <typename T, int N>
struct alignas(sizeof(T) * N) FlashVec {
  T val[N];
};

template <typename scalar_t>
__device__ __forceinline__ float flash_to_float(scalar_t in) {
  if constexpr (std::is_same<scalar_t, float>::value ||
                std::is_same<scalar_t, __half>::value) {
    return static_cast<float>(in);
  } else {
    union {
      uint32_t u32;
      float f32;
    } u = {uint32_t(in) << 16};
    return u.f32;
  }
}

// fp8 conversion. gfx938/gfx946 expose a packed hardware convert; elsewhere
// the OCP satfinite bit manipulation matches upstream vLLM.
template <bool is_e4m3>
__device__ __forceinline__ uint8_t flash_float_to_fp8(float v) {
#if defined(__gfx938__) || defined(__gfx946__)
  union {
    int i32;
    uint8_t u8[4];
  } val;
  val.i32 = 0;
  if constexpr (is_e4m3) {
    val.i32 = __builtin_hcu_cvt_pk_fp8_f32(v, v, val.i32, false);
  } else {
    val.i32 = __builtin_hcu_cvt_pk_bf8_f32(v, v, val.i32, false);
  }
  return val.u8[0];
#else
  uint32_t bits;
  memcpy(&bits, &v, sizeof(bits));
  uint8_t result = 0u;
  const uint32_t sign = bits & 0x80000000u;
  bits ^= sign;
  if constexpr (is_e4m3) {
    constexpr uint32_t fp8_finite_max = 0x43E00000u;  // 448
    constexpr uint32_t fp32_inf = 0x7F800000u;
    constexpr uint32_t denorm_mask = 0x46800000u;
    if (bits > fp32_inf) {
      result = 0x7f;
    } else if (bits > fp8_finite_max) {
      result = 0x7e;
    } else if (bits < (121u << 23)) {
      float f;
      memcpy(&f, &bits, sizeof(f));
      f += 0.0078125f;
      memcpy(&bits, &f, sizeof(bits));
      result = static_cast<uint8_t>(bits - denorm_mask);
    } else {
      uint8_t mant_odd = (bits >> 20) & 1;
      bits += (uint32_t(7 - 127) << 23) + 0x7FFFFu + mant_odd;
      result = static_cast<uint8_t>(bits >> 20);
    }
  } else {
    constexpr uint32_t fp32_inf = 0x7F800000u;
    constexpr uint32_t fp8_max = 0x47700000u;  // 57344
    constexpr uint32_t denorm_mask = 0x43000000u;
    if (bits >= fp8_max) {
      result = bits > fp32_inf ? 0x7F : 0x7C;
    } else if (bits < (113u << 23)) {
      float f;
      memcpy(&f, &bits, sizeof(f));
      f += 2.0f;
      memcpy(&bits, &f, sizeof(bits));
      result = static_cast<uint8_t>(bits - denorm_mask);
    } else {
      uint8_t mant_odd = (bits >> 21) & 1;
      bits += (uint32_t(15 - 127) << 23) + 0xFFFFFu + mant_odd;
      result = static_cast<uint8_t>(bits >> 21);
    }
  }
  return static_cast<uint8_t>(result | uint8_t(sign >> 24));
#endif
}

// One token per block, 16-byte accesses. The row and the destination page are
// both contiguous for this layout, so the loop below is a vector copy.
template <typename scalar_t, typename cache_t, FlashKvDtype kv_dt,
          int OUT_BYTES>
__global__ void flash_packed_nhd_kernel(
    const scalar_t* __restrict__ key, const scalar_t* __restrict__ value,
    cache_t* __restrict__ key_cache, cache_t* __restrict__ value_cache,
    const int64_t* __restrict__ slot_mapping, const int64_t block_stride,
    const int64_t page_stride, const int64_t key_stride,
    const int64_t value_stride, const int elements, const int block_size,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int scale_stride, const int head_shift) {
  const int64_t token = blockIdx.x;
  const int64_t slot = slot_mapping[token];
  if (slot < 0) return;

  const int64_t dst_base = (slot / block_size) * block_stride +
                           (slot % block_size) * page_stride;
  const scalar_t* __restrict__ src_k = key + token * key_stride;
  const scalar_t* __restrict__ src_v = value + token * value_stride;

  if constexpr (kv_dt == FlashKvDtype::kAuto) {
    constexpr int kVec = OUT_BYTES / sizeof(scalar_t);
    using V = FlashVec<scalar_t, kVec>;
    for (int e = threadIdx.x * kVec; e < elements; e += blockDim.x * kVec) {
      const V k = *reinterpret_cast<const V*>(src_k + e);
      const V v = *reinterpret_cast<const V*>(src_v + e);
      *reinterpret_cast<V*>(key_cache + dst_base + e) = k;
      *reinterpret_cast<V*>(value_cache + dst_base + e) = v;
    }
  } else {
    constexpr int kVec = OUT_BYTES * 2 / sizeof(scalar_t);
    using V = FlashVec<scalar_t, kVec>;
    constexpr bool is_e4m3 = (kv_dt == FlashKvDtype::kE4M3);
    for (int e = threadIdx.x * kVec; e < elements; e += blockDim.x * kVec) {
      const V k = *reinterpret_cast<const V*>(src_k + e);
      const V v = *reinterpret_cast<const V*>(src_v + e);
      const int head = head_shift >= 0 ? (e >> head_shift) : 0;
      // One reciprocal per vector instead of one division per element.
      const float ik =
          1.0f / k_scale[scale_stride ? head * scale_stride : 0];
      const float iv =
          1.0f / v_scale[scale_stride ? head * scale_stride : 0];
      cache_t ok[OUT_BYTES];
      cache_t ov[OUT_BYTES];
#pragma unroll
      for (int i = 0; i < OUT_BYTES; ++i) {
        ok[i] = flash_float_to_fp8<is_e4m3>(flash_to_float(k.val[i]) * ik);
        ov[i] = flash_float_to_fp8<is_e4m3>(flash_to_float(v.val[i]) * iv);
      }
      // fp8 cache elements are one byte, and e counts input elements.
      *reinterpret_cast<uint4*>(key_cache + dst_base + e) =
          *reinterpret_cast<uint4*>(ok);
      *reinterpret_cast<uint4*>(value_cache + dst_base + e) =
          *reinterpret_cast<uint4*>(ov);
    }
  }
}

// Stride-aware fallback for non-packed caches (HND views, padded pages, ...).
template <typename scalar_t, typename cache_t, FlashKvDtype kv_dt>
__global__ void flash_generic_kernel(
    const scalar_t* __restrict__ key, const scalar_t* __restrict__ value,
    cache_t* __restrict__ key_cache, cache_t* __restrict__ value_cache,
    const int64_t* __restrict__ slot_mapping, const int64_t block_stride,
    const int64_t page_stride, const int64_t head_stride,
    const int64_t key_stride, const int64_t value_stride, const int num_heads,
    const int head_size, const int block_size,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const int scale_stride) {
  const int64_t token = blockIdx.x;
  const int64_t slot = slot_mapping[token];
  if (slot < 0) return;
  const int64_t block_idx = slot / block_size;
  const int64_t page = slot % block_size;
  const int elements = num_heads * head_size;
  for (int e = threadIdx.x; e < elements; e += blockDim.x) {
    const int head = e / head_size;
    const int64_t dst = block_idx * block_stride + page * page_stride +
                        head * head_stride + (e - head * head_size);
    const scalar_t k = key[token * key_stride + e];
    const scalar_t v = value[token * value_stride + e];
    if constexpr (kv_dt == FlashKvDtype::kAuto) {
      key_cache[dst] = k;
      value_cache[dst] = v;
    } else {
      constexpr bool is_e4m3 = (kv_dt == FlashKvDtype::kE4M3);
      const float ik = 1.0f / k_scale[scale_stride ? head * scale_stride : 0];
      const float iv = 1.0f / v_scale[scale_stride ? head * scale_stride : 0];
      key_cache[dst] = static_cast<cache_t>(
          flash_float_to_fp8<is_e4m3>(flash_to_float(k) * ik));
      value_cache[dst] = static_cast<cache_t>(
          flash_float_to_fp8<is_e4m3>(flash_to_float(v) * iv));
    }
  }
}

struct FlashLaunchArgs {
  torch::Tensor& key;
  torch::Tensor& value;
  torch::Tensor& key_cache;
  torch::Tensor& value_cache;
  torch::Tensor& slot_mapping;
  torch::Tensor& k_scale;
  torch::Tensor& v_scale;
  int64_t block_stride;
  int64_t page_stride;
  int64_t head_stride;
  int64_t key_stride;
  int64_t value_stride;
  int num_tokens;
  int num_heads;
  int head_size;
  int block_size;
  int elements;
  int scale_stride;
  int head_shift;
  bool packed;
  cudaStream_t stream;
};

template <typename scalar_t, typename cache_t, FlashKvDtype kv_dt>
void flash_launch(const FlashLaunchArgs& a) {
  constexpr int kOutBytes = 16;
  if (a.packed) {
    constexpr int kVec = (kv_dt == FlashKvDtype::kAuto)
                             ? (kOutBytes / sizeof(scalar_t))
                             : (kOutBytes * 2 / sizeof(scalar_t));
    const int threads = std::min(256, (a.elements + kVec - 1) / kVec);
    flash_packed_nhd_kernel<scalar_t, cache_t, kv_dt, kOutBytes>
        <<<dim3(a.num_tokens), dim3(threads), 0, a.stream>>>(
            reinterpret_cast<const scalar_t*>(a.key.data_ptr()),
            reinterpret_cast<const scalar_t*>(a.value.data_ptr()),
            reinterpret_cast<cache_t*>(a.key_cache.data_ptr()),
            reinterpret_cast<cache_t*>(a.value_cache.data_ptr()),
            a.slot_mapping.data_ptr<int64_t>(), a.block_stride, a.page_stride,
            a.key_stride, a.value_stride, a.elements, a.block_size,
            reinterpret_cast<const float*>(a.k_scale.data_ptr()),
            reinterpret_cast<const float*>(a.v_scale.data_ptr()),
            a.scale_stride, a.head_shift);
  } else {
    const int threads = std::min(256, a.elements);
    flash_generic_kernel<scalar_t, cache_t, kv_dt>
        <<<dim3(a.num_tokens), dim3(threads), 0, a.stream>>>(
            reinterpret_cast<const scalar_t*>(a.key.data_ptr()),
            reinterpret_cast<const scalar_t*>(a.value.data_ptr()),
            reinterpret_cast<cache_t*>(a.key_cache.data_ptr()),
            reinterpret_cast<cache_t*>(a.value_cache.data_ptr()),
            a.slot_mapping.data_ptr<int64_t>(), a.block_stride, a.page_stride,
            a.head_stride, a.key_stride, a.value_stride, a.num_heads,
            a.head_size, a.block_size,
            reinterpret_cast<const float*>(a.k_scale.data_ptr()),
            reinterpret_cast<const float*>(a.v_scale.data_ptr()),
            a.scale_stride);
  }
}

}  // namespace

// Writes the K/V rows of `key`/`value` into the FlashAttention paged cache.
// `key_cache` / `value_cache` are the logical [blocks, page, heads, dim]
// views; pages and head rows may be strided, the packed case is dispatched to
// the vector kernel above.
void reshape_and_cache_flash(torch::Tensor& key, torch::Tensor& value,
                             torch::Tensor& key_cache,
                             torch::Tensor& value_cache,
                             torch::Tensor& slot_mapping,
                             const std::string& kv_cache_dtype,
                             torch::Tensor& k_scale, torch::Tensor& v_scale) {
  TORCH_CHECK(key.dim() == 3 && value.dim() == 3,
              "key/value must be [num_tokens, num_heads, head_size]");
  TORCH_CHECK(key.sizes() == value.sizes(),
              "key and value must have the same shape");
  TORCH_CHECK(key.scalar_type() == value.scalar_type(),
              "key and value must have the same dtype");
  TORCH_CHECK(key_cache.dim() == 4 && value_cache.dim() == 4,
              "cache must be a logical [blocks, pages, heads, dim] view");
  TORCH_CHECK(key_cache.sizes() == value_cache.sizes(),
              "key and value cache must have the same shape");
  TORCH_CHECK(key_cache.scalar_type() == value_cache.scalar_type(),
              "key and value cache must have the same dtype");
  TORCH_CHECK(slot_mapping.is_cuda() &&
                  slot_mapping.scalar_type() == at::ScalarType::Long,
              "slot_mapping must be a contiguous int64 tensor");

  const int num_tokens = slot_mapping.size(0);
  const int num_heads = key.size(1);
  const int head_size = key.size(2);
  const int block_size = key_cache.size(1);
  const int elements = num_heads * head_size;
  if (num_tokens == 0) return;

  const bool rows_packed = key.stride(2) == 1 &&
                           key.stride(1) == head_size &&
                           value.stride(2) == 1 &&
                           value.stride(1) == head_size;
  const bool cache_packed =
      key_cache.stride(3) == 1 && key_cache.stride(2) == head_size &&
      key_cache.stride(1) == elements && value_cache.stride(3) == 1 &&
      value_cache.stride(2) == head_size && value_cache.stride(1) == elements;

  const int64_t key_stride = key.stride(0);
  const int64_t value_stride = value.stride(0);
  FlashLaunchArgs a{key,
                    value,
                    key_cache,
                    value_cache,
                    slot_mapping,
                    k_scale,
                    v_scale,
                    key_cache.stride(0),
                    key_cache.stride(1),
                    key_cache.stride(2),
                    key_stride,
                    value_stride,
                    num_tokens,
                    num_heads,
                    head_size,
                    block_size,
                    elements,
                    k_scale.numel() > 1 ? 1 : 0,
                    (head_size > 0 && (head_size & (head_size - 1)) == 0)
                        ? __builtin_ctz(head_size)
                        : -1,
                    rows_packed && cache_packed && (elements % 16 == 0),
                    at::cuda::getCurrentCUDAStream()};

  const at::OptionalDeviceGuard device_guard(device_of(key));

  if (key.scalar_type() == at::ScalarType::BFloat16) {
    if (kv_cache_dtype == "auto") {
      flash_launch<uint16_t, uint16_t, FlashKvDtype::kAuto>(a);
    } else if (kv_cache_dtype == "fp8" || kv_cache_dtype == "fp8_e4m3") {
      flash_launch<uint16_t, uint8_t, FlashKvDtype::kE4M3>(a);
    } else if (kv_cache_dtype == "fp8_e5m2") {
      flash_launch<uint16_t, uint8_t, FlashKvDtype::kE5M2>(a);
    } else {
      TORCH_CHECK(false, "unsupported kv cache dtype ", kv_cache_dtype);
    }
  } else if (key.scalar_type() == at::ScalarType::Half) {
    if (kv_cache_dtype == "auto") {
      flash_launch<__half, __half, FlashKvDtype::kAuto>(a);
    } else if (kv_cache_dtype == "fp8" || kv_cache_dtype == "fp8_e4m3") {
      flash_launch<__half, uint8_t, FlashKvDtype::kE4M3>(a);
    } else if (kv_cache_dtype == "fp8_e5m2") {
      flash_launch<__half, uint8_t, FlashKvDtype::kE5M2>(a);
    } else {
      TORCH_CHECK(false, "unsupported kv cache dtype ", kv_cache_dtype);
    }
  } else if (key.scalar_type() == at::ScalarType::Float) {
    if (kv_cache_dtype == "auto") {
      flash_launch<float, float, FlashKvDtype::kAuto>(a);
    } else if (kv_cache_dtype == "fp8" || kv_cache_dtype == "fp8_e4m3") {
      flash_launch<float, uint8_t, FlashKvDtype::kE4M3>(a);
    } else if (kv_cache_dtype == "fp8_e5m2") {
      flash_launch<float, uint8_t, FlashKvDtype::kE5M2>(a);
    } else {
      TORCH_CHECK(false, "unsupported kv cache dtype ", kv_cache_dtype);
    }
  } else {
    TORCH_CHECK(false, "unsupported input type of kv cache");
  }
}

}  // namespace at::native
