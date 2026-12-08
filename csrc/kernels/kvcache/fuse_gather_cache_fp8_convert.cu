// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <torch/all.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <limits>
#include <vector>

#ifndef USE_ROCM
#define USE_ROCM 
#endif

#ifdef USE_ROCM
#include <hip/hip_fp8.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
typedef __hip_bfloat16 __nv_bfloat16;
#endif

#define CEIL_DIV(x, y) (((x) + (y) - 1) / (y))

enum class Fp8KVCacheDataType {
  kAuto,
  kFp8E4M3,
  kFp8E5M2
};

template <typename T, int N> 
struct alignas(sizeof(T) * N) Vector {
  T val[N];
};

#ifndef HIP_FP8_TYPE_OCP
#define HIP_FP8_TYPE_OCP 0
#endif

#if HIP_FP8_TYPE_OCP
using fp8_e4m3_type = __hip_fp8_e4m3;
using fp8_e5m2_type = __hip_fp8_e5m2;
#else
using fp8_e4m3_type = __hip_fp8_e4m3_fnuz;
using fp8_e5m2_type = __hip_fp8_e5m2_fnuz;
#endif

namespace at {
namespace native {

template <typename Tout, typename Tin, Fp8KVCacheDataType kv_dt>
__device__ __forceinline__ Tout scaled_convert_fp8(Tin a, float scale) {
    if constexpr (kv_dt == Fp8KVCacheDataType::kAuto) {
        return static_cast<Tout>(a);
    } else {
        float f_val = 0.0f;
        if constexpr (kv_dt == Fp8KVCacheDataType::kFp8E4M3) {
            fp8_e4m3_type f8;
            f8.__x = static_cast<uint8_t>(a);
            f_val = static_cast<float>(f8);
        } else if constexpr (kv_dt == Fp8KVCacheDataType::kFp8E5M2) {
            fp8_e5m2_type f8;
            f8.__x = static_cast<uint8_t>(a);
            f_val = static_cast<float>(f8);
        }

        f_val *= scale;

        if constexpr (std::is_same_v<Tout, float>) {
            return f_val;
        } else if constexpr (std::is_same_v<Tout, uint16_t>) {
            __half h = __float2half(f_val);
            return reinterpret_cast<const uint16_t&>(h);
        } else if constexpr (std::is_same_v<Tout, __nv_bfloat16>) {
            return __float2bfloat16(f_val);
        } else {
            return static_cast<Tout>(f_val);
        }
    }
}

template <typename Tout, typename Tin, Fp8KVCacheDataType kv_dt>
__global__ void gather_convert_fp8_kernel(
    const Tin* __restrict__ src_cache,        // [NUM_BLOCKS, BLOCK_SIZE, ENTRIES...]
    Tout* __restrict__ dst,                   // [TOT_TOKENS, ENTRIES...]
    const int32_t* __restrict__ block_table,  // [BATCH, BLOCK_INDICES]
    const int32_t* __restrict__ cu_seq_lens,  // [BATCH+1]
    const int32_t block_size, const int32_t entry_size,
    const int64_t block_table_stride, const int64_t cache_block_stride,
    const int64_t cache_entry_stride, const int64_t dst_entry_stride,
    const float scale,
    const int32_t* __restrict__ seq_starts) {

 
  const int bid = blockIdx.y;
  const int seq_start = cu_seq_lens[bid];
  const int seq_end = cu_seq_lens[bid + 1];
  const int seq_len = seq_end - seq_start;


  if (seq_len == 0) return;


  constexpr int MAX_VEC_BYTES = 16;
  constexpr int ELEM_SIZE = sizeof(Tout) > sizeof(Tin) ? sizeof(Tout) : sizeof(Tin);
  constexpr int VEC_ELEMS = MAX_VEC_BYTES / ELEM_SIZE;
  using DstVec = Vector<Tout, VEC_ELEMS>;
  using SrcVec = Vector<Tin, VEC_ELEMS>;

  const int total_chunks_per_token = CEIL_DIV(entry_size, VEC_ELEMS);
  
 
  const int total_work = seq_len * total_chunks_per_token;


  const int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
  

  if (global_idx >= total_work) return;


  const int token_idx_in_seq = global_idx / total_chunks_per_token;
  const int chunk_idx = global_idx % total_chunks_per_token;


  const int global_token_idx = seq_start + token_idx_in_seq;
  const int pid = token_idx_in_seq / block_size;
  const int eid = token_idx_in_seq % block_size;

  int offset = 0;
  if (seq_starts != nullptr) {
      offset = seq_starts[bid] / block_size;
  }
  const int block_id = block_table[bid * block_table_stride + offset + pid];


  const int elem_start = chunk_idx * VEC_ELEMS;
  const int valid_elems = entry_size - elem_start;


  const Tin* src_ptr = src_cache + block_id * cache_block_stride + eid * cache_entry_stride + elem_start;
  Tout* dst_ptr = dst + global_token_idx * dst_entry_stride + elem_start;

  if (valid_elems >= VEC_ELEMS) {
      SrcVec src_vec = *reinterpret_cast<const SrcVec*>(src_ptr);
      DstVec dst_vec;
      
      #pragma unroll
      for (int i = 0; i < VEC_ELEMS; ++i) {
          dst_vec.val[i] = scaled_convert_fp8<Tout, Tin, kv_dt>(src_vec.val[i], scale);
      }
      
      *reinterpret_cast<DstVec*>(dst_ptr) = dst_vec;
  } else {
      for (int i = 0; i < valid_elems; ++i) {
          dst_ptr[i] = scaled_convert_fp8<Tout, Tin, kv_dt>(src_ptr[i], scale);
      }
  }
}


#define CALL_GATHER_CONVERT_FP8_OPT(Tout, Tin, KV_DTYPE)                                \
  gather_convert_fp8_kernel<Tout, Tin, KV_DTYPE><<<grid, block, 0, stream>>>( \
      reinterpret_cast<const Tin*>(src_cache.data_ptr()),                               \
      reinterpret_cast<Tout*>(dst.data_ptr()),                                          \
      block_table.data_ptr<int32_t>(), cu_seq_lens.data_ptr<int32_t>(),             \
      block_size, entry_size, block_table_stride, cache_block_stride,               \
      cache_entry_stride, dst_entry_stride, scale, seq_starts_ptr);

void gather_convert_fp8_cache(
    torch::Tensor const& src_cache,    
    torch::Tensor const& dst,          
    torch::Tensor const& block_table,  
    torch::Tensor const& cu_seq_lens,  
    int64_t batch_size,
    double scale,                      
    const std::string& kv_cache_dtype, 
    std::optional<torch::Tensor> seq_starts = std::nullopt) {
    
  at::cuda::OptionalCUDAGuard device_guard(src_cache.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  int32_t block_size = src_cache.size(1);
  int32_t entry_size = src_cache.flatten(2, -1).size(2);

  int64_t block_table_stride = block_table.stride(0);
  int64_t cache_block_stride = src_cache.stride(0);
  int64_t cache_entry_stride = src_cache.stride(1);
  int64_t dst_entry_stride = dst.stride(0);

  int max_elem_size = std::max((int)dst.element_size(), (int)src_cache.element_size());
  int vec_elems = 16 / max_elem_size;
  int total_chunks_per_token = CEIL_DIV(entry_size, vec_elems);

  int max_seq_len = block_table.size(1) * block_size;
  int total_work_per_batch = max_seq_len * total_chunks_per_token;

  dim3 block(64);
  dim3 grid(CEIL_DIV(total_work_per_batch, block.x), batch_size);

  const int32_t* seq_starts_ptr =
      seq_starts.has_value() ? seq_starts.value().data_ptr<int32_t>() : nullptr;

  if (kv_cache_dtype == "auto") {
    if (dst.dtype() == at::ScalarType::Float) {
      CALL_GATHER_CONVERT_FP8_OPT(float, float, Fp8KVCacheDataType::kAuto);
    } else if (dst.dtype() == at::ScalarType::Half) {
      CALL_GATHER_CONVERT_FP8_OPT(uint16_t, uint16_t, Fp8KVCacheDataType::kAuto);
    } else if (dst.dtype() == at::ScalarType::BFloat16) {
      CALL_GATHER_CONVERT_FP8_OPT(__nv_bfloat16, __nv_bfloat16, Fp8KVCacheDataType::kAuto);
    }
  } else if (kv_cache_dtype == "fp8" || kv_cache_dtype == "fp8_e4m3") {
    if (dst.dtype() == at::ScalarType::Float) {
      CALL_GATHER_CONVERT_FP8_OPT(float, uint8_t, Fp8KVCacheDataType::kFp8E4M3);
    } else if (dst.dtype() == at::ScalarType::Half) {
      CALL_GATHER_CONVERT_FP8_OPT(uint16_t, uint8_t, Fp8KVCacheDataType::kFp8E4M3);
    } else if (dst.dtype() == at::ScalarType::BFloat16) {
      CALL_GATHER_CONVERT_FP8_OPT(__nv_bfloat16, uint8_t, Fp8KVCacheDataType::kFp8E4M3);
    }
  } else if (kv_cache_dtype == "fp8_e5m2") {
    if (dst.dtype() == at::ScalarType::Float) {
      CALL_GATHER_CONVERT_FP8_OPT(float, uint8_t, Fp8KVCacheDataType::kFp8E5M2);
    } else if (dst.dtype() == at::ScalarType::Half) {
      CALL_GATHER_CONVERT_FP8_OPT(uint16_t, uint8_t, Fp8KVCacheDataType::kFp8E5M2);
    } else if (dst.dtype() == at::ScalarType::BFloat16) {
      CALL_GATHER_CONVERT_FP8_OPT(__nv_bfloat16, uint8_t, Fp8KVCacheDataType::kFp8E5M2);
    }
  } else {
    TORCH_CHECK(false, "Unsupported kv_cache_dtype for fused gather_convert: ", kv_cache_dtype);
  }
}
__global__ void cp_gather_and_upconvert_fp8_kv_cache_opt(
    const uint8_t* __restrict__ src_cache,         // [NUM_BLOCKS, BLOCK_SIZE, 656]
    __nv_bfloat16* __restrict__ dst,               // [TOT_TOKENS, 576]
    const int32_t* __restrict__ block_table,       // [BATCH, BLOCK_INDICES]
    const int32_t* __restrict__ seq_lens,          // [BATCH]
    const int32_t* __restrict__ workspace_starts,  // [BATCH]
    const int32_t block_size, const int32_t head_dim,
    const int64_t block_table_stride, const int64_t cache_block_stride,
    const int64_t cache_entry_stride, const int64_t dst_entry_stride,
    const int32_t num_splits) 
{
    const int64_t bid = blockIdx.x; // Batch ID
    
    const int32_t task_type = blockIdx.y / num_splits; // 0: FP8 Dequant, 1: RoPE Copy
    const int32_t split = blockIdx.y % num_splits;
    
    const int32_t seq_start = workspace_starts[bid];
    const int32_t seq_len = seq_lens[bid];
    const int32_t tot_slots = seq_len;
    const int32_t split_slots = CEIL_DIV(tot_slots, num_splits);

    const int32_t split_start = split * split_slots;
    const int32_t split_end = std::min((split + 1) * split_slots, tot_slots);

    if (split_start >= tot_slots) return;

    const int32_t batch_offset = bid * block_table_stride;
    const int32_t* batch_block_table = block_table + batch_offset;

    const int tid = threadIdx.x;

    if (task_type == 0) {
        const int threads_per_token = 32;
        const int tokens_per_iter = blockDim.x / threads_per_token;
        const int local_token_id = tid / threads_per_token;
        const int lane_id = tid % threads_per_token;

        for (int pid_base = split_start; pid_base < split_end; pid_base += tokens_per_iter) {
            int pid = pid_base + local_token_id;
            
            if (pid < split_end) {
                int offset_div = pid / block_size;
                int offset_mod = pid % block_size;

                auto block_id = batch_block_table[offset_div];
                const uint8_t* token_ptr = src_cache + block_id * cache_block_stride + offset_mod * cache_entry_stride;
                __nv_bfloat16* dst_ptr = dst + (seq_start + pid) * dst_entry_stride;

                const uint8_t* no_pe_ptr = token_ptr;
                const float* scales_ptr = reinterpret_cast<const float*>(token_ptr + 512);
                
                const int tile = lane_id / 8;
                const float scale = scales_ptr[tile];

                using FP8Vec = Vector<uint8_t, 16>;
                const FP8Vec* src_vec_ptr = reinterpret_cast<const FP8Vec*>(no_pe_ptr) + lane_id;
                FP8Vec src_vec = *src_vec_ptr;

                using BF16Vec = Vector<__nv_bfloat16, 16>;
                BF16Vec dst_vec;
                
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    dst_vec.val[i] = scaled_convert_fp8<__nv_bfloat16, uint8_t, Fp8KVCacheDataType::kFp8E4M3>(src_vec.val[i], scale);
                }

                BF16Vec* dst_vec_ptr = reinterpret_cast<BF16Vec*>(dst_ptr) + lane_id;
                *dst_vec_ptr = dst_vec;
            }
        }
    } else {
        const int threads_per_token = 8;
        const int tokens_per_iter = blockDim.x / threads_per_token;
        const int local_token_id = tid / threads_per_token;
        const int lane_id = tid % threads_per_token;

        for (int pid_base = split_start; pid_base < split_end; pid_base += tokens_per_iter) {
            int pid = pid_base + local_token_id;
            
            if (pid < split_end) {
                int offset_div = pid / block_size;
                int offset_mod = pid % block_size;

                auto block_id = batch_block_table[offset_div];
                const uint8_t* token_ptr = src_cache + block_id * cache_block_stride + offset_mod * cache_entry_stride;
                __nv_bfloat16* dst_ptr = dst + (seq_start + pid) * dst_entry_stride;

                const __nv_bfloat16* rope_ptr = reinterpret_cast<const __nv_bfloat16*>(token_ptr + 512 + 16);

                using RoPEVec = Vector<__nv_bfloat16, 8>;
                const RoPEVec* src_rope_vec = reinterpret_cast<const RoPEVec*>(rope_ptr) + lane_id;
                RoPEVec* dst_rope_vec = reinterpret_cast<RoPEVec*>(dst_ptr + 512) + lane_id;
                
                *dst_rope_vec = *src_rope_vec;
            }
        }
    }
}
void cp_gather_and_upconvert_fp8_kv_cache(
    torch::Tensor const& src_cache,         // [NUM_BLOCKS, BLOCK_SIZE, 656]
    torch::Tensor const& dst,               // [TOT_TOKENS, 576]
    torch::Tensor const& block_table,       // [BATCH, BLOCK_INDICES]
    torch::Tensor const& seq_lens,          // [BATCH]
    torch::Tensor const& workspace_starts,  // [BATCH]
    int64_t batch_size) 
{
    at::cuda::OptionalCUDAGuard device_guard(src_cache.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int32_t block_size = src_cache.size(1);
    int32_t head_dim = dst.size(1);

    TORCH_CHECK(block_table.dtype() == torch::kInt32, "block_table must be int32");
    TORCH_CHECK(seq_lens.dtype() == torch::kInt32, "seq_lens must be int32");
    TORCH_CHECK(workspace_starts.dtype() == torch::kInt32, "workspace_starts must be int32");

    TORCH_CHECK(src_cache.device() == dst.device(), "src_cache and dst must be on the same device");
    TORCH_CHECK(src_cache.device() == block_table.device(), "src_cache and block_table must be on the same device");
    
    TORCH_CHECK(src_cache.dtype() == torch::kUInt8, "src_cache must be uint8");
    TORCH_CHECK(dst.dtype() == torch::kBFloat16, "dst must be bfloat16");
    TORCH_CHECK(head_dim == 576, "head_dim must be 576 for MLA");

    int64_t block_table_stride = block_table.stride(0);
    int64_t cache_block_stride = src_cache.stride(0);
    int64_t cache_entry_stride = src_cache.stride(1);
    int64_t dst_entry_stride = dst.stride(0);

    constexpr int THREADS_PER_BLOCK = 1024;

   
    int32_t num_splits;
    if (batch_size > 128) {
        num_splits = 2;
    } else if (batch_size > 64) {
        num_splits = 4;
    } else {
        num_splits = 16;
    }

    dim3 grid(batch_size, num_splits * 2); 
    
    dim3 block(THREADS_PER_BLOCK);

    cp_gather_and_upconvert_fp8_kv_cache_opt<<<grid, block, 0, stream>>>(
        src_cache.data_ptr<uint8_t>(),
        reinterpret_cast<__nv_bfloat16*>(dst.data_ptr()),
        block_table.data_ptr<int32_t>(), 
        seq_lens.data_ptr<int32_t>(),
        workspace_starts.data_ptr<int32_t>(), 
        block_size, head_dim,
        block_table_stride, cache_block_stride, cache_entry_stride,
        dst_entry_stride,
        num_splits  
    );
}

__device__ __forceinline__ uint32_t
scaled_convert_e4m3fn_pair_to_bf16_bits_fast(
    uint8_t first,
    uint8_t second,
    float scale);

__device__ __forceinline__ uint32_t
scaled_convert_e4m3fn_pair_to_bf16_bits_triton(uint8_t first, uint8_t second, float scale);

// Paged prefill counterpart of cp_gather_and_upconvert_fp8_kv_cache_opt.
// It is a drop-in replacement for dequantize_k_cache_paged for packed MLA
// FP8 cache rows: gather by the flattened page table, dequantize the 512
// no-PE values, and optionally copy the 64 BF16 RoPE values unchanged.
template <int kPhysicalTokenStride,
          int kHeadDim,
          int kRopeDim,
          int kThreadsPerItem>
__global__ void prefill_gather_and_upconvert_fp8_kv_cache_kernel(
    const uint8_t* __restrict__ src_cache,
    const int32_t* __restrict__ page_table_flat,
    __nv_bfloat16* __restrict__ kv_dst,
    int64_t num_physical_tokens,
    int64_t num_kv_tokens) {
    const int kItemsPerBlock = blockDim.x / kThreadsPerItem;
    constexpr int kNopeDim = 512;
    constexpr int kScaleBytes = 16;
    constexpr int kNopeVecElems = 16;
    constexpr int kNopeChunks = kNopeDim / kNopeVecElems;
    constexpr int kChunksPerThread = kNopeChunks / kThreadsPerItem;
    constexpr int kRopeVecElems = 8;
    static_assert(kHeadDim == kNopeDim + kRopeDim);
    static_assert(kPhysicalTokenStride ==
                  kNopeDim + kScaleBytes + kRopeDim * 2);
    static_assert(kNopeChunks % kThreadsPerItem == 0);
    static_assert(kRopeDim % kRopeVecElems == 0);

    const int local_item = threadIdx.x / kThreadsPerItem;
    const int lane_id = threadIdx.x % kThreadsPerItem;
    const int64_t item_id =
        static_cast<int64_t>(blockIdx.x) * kItemsPerBlock + local_item;
    if (item_id >= num_kv_tokens) {
        return;
    }

    const int64_t physical_token_id =
        static_cast<int64_t>(page_table_flat[item_id]);
    __nv_bfloat16* dst_ptr = kv_dst + item_id * kHeadDim;
    using PackedBF16Vec = Vector<uint32_t, kNopeVecElems / 2>;

    if (physical_token_id >= 0 &&
        physical_token_id < num_physical_tokens) {
        const uint8_t* token_ptr =
            src_cache + physical_token_id * kPhysicalTokenStride;
        const float* scales_ptr =
            reinterpret_cast<const float*>(token_ptr + kNopeDim);
        using FP8Vec16 = Vector<uint8_t, kNopeVecElems>;
#pragma unroll
        for (int chunk_iter = 0; chunk_iter < kChunksPerThread;
             ++chunk_iter) {
            const int chunk = lane_id + chunk_iter * kThreadsPerItem;
            const float scale = scales_ptr[chunk / 8];
            const FP8Vec16 src_vec =
                *(reinterpret_cast<const FP8Vec16*>(token_ptr) + chunk);
            PackedBF16Vec nope_dst;
#pragma unroll
            for (int i = 0; i < kNopeVecElems / 2; ++i) {
                nope_dst.val[i] =
                    scaled_convert_e4m3fn_pair_to_bf16_bits_triton(
                        src_vec.val[2 * i],
                        src_vec.val[2 * i + 1],
                        scale);
            }
            *(reinterpret_cast<PackedBF16Vec*>(dst_ptr) + chunk) = nope_dst;
        }

        if constexpr (kRopeDim > 0) {
            if (lane_id < kRopeDim / kRopeVecElems) {
                using BF16Vec8 = Vector<__nv_bfloat16, kRopeVecElems>;
                const __nv_bfloat16* rope_ptr =
                    reinterpret_cast<const __nv_bfloat16*>(
                        token_ptr + kNopeDim + kScaleBytes);
                const BF16Vec8 rope_vec =
                    *(reinterpret_cast<const BF16Vec8*>(rope_ptr) + lane_id);
                *(reinterpret_cast<BF16Vec8*>(dst_ptr + kNopeDim) + lane_id) =
                    rope_vec;
            }
        }
    } else {
        PackedBF16Vec zero_nope;
#pragma unroll
        for (int i = 0; i < kNopeVecElems / 2; ++i) {
            zero_nope.val[i] = 0;
        }
#pragma unroll
        for (int chunk_iter = 0; chunk_iter < kChunksPerThread;
             ++chunk_iter) {
            const int chunk = lane_id + chunk_iter * kThreadsPerItem;
            *(reinterpret_cast<PackedBF16Vec*>(dst_ptr) + chunk) = zero_nope;
        }

        if constexpr (kRopeDim > 0) {
            if (lane_id < kRopeDim / kRopeVecElems) {
                using BF16Vec8 = Vector<__nv_bfloat16, kRopeVecElems>;
                BF16Vec8 zero_vec;
#pragma unroll
                for (int i = 0; i < kRopeVecElems; ++i) {
                    zero_vec.val[i] = __float2bfloat16(0.0f);
                }
                *(reinterpret_cast<BF16Vec8*>(dst_ptr + kNopeDim) + lane_id) =
                    zero_vec;
            }
        }
    }
}

void prefill_gather_and_upconvert_fp8_kv_cache(
    torch::Tensor const& src_cache,
    torch::Tensor const& page_table_flat,
    torch::Tensor const& kv_dst) {
    constexpr int64_t kPhysicalTokenStrideWithRope = 656;
    constexpr int64_t kPhysicalTokenStrideNoRope = 528;
    constexpr int64_t kHeadDimWithRope = 576;
    constexpr int64_t kHeadDimNoRope = 512;
    constexpr int kThreadsPerItemWithRope = 32;
    constexpr int kThreadsPerItemNoRope = 8;

    TORCH_CHECK(src_cache.is_cuda(), "src_cache must be on a GPU");
    TORCH_CHECK(page_table_flat.is_cuda(),
                "page_table_flat must be on a GPU");
    TORCH_CHECK(kv_dst.is_cuda(), "kv_dst must be on a GPU");
    TORCH_CHECK(src_cache.device() == page_table_flat.device() &&
                    src_cache.device() == kv_dst.device(),
                "all inputs and outputs must be on the same device");
    TORCH_CHECK(src_cache.element_size() == 1,
                "src_cache must have one-byte FP8/uint8 elements");
    TORCH_CHECK(src_cache.is_contiguous(), "src_cache must be contiguous");
    TORCH_CHECK(src_cache.dim() > 1,
                "1D src_cache is not supported; pass src_cache with shape "
                "[*, 1, 656] or [*, 1, 528]");
    TORCH_CHECK(src_cache.dim() == 3 || src_cache.dim() == 4,
                "src_cache must have shape [*, 1, 656] or [*, 1, 528]");
    const int64_t physical_token_stride = src_cache.size(-1);
    TORCH_CHECK(
        src_cache.size(-2) == 1 &&
            (physical_token_stride == kPhysicalTokenStrideWithRope ||
             physical_token_stride == kPhysicalTokenStrideNoRope),
        "src_cache must have shape [*, 1, 656] or [*, 1, 528]");
    TORCH_CHECK(page_table_flat.dim() == 1 &&
                    page_table_flat.scalar_type() == at::ScalarType::Int &&
                    page_table_flat.is_contiguous(),
                "page_table_flat must be contiguous int32 [num_kv_tokens]");

    const int64_t num_kv_tokens = page_table_flat.numel();
    const int64_t head_dim = kv_dst.dim() == 3 ? kv_dst.size(2) : -1;
    TORCH_CHECK(
        kv_dst.scalar_type() == at::ScalarType::BFloat16 &&
            kv_dst.is_contiguous() && kv_dst.dim() == 3 &&
            kv_dst.size(0) == num_kv_tokens && kv_dst.size(1) == 1 &&
            ((physical_token_stride == kPhysicalTokenStrideWithRope &&
              head_dim == kHeadDimWithRope) ||
             (physical_token_stride == kPhysicalTokenStrideNoRope &&
              head_dim == kHeadDimNoRope)),
        "kv_dst must be contiguous BF16 [num_kv_tokens, 1, 576] for "
        "[*, 1, 656] src_cache, or [num_kv_tokens, 1, 512] for "
        "[*, 1, 528] src_cache");

    const uint32_t block_size =
        physical_token_stride == kPhysicalTokenStrideWithRope ? 1024 : 512;
    const int64_t items_per_block =
        physical_token_stride == kPhysicalTokenStrideWithRope
        ? block_size / kThreadsPerItemWithRope
        : block_size / kThreadsPerItemNoRope;
    const int64_t block_count = CEIL_DIV(num_kv_tokens, items_per_block);
    if (block_count == 0) {
        return;
    }

    at::cuda::OptionalCUDAGuard device_guard(src_cache.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<uint32_t>(block_count));
    const dim3 block(block_size);
    if (physical_token_stride == kPhysicalTokenStrideWithRope) {
        prefill_gather_and_upconvert_fp8_kv_cache_kernel<
            kPhysicalTokenStrideWithRope,
            kHeadDimWithRope,
            kHeadDimWithRope - kHeadDimNoRope,
            kThreadsPerItemWithRope>
            <<<grid, block, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(src_cache.data_ptr()),
                page_table_flat.data_ptr<int32_t>(),
                reinterpret_cast<__nv_bfloat16*>(kv_dst.data_ptr()),
                src_cache.numel() / physical_token_stride,
                num_kv_tokens);
    } else {
        prefill_gather_and_upconvert_fp8_kv_cache_kernel<
            kPhysicalTokenStrideNoRope,
            kHeadDimNoRope,
            0,
            kThreadsPerItemNoRope>
            <<<grid, block, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(src_cache.data_ptr()),
                page_table_flat.data_ptr<int32_t>(),
                reinterpret_cast<__nv_bfloat16*>(kv_dst.data_ptr()),
                src_cache.numel() / physical_token_stride,
                num_kv_tokens);
    }
}

__device__ __forceinline__ int64_t decode_wave_broadcast_i64(
    int64_t value,
    int src_lane,
    int width) {
    union {
        int64_t value;
        int32_t parts[2];
    } data;
    data.value = value;
    data.parts[0] = __shfl(data.parts[0], src_lane, width);
    data.parts[1] = __shfl(data.parts[1], src_lane, width);
    return data.value;
}
// gfx936 does not expose a native scalar OCP E4M3FN-to-float conversion.
// Preserve every finite value and the canonical NaN exactly in FP32 bits.
__device__ __constant__ uint32_t kE4M3FnMagnitudeFloatBits[128] = {
    0x00000000,0x3b000000,0x3b800000,0x3bc00000,0x3c000000,0x3c200000,0x3c400000,0x3c600000,
    0x3c800000,0x3c900000,0x3ca00000,0x3cb00000,0x3cc00000,0x3cd00000,0x3ce00000,0x3cf00000,
    0x3d000000,0x3d100000,0x3d200000,0x3d300000,0x3d400000,0x3d500000,0x3d600000,0x3d700000,
    0x3d800000,0x3d900000,0x3da00000,0x3db00000,0x3dc00000,0x3dd00000,0x3de00000,0x3df00000,
    0x3e000000,0x3e100000,0x3e200000,0x3e300000,0x3e400000,0x3e500000,0x3e600000,0x3e700000,
    0x3e800000,0x3e900000,0x3ea00000,0x3eb00000,0x3ec00000,0x3ed00000,0x3ee00000,0x3ef00000,
    0x3f000000,0x3f100000,0x3f200000,0x3f300000,0x3f400000,0x3f500000,0x3f600000,0x3f700000,
    0x3f800000,0x3f900000,0x3fa00000,0x3fb00000,0x3fc00000,0x3fd00000,0x3fe00000,0x3ff00000,
    0x40000000,0x40100000,0x40200000,0x40300000,0x40400000,0x40500000,0x40600000,0x40700000,
    0x40800000,0x40900000,0x40a00000,0x40b00000,0x40c00000,0x40d00000,0x40e00000,0x40f00000,
    0x41000000,0x41100000,0x41200000,0x41300000,0x41400000,0x41500000,0x41600000,0x41700000,
    0x41800000,0x41900000,0x41a00000,0x41b00000,0x41c00000,0x41d00000,0x41e00000,0x41f00000,
    0x42000000,0x42100000,0x42200000,0x42300000,0x42400000,0x42500000,0x42600000,0x42700000,
    0x42800000,0x42900000,0x42a00000,0x42b00000,0x42c00000,0x42d00000,0x42e00000,0x42f00000,
    0x43000000,0x43100000,0x43200000,0x43300000,0x43400000,0x43500000,0x43600000,0x43700000,
    0x43800000,0x43900000,0x43a00000,0x43b00000,0x43c00000,0x43d00000,0x43e00000,0x7fc00000
};

__device__ __forceinline__ float decode_finite_e4m3fn_to_float_fast(
    uint8_t value) {
    const uint32_t sign = static_cast<uint32_t>(value & 0x80u) << 24;
    const uint32_t magnitude = static_cast<uint32_t>(value & 0x7fu);

    union {
        uint32_t bits;
        float value;
    } result{kE4M3FnMagnitudeFloatBits[magnitude] | sign};
    return result.value;
}

__device__ __forceinline__ uint16_t
finite_float_to_bf16_rne_bits_fast(float value) {
    union {
        float value;
        uint32_t bits;
    } input{value};
    const uint32_t rounded =
        input.bits + 0x7fffu + ((input.bits >> 16) & 1u);
    return static_cast<uint16_t>(rounded >> 16);
}

__device__ __forceinline__ uint16_t
scaled_convert_finite_e4m3fn_to_bf16_bits_fast(
    uint8_t value,
    float scale) {
    return finite_float_to_bf16_rne_bits_fast(
        decode_finite_e4m3fn_to_float_fast(value) * scale);
}

__device__ __forceinline__ uint32_t
scaled_convert_e4m3fn_pair_to_bf16_bits_fast(
    uint8_t first,
    uint8_t second,
    float scale) {
    union {
        float value;
        uint32_t bits;
    } first_value{
        decode_finite_e4m3fn_to_float_fast(first) * scale};
    union {
        float value;
        uint32_t bits;
    } second_value{
        decode_finite_e4m3fn_to_float_fast(second) * scale};

    first_value.bits +=
        0x7fffu + ((first_value.bits >> 16) & 1u);
    second_value.bits +=
        0x7fffu + ((second_value.bits >> 16) & 1u);
    return __builtin_amdgcn_perm(
        first_value.bits, second_value.bits, 0x03020706u);
}

__device__ __forceinline__ uint32_t
scaled_convert_e4m3fn_pair_to_bf16_bits_triton(
    uint8_t first,
    uint8_t second,
    float scale) {
    union {
        float value;
        uint32_t bits;
    } first_value{
        decode_finite_e4m3fn_to_float_fast(first) * scale};
    union {
        float value;
        uint32_t bits;
    } second_value{
        decode_finite_e4m3fn_to_float_fast(second) * scale};

    // Match Triton's BF16 conversion: canonical positive all-ones NaN.
    first_value.bits = (first_value.bits & 0x7fffffffu) > 0x7f800000u
        ? 0x7fff0000u
        : first_value.bits + 0x7fffu + ((first_value.bits >> 16) & 1u);
    second_value.bits = (second_value.bits & 0x7fffffffu) > 0x7f800000u
        ? 0x7fff0000u
        : second_value.bits + 0x7fffu + ((second_value.bits >> 16) & 1u);
    return __builtin_amdgcn_perm(
        first_value.bits, second_value.bits, 0x03020706u);
}

__device__ __forceinline__ uint32_t decode_e4m3fn_magnitude_bits(int magnitude) {
    union { float value; uint32_t bits; } subnormal{
        static_cast<float>(magnitude) * 0x1p-9f};
    uint32_t bits = magnitude < 8 ? subnormal.bits
                                 : (static_cast<uint32_t>(magnitude) << 20) + 0x3c000000u;
    return magnitude == 127 ? 0x7fc00000u : bits;
}

__device__ __forceinline__ uint32_t scaled_convert_e4m3fn_pair_lds(
    uint8_t first, uint8_t second, float scale, const uint32_t* table) {
    union { uint32_t bits; float value; } a{
        table[first & 127] | (static_cast<uint32_t>(first & 128) << 24)};
    union { uint32_t bits; float value; } b{
        table[second & 127] | (static_cast<uint32_t>(second & 128) << 24)};
    a.value *= scale;
    b.value *= scale;
    a.bits += 0x7fffu + ((a.bits >> 16) & 1u);
    b.bits += 0x7fffu + ((b.bits >> 16) & 1u);
    return __builtin_amdgcn_perm(a.bits, b.bits, 0x03020706u);
}

constexpr int kDecodeNopeDim = 512;
constexpr int kDecodeScaleBytes = 16;
constexpr int kDecodeRopeDim = 64;
constexpr int kDecodePhysicalTokenStrideNoRope =
    kDecodeNopeDim + kDecodeScaleBytes;
constexpr int kDecodePhysicalTokenStrideWithRope =
    kDecodeNopeDim + kDecodeScaleBytes + kDecodeRopeDim * sizeof(__nv_bfloat16);

template <bool kCopyRope, int kPhysicalTokenStride>
__device__ __forceinline__ void decode_store_optional_rope(
    const uint8_t* src_cache,
    int64_t physical_token_id,
    bool is_valid,
    int lane_id,
    __nv_bfloat16* dst_ptr) {
    static_assert(
        kPhysicalTokenStride == kDecodePhysicalTokenStrideNoRope ||
            kPhysicalTokenStride == kDecodePhysicalTokenStrideWithRope,
        "decode source row must be 528 or 656 bytes");
    static_assert(
        !kCopyRope ||
            kPhysicalTokenStride == kDecodePhysicalTokenStrideWithRope,
        "RoPE copy requires 656-byte source rows");
    if constexpr (kCopyRope) {
        if (lane_id < 8) {
            using PackedRopeVec = Vector<uint32_t, 4>;
            PackedRopeVec rope_vec;
            if (is_valid) {
                const uint8_t* rope_ptr =
                    src_cache + physical_token_id * kPhysicalTokenStride +
                    kDecodeNopeDim + kDecodeScaleBytes;
                rope_vec =
                    *(reinterpret_cast<const PackedRopeVec*>(rope_ptr) + lane_id);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    rope_vec.val[i] = 0;
                }
            }
            *(reinterpret_cast<PackedRopeVec*>(dst_ptr + kDecodeNopeDim) +
              lane_id) = rope_vec;
        }
    }
}

template <
    typename index_t,
    int kTokensPerBlock,
    bool kCopyRope,
    int kPhysicalTokenStride>
__launch_bounds__(64 * kTokensPerBlock)
__global__ void decode_gather_and_up_convert_kernel(
    const uint8_t* __restrict__ src_cache,
    const index_t* __restrict__ token_ids,
    const int32_t* __restrict__ valid_lengths,
    __nv_bfloat16* __restrict__ dst,
    int64_t width,
    int64_t num_physical_tokens,
    int64_t token_ids_stride_0,
    int64_t token_ids_stride_1,
    int64_t valid_lengths_stride_0,
    int64_t dst_stride_0,
    int64_t dst_stride_1) {
    // A half-wave handles one cache row.  This lets every wave keep two
    // independent random rows in flight while retaining fully coalesced 16B
    // source loads and sequential BF16 stores.
    constexpr int kThreadsPerToken = 32;
    constexpr int kElementsPerLane = 16;

    const int lane_id = threadIdx.x & (kThreadsPerToken - 1);
    const int local_token_id = threadIdx.x / kThreadsPerToken;
    const int64_t batch_id = static_cast<int64_t>(blockIdx.y);
    const int64_t token_offset =
        static_cast<int64_t>(blockIdx.x) * kTokensPerBlock + local_token_id;
    if (token_offset >= width) {
        return;
    }

    const int32_t valid_width =
        valid_lengths[batch_id * valid_lengths_stride_0];
    int64_t physical_token_id = -1;
    if constexpr (sizeof(index_t) == sizeof(int32_t)) {
        physical_token_id = static_cast<int64_t>(
            token_ids[batch_id * token_ids_stride_0 +
                      token_offset * token_ids_stride_1]);
    } else {
        if (lane_id == 0) {
            physical_token_id = static_cast<int64_t>(
                token_ids[batch_id * token_ids_stride_0 +
                          token_offset * token_ids_stride_1]);
        }
        physical_token_id = decode_wave_broadcast_i64(
            physical_token_id, 0, kThreadsPerToken);
    }
    if (token_offset >= static_cast<int64_t>(valid_width)) {
        physical_token_id = -1;
    }

    __nv_bfloat16* dst_ptr =
        dst + batch_id * dst_stride_0 + token_offset * dst_stride_1;

    using PackedBF16Vec = Vector<uint32_t, kElementsPerLane / 2>;
    PackedBF16Vec dst_vec;

    const bool is_valid =
        physical_token_id >= 0 && physical_token_id < num_physical_tokens;
    if (is_valid) {
        const uint8_t* token_ptr =
            src_cache + physical_token_id * kPhysicalTokenStride;
        using FP8Vec = Vector<uint8_t, kElementsPerLane>;
        const FP8Vec src_vec =
            *(reinterpret_cast<const FP8Vec*>(token_ptr) + lane_id);

        const float* scales_ptr =
            reinterpret_cast<const float*>(token_ptr + kDecodeNopeDim);
        float scale = 0.0f;
        if ((lane_id & 7) == 0) {
            scale = scales_ptr[lane_id / 8];
        }
        scale = __shfl(scale, 0, 8);

        #pragma unroll
        for (int i = 0; i < kElementsPerLane / 2; ++i) {
            dst_vec.val[i] =
                scaled_convert_e4m3fn_pair_to_bf16_bits_fast(
                    src_vec.val[2 * i], src_vec.val[2 * i + 1], scale);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < kElementsPerLane / 2; ++i) {
            dst_vec.val[i] = 0;
        }
    }

    *(reinterpret_cast<PackedBF16Vec*>(dst_ptr) + lane_id) = dst_vec;
    decode_store_optional_rope<kCopyRope, kPhysicalTokenStride>(
        src_cache, physical_token_id, is_valid, lane_id, dst_ptr);
}

template <
    typename index_t,
    int kTokensPerBlock,
    bool kCopyRope,
    int kPhysicalTokenStride>
void launch_decode_gather_and_up_convert(
    const uint8_t* src_cache,
    const index_t* token_ids,
    const int32_t* valid_lengths,
    __nv_bfloat16* dst,
    int64_t batch_size,
    int64_t width,
    int64_t num_physical_tokens,
    int64_t token_ids_stride_0,
    int64_t token_ids_stride_1,
    int64_t valid_lengths_stride_0,
    int64_t dst_stride_0,
    int64_t dst_stride_1,
    cudaStream_t stream) {
    constexpr int kThreadsPerToken = 32;
    const dim3 grid(CEIL_DIV(width, kTokensPerBlock), batch_size);
    const dim3 block(kThreadsPerToken * kTokensPerBlock);
    decode_gather_and_up_convert_kernel<
        index_t, kTokensPerBlock, kCopyRope, kPhysicalTokenStride>
        <<<grid, block, 0, stream>>>(
            src_cache,
            token_ids,
            valid_lengths,
            dst,
            width,
            num_physical_tokens,
            token_ids_stride_0,
            token_ids_stride_1,
            valid_lengths_stride_0,
            dst_stride_0,
            dst_stride_1);
}

#if defined(__gfx936__)
// The no-RoPE LDS schedule was measured on gfx936 and is enabled only for
// explicit request-local dedup. Ordinary gather keeps its existing conversion.
constexpr bool kNoRopeDecodeUseLDS = true;
#else
constexpr bool kNoRopeDecodeUseLDS = false;
#endif

template <
    typename index_t,
    int kTokensPerBlock,
    bool kUseRowValidLengths,
    bool kCopyRope,
    int kPhysicalTokenStride,
    bool kDeduplicated = false>
__launch_bounds__((sizeof(index_t) == 4 &&
                   ((kCopyRope && kPhysicalTokenStride == 656) ||
                    (kDeduplicated && kNoRopeDecodeUseLDS && !kCopyRope &&
                     kPhysicalTokenStride == 528))
                   ? 32 : 64) * kTokensPerBlock)
__global__ void decode_gather_and_up_convert_with_indices_kernel(
    const uint8_t* __restrict__ src_cache,
    const index_t* __restrict__ token_ids,
    const int32_t* __restrict__ valid_lengths,
    __nv_bfloat16* __restrict__ dst,
    int32_t* __restrict__ compact_indices,
    int64_t width,
    int64_t num_physical_tokens) {
    constexpr int kThreadsPerToken = 32;
    constexpr int kElementsPerLane = 16;
    constexpr int kHeadDim =
        kDecodeNopeDim + (kCopyRope ? kDecodeRopeDim : 0);

    // Both packed layouts use the same 512 FP8 values and four FP32 scales.
    // The 528-byte LDS optimization is opt-in with request-local dedup.
    // Ordinary no-RoPE gather retains the original conversion path.
    constexpr bool kUseLDS = sizeof(index_t) == 4 &&
        ((kCopyRope && kPhysicalTokenStride == kDecodePhysicalTokenStrideWithRope) ||
         (kDeduplicated && kNoRopeDecodeUseLDS && !kCopyRope &&
          kPhysicalTokenStride == kDecodePhysicalTokenStrideNoRope));
    __shared__ uint32_t magnitude_table[kUseLDS ? 128 : 1];
    if constexpr (kUseLDS) {
        for (int i = threadIdx.x; i < 128; i += blockDim.x) {
            magnitude_table[i] = decode_e4m3fn_magnitude_bits(i);
        }
        __syncthreads();
    }
    const int lane_id = threadIdx.x & (kThreadsPerToken - 1);
    const int local_token_id = threadIdx.x / kThreadsPerToken;
    const int64_t batch_id = static_cast<int64_t>(blockIdx.y);
    const int64_t token_offset =
        static_cast<int64_t>(blockIdx.x) * kTokensPerBlock + local_token_id;
    if (token_offset >= width) {
        return;
    }
    if constexpr (kDeduplicated) {
        const int64_t slot = batch_id * width + token_offset;
        if (compact_indices[slot] != slot) return;
    }

    int32_t valid_width = static_cast<int32_t>(width);
    if constexpr (kUseRowValidLengths) {
        valid_width = valid_lengths[batch_id];
    }

    int64_t physical_token_id = -1;
    if constexpr (sizeof(index_t) == sizeof(int32_t)) {
        physical_token_id = static_cast<int64_t>(
            token_ids[batch_id * width + token_offset]);
    } else {
        if (lane_id == 0) {
            physical_token_id = static_cast<int64_t>(
                token_ids[batch_id * width + token_offset]);
        }
        physical_token_id = decode_wave_broadcast_i64(
            physical_token_id, 0, kThreadsPerToken);
    }
    if constexpr (kUseRowValidLengths) {
        if (token_offset >= static_cast<int64_t>(valid_width)) {
            physical_token_id = -1;
        }
    }

    const bool is_valid =
        physical_token_id >= 0 && physical_token_id < num_physical_tokens;
    if (!kDeduplicated && lane_id == 0) {
        compact_indices[batch_id * width + token_offset] =
            is_valid
            ? static_cast<int32_t>(batch_id * width + token_offset)
            : -1;
    }

    __nv_bfloat16* dst_ptr =
        dst + (batch_id * width + token_offset) * kHeadDim;
    using PackedBF16Vec = Vector<uint32_t, kElementsPerLane / 2>;
    PackedBF16Vec dst_vec;

    if (is_valid) {
        const uint8_t* token_ptr =
            src_cache + physical_token_id * kPhysicalTokenStride;
        using FP8Vec = Vector<uint8_t, kElementsPerLane>;
        const FP8Vec src_vec =
            *(reinterpret_cast<const FP8Vec*>(token_ptr) + lane_id);

        const float* scales_ptr =
            reinterpret_cast<const float*>(token_ptr + kDecodeNopeDim);
        float scale = 0.0f;
        if ((lane_id & 7) == 0) {
            scale = scales_ptr[lane_id / 8];
        }
        scale = __shfl(scale, 0, 8);

        #pragma unroll
        for (int i = 0; i < kElementsPerLane / 2; ++i) {
            if constexpr (kUseLDS) {
                dst_vec.val[i] = scaled_convert_e4m3fn_pair_lds(
                    src_vec.val[2 * i], src_vec.val[2 * i + 1], scale, magnitude_table);
            } else {
                dst_vec.val[i] = scaled_convert_e4m3fn_pair_to_bf16_bits_fast(
                    src_vec.val[2 * i], src_vec.val[2 * i + 1], scale);
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < kElementsPerLane / 2; ++i) {
            dst_vec.val[i] = 0;
        }
    }

    *(reinterpret_cast<PackedBF16Vec*>(dst_ptr) + lane_id) = dst_vec;

    decode_store_optional_rope<kCopyRope, kPhysicalTokenStride>(
        src_cache, physical_token_id, is_valid, lane_id, dst_ptr);
}

template <
    typename index_t,
    int kTokensPerBlock,
    bool kUseRowValidLengths,
    bool kCopyRope,
    int kPhysicalTokenStride,
    bool kDeduplicated = false>
void launch_decode_gather_and_up_convert_with_indices(
    const uint8_t* src_cache,
    const index_t* token_ids,
    const int32_t* valid_lengths,
    __nv_bfloat16* dst,
    int32_t* compact_indices,
    int64_t batch_size,
    int64_t width,
    int64_t num_physical_tokens,
    cudaStream_t stream) {
    constexpr int kThreadsPerToken = 32;
    const dim3 grid(CEIL_DIV(width, kTokensPerBlock), batch_size);
    const dim3 block(kThreadsPerToken * kTokensPerBlock);
    decode_gather_and_up_convert_with_indices_kernel<
        index_t,
        kTokensPerBlock,
        kUseRowValidLengths,
        kCopyRope,
        kPhysicalTokenStride,
        kDeduplicated>
        <<<grid, block, 0, stream>>>(
            src_cache,
            token_ids,
            valid_lengths,
            dst,
            compact_indices,
            width,
            num_physical_tokens);
}

template <typename index_t, bool kCopyRope, int kPhysicalTokenStride>
void dispatch_decode_gather_and_up_convert(
    const uint8_t* src_ptr,
    const index_t* token_ids_ptr,
    const int32_t* valid_lengths_ptr,
    __nv_bfloat16* dst_ptr,
    int32_t* compact_indices_ptr,
    bool has_compact_indices,
    bool use_row_valid_lengths,
    int tokens_per_block,
    int64_t batch_size,
    int64_t width,
    int64_t num_physical_tokens,
    int64_t token_ids_stride_0,
    int64_t token_ids_stride_1,
    int64_t valid_lengths_stride_0,
    int64_t dst_stride_0,
    int64_t dst_stride_1,
    cudaStream_t stream) {
    if (has_compact_indices) {
        if (!use_row_valid_lengths) {
            if (tokens_per_block == 4) {
                launch_decode_gather_and_up_convert_with_indices<
                    index_t, 4, false, kCopyRope, kPhysicalTokenStride>(
                    src_ptr, token_ids_ptr, valid_lengths_ptr, dst_ptr,
                    compact_indices_ptr, batch_size, width,
                    num_physical_tokens, stream);
            } else if (tokens_per_block == 8) {
                launch_decode_gather_and_up_convert_with_indices<
                    index_t, 8, false, kCopyRope, kPhysicalTokenStride>(
                    src_ptr, token_ids_ptr, valid_lengths_ptr, dst_ptr,
                    compact_indices_ptr, batch_size, width,
                    num_physical_tokens, stream);
            } else {
                launch_decode_gather_and_up_convert_with_indices<
                    index_t, 16, false, kCopyRope, kPhysicalTokenStride>(
                    src_ptr, token_ids_ptr, valid_lengths_ptr, dst_ptr,
                    compact_indices_ptr, batch_size, width,
                    num_physical_tokens, stream);
            }
        } else {
            if (tokens_per_block == 4) {
                launch_decode_gather_and_up_convert_with_indices<
                    index_t, 4, true, kCopyRope, kPhysicalTokenStride>(
                    src_ptr, token_ids_ptr, valid_lengths_ptr, dst_ptr,
                    compact_indices_ptr, batch_size, width,
                    num_physical_tokens, stream);
            } else if (tokens_per_block == 8) {
                launch_decode_gather_and_up_convert_with_indices<
                    index_t, 8, true, kCopyRope, kPhysicalTokenStride>(
                    src_ptr, token_ids_ptr, valid_lengths_ptr, dst_ptr,
                    compact_indices_ptr, batch_size, width,
                    num_physical_tokens, stream);
            } else {
                launch_decode_gather_and_up_convert_with_indices<
                    index_t, 16, true, kCopyRope, kPhysicalTokenStride>(
                    src_ptr, token_ids_ptr, valid_lengths_ptr, dst_ptr,
                    compact_indices_ptr, batch_size, width,
                    num_physical_tokens, stream);
            }
        }
    } else {
        if (tokens_per_block == 4) {
            launch_decode_gather_and_up_convert<
                index_t, 4, kCopyRope, kPhysicalTokenStride>(
                src_ptr, token_ids_ptr, valid_lengths_ptr, dst_ptr,
                batch_size, width, num_physical_tokens,
                token_ids_stride_0, token_ids_stride_1,
                valid_lengths_stride_0, dst_stride_0, dst_stride_1, stream);
        } else if (tokens_per_block == 8) {
            launch_decode_gather_and_up_convert<
                index_t, 8, kCopyRope, kPhysicalTokenStride>(
                src_ptr, token_ids_ptr, valid_lengths_ptr, dst_ptr,
                batch_size, width, num_physical_tokens,
                token_ids_stride_0, token_ids_stride_1,
                valid_lengths_stride_0, dst_stride_0, dst_stride_1, stream);
        } else {
            launch_decode_gather_and_up_convert<
                index_t, 16, kCopyRope, kPhysicalTokenStride>(
                src_ptr, token_ids_ptr, valid_lengths_ptr, dst_ptr,
                batch_size, width, num_physical_tokens,
                token_ids_stride_0, token_ids_stride_1,
                valid_lengths_stride_0, dst_stride_0, dst_stride_1, stream);
        }
    }
}
__global__ void decode_build_kv_dedup_indices_kernel(
    const int32_t* __restrict__ token_ids,
    const int32_t* __restrict__ valid_lengths,
    int32_t* __restrict__ compact_indices,
    unsigned long long* __restrict__ table,
    int64_t rows, int64_t width, int64_t num_physical_tokens,
    int64_t tokens_per_request, int64_t table_width,
    bool use_row_valid_lengths) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const int64_t row = i / width;
    const int32_t token = token_ids[i];
    if (token < 0 || token >= num_physical_tokens ||
        (use_row_valid_lengths && i % width >= valid_lengths[row])) {
        compact_indices[i] = -1;
        return;
    }
    const int64_t request = row / tokens_per_request;
    auto* request_table = table + request * table_width;
    const uint64_t key = static_cast<uint32_t>(token);
    const unsigned long long entry = (key << 32) | static_cast<uint32_t>(i);
    // Mix the high bits as well: paged physical IDs can be widely spaced.
    uint32_t hash = static_cast<uint32_t>(token);
    hash ^= hash >> 16;
    hash *= 0x7feb352du;
    hash ^= hash >> 15;
    uint32_t slot = hash & (table_width - 1);
    for (int64_t probe = 0; probe < table_width; ++probe) {
        const unsigned long long previous = atomicCAS(
            request_table + slot, ~0ull, entry);
        if (previous == ~0ull || (previous >> 32) == key) {
            compact_indices[i] = previous == ~0ull
                ? static_cast<int32_t>(i)
                : static_cast<int32_t>(previous & 0xffffffffull);
            return;
        }
        slot = (slot + 1) & (table_width - 1);
    }
    // Capacity is checked against all input slots, so this is only a defensive
    // correctness fallback: retain the original slot rather than drop a token.
    compact_indices[i] = static_cast<int32_t>(i);
}

void decode_gather_and_up_convert_impl(
    torch::Tensor const& src_cache,
    torch::Tensor const& token_ids,
    torch::Tensor const& dst,
    torch::Tensor const& valid_lengths,
    std::optional<torch::Tensor> compact_indices,
    std::optional<torch::Tensor> dedup_table = std::nullopt,
    int64_t tokens_per_request = 1,
    bool reuse_compact_indices = false) {
    constexpr int64_t kNoRopeHeadDim = kDecodeNopeDim;
    constexpr int64_t kWithRopeHeadDim = kDecodeNopeDim + kDecodeRopeDim;

    TORCH_CHECK(src_cache.is_cuda(), "src_cache must be on a GPU");
    TORCH_CHECK(token_ids.is_cuda(), "token_ids must be on a GPU");
    TORCH_CHECK(dst.is_cuda(), "dst must be on a GPU");
    TORCH_CHECK(valid_lengths.is_cuda(), "valid_lengths must be on a GPU");
    TORCH_CHECK(src_cache.device() == token_ids.device(),
                "src_cache and token_ids must be on the same device");
    TORCH_CHECK(src_cache.device() == dst.device(),
                "src_cache and dst must be on the same device");
    TORCH_CHECK(src_cache.device() == valid_lengths.device(),
                "src_cache and valid_lengths must be on the same device");
    TORCH_CHECK(src_cache.dtype() == torch::kUInt8, "src_cache must be uint8");
    TORCH_CHECK(src_cache.is_contiguous(), "src_cache must be contiguous");
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(src_cache.data_ptr()) % 16 == 0,
        "src_cache data must be 16-byte aligned");
    TORCH_CHECK(src_cache.dim() > 0,
                "src_cache must have at least one dimension");
    TORCH_CHECK(src_cache.dim() > 1,
                "1D src_cache is not supported; pass src_cache with "
                "last dimension 528 or 656");
    TORCH_CHECK(token_ids.dim() == 2, "token_ids must have shape [batch, width]");
    TORCH_CHECK(token_ids.dtype() == torch::kInt32 ||
                    token_ids.dtype() == torch::kInt64,
                "token_ids must be int32 or int64");
    TORCH_CHECK(token_ids.stride(0) > 0 && token_ids.stride(1) > 0,
                "token_ids must have positive strides");
    TORCH_CHECK(valid_lengths.dim() == 1,
                "valid_lengths must have shape [batch]");
    if (compact_indices.has_value()) {
        TORCH_CHECK(
            (valid_lengths.size(0) > 0 &&
             valid_lengths.size(0) <= token_ids.size(0)) ||
                token_ids.size(0) == 0,
            "valid_lengths batch must be non-empty and no larger than "
            "token_ids batch");
    } else {
        TORCH_CHECK(valid_lengths.size(0) == token_ids.size(0),
                    "valid_lengths batch must match token_ids");
    }
    TORCH_CHECK(valid_lengths.dtype() == torch::kInt32,
                "valid_lengths must be int32");
    TORCH_CHECK(valid_lengths.stride(0) > 0,
                "valid_lengths must have a positive stride");
    TORCH_CHECK(dst.dtype() == torch::kBFloat16, "dst must be bfloat16");
    TORCH_CHECK(dst.dim() == 3,
                "dst must have shape [batch, width, 512 or 576]");
    const int64_t head_dim = dst.size(2);
    TORCH_CHECK(head_dim == kNoRopeHeadDim || head_dim == kWithRopeHeadDim,
                "dst head dimension must be 512 (no RoPE) or 576 (64 RoPE)");
    const int64_t src_cache_inner_dim = src_cache.size(src_cache.dim() - 1);
    int64_t physical_token_stride = 0;
    if (src_cache_inner_dim == kDecodePhysicalTokenStrideNoRope ||
        src_cache_inner_dim == kDecodePhysicalTokenStrideWithRope) {
        physical_token_stride = src_cache_inner_dim;
    } else if (src_cache.numel() % kDecodePhysicalTokenStrideWithRope == 0) {
        physical_token_stride = kDecodePhysicalTokenStrideWithRope;
    } else if (head_dim == kNoRopeHeadDim &&
               src_cache.numel() % kDecodePhysicalTokenStrideNoRope == 0) {
        physical_token_stride = kDecodePhysicalTokenStrideNoRope;
    }
    TORCH_CHECK(
        physical_token_stride == kDecodePhysicalTokenStrideNoRope ||
            physical_token_stride == kDecodePhysicalTokenStrideWithRope,
        "src_cache must use 528-byte no-RoPE or 656-byte RoPE packed rows");
    TORCH_CHECK(src_cache.numel() % physical_token_stride == 0,
                "src_cache.numel() must be divisible by its physical token stride");
    TORCH_CHECK(
        head_dim != kWithRopeHeadDim ||
            physical_token_stride == kDecodePhysicalTokenStrideWithRope,
        "dst head dimension 576 requires src_cache last dimension 656");
    TORCH_CHECK(dst.size(0) == token_ids.size(0) &&
                    dst.size(1) == token_ids.size(1) &&
                    dst.size(2) == head_dim,
                "dst batch and width dimensions must match token_ids");
    TORCH_CHECK(dst.stride(2) == 1 && dst.stride(1) == head_dim,
                "dst must be contiguous in its last two dimensions");
    TORCH_CHECK(dst.stride(0) > 0, "dst batch stride must be positive");
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(dst.data_ptr()) % 32 == 0,
        "dst data must be 32-byte aligned");
    TORCH_CHECK(dst.stride(0) % 16 == 0,
                "dst batch stride must preserve 32-byte alignment");
    if (compact_indices.has_value()) {
        const torch::Tensor& compact = compact_indices.value();
        TORCH_CHECK(compact.is_cuda(), "compact_indices must be on a GPU");
        TORCH_CHECK(src_cache.device() == compact.device(),
                    "src_cache and compact_indices must be on the same device");
        TORCH_CHECK(compact.dtype() == torch::kInt32,
                    "compact_indices must be int32");
        TORCH_CHECK(compact.dim() == 2,
                    "compact_indices must have shape [batch, width]");
        TORCH_CHECK(compact.size(0) == token_ids.size(0) &&
                        compact.size(1) == token_ids.size(1),
                    "compact_indices shape must match token_ids");
        TORCH_CHECK(compact.stride(0) > 0 && compact.stride(1) > 0,
                    "compact_indices must have positive strides");
        TORCH_CHECK(token_ids.is_contiguous(),
                    "token_ids must be contiguous when compact_indices is requested");
        TORCH_CHECK(valid_lengths.is_contiguous(),
                    "valid_lengths must be contiguous when compact_indices is requested");
        TORCH_CHECK(dst.is_contiguous(),
                    "dst must be contiguous when compact_indices is requested");
        TORCH_CHECK(compact.is_contiguous(),
                    "compact_indices must be contiguous");
        TORCH_CHECK(token_ids.size(0) * token_ids.size(1) <=
                        std::numeric_limits<int32_t>::max(),
                    "compact_indices values exceed int32 range");
    }

    const int64_t batch_size = token_ids.size(0);
    const int64_t width = token_ids.size(1);
    const int64_t total_tokens = batch_size * width;
    if (total_tokens == 0) {
        return;
    }

    at::cuda::OptionalCUDAGuard device_guard(src_cache.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t num_physical_tokens =
        src_cache.numel() / physical_token_stride;
    const bool use_row_valid_lengths =
        batch_size == valid_lengths.size(0);

    // ``valid_lengths`` is request-major while ``token_ids`` may include
    // speculative-token rows and DP padding.  Use the logical decode batch
    // size for the simple block-size dispatch.
    const int64_t decode_batch_size = valid_lengths.size(0);
    const bool use_lds = compact_indices.has_value() &&
        token_ids.scalar_type() == at::ScalarType::Int && head_dim == kWithRopeHeadDim &&
        physical_token_stride == kDecodePhysicalTokenStrideWithRope;
    const int tokens_per_block = use_lds ? 4 : (decode_batch_size <= 8 ? 8 : 4);

    TORCH_CHECK(!reuse_compact_indices || dedup_table.has_value() || tokens_per_request > 1,
                "reuse_compact_indices requires dedup mode");
    if (dedup_table.has_value() || tokens_per_request > 1) {
        TORCH_CHECK(compact_indices.has_value(), "dedup requires compact indices");
        const bool packed_with_rope = head_dim == kWithRopeHeadDim &&
            physical_token_stride == kDecodePhysicalTokenStrideWithRope;
        const bool packed_no_rope = head_dim == kNoRopeHeadDim &&
            physical_token_stride == kDecodePhysicalTokenStrideNoRope;
        TORCH_CHECK(token_ids.scalar_type() == at::ScalarType::Int &&
                    (packed_with_rope || packed_no_rope),
                    "dedup requires int32 indices and matching packed 528/656-byte KV");
        TORCH_CHECK(tokens_per_request > 0 && tokens_per_request <= batch_size,
                    "invalid tokens_per_request");
        auto* compact_ptr = compact_indices.value().data_ptr<int32_t>();
        // Reuse only the mapping; every layer gathers its own KV values.
        // A new selection or an intervening ordinary gather invalidates it.
        if (!reuse_compact_indices) {
            const int64_t requests = CEIL_DIV(batch_size, tokens_per_request);
            if (!dedup_table.has_value()) {
                int64_t table_width = 1;
                while (table_width < 2 * tokens_per_request * width) {
                    table_width <<= 1;
                }
                const int64_t table_entries = requests * table_width;
                auto storage = dst.view(at::kLong).view({-1});
                TORCH_CHECK(storage.numel() >= table_entries,
                            "dst storage is too small for the dedup table");
                // Clear/build finish on this stream before gather overwrites dst.
                // Only compact_indices survive into gather/MLA; no device allocation.
                dedup_table = storage.narrow(0, 0, table_entries)
                                    .view({requests, table_width});
            }
            const auto& table = dedup_table.value();
            TORCH_CHECK(table.is_cuda() && table.device() == src_cache.device() &&
                        table.scalar_type() == at::ScalarType::Long &&
                        table.dim() == 2 && table.is_contiguous(),
                        "dedup table must be a contiguous int64 GPU matrix");
            const int64_t table_width = table.size(1);
            TORCH_CHECK(table.size(0) >= requests && table_width > 0 &&
                        (table_width & (table_width - 1)) == 0 &&
                        table_width >= 2 * tokens_per_request * width,
                        "dedup table must cover all requests at <= 50% load");
            table.narrow(0, 0, requests).fill_(-1);
            decode_build_kv_dedup_indices_kernel<<<CEIL_DIV(total_tokens, 256), 256, 0, stream>>>(
                token_ids.data_ptr<int32_t>(), valid_lengths.data_ptr<int32_t>(),
                compact_ptr, reinterpret_cast<unsigned long long*>(table.data_ptr<int64_t>()),
                batch_size, width, num_physical_tokens, tokens_per_request,
                table_width, use_row_valid_lengths);
        }
        const auto launch = [&](auto row_lengths) {
            if (packed_no_rope) {
                launch_decode_gather_and_up_convert_with_indices<
                    int32_t, 8, decltype(row_lengths)::value, false,
                    kDecodePhysicalTokenStrideNoRope, true>(
                    src_cache.data_ptr<uint8_t>(), token_ids.data_ptr<int32_t>(),
                    valid_lengths.data_ptr<int32_t>(),
                    reinterpret_cast<__nv_bfloat16*>(dst.data_ptr()), compact_ptr,
                    batch_size, width, num_physical_tokens, stream);
            } else {
                launch_decode_gather_and_up_convert_with_indices<
                    int32_t, 8, decltype(row_lengths)::value, true,
                    kDecodePhysicalTokenStrideWithRope, true>(
                    src_cache.data_ptr<uint8_t>(), token_ids.data_ptr<int32_t>(),
                    valid_lengths.data_ptr<int32_t>(),
                    reinterpret_cast<__nv_bfloat16*>(dst.data_ptr()), compact_ptr,
                    batch_size, width, num_physical_tokens, stream);
            }
        };
        if (use_row_valid_lengths) launch(std::true_type{});
        else launch(std::false_type{});
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    AT_DISPATCH_INDEX_TYPES(token_ids.scalar_type(), "decode_gather_and_up_convert", [&] {
        const uint8_t* src_ptr = src_cache.data_ptr<uint8_t>();
        const index_t* token_ids_ptr = token_ids.data_ptr<index_t>();
        const int32_t* valid_lengths_ptr = valid_lengths.data_ptr<int32_t>();
        __nv_bfloat16* dst_ptr =
            reinterpret_cast<__nv_bfloat16*>(dst.data_ptr());
        int32_t* compact_indices_ptr = compact_indices.has_value()
            ? compact_indices.value().data_ptr<int32_t>()
            : nullptr;
        if (head_dim == kWithRopeHeadDim) {
            dispatch_decode_gather_and_up_convert<
                index_t, true, kDecodePhysicalTokenStrideWithRope>(
                src_ptr, token_ids_ptr, valid_lengths_ptr, dst_ptr,
                compact_indices_ptr, compact_indices.has_value(),
                use_row_valid_lengths, tokens_per_block, batch_size, width,
                num_physical_tokens, token_ids.stride(0), token_ids.stride(1),
                valid_lengths.stride(0), dst.stride(0), dst.stride(1), stream);
        } else if (physical_token_stride == kDecodePhysicalTokenStrideNoRope) {
            dispatch_decode_gather_and_up_convert<
                index_t, false, kDecodePhysicalTokenStrideNoRope>(
                src_ptr, token_ids_ptr, valid_lengths_ptr, dst_ptr,
                compact_indices_ptr, compact_indices.has_value(),
                use_row_valid_lengths, tokens_per_block, batch_size, width,
                num_physical_tokens, token_ids.stride(0), token_ids.stride(1),
                valid_lengths.stride(0), dst.stride(0), dst.stride(1), stream);
        } else {
            dispatch_decode_gather_and_up_convert<
                index_t, false, kDecodePhysicalTokenStrideWithRope>(
                src_ptr, token_ids_ptr, valid_lengths_ptr, dst_ptr,
                compact_indices_ptr, compact_indices.has_value(),
                use_row_valid_lengths, tokens_per_block, batch_size, width,
                num_physical_tokens, token_ids.stride(0), token_ids.stride(1),
                valid_lengths.stride(0), dst.stride(0), dst.stride(1), stream);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void decode_gather_and_up_convert(
    torch::Tensor const& src_cache,
    torch::Tensor const& token_ids,
    torch::Tensor const& dst,
    torch::Tensor const& valid_lengths) {
    decode_gather_and_up_convert_impl(
        src_cache, token_ids, dst, valid_lengths, std::nullopt);
}

void decode_gather_and_up_convert_with_indices(
    torch::Tensor const& src_cache,
    torch::Tensor const& token_ids,
    torch::Tensor const& dst,
    torch::Tensor const& valid_lengths,
    torch::Tensor const& compact_indices,
    int64_t tokens_per_request,
    std::optional<torch::Tensor> dedup_table,
    bool reuse_compact_indices) {
    decode_gather_and_up_convert_impl(
        src_cache, token_ids, dst, valid_lengths, compact_indices,
        dedup_table, tokens_per_request, reuse_compact_indices);
}

}
}
