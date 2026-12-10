// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <torch/all.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <hip/hip_bf16.h>

#if defined(__gfx938__)
  constexpr float LOG2_E_VAL = 1.44269504089f; 
  __device__ inline float exp_func(float x) {
      return __builtin_amdgcn_exp2f(x * LOG2_E_VAL);
  }
#else
  __device__ inline float exp_func(float x) {
      return __expf(x);
  }
#endif

namespace at {
namespace native {
typedef __hip_bfloat16 __nv_bfloat16;

#ifndef USE_ROCM
 #define VLLM_SHFL_XOR_SYNC(var, lane_mask) \
   __shfl_xor_sync(uint32_t(-1), var, lane_mask)
 #define VLLM_SHFL_XOR_SYNC_WIDTH(var, lane_mask, width) \
   __shfl_xor_sync(uint32_t(-1), var, lane_mask, width)
 #define VLLM_SHFL_BCAST_SYNC_WIDTH(var, src_lane, width) \
   __shfl_sync(uint32_t(-1), var, src_lane, width)
#else
 #define VLLM_SHFL_XOR_SYNC(var, lane_mask) __shfl_xor(var, lane_mask)
 #define VLLM_SHFL_XOR_SYNC_WIDTH(var, lane_mask, width) \
   __shfl_xor(var, lane_mask, width)
 #define VLLM_SHFL_BCAST_SYNC_WIDTH(var, src_lane, width) \
   __shfl(var, src_lane, width)
#endif

#define WARP_SIZE 64

/// Aligned array type
template <
 typename T,
   /// Number of elements in the array
   int N,
   /// Alignment requirement in bytes
   int Alignment = sizeof(T) * N
>
class alignas(Alignment) AlignedArray {
   T data[N];

public:
   __device__ T& operator[](int index) {
     return data[index];
   }

   __device__ const T& operator[](int index) const {
     return data[index];
   }
};

// Fixed constants common to both dynamic and static template versions:
static constexpr int WARPS_PER_CTA = 1;
static constexpr int MAX_VPT = 32; 

// Create an alias for Array using AlignedArray
template <typename T, int N>
using Array = AlignedArray<T, N>;

/* deepseek 使用,写死了，四个线程一个gourp, vpt_per_thread=8*/
template <typename T, typename T_bias, typename Params>
__device__ void moe_fused_gate_impl(
  void* input,
  void* bias,
  float* output_ptr,
  int32_t* indices_ptr,
  int num_rows,
  int topk_group,
  int topk,
  int n_share_experts_fusion,
  double routed_scaling_factor,
  bool apply_routed_scaling_factor_on_output,
  Params params) 
{
 
  int tidx = threadIdx.x;
  int group_row = tidx / params.THREADS_PER_ROW; 
  int thread_row = blockIdx.x * params.ROWS_PER_CTA + group_row;

   int topk_routed = topk - n_share_experts_fusion;

  if (thread_row >= num_rows) {
    return;
  }
  constexpr float Negative_inf = -FLT_MAX;
  auto* input_ptr = reinterpret_cast<T*>(input);
  auto* bias_ptr = reinterpret_cast<T_bias*>(bias);
  auto* thread_row_ptr = input_ptr + thread_row * params.NUM_EXPERTS;
  int thread_group_idx = tidx % params.THREADS_PER_ROW;
  int first_elt_read_by_thread = thread_group_idx * params.VPT;
  T* thread_read_ptr = thread_row_ptr + first_elt_read_by_thread;
  T_bias* bias_thread_read_ptr = bias_ptr + first_elt_read_by_thread;

  Array<float, 8> row_chunk; 
  Array<float, 8> scores_chunk;
  using vectype = Array<T, 8>;
  using vectype_bias = Array<T_bias, 8>;
  vectype in = *((vectype*)(thread_read_ptr));
  vectype_bias b = *((vectype_bias*)(bias_thread_read_ptr));
  for(int kk =0; kk < 8; kk++){
   row_chunk[kk]=1.0f/(1.0f + exp_func(-static_cast<float>(in[kk])));
   scores_chunk[kk]=static_cast<float>(b[kk])+row_chunk[kk];
  }


  /////////////////////// 线程组计算top2 ///////////////////////////// 
  // int my_local_start_id = first_elt_read_by_thread;
 float max_val_group = scores_chunk[0];
 float max_val_second_group = Negative_inf;
  int max_val_group_idx = first_elt_read_by_thread;  //缓存top1
  int max_val_second_group_idx = first_elt_read_by_thread;
 for (int ii = 1; ii < params.VPT; ++ii) {
   float val = scores_chunk[ii];
   int curr_idx = first_elt_read_by_thread + ii;
   if (val > max_val_group) {
    max_val_second_group = max_val_group;
    max_val_second_group_idx = max_val_group_idx;
    max_val_group = val;
    max_val_group_idx = curr_idx;
   } else if (val > max_val_second_group) {
     max_val_second_group = val;
     max_val_second_group_idx = curr_idx;
   }
 }
  float tmp_top1 = max_val_group;
  float tmp_top2 = max_val_second_group;
  for (int mask = 1; mask < 4; mask *= 2) {
    float other_top1 = VLLM_SHFL_XOR_SYNC_WIDTH(tmp_top1, mask, params.THREADS_PER_ROW);
    float other_top2 = VLLM_SHFL_XOR_SYNC_WIDTH(tmp_top2, mask, params.THREADS_PER_ROW);
    float old_top1 = tmp_top1;
    //top1 = max(My1,Other1)
    tmp_top1 = fmaxf(old_top1, other_top1);
    // top2 = max(min(My1, Other1), max(My2, Other2))
    tmp_top2 = fmaxf(fminf(old_top1, other_top1), fmaxf(tmp_top2, other_top2));
  }
  float max_sum_group = tmp_top1 + tmp_top2; // Group Score 
  int my_group_logical_id = thread_group_idx / 4;
  int my_lane_in_group = thread_group_idx % 4;
 
  int my_group_start_expert_id = my_group_logical_id * (params.VPT * 4);

  float temp_group_score = max_sum_group;
  // 只让每个 Group 的第 0 号线程参与竞争，其设为负无穷
  if (my_lane_in_group != 0) {
    temp_group_score = Negative_inf;
  }
  bool is_my_group_in_top_k = false;
  /////////////////////// 选组 ///////////////////////////// 
  for (int k_idx = 0; k_idx < topk_group; ++k_idx) {
    float max_val_reduce = temp_group_score;
    int winning_group_id = my_group_start_expert_id;
    for (int mask = params.THREADS_PER_ROW / 2; mask > 0; mask >>= 1) {
      float other_max = VLLM_SHFL_XOR_SYNC_WIDTH(max_val_reduce, mask, params.THREADS_PER_ROW);
      int other_group = VLLM_SHFL_XOR_SYNC_WIDTH(winning_group_id, mask, params.THREADS_PER_ROW);

      if (other_max > max_val_reduce ||
          (other_max == max_val_reduce && other_group < winning_group_id)) {
        max_val_reduce = other_max;
        winning_group_id = other_group;
      }
    }
    if (my_group_start_expert_id == winning_group_id) {
      is_my_group_in_top_k = true;
      temp_group_score = Negative_inf; // 赢过的组退出下一轮竞争
    }
  }
  //提前屏蔽被淘汰的组
  if (!is_my_group_in_top_k) {
    max_val_group = Negative_inf;
    max_val_second_group = Negative_inf;
    for (int ii = 0; ii < params.VPT; ++ii) {
      scores_chunk[ii] = Negative_inf;
    }
  }
  /////////////////////// topk ///////////////////////////// 
  // 第 k 个结果由 thread_group_idx == k 的线程写入
  float my_stored_prob = 0.0f;
  int my_stored_idx = 0;
  float output_sum = 0.0f;
  if(topk_routed > 0){
    constexpr int k_idx=0;
    float local_max = max_val_group;
    int local_idx = max_val_group_idx;
    float global_max_val = local_max;
    int global_best_expert_id = local_idx;
    for (int mask = params.THREADS_PER_ROW / 2; mask > 0; mask >>= 1) {
      float other_max = VLLM_SHFL_XOR_SYNC_WIDTH(global_max_val, mask, params.THREADS_PER_ROW);
      int other_expert = VLLM_SHFL_XOR_SYNC_WIDTH(global_best_expert_id, mask, params.THREADS_PER_ROW);
      if (other_max > global_max_val ||
          (other_max == global_max_val && other_expert < global_best_expert_id)) {
        global_max_val = other_max;
        global_best_expert_id = other_expert;
      }
    }
    int winner_thread_id = global_best_expert_id / params.VPT;
    int winner_offset = global_best_expert_id % params.VPT;
    float val_to_broadcast = (thread_group_idx == winner_thread_id) ? row_chunk[winner_offset] : 0.0f;
    float best_prob = VLLM_SHFL_BCAST_SYNC_WIDTH(val_to_broadcast, winner_thread_id, params.THREADS_PER_ROW);
    output_sum += best_prob;
    if (thread_group_idx == k_idx) {
      my_stored_prob = best_prob;
      my_stored_idx = global_best_expert_id;
    }
    if (thread_group_idx == winner_thread_id) {
     scores_chunk[winner_offset] = Negative_inf;
     max_val_group = Negative_inf; 
    }
  }
  if(topk_routed > 1){
    constexpr int k_idx=1;
    float local_max;
    int local_idx; 
    if (max_val_group == Negative_inf) { 
        local_max = max_val_second_group;
        local_idx = max_val_second_group_idx;
      } else {
        local_max = max_val_group;
        local_idx = max_val_group_idx;
    }
    float global_max_val = local_max;
    int global_best_expert_id = local_idx;
    for (int mask = params.THREADS_PER_ROW / 2; mask > 0; mask >>= 1) {
      float other_max = VLLM_SHFL_XOR_SYNC_WIDTH(global_max_val, mask, params.THREADS_PER_ROW);
      int other_expert = VLLM_SHFL_XOR_SYNC_WIDTH(global_best_expert_id, mask, params.THREADS_PER_ROW);
      if (other_max > global_max_val ||
          (other_max == global_max_val && other_expert < global_best_expert_id)) {
        global_max_val = other_max;
        global_best_expert_id = other_expert;
      }
    }
    int winner_thread_id = global_best_expert_id / params.VPT;
    int winner_offset = global_best_expert_id % params.VPT;
    float val_to_broadcast = (thread_group_idx == winner_thread_id) ? row_chunk[winner_offset] : 0.0f;
    float best_prob = VLLM_SHFL_BCAST_SYNC_WIDTH(val_to_broadcast, winner_thread_id, params.THREADS_PER_ROW);
    output_sum += best_prob;
    if (thread_group_idx == k_idx) {
      my_stored_prob = best_prob;
      my_stored_idx = global_best_expert_id;
    }
    if (thread_group_idx == winner_thread_id) {
     scores_chunk[winner_offset] = Negative_inf;
    }
  }
  for (int k_idx = 2; k_idx < topk_routed; ++k_idx) {
    float local_max = Negative_inf;
    int local_idx = first_elt_read_by_thread; 
    for (int ii = 0; ii < params.VPT; ++ii) {
      float val = scores_chunk[ii];
      if (val > local_max) {
        local_max = val;
        local_idx = first_elt_read_by_thread + ii;
      }
    }

    float global_max_val = local_max;
    int global_best_expert_id = local_idx;
    for (int mask = params.THREADS_PER_ROW / 2; mask > 0; mask >>= 1) {
      float other_max = VLLM_SHFL_XOR_SYNC_WIDTH(global_max_val, mask, params.THREADS_PER_ROW);
      int other_expert = VLLM_SHFL_XOR_SYNC_WIDTH(global_best_expert_id, mask, params.THREADS_PER_ROW);
      if (other_max > global_max_val ||
          (other_max == global_max_val && other_expert < global_best_expert_id)) {
        global_max_val = other_max;
        global_best_expert_id = other_expert;
      }
    }
    int winner_thread_id = global_best_expert_id / params.VPT;
    int winner_offset = global_best_expert_id % params.VPT;
    float val_to_broadcast = (thread_group_idx == winner_thread_id) ? row_chunk[winner_offset] : 0.0f;
    float best_prob = VLLM_SHFL_BCAST_SYNC_WIDTH(val_to_broadcast, winner_thread_id, params.THREADS_PER_ROW);
    output_sum += best_prob;
    if (thread_group_idx == k_idx) {
      my_stored_prob = best_prob;
      my_stored_idx = global_best_expert_id;
    }
   if(k_idx + 1 < topk){
    if (thread_group_idx == winner_thread_id) {
     scores_chunk[winner_offset] = Negative_inf;
    }
   }
  }
   if (n_share_experts_fusion > 0 && thread_group_idx >= topk_routed && thread_group_idx < topk) {
      int share_offset = thread_group_idx - topk_routed;
      my_stored_idx = params.NUM_EXPERTS + share_offset;
      my_stored_prob = output_sum / (routed_scaling_factor > 0.0
          ? static_cast<float>(routed_scaling_factor)
          : 1.0f);
  }
 
  if (thread_group_idx < topk) {
    int const idx = topk * thread_row + thread_group_idx;
    float route_scale = apply_routed_scaling_factor_on_output &&
            routed_scaling_factor > 0.0
        ? static_cast<float>(routed_scaling_factor)
        : 1.0f;
    output_ptr[idx] = (my_stored_prob / output_sum) * route_scale;
    indices_ptr[idx] = my_stored_idx;
  }
}
template <typename T, typename T_bias, typename Params, int VPT_Capacity>
__device__ void moe_fused_gate_impl_expert_384(
  void* input,
  void* bias,
  float* output_ptr,
  int32_t* indices_ptr,
  int num_rows,
  int topk_group,
  int topk,
  int n_share_experts_fusion,
  double routed_scaling_factor,
  bool apply_routed_scaling_factor_on_output,
  Params params) 
{
  int tidx = threadIdx.x;
  int group_row = tidx / params.THREADS_PER_ROW; 
  int thread_row = blockIdx.x * params.ROWS_PER_CTA + group_row;

  if (thread_row >= num_rows) {
    return;
  }
  constexpr float Negative_inf = -FLT_MAX;
  auto* input_ptr = reinterpret_cast<T*>(input);
  auto* bias_ptr = reinterpret_cast<T_bias*>(bias);
  auto* thread_row_ptr = input_ptr + thread_row * params.NUM_EXPERTS;
  int thread_group_idx = tidx % params.THREADS_PER_ROW;
  
  int first_elt_read_by_thread = thread_group_idx * VPT_Capacity;
  
  T* thread_read_ptr = thread_row_ptr + first_elt_read_by_thread;
  T_bias* bias_thread_read_ptr = bias_ptr + first_elt_read_by_thread;

  float row_chunk[VPT_Capacity]; 
  float scores_chunk[VPT_Capacity];
  
  T in[VPT_Capacity];
  T_bias b[VPT_Capacity];

  #pragma unroll
  for(int i=0; i < VPT_Capacity; ++i) {
      in[i] = thread_read_ptr[i];
      b[i] = bias_thread_read_ptr[i];
  }

  #pragma unroll
  for(int kk = 0; kk < VPT_Capacity; kk++){
      row_chunk[kk] = 1.0f/(1.0f + exp_func(-static_cast<float>(in[kk])));
      scores_chunk[kk] = static_cast<float>(b[kk]) + row_chunk[kk];
  }

  /////////////////////// 线程组计算top2 ///////////////////////////// 
 float max_val_group = scores_chunk[0];
 float max_val_second_group = Negative_inf;
  int max_val_group_idx = first_elt_read_by_thread;  //缓存top1
  int max_val_second_group_idx = first_elt_read_by_thread;
 
 #pragma unroll
 for (int ii = 1; ii < VPT_Capacity; ++ii) {
   float val = scores_chunk[ii];
   int curr_idx = first_elt_read_by_thread + ii;
   if (val > max_val_group) {
    max_val_second_group = max_val_group;
    max_val_second_group_idx = max_val_group_idx;
    max_val_group = val;
    max_val_group_idx = curr_idx;
   } else if (val > max_val_second_group) {
     max_val_second_group = val;
     max_val_second_group_idx = curr_idx;
   }
 }

  float tmp_top1 = max_val_group;
  float tmp_top2 = max_val_second_group;
  for (int mask = 1; mask < 4; mask *= 2) {
    float other_top1 = VLLM_SHFL_XOR_SYNC_WIDTH(tmp_top1, mask, params.THREADS_PER_ROW);
    float other_top2 = VLLM_SHFL_XOR_SYNC_WIDTH(tmp_top2, mask, params.THREADS_PER_ROW);
    float old_top1 = tmp_top1;
    //top1 = max(My1,Other1)
    tmp_top1 = fmaxf(old_top1, other_top1);
    // top2 = max(min(My1, Other1), max(My2, Other2))
    tmp_top2 = fmaxf(fminf(old_top1, other_top1), fmaxf(tmp_top2, other_top2));
  }
  float max_sum_group = tmp_top1 + tmp_top2; // Group Score 
  int my_group_logical_id = thread_group_idx / 4;
  int my_lane_in_group = thread_group_idx % 4;
  
  int my_group_start_expert_id = my_group_logical_id * (VPT_Capacity * 4);

  float temp_group_score = max_sum_group;
  // 只让每个 Group 的第 0 号线程参与竞争，其设为负无穷
  if (my_lane_in_group != 0) {
    temp_group_score = Negative_inf;
  }
  bool is_my_group_in_top_k = false;
  /////////////////////// 选组 ///////////////////////////// 
  for (int k_idx = 0; k_idx < topk_group; ++k_idx) {
    float max_val_reduce = temp_group_score;
    int winning_group_id = my_group_start_expert_id;
    for (int mask = params.THREADS_PER_ROW / 2; mask > 0; mask >>= 1) {
      float other_max = VLLM_SHFL_XOR_SYNC_WIDTH(max_val_reduce, mask, params.THREADS_PER_ROW);
      int other_group = VLLM_SHFL_XOR_SYNC_WIDTH(winning_group_id, mask, params.THREADS_PER_ROW);

      if (other_max > max_val_reduce ||
          (other_max == max_val_reduce && other_group < winning_group_id)) {
        max_val_reduce = other_max;
        winning_group_id = other_group;
      }
    }
    if (my_group_start_expert_id == winning_group_id) {
      is_my_group_in_top_k = true;
      temp_group_score = Negative_inf; // 赢过的组退出下一轮竞争
    }
  }
  //提前屏蔽被淘汰的组
  if (!is_my_group_in_top_k) {
    max_val_group = Negative_inf;
    max_val_second_group = Negative_inf;
    // Loop bound uses VPT_Capacity
    #pragma unroll
    for (int ii = 0; ii < VPT_Capacity; ++ii) {
      scores_chunk[ii] = Negative_inf;
    }
  }
  /////////////////////// topk ///////////////////////////// 
  // 第 k 个结果由 thread_group_idx == k 的线程写入
  float my_stored_prob = 0.0f;
  int my_stored_idx = 0;
  float output_sum = 0.0f;
  {
    constexpr int k_idx=0;
    float local_max = max_val_group;
    int local_idx = max_val_group_idx;
    float global_max_val = local_max;
    int global_best_expert_id = local_idx;
    for (int mask = params.THREADS_PER_ROW / 2; mask > 0; mask >>= 1) {
      float other_max = VLLM_SHFL_XOR_SYNC_WIDTH(global_max_val, mask, params.THREADS_PER_ROW);
      int other_expert = VLLM_SHFL_XOR_SYNC_WIDTH(global_best_expert_id, mask, params.THREADS_PER_ROW);
      if (other_max > global_max_val ||
          (other_max == global_max_val && other_expert < global_best_expert_id)) {
        global_max_val = other_max;
        global_best_expert_id = other_expert;
      }
    }
    // Replaced params.VPT with VPT_Capacity
    int winner_thread_id = global_best_expert_id / VPT_Capacity;
    int winner_offset = global_best_expert_id % VPT_Capacity;
    float val_to_broadcast = (thread_group_idx == winner_thread_id) ? row_chunk[winner_offset] : 0.0f;
    float best_prob = VLLM_SHFL_BCAST_SYNC_WIDTH(val_to_broadcast, winner_thread_id, params.THREADS_PER_ROW);
    output_sum += best_prob;
    if (thread_group_idx == k_idx) {
      my_stored_prob = best_prob;
      my_stored_idx = global_best_expert_id;
    }
    if (thread_group_idx == winner_thread_id) {
     scores_chunk[winner_offset] = Negative_inf;
     max_val_group = Negative_inf; 
    }
  }
  {
    constexpr int k_idx=1;
    float local_max;
    int local_idx; 
    if (max_val_group == Negative_inf) { 
        local_max = max_val_second_group;
        local_idx = max_val_second_group_idx;
      } else {
        local_max = max_val_group;
        local_idx = max_val_group_idx;
    }
    float global_max_val = local_max;
    int global_best_expert_id = local_idx;
    for (int mask = params.THREADS_PER_ROW / 2; mask > 0; mask >>= 1) {
      float other_max = VLLM_SHFL_XOR_SYNC_WIDTH(global_max_val, mask, params.THREADS_PER_ROW);
      int other_expert = VLLM_SHFL_XOR_SYNC_WIDTH(global_best_expert_id, mask, params.THREADS_PER_ROW);
      if (other_max > global_max_val ||
          (other_max == global_max_val && other_expert < global_best_expert_id)) {
        global_max_val = other_max;
        global_best_expert_id = other_expert;
      }
    }
    // Replaced params.VPT with VPT_Capacity
    int winner_thread_id = global_best_expert_id / VPT_Capacity;
    int winner_offset = global_best_expert_id % VPT_Capacity;
    float val_to_broadcast = (thread_group_idx == winner_thread_id) ? row_chunk[winner_offset] : 0.0f;
    float best_prob = VLLM_SHFL_BCAST_SYNC_WIDTH(val_to_broadcast, winner_thread_id, params.THREADS_PER_ROW);
    output_sum += best_prob;
    if (thread_group_idx == k_idx) {
      my_stored_prob = best_prob;
      my_stored_idx = global_best_expert_id;
    }
    if (thread_group_idx == winner_thread_id) {
     scores_chunk[winner_offset] = Negative_inf;
    }
  }
  for (int k_idx = 2; k_idx < topk; ++k_idx) {
    float local_max = Negative_inf;
    int local_idx = first_elt_read_by_thread; 
    // Loop bound uses VPT_Capacity
    #pragma unroll
    for (int ii = 0; ii < VPT_Capacity; ++ii) {
      float val = scores_chunk[ii];
      if (val > local_max) {
        local_max = val;
        local_idx = first_elt_read_by_thread + ii;
      }
    }

    float global_max_val = local_max;
    int global_best_expert_id = local_idx;
    for (int mask = params.THREADS_PER_ROW / 2; mask > 0; mask >>= 1) {
      float other_max = VLLM_SHFL_XOR_SYNC_WIDTH(global_max_val, mask, params.THREADS_PER_ROW);
      int other_expert = VLLM_SHFL_XOR_SYNC_WIDTH(global_best_expert_id, mask, params.THREADS_PER_ROW);
      if (other_max > global_max_val ||
          (other_max == global_max_val && other_expert < global_best_expert_id)) {
        global_max_val = other_max;
        global_best_expert_id = other_expert;
      }
    }
    // Replaced params.VPT with VPT_Capacity
    int winner_thread_id = global_best_expert_id / VPT_Capacity;
    int winner_offset = global_best_expert_id % VPT_Capacity;
    float val_to_broadcast = (thread_group_idx == winner_thread_id) ? row_chunk[winner_offset] : 0.0f;
    float best_prob = VLLM_SHFL_BCAST_SYNC_WIDTH(val_to_broadcast, winner_thread_id, params.THREADS_PER_ROW);
    output_sum += best_prob;
    if (thread_group_idx == k_idx) {
      my_stored_prob = best_prob;
      my_stored_idx = global_best_expert_id;
    }
   if(k_idx + 1 < topk){
    if (thread_group_idx == winner_thread_id) {
     scores_chunk[winner_offset] = Negative_inf;
    }
   }
  }
  if (thread_group_idx < topk) {
    int const idx = topk * thread_row + thread_group_idx;
    float route_scale = apply_routed_scaling_factor_on_output &&
            routed_scaling_factor > 0.0
        ? static_cast<float>(routed_scaling_factor)
        : 1.0f;
    output_ptr[idx] = (my_stored_prob / output_sum) * route_scale;
    indices_ptr[idx] = my_stored_idx;
  }
}

template <int VPT_, int NUM_EXPERTS_, int THREADS_PER_ROW_, int ROWS_PER_WARP_, int ROWS_PER_CTA_, int WARPS_PER_CTA_>
struct KernelParams {
 static constexpr int VPT = VPT_;
 static constexpr int NUM_EXPERTS = NUM_EXPERTS_;
 static constexpr int THREADS_PER_ROW = THREADS_PER_ROW_;
 static constexpr int ROWS_PER_WARP = ROWS_PER_WARP_;
 static constexpr int ROWS_PER_CTA = ROWS_PER_CTA_;
 static constexpr int WARPS_PER_CTA = WARPS_PER_CTA_;
};

template <typename T, typename T_bias, typename Params, int VPT_LOCAL, int NUM_EXPERTS, int TOPK>
__global__ void moe_fused_gate_kernel_gourp1(
  void* input,
  void* bias,
  float* output_ptr,
  void* indices_ptr,
  int64_t num_rows,
  int64_t n_share_experts_fusion,
  double routed_scaling_factor,
  bool apply_routed_scaling_factor_on_output,
  bool output_indices_int64,
  const int32_t* num_token_non_padded_i32,
  const int64_t* num_token_non_padded_i64,
  Params params) 
{
  constexpr float Negative_inf = -FLT_MAX;

  int tidx = threadIdx.x;
  int group_row = tidx / params.THREADS_PER_ROW; 
  int thread_row = blockIdx.x * params.ROWS_PER_CTA + group_row;
  
  if (thread_row >= num_rows) {
      return;
  }

  auto* input_ptr = reinterpret_cast<T*>(input);
  auto* bias_ptr = reinterpret_cast<T_bias*>(bias);
  
  auto* thread_row_input = input_ptr + thread_row * NUM_EXPERTS;
  auto* thread_row_bias = bias_ptr; 

  int thread_group_idx = tidx % params.THREADS_PER_ROW;
  int start_col = thread_group_idx * VPT_LOCAL;

  float scores_chunk[VPT_LOCAL];
  float row_chunk[VPT_LOCAL];

  constexpr int EFFECTIVE_THREADS = NUM_EXPERTS / VPT_LOCAL;
  
  if (thread_group_idx < EFFECTIVE_THREADS) {
      using VecT = AlignedArray<T, VPT_LOCAL>;
      using VecBias = AlignedArray<T_bias, VPT_LOCAL>;

      VecT input_vec = *reinterpret_cast<VecT*>(thread_row_input + start_col);
      VecBias bias_vec = *reinterpret_cast<VecBias*>(thread_row_bias + start_col);

      #pragma unroll
      for(int i=0; i < VPT_LOCAL; ++i) {
          float in = static_cast<float>(input_vec[i]);
          float b = static_cast<float>(bias_vec[i]);
          float prob = 1.0f / (1.0f + exp_func(-in)); 
          row_chunk[i] = prob; 
          scores_chunk[i] = b + prob; 
      }
  } else {
      #pragma unroll
      for(int i=0; i < VPT_LOCAL; ++i) {
          scores_chunk[i] = Negative_inf;
          row_chunk[i] = 0.0f; 
      }
  }

  float my_stored_prob = 0.0f;
  int my_stored_idx = 0;
  float output_sum = 0.0f;
  
  int topk_routed = TOPK - n_share_experts_fusion;

  #pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    float local_max = Negative_inf;
    int local_idx = (thread_group_idx < EFFECTIVE_THREADS) ? start_col : 0;
  
    #pragma unroll
    for (int i = 0; i < VPT_LOCAL; ++i) {
      if (scores_chunk[i] > local_max) {
        local_max = scores_chunk[i];
        local_idx = start_col + i;
      }
    }

    float global_max_val = local_max;
    int global_best_expert_id = local_idx;

    #pragma unroll
    for (int mask = params.THREADS_PER_ROW / 2; mask > 0; mask >>= 1) {
      float other_max = VLLM_SHFL_XOR_SYNC_WIDTH(global_max_val, mask, params.THREADS_PER_ROW);
      int other_expert = VLLM_SHFL_XOR_SYNC_WIDTH(global_best_expert_id, mask, params.THREADS_PER_ROW);
      // Every lane must agree on the same winning expert, including ties.
      // Otherwise each tied lane can invalidate a different expert in this
      // iteration and later iterations skip valid top-k candidates.
      if (other_max > global_max_val ||
          (other_max == global_max_val &&
           other_expert < global_best_expert_id)) {
            global_max_val = other_max;
            global_best_expert_id = other_expert;
      }
    }
    int winner_thread = global_best_expert_id / VPT_LOCAL;
    int winner_offset = global_best_expert_id % VPT_LOCAL;
    
    float best_prob_val = 0.0f;
  
    if (thread_group_idx == winner_thread) {
       scores_chunk[winner_offset] = Negative_inf;
       best_prob_val = row_chunk[winner_offset];
    }
    
    float best_prob = VLLM_SHFL_BCAST_SYNC_WIDTH(best_prob_val, winner_thread, params.THREADS_PER_ROW);

    if (k < topk_routed) {
        output_sum += best_prob;
    }

    if (thread_group_idx == k) {
      my_stored_prob = best_prob;
      my_stored_idx = global_best_expert_id;
    }
  }

  if (n_share_experts_fusion > 0 && thread_group_idx >= topk_routed && thread_group_idx < TOPK) {
      int share_offset = thread_group_idx - topk_routed;
      my_stored_idx = NUM_EXPERTS + share_offset; 
      my_stored_prob = output_sum / (routed_scaling_factor > 0.0
          ? static_cast<float>(routed_scaling_factor)
          : 1.0f);
  }

  if (thread_group_idx < TOPK) { 
    int const out_idx = TOPK * thread_row + thread_group_idx;
    bool is_padded = false;
    if (num_token_non_padded_i32 != nullptr) {
      is_padded =
          thread_row >= static_cast<int64_t>(*num_token_non_padded_i32);
    } else if (num_token_non_padded_i64 != nullptr) {
      is_padded = thread_row >= *num_token_non_padded_i64;
    }
    // Scaling is an API option, not a property of the expert count.  In
    // particular, HY V4 uses 256 experts with routed_scaling_factor=2.827.
    float route_scale = apply_routed_scaling_factor_on_output &&
            routed_scaling_factor > 0.0
        ? static_cast<float>(routed_scaling_factor)
        : 1.0f;
    output_ptr[out_idx] =
        is_padded ? 0.0f : (my_stored_prob / output_sum) * route_scale;
    int64_t const final_idx =
        is_padded ? -1LL : static_cast<int64_t>(my_stored_idx);
    if (output_indices_int64) {
      static_cast<int64_t*>(indices_ptr)[out_idx] = final_idx;
    } else {
      static_cast<int32_t*>(indices_ptr)[out_idx] =
          static_cast<int32_t>(final_idx);
    }
  }
}

// Kimi-K3 uses one routing group with 896 experts and selects 16 routed
// experts.  The generic dynamic implementation assigns 224 values to each of
// four lanes for this shape, while its per-lane scratch space only holds eight
// values.  Use a full wave instead: each lane owns 14 contiguous experts.
template <typename T, typename T_bias, int WARPS_PER_BLOCK>
__global__ void moe_fused_gate_kernel_k3_896_group1_top16(
    const void* input,
    const void* bias,
    float* output_ptr,
    int32_t* indices_ptr,
    int64_t num_rows,
    float routed_scaling_factor,
    bool apply_routed_scaling_factor_on_output) {
  constexpr int NUM_EXPERTS = 896;
  constexpr int TOPK = 16;
  constexpr int VPT = NUM_EXPERTS / WARP_SIZE;
  constexpr float NEG_INF = -FLT_MAX;
  static_assert(NUM_EXPERTS % WARP_SIZE == 0,
                "K3 expert count must divide evenly across a wave");

  const int tidx = threadIdx.x;
  const int wave_in_block = tidx / WARP_SIZE;
  const int lane = tidx % WARP_SIZE;
  const int64_t row = blockIdx.x * WARPS_PER_BLOCK + wave_in_block;
  if (row >= num_rows) {
    return;
  }

  const auto* input_ptr = reinterpret_cast<const T*>(input);
  const auto* bias_ptr = reinterpret_cast<const T_bias*>(bias);
  const auto* row_input = input_ptr + row * NUM_EXPERTS;
  const int start_col = lane * VPT;

  float probabilities[VPT];
  float selection_scores[VPT];
  #pragma unroll
  for (int i = 0; i < VPT; ++i) {
    const float probability =
        1.0f / (1.0f + exp_func(-static_cast<float>(row_input[start_col + i])));
    probabilities[i] = probability;
    selection_scores[i] = probability + static_cast<float>(bias_ptr[start_col + i]);
  }

  float selected_weight = 0.0f;
  int selected_expert = 0;
  float selected_weight_sum = 0.0f;

  #pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    float local_best = NEG_INF;
    int local_expert = start_col;
    #pragma unroll
    for (int i = 0; i < VPT; ++i) {
      if (selection_scores[i] > local_best) {
        local_best = selection_scores[i];
        local_expert = start_col + i;
      }
    }

    float best_score = local_best;
    int best_expert = local_expert;
    #pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
      const float other_score = VLLM_SHFL_XOR_SYNC(best_score, mask);
      const int other_expert = VLLM_SHFL_XOR_SYNC(best_expert, mask);
      if (other_score > best_score ||
          (other_score == best_score && other_expert < best_expert)) {
        best_score = other_score;
        best_expert = other_expert;
      }
    }

    const int winner_lane = best_expert / VPT;
    const int winner_offset = best_expert % VPT;
    float winner_weight = 0.0f;
    if (lane == winner_lane) {
      winner_weight = probabilities[winner_offset];
      selection_scores[winner_offset] = NEG_INF;
    }
    winner_weight = VLLM_SHFL_BCAST_SYNC_WIDTH(
        winner_weight, winner_lane, WARP_SIZE);
    selected_weight_sum += winner_weight;

    if (lane == k) {
      selected_weight = winner_weight;
      selected_expert = best_expert;
    }
  }

  if (lane < TOPK) {
    const float scale = apply_routed_scaling_factor_on_output
        ? routed_scaling_factor
        : 1.0f;
    const int64_t out_idx = row * TOPK + lane;
    output_ptr[out_idx] = selected_weight / selected_weight_sum * scale;
    indices_ptr[out_idx] = selected_expert;
  }
}

template <
    typename T,
    typename T_bias,
    int TOPK,
    int WARPS_PER_BLOCK,
    int VPT_LOCAL,
    bool CACHE_FIRST_TWO>
__global__ void moe_fused_gate_kernel_254_group2(
  void* input,
  void* bias,
  float* output_ptr,
  int32_t* indices_ptr,
  int64_t num_rows,
  int64_t topk_group,
  double routed_scaling_factor,
  bool apply_routed_scaling_factor_on_output)
{
  constexpr int NUM_EXPERTS = 254;
  constexpr int NUM_EXPERT_GROUPS = 2;
  constexpr int EXPERTS_PER_GROUP = NUM_EXPERTS / NUM_EXPERT_GROUPS;
  constexpr int THREADS_PER_GROUP =
      (EXPERTS_PER_GROUP + VPT_LOCAL - 1) / VPT_LOCAL;
  constexpr int THREADS_PER_ROW = NUM_EXPERT_GROUPS * THREADS_PER_GROUP;
  constexpr int ROWS_PER_WARP = WARP_SIZE / THREADS_PER_ROW;
  constexpr int ROWS_PER_BLOCK = WARPS_PER_BLOCK * ROWS_PER_WARP;
  constexpr int SHARED_EXPERTS = 2;
  constexpr int TOPK_ROUTED = TOPK - SHARED_EXPERTS;
  constexpr float Negative_inf = -FLT_MAX;

  const int tidx = threadIdx.x;
  const int wave_in_block = tidx / WARP_SIZE;
  const int lane_in_wave = tidx % WARP_SIZE;
  const int row_in_wave = lane_in_wave / THREADS_PER_ROW;
  const int lane = lane_in_wave % THREADS_PER_ROW;
  const int row_in_block =
      wave_in_block * ROWS_PER_WARP + row_in_wave;
  const int thread_row = blockIdx.x * ROWS_PER_BLOCK + row_in_block;
  if (thread_row >= num_rows) {
    return;
  }

  const int expert_group = lane / THREADS_PER_GROUP;
  const int lane_in_group = lane % THREADS_PER_GROUP;
  const int group_start = expert_group * EXPERTS_PER_GROUP;
  const int group_end = group_start + EXPERTS_PER_GROUP;
  const int start_col = group_start + lane_in_group * VPT_LOCAL;

  auto* input_ptr = reinterpret_cast<T*>(input);
  auto* bias_ptr = reinterpret_cast<T_bias*>(bias);
  auto* row_input = input_ptr + thread_row * NUM_EXPERTS;

  float scores_chunk[VPT_LOCAL];
  float row_chunk[VPT_LOCAL];
  float local_top1 = Negative_inf;
  float local_top2 = Negative_inf;
  int local_top1_idx = start_col;
  int local_top2_idx = start_col;

  #pragma unroll
  for (int i = 0; i < VPT_LOCAL; ++i) {
    const int expert_idx = start_col + i;
    if (expert_idx < group_end) {
      const float prob =
          1.0f / (1.0f + exp_func(-static_cast<float>(row_input[expert_idx])));
      row_chunk[i] = prob;
      scores_chunk[i] = prob + static_cast<float>(bias_ptr[expert_idx]);
    } else {
      row_chunk[i] = 0.0f;
      scores_chunk[i] = Negative_inf;
    }
    const float score = scores_chunk[i];
    if (score > local_top1) {
      local_top2 = local_top1;
      local_top1 = score;
      if constexpr (CACHE_FIRST_TWO) {
        local_top2_idx = local_top1_idx;
        local_top1_idx = expert_idx;
      }
    } else if (score > local_top2) {
      local_top2 = score;
      if constexpr (CACHE_FIRST_TWO) {
        local_top2_idx = expert_idx;
      }
    }
  }

  float group_top1 = local_top1;
  float group_top2 = local_top2;
  #pragma unroll
  for (int mask = 1; mask < THREADS_PER_GROUP; mask <<= 1) {
    const float other_top1 =
        VLLM_SHFL_XOR_SYNC_WIDTH(group_top1, mask, THREADS_PER_GROUP);
    const float other_top2 =
        VLLM_SHFL_XOR_SYNC_WIDTH(group_top2, mask, THREADS_PER_GROUP);
    const float old_top1 = group_top1;
    group_top1 = fmaxf(old_top1, other_top1);
    group_top2 =
        fmaxf(fminf(old_top1, other_top1), fmaxf(group_top2, other_top2));
  }

  const float group_score = group_top1 + group_top2;
  const float other_group_score =
      VLLM_SHFL_XOR_SYNC_WIDTH(group_score, THREADS_PER_GROUP, THREADS_PER_ROW);
  const bool group_selected =
      topk_group == NUM_EXPERT_GROUPS ||
      group_score > other_group_score ||
      (group_score == other_group_score && expert_group == 0);

  if (!group_selected) {
    local_top1 = Negative_inf;
    local_top2 = Negative_inf;
    #pragma unroll
    for (int i = 0; i < VPT_LOCAL; ++i) {
      scores_chunk[i] = Negative_inf;
    }
  }

  float my_stored_prob = 0.0f;
  int my_stored_idx = 0;
  float output_sum = 0.0f;

  if constexpr (CACHE_FIRST_TWO) {
    if constexpr (TOPK_ROUTED > 0) {
      float global_max = local_top1;
      int global_best_expert = local_top1_idx;
      #pragma unroll
      for (int mask = THREADS_PER_ROW / 2; mask > 0; mask >>= 1) {
        const float other_max =
            VLLM_SHFL_XOR_SYNC_WIDTH(global_max, mask, THREADS_PER_ROW);
        const int other_expert =
            VLLM_SHFL_XOR_SYNC_WIDTH(global_best_expert, mask, THREADS_PER_ROW);
        if (other_max > global_max ||
            (other_max == global_max && other_expert < global_best_expert)) {
          global_max = other_max;
          global_best_expert = other_expert;
        }
      }

      const int winner_group = global_best_expert / EXPERTS_PER_GROUP;
      const int winner_group_offset =
          global_best_expert - winner_group * EXPERTS_PER_GROUP;
      const int winner_lane =
          winner_group * THREADS_PER_GROUP + winner_group_offset / VPT_LOCAL;
      const int winner_offset = winner_group_offset % VPT_LOCAL;

      float best_prob_value = 0.0f;
      if (lane == winner_lane) {
        best_prob_value = row_chunk[winner_offset];
        scores_chunk[winner_offset] = Negative_inf;
        local_top1 = Negative_inf;
      }
      const float best_prob = VLLM_SHFL_BCAST_SYNC_WIDTH(
          best_prob_value, winner_lane, THREADS_PER_ROW);
      output_sum += best_prob;

      if (lane == 0) {
        my_stored_prob = best_prob;
        my_stored_idx = global_best_expert;
      }
    }

    if constexpr (TOPK_ROUTED > 1) {
      float global_max = local_top1 == Negative_inf ? local_top2 : local_top1;
      int global_best_expert =
          local_top1 == Negative_inf ? local_top2_idx : local_top1_idx;
      #pragma unroll
      for (int mask = THREADS_PER_ROW / 2; mask > 0; mask >>= 1) {
        const float other_max =
            VLLM_SHFL_XOR_SYNC_WIDTH(global_max, mask, THREADS_PER_ROW);
        const int other_expert =
            VLLM_SHFL_XOR_SYNC_WIDTH(global_best_expert, mask, THREADS_PER_ROW);
        if (other_max > global_max ||
            (other_max == global_max && other_expert < global_best_expert)) {
          global_max = other_max;
          global_best_expert = other_expert;
        }
      }

      const int winner_group = global_best_expert / EXPERTS_PER_GROUP;
      const int winner_group_offset =
          global_best_expert - winner_group * EXPERTS_PER_GROUP;
      const int winner_lane =
          winner_group * THREADS_PER_GROUP + winner_group_offset / VPT_LOCAL;
      const int winner_offset = winner_group_offset % VPT_LOCAL;

      float best_prob_value = 0.0f;
      if (lane == winner_lane) {
        best_prob_value = row_chunk[winner_offset];
        scores_chunk[winner_offset] = Negative_inf;
      }
      const float best_prob = VLLM_SHFL_BCAST_SYNC_WIDTH(
          best_prob_value, winner_lane, THREADS_PER_ROW);
      output_sum += best_prob;

      if (lane == 1) {
        my_stored_prob = best_prob;
        my_stored_idx = global_best_expert;
      }
    }

    #pragma unroll
    for (int k = 2; k < TOPK_ROUTED; ++k) {
      float local_max = Negative_inf;
      int local_idx = start_col;
      #pragma unroll
      for (int i = 0; i < VPT_LOCAL; ++i) {
        if (scores_chunk[i] > local_max) {
          local_max = scores_chunk[i];
          local_idx = start_col + i;
        }
      }

      float global_max = local_max;
      int global_best_expert = local_idx;
      #pragma unroll
      for (int mask = THREADS_PER_ROW / 2; mask > 0; mask >>= 1) {
        const float other_max =
            VLLM_SHFL_XOR_SYNC_WIDTH(global_max, mask, THREADS_PER_ROW);
        const int other_expert =
            VLLM_SHFL_XOR_SYNC_WIDTH(global_best_expert, mask, THREADS_PER_ROW);
        if (other_max > global_max ||
            (other_max == global_max && other_expert < global_best_expert)) {
          global_max = other_max;
          global_best_expert = other_expert;
        }
      }

      const int winner_group = global_best_expert / EXPERTS_PER_GROUP;
      const int winner_group_offset =
          global_best_expert - winner_group * EXPERTS_PER_GROUP;
      const int winner_lane =
          winner_group * THREADS_PER_GROUP + winner_group_offset / VPT_LOCAL;
      const int winner_offset = winner_group_offset % VPT_LOCAL;

      float best_prob_value = 0.0f;
      if (lane == winner_lane) {
        best_prob_value = row_chunk[winner_offset];
        scores_chunk[winner_offset] = Negative_inf;
      }
      const float best_prob = VLLM_SHFL_BCAST_SYNC_WIDTH(
          best_prob_value, winner_lane, THREADS_PER_ROW);
      output_sum += best_prob;

      if (lane == k) {
        my_stored_prob = best_prob;
        my_stored_idx = global_best_expert;
      }
    }
  } else {
    #pragma unroll
    for (int k = 0; k < TOPK_ROUTED; ++k) {
      float local_max = Negative_inf;
      int local_idx = start_col;
      #pragma unroll
      for (int i = 0; i < VPT_LOCAL; ++i) {
        if (scores_chunk[i] > local_max) {
          local_max = scores_chunk[i];
          local_idx = start_col + i;
        }
      }

      float global_max = local_max;
      int global_best_expert = local_idx;
      #pragma unroll
      for (int mask = THREADS_PER_ROW / 2; mask > 0; mask >>= 1) {
        const float other_max =
            VLLM_SHFL_XOR_SYNC_WIDTH(global_max, mask, THREADS_PER_ROW);
        const int other_expert =
            VLLM_SHFL_XOR_SYNC_WIDTH(global_best_expert, mask, THREADS_PER_ROW);
        if (other_max > global_max ||
            (other_max == global_max && other_expert < global_best_expert)) {
          global_max = other_max;
          global_best_expert = other_expert;
        }
      }

      const int winner_group = global_best_expert / EXPERTS_PER_GROUP;
      const int winner_group_offset =
          global_best_expert - winner_group * EXPERTS_PER_GROUP;
      const int winner_lane =
          winner_group * THREADS_PER_GROUP + winner_group_offset / VPT_LOCAL;
      const int winner_offset = winner_group_offset % VPT_LOCAL;

      float best_prob_value = 0.0f;
      if (lane == winner_lane) {
        best_prob_value = row_chunk[winner_offset];
        scores_chunk[winner_offset] = Negative_inf;
      }
      const float best_prob = VLLM_SHFL_BCAST_SYNC_WIDTH(
          best_prob_value, winner_lane, THREADS_PER_ROW);
      output_sum += best_prob;

      if (lane == k) {
        my_stored_prob = best_prob;
        my_stored_idx = global_best_expert;
      }
    }
  }

  if (lane >= TOPK_ROUTED && lane < TOPK) {
    const int shared_offset = lane - TOPK_ROUTED;
    const float share_scale = routed_scaling_factor > 0.0
        ? static_cast<float>(routed_scaling_factor)
        : 1.0f;
    my_stored_prob = output_sum / share_scale;
    my_stored_idx = NUM_EXPERTS + shared_offset;
  }

  if (lane < TOPK) {
    const int out_idx = TOPK * thread_row + lane;
    const float route_scale = apply_routed_scaling_factor_on_output &&
            routed_scaling_factor > 0.0
        ? static_cast<float>(routed_scaling_factor)
        : 1.0f;
    output_ptr[out_idx] = (my_stored_prob / output_sum) * route_scale;
    indices_ptr[out_idx] = my_stored_idx;
  }
}

template <
   typename T,
   typename T_bias, 
   int VPT, 
   int NUM_EXPERTS,
   int THREADS_PER_ROW, 
   int ROWS_PER_WARP,
   int ROWS_PER_CTA,
   int WARPS_PER_CTA>
__global__ void moe_fused_gate_kernel(
   void* input,
   void* bias,
   float* output_ptr,
   int32_t* indices_ptr,
   int64_t num_rows,
   int64_t topk_group,
   int64_t topk,
   int64_t n_share_experts_fusion,
   double routed_scaling_factor,
   bool apply_routed_scaling_factor_on_output) {
 KernelParams<VPT, NUM_EXPERTS, THREADS_PER_ROW, ROWS_PER_WARP, ROWS_PER_CTA, WARPS_PER_CTA> params;
    if (NUM_EXPERTS == 384) {
      moe_fused_gate_impl_expert_384<T, T_bias, decltype(params), VPT>(
          input,
          bias,
          output_ptr,
          indices_ptr,
          num_rows,
          topk_group,
          topk,
          n_share_experts_fusion,
          routed_scaling_factor,
          apply_routed_scaling_factor_on_output,
          params);
  } else {
    moe_fused_gate_impl<T, T_bias, decltype(params)>(
          input,
          bias,
          output_ptr,
          indices_ptr,
          num_rows,
          topk_group,
          topk,
          n_share_experts_fusion,
          routed_scaling_factor,
          apply_routed_scaling_factor_on_output,
          params);
  }
}

// Macro to compute compile-time constants and launch the kernel.
#define LAUNCH_MOE_GATE_CONFIG(T, T_bias, EXPERTS, EXPERT_GROUP) \
 do {               \
   constexpr int N_WARP = 2;\
   constexpr int VPT_PER_GROUP = (EXPERTS) / (EXPERT_GROUP);    \
   constexpr int VPT_PER_THREAD = VPT_PER_GROUP / 4;      \
   /* threads per row 变成了之前的四倍*/ \
   constexpr int THREADS_PER_ROW_NEW = (EXPERT_GROUP) * 4;    \
   constexpr int ROWS_PER_WARP = ((THREADS_PER_ROW_NEW) <= WARP_SIZE) ? (WARP_SIZE / (THREADS_PER_ROW_NEW)) : 1; \
   constexpr int ROWS_PER_CTA = WARPS_PER_CTA * ROWS_PER_WARP; \
   moe_fused_gate_kernel<T, T_bias, VPT_PER_THREAD, EXPERTS, THREADS_PER_ROW_NEW, ROWS_PER_WARP, ROWS_PER_CTA, WARPS_PER_CTA> \
     <<<num_blocks, block_dim, 0, stream>>>( \
       input.data_ptr(),          \
       bias.data_ptr(),          \
       output.data_ptr<float>(),        \
       indices.data_ptr<int32_t>(),      \
       num_rows,              \
       topk_group,            \
       topk,                \
       n_share_experts_fusion,        \
       routed_scaling_factor,         \
       apply_routed_scaling_factor_on_output); \
   dispatched = true;              \
 } while (0)

 #define LAUNCH_MOE_GATE_OPT_NE1(T, T_bias, EXPERTS_VAL, THREADS_PER_ROW_VAL, VPT_VAL, N_WARP_VAL) \
 do { \
   constexpr int N_WARP = N_WARP_VAL; \
   constexpr int THREADS_PER_ROW = THREADS_PER_ROW_VAL; \
   constexpr int VPT = VPT_VAL; \
   constexpr int EXPERTS = EXPERTS_VAL; \
   constexpr int ROWS_PER_WARP = WARP_SIZE / THREADS_PER_ROW; \
   constexpr int ROWS_PER_CTA = N_WARP * ROWS_PER_WARP; \
   dim3 block_dim_spec(WARP_SIZE*N_WARP); \
   int64_t num_blocks_spec = (num_rows + ROWS_PER_CTA - 1) / ROWS_PER_CTA; \
   KernelParams<VPT, EXPERTS, THREADS_PER_ROW, ROWS_PER_WARP, ROWS_PER_CTA, N_WARP> params_spec; \
    if (topk == 7) { \
        moe_fused_gate_kernel_gourp1<T, T_bias, decltype(params_spec), VPT, EXPERTS, 7> \
          <<<num_blocks_spec, block_dim_spec, 0, stream>>>( \
            input.data_ptr(),          \
            bias.data_ptr(),          \
            output.data_ptr<float>(),        \
            indices.data_ptr(),       \
            num_rows,              \
            n_share_experts_fusion,        \
            routed_scaling_factor, \
            apply_routed_scaling_factor_on_output, \
            output_indices_int64, \
            num_token_non_padded_i32, \
            num_token_non_padded_i64, \
            params_spec);        \
    } else if (topk == 8) { \
        moe_fused_gate_kernel_gourp1<T, T_bias, decltype(params_spec), VPT, EXPERTS, 8> \
          <<<num_blocks_spec, block_dim_spec, 0, stream>>>( \
            input.data_ptr(),          \
           bias.data_ptr(),          \
           output.data_ptr<float>(),        \
           indices.data_ptr(),       \
           num_rows,              \
            n_share_experts_fusion,        \
            routed_scaling_factor, \
            apply_routed_scaling_factor_on_output, \
            output_indices_int64, \
            num_token_non_padded_i32, \
            num_token_non_padded_i64, \
            params_spec);        \
    } else if (topk == 14) { \
        moe_fused_gate_kernel_gourp1<T, T_bias, decltype(params_spec), VPT, EXPERTS, 14> \
          <<<num_blocks_spec, block_dim_spec, 0, stream>>>( \
            input.data_ptr(),          \
            bias.data_ptr(),          \
            output.data_ptr<float>(),        \
            indices.data_ptr(),       \
            num_rows,              \
            n_share_experts_fusion,        \
            routed_scaling_factor, \
            apply_routed_scaling_factor_on_output, \
            output_indices_int64, \
            num_token_non_padded_i32, \
            num_token_non_padded_i64, \
            params_spec);        \
    } else if (topk == 22) { \
        moe_fused_gate_kernel_gourp1<T, T_bias, decltype(params_spec), VPT, EXPERTS, 22> \
         <<<num_blocks_spec, block_dim_spec, 0, stream>>>( \
           input.data_ptr(),          \
           bias.data_ptr(),          \
           output.data_ptr<float>(),        \
           indices.data_ptr(),       \
           num_rows,              \
           n_share_experts_fusion,        \
           routed_scaling_factor, \
           apply_routed_scaling_factor_on_output, \
           output_indices_int64, \
           num_token_non_padded_i32, \
           num_token_non_padded_i64, \
           params_spec);        \
   } \
    dispatched = true; \
  } while (0)

 #define LAUNCH_MOE_GATE_254_GROUP2(T, T_bias, TOPK_VAL) \
 do { \
   constexpr int TOPK_C = TOPK_VAL; \
   constexpr int WARPS_PER_BLOCK = 2; \
   dim3 block_dim_spec(WARP_SIZE * WARPS_PER_BLOCK); \
   if (num_rows < 512 || (TOPK_C == 7 && num_rows >= 8192)) { \
     constexpr int VPT = 4; \
     constexpr int ROWS_PER_BLOCK = WARPS_PER_BLOCK; \
     int64_t num_blocks_spec = \
         (num_rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK; \
     moe_fused_gate_kernel_254_group2< \
         T, T_bias, TOPK_C, WARPS_PER_BLOCK, VPT, false> \
       <<<num_blocks_spec, block_dim_spec, 0, stream>>>( \
         input.data_ptr(), \
         bias.data_ptr(), \
         output.data_ptr<float>(), \
         indices.data_ptr<int32_t>(), \
         num_rows, \
         topk_group, \
         routed_scaling_factor, \
         apply_routed_scaling_factor_on_output); \
   } else { \
     constexpr int VPT = 8; \
     constexpr int ROWS_PER_BLOCK = WARPS_PER_BLOCK * 2; \
     int64_t num_blocks_spec = \
         (num_rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK; \
     moe_fused_gate_kernel_254_group2< \
         T, T_bias, TOPK_C, WARPS_PER_BLOCK, VPT, true> \
       <<<num_blocks_spec, block_dim_spec, 0, stream>>>( \
         input.data_ptr(), \
         bias.data_ptr(), \
         output.data_ptr<float>(), \
         indices.data_ptr<int32_t>(), \
         num_rows, \
         topk_group, \
         routed_scaling_factor, \
         apply_routed_scaling_factor_on_output); \
   } \
   dispatched = true; \
 } while (0)

// 16-lane DPP single-group MoE gate for gfx938: eliminates scratch arrays and
// LDS/sub-warp shuffle overhead via unrolled compare-clear and DPP butterfly.
constexpr int kDppLanes = 16;
constexpr int kDppRowsPerBlock = 4;
constexpr float kDppLog2e = 1.44269504089f;

template <typename T, int N>
__device__ __forceinline__ void load_float_16b(
    const T* __restrict__ p,
    float (&v)[N]) {
  constexpr int kChunks = N * sizeof(T) / 16;
  static_assert(N * sizeof(T) % 16 == 0, "16B aligned lane slices only");
  uint4 raw[kChunks];
  #pragma unroll
  for (int i = 0; i < kChunks; ++i) {
    raw[i] = reinterpret_cast<const uint4*>(p)[i];
  }
  if constexpr (sizeof(T) == 4) {
    const float* f = reinterpret_cast<const float*>(raw);
    #pragma unroll
    for (int i = 0; i < N; ++i) {
      v[i] = f[i];
    }
  } else {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(raw);
    #pragma unroll
    for (int i = 0; i < N; ++i) {
      v[i] = __uint_as_float(static_cast<uint32_t>(h[i]) << 16);
    }
  }
}

__device__ __forceinline__ uint32_t dpp_ord_key(float f) {
  if (f == 0.0f) f = 0.0f;
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

#if defined(__gfx938__)
template <int Ctrl>
__device__ __forceinline__ uint32_t gate_dpp(uint32_t v) {
  return static_cast<uint32_t>(
      __builtin_amdgcn_update_dpp(0, static_cast<int>(v), Ctrl, 0xF, 0xF, false));
}

template <int Ctrl>
__device__ __forceinline__ void gate_max_step(
    uint32_t& hi,
    uint32_t& lo,
    float& p) {
  const uint32_t ohi = gate_dpp<Ctrl>(hi);
  const uint32_t olo = gate_dpp<Ctrl>(lo);
  const float op = __uint_as_float(gate_dpp<Ctrl>(__float_as_uint(p)));
  const uint64_t mine = (static_cast<uint64_t>(hi) << 32) | lo;
  const uint64_t other = (static_cast<uint64_t>(ohi) << 32) | olo;
  if (other > mine) {
    hi = ohi;
    lo = olo;
    p = op;
  }
}
#endif

template <typename TL, typename TB, int E, int K>
__global__ __launch_bounds__(kDppLanes * kDppRowsPerBlock)
void moe_gate_topk_dpp_kernel(
    const TL* __restrict__ logits,
    const TB* __restrict__ bias,
    float* __restrict__ weights,
    void* __restrict__ ids,
    int64_t rows,
    float route_scale,
    bool output_indices_int64,
    const int32_t* __restrict__ non_padded_i32,
    const int64_t* __restrict__ non_padded_i64) {
#if defined(__gfx938__)
  constexpr int V = E / kDppLanes;
  const int lane = threadIdx.x % kDppLanes;
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * kDppRowsPerBlock +
      threadIdx.x / kDppLanes;
  // Trailing lanes stay active on row 0 so every 16-lane DPP row stays full.
  const int64_t r = row < rows ? row : 0;
  const int start = lane * V;

  float score[V];
  float prob[V];
  {
    float x[V];
    float b[V];
    load_float_16b(logits + r * E + start, x);
    load_float_16b(bias + start, b);
    #pragma unroll
    for (int i = 0; i < V; ++i) {
      prob[i] = 1.0f / (1.0f + __builtin_amdgcn_exp2f(-x[i] * kDppLog2e));
      score[i] = b[i] + prob[i];
    }
  }

  float sum = 0.0f;
  float my_prob = 0.0f;
  int my_id = 0;
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    float best = -FLT_MAX;
    float best_prob = prob[0];
    int best_id = start;
    #pragma unroll
    for (int i = 0; i < V; ++i) {
      if (score[i] > best) {
        best = score[i];
        best_id = start + i;
        best_prob = prob[i];
      }
    }
    uint32_t hi = dpp_ord_key(best);
    uint32_t lo = ~static_cast<uint32_t>(best_id);
    gate_max_step<0x128>(hi, lo, best_prob);  // row_ror:8
    gate_max_step<0x124>(hi, lo, best_prob);  // row_ror:4
    gate_max_step<0x4E>(hi, lo, best_prob);   // quad_perm [2,3,0,1]
    gate_max_step<0xB1>(hi, lo, best_prob);   // quad_perm [1,0,3,2]
    const int winner = static_cast<int>(~lo);
    const int off = winner - start;
    #pragma unroll
    for (int i = 0; i < V; ++i) {
      score[i] = (off == i) ? -FLT_MAX : score[i];
    }
    sum += best_prob;
    if (lane == k) {
      my_prob = best_prob;
      my_id = winner;
    }
  }

  if (row < rows && lane < K) {
    const int64_t o = row * K + lane;
    bool pad = false;
    if (non_padded_i32 != nullptr) {
      pad = row >= static_cast<int64_t>(*non_padded_i32);
    } else if (non_padded_i64 != nullptr) {
      pad = row >= *non_padded_i64;
    }
    weights[o] = pad ? 0.0f : (my_prob / sum) * route_scale;
    const int64_t final_id = pad ? -1LL : static_cast<int64_t>(my_id);
    if (output_indices_int64) {
      static_cast<int64_t*>(ids)[o] = final_id;
    } else {
      static_cast<int32_t*>(ids)[o] = static_cast<int32_t>(final_id);
    }
  }
#endif
}

template <typename TL, typename TB, int E>
void launch_moe_gate_dpp_e(
    const void* x,
    const void* b,
    float* wp,
    void* ip,
    int64_t rows,
    int64_t topk,
    float route_scale,
    bool output_indices_int64,
    const int32_t* np_i32,
    const int64_t* np_i64,
    cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned int>((rows + kDppRowsPerBlock - 1) / kDppRowsPerBlock));
  const dim3 block(kDppLanes * kDppRowsPerBlock);
  const auto* xl = reinterpret_cast<const TL*>(x);
  const auto* bl = reinterpret_cast<const TB*>(b);
  switch (topk) {
    case 7:
      moe_gate_topk_dpp_kernel<TL, TB, E, 7><<<grid, block, 0, stream>>>(
          xl, bl, wp, ip, rows, route_scale, output_indices_int64, np_i32, np_i64);
      break;
    case 8:
      moe_gate_topk_dpp_kernel<TL, TB, E, 8><<<grid, block, 0, stream>>>(
          xl, bl, wp, ip, rows, route_scale, output_indices_int64, np_i32, np_i64);
      break;
    case 14:
      moe_gate_topk_dpp_kernel<TL, TB, E, 14><<<grid, block, 0, stream>>>(
          xl, bl, wp, ip, rows, route_scale, output_indices_int64, np_i32, np_i64);
      break;
    default:
      TORCH_CHECK(false, "moe_gate_topk_dpp: unsupported topk ", topk);
  }
}

template <typename TL, typename TB>
void launch_moe_gate_dpp_t(
    const torch::Tensor& input,
    const torch::Tensor& bias,
    torch::Tensor& output,
    torch::Tensor& indices,
    int64_t topk,
    float route_scale,
    bool output_indices_int64,
    const int32_t* np_i32,
    const int64_t* np_i64,
    cudaStream_t stream) {
  const int64_t rows = input.size(0);
  const void* x = input.data_ptr();
  const void* b = bias.data_ptr();
  float* wp = output.data_ptr<float>();
  void* ip = indices.data_ptr();
  switch (input.size(1)) {
    case 128:
      launch_moe_gate_dpp_e<TL, TB, 128>(
          x, b, wp, ip, rows, topk, route_scale, output_indices_int64, np_i32, np_i64, stream);
      break;
    case 256:
      launch_moe_gate_dpp_e<TL, TB, 256>(
          x, b, wp, ip, rows, topk, route_scale, output_indices_int64, np_i32, np_i64, stream);
      break;
    case 384:
      launch_moe_gate_dpp_e<TL, TB, 384>(
          x, b, wp, ip, rows, topk, route_scale, output_indices_int64, np_i32, np_i64, stream);
      break;
    case 512:
      launch_moe_gate_dpp_e<TL, TB, 512>(
          x, b, wp, ip, rows, topk, route_scale, output_indices_int64, np_i32, np_i64, stream);
      break;
    default:
      TORCH_CHECK(false, "moe_gate_topk_dpp: unsupported expert count ", input.size(1));
  }
}

#define LAUNCH_MOE_GATE_K3_896_GROUP1_TOP16(T, T_bias) \
 do { \
   constexpr int WARPS_PER_BLOCK_K3 = 4; \
   const dim3 block_dim_k3(WARP_SIZE * WARPS_PER_BLOCK_K3); \
   const int64_t num_blocks_k3 = \
       (num_rows + WARPS_PER_BLOCK_K3 - 1) / WARPS_PER_BLOCK_K3; \
   moe_fused_gate_kernel_k3_896_group1_top16< \
       T, T_bias, WARPS_PER_BLOCK_K3><<<num_blocks_k3, block_dim_k3, 0, stream>>>( \
       input.data_ptr(), \
       bias.data_ptr(), \
       output.data_ptr<float>(), \
       indices.data_ptr<int32_t>(), \
       num_rows, \
       static_cast<float>(routed_scaling_factor), \
       apply_routed_scaling_factor_on_output); \
   dispatched = true; \
 } while (0)

std::vector<torch::Tensor> moe_fused_gate(
   torch::Tensor& input, //[num_tokens,num_expert]
   torch::Tensor& bias,
   int64_t num_expert_group,
   int64_t topk_group,
   int64_t topk,
   int64_t n_share_experts_fusion,
   double routed_scaling_factor,
   bool apply_routed_scaling_factor_on_output,
   bool output_indices_int64,
   torch::optional<torch::Tensor> num_token_non_padded = torch::nullopt) {
 TORCH_CHECK(input.dim() == 2,
             "moe_fused_gate: input must have shape [tokens, experts], got ",
             input.sizes());
 TORCH_CHECK(bias.dim() == 1 && bias.numel() == input.size(1),
             "moe_fused_gate: bias must have shape [experts], got ",
             bias.sizes(), " for input ", input.sizes());
 TORCH_CHECK(input.is_cuda() && bias.is_cuda() &&
                 input.device() == bias.device(),
             "moe_fused_gate: input and bias must be on the same CUDA/ROCm device");
 TORCH_CHECK(input.is_contiguous() && bias.is_contiguous(),
             "moe_fused_gate: input and bias must be contiguous");
 TORCH_CHECK(num_expert_group > 0 && num_expert_group <= input.size(1) &&
                 input.size(1) % num_expert_group == 0,
             "moe_fused_gate: invalid num_expert_group=", num_expert_group,
             " for experts=", input.size(1));
 TORCH_CHECK(topk_group > 0 && topk_group <= num_expert_group,
             "moe_fused_gate: topk_group must be in [1, num_expert_group], got ",
             topk_group, " with num_expert_group=", num_expert_group);
 TORCH_CHECK(topk > 0 && n_share_experts_fusion >= 0 &&
                 n_share_experts_fusion < topk &&
                 topk - n_share_experts_fusion <=
                     (input.size(1) / num_expert_group) * topk_group,
             "moe_fused_gate: invalid topk/shared-expert configuration: topk=",
             topk, ", shared=", n_share_experts_fusion,
             ", experts=", input.size(1), ", groups=", num_expert_group,
             ", topk_group=", topk_group);
 TORCH_CHECK(std::isfinite(routed_scaling_factor),
             "moe_fused_gate: routed_scaling_factor must be finite, got ",
             routed_scaling_factor);

 int64_t num_rows = input.size(0);
 int32_t num_experts = input.size(1);
 const bool group1_experts = num_experts == 128 || num_experts == 160 ||
     num_experts == 192 || num_experts == 256 || num_experts == 288 ||
     num_experts == 384 || num_experts == 512;
 const bool supported_group1 = group1_experts && num_expert_group == 1 &&
     topk_group == 1 && (topk == 7 || topk == 8 || topk == 14 || topk == 22);
 const bool supported_254 = num_experts == 254 && num_expert_group == 2 &&
     (topk == 7 || topk == 14) && n_share_experts_fusion == 2;
 const bool supported_896 = num_experts == 896 && num_expert_group == 1 &&
     topk_group == 1 && topk == 16 && n_share_experts_fusion == 0;
 // The generic grouped kernel has an eight-element per-lane load/scratch
 // contract.  Reject the old VPT=4 and arbitrary dynamic fallbacks instead of
 // silently reading beyond a row or overflowing the per-lane arrays.
 // The 384-expert specialization always selects at least two routed experts
 // and does not implement shared-expert fusion.
 const bool supported_grouped = topk <= num_expert_group * 4 &&
     ((num_experts == 128 && num_expert_group == 4) ||
      (num_experts == 256 && num_expert_group == 8) ||
      (num_experts == 384 && topk >= 2 && n_share_experts_fusion == 0 &&
       (num_expert_group == 4 || num_expert_group == 8 || num_expert_group == 16)));
 TORCH_CHECK(supported_group1 || supported_254 || supported_896 ||
                 supported_grouped,
             "moe_fused_gate: unsupported configuration: experts=", num_experts,
             ", groups=", num_expert_group, ", topk_group=", topk_group,
             ", topk=", topk, ", shared=", n_share_experts_fusion,
             ". Supported: group=1 experts={128,160,192,256,288,384,512} "
             "topk={7,8,14,22}; (experts,groups)={(128,4),(256,8),"
             "(384,4),(384,8),(384,16)} with topk<=4*groups "
             "(384 experts additionally requires topk>=2 and shared=0); "
             "(254,2) topk={7,14} shared=2; (896,1) topk=16 shared=0. "
             "No unvalidated dynamic fallback is allowed. In vLLM HCU, set "
             "VLLM_HCU_USE_FUSE_MOE_GATE=0 to use the standard router.");

 TORCH_CHECK(!output_indices_int64 || supported_group1,
             "moe_fused_gate: output_indices_int64 is currently supported "
             "only for group=1 specialized kernels; got experts=", num_experts,
             ", groups=", num_expert_group, ", topk_group=", topk_group,
             ", topk=", topk, ", shared=", n_share_experts_fusion);

 const int32_t* num_token_non_padded_i32 = nullptr;
 const int64_t* num_token_non_padded_i64 = nullptr;
 if (num_token_non_padded.has_value()) {
   TORCH_CHECK(supported_group1,
               "moe_fused_gate: num_token_non_padded is currently supported "
               "only for group=1 specialized kernels; got experts=", num_experts,
               ", groups=", num_expert_group, ", topk_group=", topk_group,
               ", topk=", topk, ", shared=", n_share_experts_fusion);
   const auto& count = num_token_non_padded.value();
   TORCH_CHECK(count.is_cuda() && count.device() == input.device(),
               "moe_fused_gate: num_token_non_padded must be on the input CUDA/ROCm device");
   TORCH_CHECK(count.is_contiguous() && count.numel() == 1,
               "moe_fused_gate: num_token_non_padded must be contiguous with one element");
   if (count.scalar_type() == at::kInt) {
     num_token_non_padded_i32 = count.data_ptr<int32_t>();
   } else if (count.scalar_type() == at::kLong) {
     num_token_non_padded_i64 = count.data_ptr<int64_t>();
   } else {
     TORCH_CHECK(false,
                 "moe_fused_gate: num_token_non_padded must be int32 or int64, got ",
                 count.scalar_type());
   }
 }

 const auto input_type = input.scalar_type();
 const auto bias_type = bias.scalar_type();
 const bool supported_types =
     (input_type == at::kBFloat16 &&
      (bias_type == at::kBFloat16 || bias_type == at::kFloat)) ||
     (input_type == at::kHalf && bias_type == at::kHalf) ||
     (input_type == at::kFloat &&
      (bias_type == at::kFloat ||
       (!supported_grouped && (bias_type == at::kBFloat16 || bias_type == at::kHalf))));
 TORCH_CHECK(supported_types,
             "moe_fused_gate: unsupported input/bias dtype combination: input=",
             input_type, ", bias=", bias_type, ", experts=", num_experts,
             ", groups=", num_expert_group);

 const c10::cuda::CUDAGuard device_guard(input.device());
 auto options = input.options().dtype(torch::kFloat32);
 auto output = torch::empty({num_rows, topk}, options);
 auto indices = torch::empty(
     {num_rows, topk},
     options.dtype(output_indices_int64 ? torch::kInt64 : torch::kInt32));
 if (num_rows == 0) return {output, indices};

 int64_t threads_per_row = num_expert_group * 4;

 int64_t rows_per_warp = std::max<int64_t>(1, WARP_SIZE / threads_per_row);
 int64_t num_warps = (num_rows + rows_per_warp - 1) / rows_per_warp;
 int64_t num_blocks = (num_warps + WARPS_PER_CTA - 1) / WARPS_PER_CTA;
 const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
 dim3 block_dim(WARP_SIZE, WARPS_PER_CTA); // This is correct for the new thread_row calculation

 bool dispatched = false;
 if (num_experts == 254 && num_expert_group == 2 &&
     (topk == 7 || topk == 14)) {
    TORCH_CHECK(topk_group == 1 || topk_group == 2,
                "254-expert group=2 configuration requires topk_group=1 or 2. Got ",
                topk_group);
    TORCH_CHECK(n_share_experts_fusion == 2,
                "254-expert group=2 configuration requires 2 fused shared experts. Got ",
                n_share_experts_fusion);

    if (input.scalar_type() == at::kBFloat16) {
      if (bias.scalar_type() == at::kFloat) {
        if (topk == 7) {
          LAUNCH_MOE_GATE_254_GROUP2(__nv_bfloat16, float, 7);
        } else {
          LAUNCH_MOE_GATE_254_GROUP2(__nv_bfloat16, float, 14);
        }
      } else if (bias.scalar_type() == at::kBFloat16) {
        if (topk == 7) {
          LAUNCH_MOE_GATE_254_GROUP2(__nv_bfloat16, __nv_bfloat16, 7);
        } else {
          LAUNCH_MOE_GATE_254_GROUP2(__nv_bfloat16, __nv_bfloat16, 14);
        }
      }
    } else if (input.scalar_type() == at::kHalf) {
      if (bias.scalar_type() == at::kHalf) {
        if (topk == 7) {
          LAUNCH_MOE_GATE_254_GROUP2(half, half, 7);
        } else {
          LAUNCH_MOE_GATE_254_GROUP2(half, half, 14);
        }
      }
    } else if (input.scalar_type() == at::kFloat) {
      if (bias.scalar_type() == at::kFloat) {
        if (topk == 7) {
          LAUNCH_MOE_GATE_254_GROUP2(float, float, 7);
        } else {
          LAUNCH_MOE_GATE_254_GROUP2(float, float, 14);
        }
      } else if (bias.scalar_type() == at::kBFloat16) {
        if (topk == 7) {
          LAUNCH_MOE_GATE_254_GROUP2(float, __nv_bfloat16, 7);
        } else {
          LAUNCH_MOE_GATE_254_GROUP2(float, __nv_bfloat16, 14);
        }
      } else if (bias.scalar_type() == at::kHalf) {
        if (topk == 7) {
          LAUNCH_MOE_GATE_254_GROUP2(float, half, 7);
        } else {
          LAUNCH_MOE_GATE_254_GROUP2(float, half, 14);
        }
      }
    }
    TORCH_CHECK(dispatched,
                "Unsupported input/bias data type combination for 254-expert group=2 moe_fused_gate");
    return {output, indices};
 }

 // Kimi-K3: one group containing all 896 routed experts.  Its group-level
 // top-k is a no-op, so dispatch directly to the one-wave top-16 kernel.
 if (num_experts == 896 && num_expert_group == 1 && topk_group == 1 &&
     topk == 16 && n_share_experts_fusion == 0) {
   if (input.scalar_type() == at::kBFloat16) {
     if (bias.scalar_type() == at::kFloat) {
       LAUNCH_MOE_GATE_K3_896_GROUP1_TOP16(__nv_bfloat16, float);
     } else if (bias.scalar_type() == at::kBFloat16) {
       LAUNCH_MOE_GATE_K3_896_GROUP1_TOP16(__nv_bfloat16, __nv_bfloat16);
     }
   } else if (input.scalar_type() == at::kHalf) {
     if (bias.scalar_type() == at::kHalf) {
       LAUNCH_MOE_GATE_K3_896_GROUP1_TOP16(half, half);
     }
   } else if (input.scalar_type() == at::kFloat) {
     if (bias.scalar_type() == at::kFloat) {
       LAUNCH_MOE_GATE_K3_896_GROUP1_TOP16(float, float);
     } else if (bias.scalar_type() == at::kBFloat16) {
       LAUNCH_MOE_GATE_K3_896_GROUP1_TOP16(float, __nv_bfloat16);
     } else if (bias.scalar_type() == at::kHalf) {
       LAUNCH_MOE_GATE_K3_896_GROUP1_TOP16(float, half);
     }
   }
   TORCH_CHECK(dispatched,
               "Unsupported input/bias data type combination for Kimi-K3 "
               "896-expert moe_fused_gate");
   return {output, indices};
 }

 if ((topk == 7 || topk == 8 || topk == 14 || topk == 22) &&
     num_expert_group == 1 && topk_group == 1) {
    TORCH_CHECK(num_experts == 128 || num_experts == 160 || num_experts == 192 || num_experts == 256 || num_experts == 288 || num_experts == 384 || num_experts == 512, 
                "(topk=7, 8, 14, or 22, expert_group=1) only supports 128, 160, 192, 256, 288, 384, or 512 experts. Got ", num_experts);
    const char* decode_opt_env = std::getenv("LIGHTOP_GFX938_DECODE_OPT");
    const bool use_decode_opt =
        decode_opt_env != nullptr && std::strcmp(decode_opt_env, "1") == 0;
    const auto* dpp_props = at::cuda::getCurrentDeviceProperties();
    const bool use_dpp_gate =
        use_decode_opt &&
        std::strncmp(dpp_props->gcnArchName, "gfx938", 6) == 0 &&
        n_share_experts_fusion == 0 &&
        (topk == 7 || topk == 8 || topk == 14) &&
        (num_experts == 128 || num_experts == 256 ||
         num_experts == 384 || num_experts == 512) &&
        (input_type == at::kFloat || input_type == at::kBFloat16) &&
        (bias_type == at::kFloat || bias_type == at::kBFloat16) &&
        (reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(bias.data_ptr()) % 16 == 0);
    if (use_dpp_gate) {
      const float dpp_route_scale =
          apply_routed_scaling_factor_on_output && routed_scaling_factor > 0.0
              ? static_cast<float>(routed_scaling_factor)
              : 1.0f;
      const bool xb = input_type == at::kBFloat16;
      const bool bb = bias_type == at::kBFloat16;
      if (xb && bb) {
        launch_moe_gate_dpp_t<uint16_t, uint16_t>(
            input, bias, output, indices, topk, dpp_route_scale,
            output_indices_int64, num_token_non_padded_i32,
            num_token_non_padded_i64, stream);
      } else if (xb) {
        launch_moe_gate_dpp_t<uint16_t, float>(
            input, bias, output, indices, topk, dpp_route_scale,
            output_indices_int64, num_token_non_padded_i32,
            num_token_non_padded_i64, stream);
      } else if (bb) {
        launch_moe_gate_dpp_t<float, uint16_t>(
            input, bias, output, indices, topk, dpp_route_scale,
            output_indices_int64, num_token_non_padded_i32,
            num_token_non_padded_i64, stream);
      } else {
        launch_moe_gate_dpp_t<float, float>(
            input, bias, output, indices, topk, dpp_route_scale,
            output_indices_int64, num_token_non_padded_i32,
            num_token_non_padded_i64, stream);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return {output, indices};
    }
    //Nemotron E 512 TopK 22
    if (num_experts == 512) {
        if (input.scalar_type() == at::kBFloat16) {
            if (bias.scalar_type() == at::kFloat) {
                LAUNCH_MOE_GATE_OPT_NE1(__nv_bfloat16, float, 512, 64, 8, 2);
            } else if (bias.scalar_type() == at::kBFloat16) {
                LAUNCH_MOE_GATE_OPT_NE1(__nv_bfloat16, __nv_bfloat16, 512, 64, 8, 2);
            }
        } else if (input.scalar_type() == at::kHalf) {
             if (bias.scalar_type() == at::kHalf) {
                LAUNCH_MOE_GATE_OPT_NE1(half, half, 512, 64, 8, 2);
             }
        } else if (input.scalar_type() == at::kFloat) {
             if (bias.scalar_type() == at::kFloat) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, float, 512, 64, 8, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, float, 512, 64, 8, 2);
                }
             } else if (bias.scalar_type() == at::kBFloat16) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, __nv_bfloat16, 512, 64, 8, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, __nv_bfloat16, 512, 64, 8, 2);
                }
             } else if (bias.scalar_type() == at::kHalf) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, half, 512, 64, 8, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, half, 512, 64, 8, 2);
                }
             }
        }
    } else if (num_experts == 384) {
        if (input.scalar_type() == at::kBFloat16) {
            if (bias.scalar_type() == at::kFloat) {
                LAUNCH_MOE_GATE_OPT_NE1(__nv_bfloat16, float, 384, 64, 8, 2);
            } else if (bias.scalar_type() == at::kBFloat16) {
                LAUNCH_MOE_GATE_OPT_NE1(__nv_bfloat16, __nv_bfloat16, 384, 64, 8, 2);
            }
        } else if (input.scalar_type() == at::kHalf) {
             if (bias.scalar_type() == at::kHalf) {
                LAUNCH_MOE_GATE_OPT_NE1(half, half, 384, 64, 8, 2);
             }
        } else if (input.scalar_type() == at::kFloat) {
             if (bias.scalar_type() == at::kFloat) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, float, 384, 64, 8, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, float, 384, 64, 8, 2);
                }
             } else if (bias.scalar_type() == at::kBFloat16) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, __nv_bfloat16, 384, 64, 8, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, __nv_bfloat16, 384, 64, 8, 2);
                }
             } else if (bias.scalar_type() == at::kHalf) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, half, 384, 64, 8, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, half, 384, 64, 8, 2);
                }
             }
        }
    } else if (num_experts == 288) {
        if (input.scalar_type() == at::kBFloat16) {
            if (bias.scalar_type() == at::kFloat) {
                LAUNCH_MOE_GATE_OPT_NE1(__nv_bfloat16, float, 288, 64, 8, 2);
            } else if (bias.scalar_type() == at::kBFloat16) {
                LAUNCH_MOE_GATE_OPT_NE1(__nv_bfloat16, __nv_bfloat16, 288, 64, 8, 2);
            }
        } else if (input.scalar_type() == at::kHalf) {
             if (bias.scalar_type() == at::kHalf) {
                LAUNCH_MOE_GATE_OPT_NE1(half, half, 288, 64, 8, 2);
             }
        } else if (input.scalar_type() == at::kFloat) {
             if (bias.scalar_type() == at::kFloat) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, float, 288, 64, 8, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, float, 288, 64, 8, 2);
                }
             } else if (bias.scalar_type() == at::kBFloat16) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, __nv_bfloat16, 288, 64, 8, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, __nv_bfloat16, 288, 64, 8, 2);
                }
             } else if (bias.scalar_type() == at::kHalf) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, half, 288, 64, 8, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, half, 288, 64, 8, 2);
                }
             }
        }
    } else if (num_experts == 256) {
        if (input.scalar_type() == at::kBFloat16) {
            if (bias.scalar_type() == at::kFloat) {
                LAUNCH_MOE_GATE_OPT_NE1(__nv_bfloat16, float, 256, 32, 8, 2);
            } else if (bias.scalar_type() == at::kBFloat16) {
                LAUNCH_MOE_GATE_OPT_NE1(__nv_bfloat16, __nv_bfloat16, 256, 32, 8, 2);
            }
        } else if (input.scalar_type() == at::kHalf) {
             if (bias.scalar_type() == at::kHalf) {
                LAUNCH_MOE_GATE_OPT_NE1(half, half, 256, 32, 8, 2);
             }
        } else if (input.scalar_type() == at::kFloat) {
             if (bias.scalar_type() == at::kFloat) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, float, 256, 64, 4, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, float, 256, 32, 8, 2);
                }
             } else if (bias.scalar_type() == at::kBFloat16) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, __nv_bfloat16, 256, 64, 4, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, __nv_bfloat16, 256, 32, 8, 2);
                }
             } else if (bias.scalar_type() == at::kHalf) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, half, 256, 64, 4, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, half, 256, 32, 8, 2);
                }
             }
        }
    } else if (num_experts == 192) {
        if (input.scalar_type() == at::kBFloat16) {
            if (bias.scalar_type() == at::kFloat) {
                LAUNCH_MOE_GATE_OPT_NE1(__nv_bfloat16, float, 192, 32, 8, 2);
            } else if (bias.scalar_type() == at::kBFloat16) {
                LAUNCH_MOE_GATE_OPT_NE1(__nv_bfloat16, __nv_bfloat16, 192, 32, 8, 2);
            }
        } else if (input.scalar_type() == at::kHalf) {
             if (bias.scalar_type() == at::kHalf) {
                LAUNCH_MOE_GATE_OPT_NE1(half, half, 192, 32, 8, 2);
             }
        } else if (input.scalar_type() == at::kFloat) {
             if (bias.scalar_type() == at::kFloat) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, float, 192, 64, 4, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, float, 192, 32, 8, 2);
                }
             } else if (bias.scalar_type() == at::kBFloat16) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, __nv_bfloat16, 192, 64, 4, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, __nv_bfloat16, 192, 32, 8, 2);
                }
             } else if (bias.scalar_type() == at::kHalf) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, half, 192, 64, 4, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, half, 192, 32, 8, 2);
                }
             }
        }
    } else if (num_experts == 160) {
        if (input.scalar_type() == at::kBFloat16) {
            if (bias.scalar_type() == at::kFloat) {
                LAUNCH_MOE_GATE_OPT_NE1(__nv_bfloat16, float, 160, 32, 8, 2);
            } else if (bias.scalar_type() == at::kBFloat16) {
                LAUNCH_MOE_GATE_OPT_NE1(__nv_bfloat16, __nv_bfloat16, 160, 32, 8, 2);
            }
        } else if (input.scalar_type() == at::kHalf) {
             if (bias.scalar_type() == at::kHalf) {
                LAUNCH_MOE_GATE_OPT_NE1(half, half, 160, 32, 8, 2);
             }
        } else if (input.scalar_type() == at::kFloat) {
             if (bias.scalar_type() == at::kFloat) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, float, 160, 64, 4, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, float, 160, 32, 8, 2);
                }
             } else if (bias.scalar_type() == at::kBFloat16) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, __nv_bfloat16, 160, 64, 4, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, __nv_bfloat16, 160, 32, 8, 2);
                }
             } else if (bias.scalar_type() == at::kHalf) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, half, 160, 64, 4, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, half, 160, 32, 8, 2);
                }
             }
        }
    } else if (num_experts == 128) {
        if (input.scalar_type() == at::kBFloat16) {
            if (bias.scalar_type() == at::kFloat) {
                LAUNCH_MOE_GATE_OPT_NE1(__nv_bfloat16, float, 128, 32, 4, 2);
            } else if (bias.scalar_type() == at::kBFloat16) {
                LAUNCH_MOE_GATE_OPT_NE1(__nv_bfloat16, __nv_bfloat16, 128, 32, 4, 2);
            }
        } else if (input.scalar_type() == at::kHalf) {
             if (bias.scalar_type() == at::kHalf) {
                LAUNCH_MOE_GATE_OPT_NE1(half, half, 128, 32, 4, 2);
             }
        } else if (input.scalar_type() == at::kFloat) {
             if (bias.scalar_type() == at::kFloat) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, float, 128, 64, 2, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, float, 128, 32, 4, 2);
                }
             } else if (bias.scalar_type() == at::kBFloat16) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, __nv_bfloat16, 128, 64, 2, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, __nv_bfloat16, 128, 32, 4, 2);
                }
             } else if (bias.scalar_type() == at::kHalf) {
                if (num_rows < 512) {
                    LAUNCH_MOE_GATE_OPT_NE1(float, half, 128, 64, 2, 1);
                } else {
                    LAUNCH_MOE_GATE_OPT_NE1(float, half, 128, 32, 4, 2);
                }
             }
        }
    }
    if (dispatched) return {output, indices};
 }

 if (input.scalar_type() == at::kBFloat16) {
   if (bias.scalar_type() == at::kFloat) {
    switch (num_experts) {
     case 384: // 支持 384 专家
        if (num_expert_group == 16) {
          LAUNCH_MOE_GATE_CONFIG(__nv_bfloat16, float, 384, 16);
        } else if (num_expert_group == 8) {
          LAUNCH_MOE_GATE_CONFIG(__nv_bfloat16, float, 384, 8);
        } else if (num_expert_group == 4) {
          LAUNCH_MOE_GATE_CONFIG(__nv_bfloat16, float, 384, 4);
        }
        break;
     case 256:
      if (num_expert_group == 16) {
       LAUNCH_MOE_GATE_CONFIG(__nv_bfloat16, float, 256, 16);
      }
      else if (num_expert_group == 8) { 
       LAUNCH_MOE_GATE_CONFIG(__nv_bfloat16, float, 256, 8);
      }
      break;
     case 128:
      if (num_expert_group == 8) {
       LAUNCH_MOE_GATE_CONFIG(__nv_bfloat16, float, 128, 8);
      }
      else if (num_expert_group == 4) {
       LAUNCH_MOE_GATE_CONFIG(__nv_bfloat16, float, 128, 4);
      }
      break;
     default:
      break;
    }
   } else if (bias.scalar_type() == at::kBFloat16) {
    switch (num_experts) {
     case 384: // 支持 384 专家
        if (num_expert_group == 16) {
          LAUNCH_MOE_GATE_CONFIG(__nv_bfloat16, __nv_bfloat16, 384, 16);
        } else if (num_expert_group == 8) {
          LAUNCH_MOE_GATE_CONFIG(__nv_bfloat16, __nv_bfloat16, 384, 8);
        } else if (num_expert_group == 4) {
          LAUNCH_MOE_GATE_CONFIG(__nv_bfloat16, __nv_bfloat16, 384, 4);
        }
        break;
     case 256:
      if (num_expert_group == 16) {
       LAUNCH_MOE_GATE_CONFIG(__nv_bfloat16, __nv_bfloat16, 256, 16);
      } else if (num_expert_group == 8) {
       LAUNCH_MOE_GATE_CONFIG(__nv_bfloat16, __nv_bfloat16, 256, 8);
      }
      break;
     case 128:
      if (num_expert_group == 8) {
       LAUNCH_MOE_GATE_CONFIG(__nv_bfloat16, __nv_bfloat16, 128, 8);
      } else if (num_expert_group == 4) {
       LAUNCH_MOE_GATE_CONFIG(__nv_bfloat16, __nv_bfloat16, 128, 4);
      }
      break;
     default:
      break;
    }
   }
 } else if (input.scalar_type() == at::kHalf) {
   if (bias.scalar_type() == at::kHalf) {
    switch (num_experts) {
     case 384: // 支持 384 专家
      if (num_expert_group == 16) {
        LAUNCH_MOE_GATE_CONFIG(half, half, 384, 16);
      } else if (num_expert_group == 8) {
        LAUNCH_MOE_GATE_CONFIG(half, half, 384, 8);
      } else if (num_expert_group == 4) {
        LAUNCH_MOE_GATE_CONFIG(half, half, 384, 4);
      }
      break;
     case 256:
      if (num_expert_group == 16) {
       LAUNCH_MOE_GATE_CONFIG(half, half, 256, 16);
      } else if (num_expert_group == 8) {
       LAUNCH_MOE_GATE_CONFIG(half, half, 256, 8);
      }
      break;
     case 128:
      if (num_expert_group == 8) {
       LAUNCH_MOE_GATE_CONFIG(half, half, 128, 8);
      } else if (num_expert_group == 4) {
       LAUNCH_MOE_GATE_CONFIG(half, half, 128, 4);
      }
      break;
     default:
      break;
    }
   }
 } else if (input.scalar_type() == at::kFloat) {
   if (bias.scalar_type() == at::kFloat) {
    switch (num_experts) {
     case 384: // 支持 384 专家
      if (num_expert_group == 16) {
        LAUNCH_MOE_GATE_CONFIG(float, float, 384, 16);
      } else if (num_expert_group == 8) {
        LAUNCH_MOE_GATE_CONFIG(float, float, 384, 8);
      } else if (num_expert_group == 4) {
        LAUNCH_MOE_GATE_CONFIG(float, float, 384, 4);
      }
      break;
     case 256:
      if (num_expert_group == 16) {
       LAUNCH_MOE_GATE_CONFIG(float, float, 256, 16);
      } else if (num_expert_group == 8) {
       LAUNCH_MOE_GATE_CONFIG(float, float, 256, 8);
      }
      break;
     case 128:
      if (num_expert_group == 8) {
       LAUNCH_MOE_GATE_CONFIG(float, float, 128, 8);
      } else if (num_expert_group == 4) {
       LAUNCH_MOE_GATE_CONFIG(float, float, 128, 4);
      }
      break;
     default:
      break;
    }
   }
 }
 
 TORCH_CHECK(dispatched,
             "moe_fused_gate: no specialized kernel was dispatched for experts=",
             num_experts, ", groups=", num_expert_group, ", topk=", topk,
             ", input dtype=", input.scalar_type(),
             ", bias dtype=", bias.scalar_type());
 return {output, indices};
}
}
}
