// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "../include/csa2_refine.h"

#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cmath>
#include <cstdint>

namespace lightop::csa2 {
namespace {

using I2 = int __attribute__((ext_vector_type(2)));
using I4 = int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void mmac_i8(const I2& a, const I2& b, I4& c) {
#if defined(__gfx936__) || defined(__gfx938__)
    c = __builtin_hcu_mmac_i32_16x16x32_i8(a, b, c);
#else
    (void)a;
    (void)b;
    (void)c;
#endif
}

template <typename SlotT>
__global__ void __launch_bounds__(256)
store_token_index_int8_kernel(
    const uint16_t* __restrict__ values,
    int8_t* __restrict__ data,
    float* __restrict__ scales,
    const SlotT* __restrict__ slots,
    const bool* __restrict__ valid,
    int num_rows
) {
    constexpr int LANES_PER_ROW = 16;
    const int tid = threadIdx.x;
    const int row_in_blk = tid / LANES_PER_ROW;
    const int lane_in_row = tid % LANES_PER_ROW;
    const int row = blockIdx.x * (256 / LANES_PER_ROW) + row_in_blk;
    if (row >= num_rows) return;
    if (!valid[row]) return;
    const int64_t slot = static_cast<int64_t>(slots[row]);
    if (slot < 0) return;

    const uint4 raw = *reinterpret_cast<const uint4*>(
        values + static_cast<int64_t>(row) * 128 + lane_in_row * 8);
    uint16_t bits[8];
    *reinterpret_cast<uint4*>(bits) = raw;

    float vals[8];
    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t f32_bits = static_cast<uint32_t>(bits[i]) << 16;
        float v = __uint_as_float(f32_bits);
        vals[i] = v;
        local_max = fmaxf(local_max, fabsf(v));
    }

    #pragma unroll
    for (int offset = 8; offset >= 1; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor(local_max, offset, 16));
    }
    const float scale = fmaxf(local_max, 1e-4f) / 127.0f;
    const float inv_scale = 1.0f / scale;

    int8_t q[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float scaled = vals[i] * inv_scale;
        int qi = __float2int_rn(fminf(fmaxf(scaled, -127.0f), 127.0f));
        q[i] = static_cast<int8_t>(qi);
    }

    *reinterpret_cast<uint2*>(data + slot * 128 + lane_in_row * 8) =
        *reinterpret_cast<const uint2*>(q);
    if (lane_in_row == 0) {
        scales[slot] = scale;
    }
}

// Fused resolve + INT8 candidate MQA logits (zero out_logical write, software-pipelined K loads).
template <typename BlockT, typename ReqT, typename TableT, int TILES_PER_WARP>
__global__ void __launch_bounds__(256)
fused_candidate_logits_int8_kernel(
    const int8_t* __restrict__ q_int8,
    const int8_t* __restrict__ k_int8,
    const float* __restrict__ k_scales,
    const float* __restrict__ weights,
    const BlockT* __restrict__ blocks,
    const ReqT* __restrict__ requests,
    const TableT* __restrict__ table,
    float* __restrict__ out_scores,
    int Q_rows,
    int B,
    int ratio,
    int nreq,
    int width,
    int64_t table_s0,
    int64_t table_s1
) {
    constexpr int WARPS = 4;
    constexpr int D = 128;
    constexpr int K_STRIDE = 136;

    const int row = blockIdx.x;
    if (row >= Q_rows) return;
    const int C = B * ratio;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane_id = tid & 63;

    __shared__ int8_t q_lds[32][128];
    __shared__ float w_lds[32];
    __shared__ int8_t k_lds[WARPS][16][K_STRIDE];
    __shared__ int64_t warp_slots[WARPS][16];
    __shared__ float warp_scales[WARPS][16];

    reinterpret_cast<uint4*>(&q_lds[0][0])[tid] =
        reinterpret_cast<const uint4*>(q_int8 + static_cast<int64_t>(row) * 32 * D)[tid];
    if (tid < 32) {
        w_lds[tid] = weights[static_cast<int64_t>(row) * 32 + tid];
    }
    __syncthreads();

    const int64_t req = static_cast<int64_t>(requests[row]);
    const int max_blocks = width / ratio;
    const int n_idx = lane_id & 15;
    const int k_grp = lane_id >> 4;

    float w0[4], w1[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        w0[i] = w_lds[k_grp + i * 4];
        w1[i] = w_lds[16 + k_grp + i * 4];
    }

    I2 q0_reg[4], q1_reg[4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int kk = ks * 32 + k_grp * 8;
        q0_reg[ks] = *reinterpret_cast<const I2*>(&q_lds[n_idx][kk]);
        q1_reg[ks] = *reinterpret_cast<const I2*>(&q_lds[16 + n_idx][kk]);
    }

    const int block_c_base = blockIdx.y * (WARPS * 16 * TILES_PER_WARP);
    const int sub_c = lane_id >> 3;        // 0..7
    const int sub_d = (lane_id & 7) * 16;  // 0, 16, ..., 112

    auto resolve_tile = [&](int c_base) {
        if (lane_id < 16) {
            int c = c_base + lane_id;
            int64_t slot = -1;
            if (c < C) {
                int64_t blk = static_cast<int64_t>(
                    blocks[static_cast<int64_t>(row) * B + (c / ratio)]);
                if (blk >= 0 && blk < max_blocks && req >= 0 && req < nreq) {
                    int64_t log_tok = blk * ratio + (c % ratio);
                    slot = static_cast<int64_t>(
                        table[req * table_s0 + log_tok * table_s1]);
                }
            }
            warp_slots[warp_id][lane_id] = slot;
            warp_scales[warp_id][lane_id] = (slot >= 0) ? k_scales[slot] : 0.0f;
        }
        asm volatile("" ::: "memory");
    };

    auto load_k_tile = [&](uint4& v0, uint4& v1) {
        int64_t s0 = warp_slots[warp_id][sub_c];
        int64_t s1 = warp_slots[warp_id][8 + sub_c];
        v0 = (s0 >= 0) ? *reinterpret_cast<const uint4*>(k_int8 + s0 * D + sub_d)
                       : make_uint4(0u, 0u, 0u, 0u);
        v1 = (s1 >= 0) ? *reinterpret_cast<const uint4*>(k_int8 + s1 * D + sub_d)
                       : make_uint4(0u, 0u, 0u, 0u);
    };

    // Prologue: load first tile
    const int c_base0 = block_c_base + (warp_id * TILES_PER_WARP) * 16;
    if (c_base0 >= C) return;
    resolve_tile(c_base0);
    uint4 cur_v0, cur_v1;
    load_k_tile(cur_v0, cur_v1);

    #pragma unroll
    for (int t = 0; t < TILES_PER_WARP; ++t) {
        const int c_base = block_c_base + (warp_id * TILES_PER_WARP + t) * 16;
        if (c_base >= C) break;

        // Write current K into LDS & save current slot/scale in lane registers before prefetching next tile
        *reinterpret_cast<uint4*>(&k_lds[warp_id][sub_c][sub_d]) = cur_v0;
        *reinterpret_cast<uint4*>(&k_lds[warp_id][8 + sub_c][sub_d]) = cur_v1;
        int64_t my_slot = (lane_id < 16) ? warp_slots[warp_id][lane_id] : -1;
        float my_scale = (lane_id < 16) ? warp_scales[warp_id][lane_id] : 0.0f;
        asm volatile("" ::: "memory");

        // Prefetch next tile from global memory while MMAC runs on current LDS tile!
        uint4 next_v0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 next_v1 = make_uint4(0u, 0u, 0u, 0u);
        const int next_c_base = block_c_base + (warp_id * TILES_PER_WARP + t + 1) * 16;
        if (t + 1 < TILES_PER_WARP && next_c_base < C) {
            resolve_tile(next_c_base);
            load_k_tile(next_v0, next_v1);
        }

        I4 acc0 = {0, 0, 0, 0};
        I4 acc1 = {0, 0, 0, 0};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int kk = ks * 32 + k_grp * 8;
            I2 k_vec = *reinterpret_cast<const I2*>(&k_lds[warp_id][n_idx][kk]);
            mmac_i8(k_vec, q0_reg[ks], acc0);
            mmac_i8(k_vec, q1_reg[ks], acc1);
        }

        float partial = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float d0 = acc0[i] > 0 ? static_cast<float>(acc0[i]) : 0.0f;
            float d1 = acc1[i] > 0 ? static_cast<float>(acc1[i]) : 0.0f;
            partial += d0 * w0[i] + d1 * w1[i];
        }
        partial += __shfl_xor(partial, 16, 64);
        partial += __shfl_xor(partial, 32, 64);

        if (lane_id < 16) {
            int c = c_base + lane_id;
            if (c < C) {
                out_scores[static_cast<int64_t>(row) * C + c] =
                    (my_slot >= 0) ? (partial * my_scale) : -INFINITY;
            }
        }

        cur_v0 = next_v0;
        cur_v1 = next_v1;
    }
}

template <typename BlockT>
__global__ void gather_logical_ids_from_blocks_kernel(
    const BlockT* __restrict__ blocks,
    const int32_t* __restrict__ pos,
    int64_t* __restrict__ out,
    int Q_rows,
    int B,
    int ratio,
    int K
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = Q_rows * K;
    if (idx >= total) return;
    int row = idx / K;
    int p = pos[idx];
    int C = B * ratio;
    int64_t res = -1LL;
    if (p >= 0 && p < C) {
        int64_t blk = static_cast<int64_t>(blocks[static_cast<int64_t>(row) * B + (p / ratio)]);
        if (blk >= 0) {
            res = blk * ratio + (p % ratio);
        }
    }
    out[idx] = res;
}

}  // namespace

void store_token_index_int8(
    const torch::Tensor& values,
    torch::Tensor& data,
    torch::Tensor& scales,
    const torch::Tensor& slots,
    const torch::Tensor& valid
) {
    TORCH_CHECK(values.is_cuda() && data.is_cuda() && scales.is_cuda(),
                "csa2_store_token_index_int8 requires CUDA/HIP tensors");
    TORCH_CHECK(values.scalar_type() == torch::kBFloat16 && values.dim() == 2 && values.size(1) == 128,
                "csa2_store_token_index_int8 expects BF16 values [M, 128]");
    TORCH_CHECK(data.dim() == 2 && data.size(1) == 128 && data.element_size() == 1,
                "csa2_store_token_index_int8 expects 1-byte data [N, 128]");
    TORCH_CHECK(scales.scalar_type() == torch::kFloat32 && scales.dim() == 1,
                "csa2_store_token_index_int8 expects FP32 scales [N]");

    const int num_rows = static_cast<int>(values.size(0));
    if (num_rows == 0) return;
    auto vals_c = values.contiguous();
    auto slots_c = slots.contiguous();
    auto valid_c = valid.to(torch::kBool).contiguous();

    constexpr int ROWS_PER_BLK = 16;
    dim3 grid((num_rows + ROWS_PER_BLK - 1) / ROWS_PER_BLK);
    dim3 block(256);
    auto stream = at::cuda::getCurrentCUDAStream();

    if (slots_c.scalar_type() == torch::kInt32) {
        hipLaunchKernelGGL(
            store_token_index_int8_kernel<int32_t>, grid, block, 0, stream,
            reinterpret_cast<const uint16_t*>(vals_c.data_ptr()),
            reinterpret_cast<int8_t*>(data.data_ptr()),
            scales.data_ptr<float>(),
            slots_c.data_ptr<int32_t>(),
            valid_c.data_ptr<bool>(),
            num_rows);
    } else {
        hipLaunchKernelGGL(
            store_token_index_int8_kernel<int64_t>, grid, block, 0, stream,
            reinterpret_cast<const uint16_t*>(vals_c.data_ptr()),
            reinterpret_cast<int8_t*>(data.data_ptr()),
            scales.data_ptr<float>(),
            slots_c.data_ptr<int64_t>(),
            valid_c.data_ptr<bool>(),
            num_rows);
    }
}

torch::Tensor fused_candidate_logits_int8(
    const torch::Tensor& q_int8,
    const torch::Tensor& k_int8,
    const torch::Tensor& k_scales,
    const torch::Tensor& weights,
    const torch::Tensor& blocks,
    const torch::Tensor& requests,
    const torch::Tensor& table,
    int64_t ratio
) {
    TORCH_CHECK(q_int8.is_cuda() && k_int8.is_cuda() && k_scales.is_cuda(),
                "csa2_fused_candidate_logits_int8 requires CUDA/HIP tensors");
    TORCH_CHECK(q_int8.scalar_type() == torch::kInt8 && q_int8.dim() == 3 &&
                    q_int8.size(1) == 32 && q_int8.size(2) == 128,
                "csa2_fused_candidate_logits_int8 expects INT8 q [Q, 32, 128]");
    TORCH_CHECK(k_int8.dim() == 2 && k_int8.size(1) == 128 && k_int8.element_size() == 1,
                "csa2_fused_candidate_logits_int8 expects 1-byte k [N, 128]");
    TORCH_CHECK(k_scales.scalar_type() == torch::kFloat32 && k_scales.dim() == 1,
                "csa2_fused_candidate_logits_int8 expects FP32 k_scales [N]");
    TORCH_CHECK(ratio > 0, "ratio must be positive");

    auto q_c = q_int8.contiguous();
    auto w_c = weights.contiguous();
    auto blk_c = blocks.contiguous();
    auto req_c = requests.contiguous();

    const int Q_rows = static_cast<int>(q_c.size(0));
    const int B = static_cast<int>(blk_c.size(1));
    const int C = B * static_cast<int>(ratio);
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(q_c.device());
    auto out_scores = torch::empty({Q_rows, C}, opts_f32);
    if (Q_rows == 0 || C == 0) {
        return out_scores;
    }

    const int nreq = static_cast<int>(table.size(0));
    const int width = static_cast<int>(table.size(1));
    const int64_t s0 = table.stride(0);
    const int64_t s1 = table.stride(1);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto launch = [&](auto blk_tag, auto req_tag, auto tbl_tag) {
        using BT = decltype(blk_tag);
        using RT = decltype(req_tag);
        using TT = decltype(tbl_tag);
        if (Q_rows >= 64) {
            constexpr int TPW = 4;
            dim3 grid(Q_rows, (C + 4 * 16 * TPW - 1) / (4 * 16 * TPW));
            hipLaunchKernelGGL(
                (fused_candidate_logits_int8_kernel<BT, RT, TT, TPW>),
                grid, dim3(256), 0, stream,
                q_c.data_ptr<int8_t>(),
                reinterpret_cast<const int8_t*>(k_int8.data_ptr()),
                k_scales.data_ptr<float>(),
                w_c.data_ptr<float>(),
                blk_c.data_ptr<BT>(),
                req_c.data_ptr<RT>(),
                table.data_ptr<TT>(),
                out_scores.data_ptr<float>(),
                Q_rows, B, static_cast<int>(ratio), nreq, width, s0, s1);
        } else {
            constexpr int TPW = 2;
            dim3 grid(Q_rows, (C + 4 * 16 * TPW - 1) / (4 * 16 * TPW));
            hipLaunchKernelGGL(
                (fused_candidate_logits_int8_kernel<BT, RT, TT, TPW>),
                grid, dim3(256), 0, stream,
                q_c.data_ptr<int8_t>(),
                reinterpret_cast<const int8_t*>(k_int8.data_ptr()),
                k_scales.data_ptr<float>(),
                w_c.data_ptr<float>(),
                blk_c.data_ptr<BT>(),
                req_c.data_ptr<RT>(),
                table.data_ptr<TT>(),
                out_scores.data_ptr<float>(),
                Q_rows, B, static_cast<int>(ratio), nreq, width, s0, s1);
        }
    };

    auto dispatch_tbl = [&](auto bt, auto rt) {
        if (table.scalar_type() == torch::kInt32) launch(bt, rt, int32_t{});
        else launch(bt, rt, int64_t{});
    };
    auto dispatch_req = [&](auto bt) {
        if (req_c.scalar_type() == torch::kInt32) dispatch_tbl(bt, int32_t{});
        else dispatch_tbl(bt, int64_t{});
    };
    if (blk_c.scalar_type() == torch::kInt32) dispatch_req(int32_t{});
    else dispatch_req(int64_t{});

    return out_scores;
}

torch::Tensor gather_logical_ids(
    const torch::Tensor& blocks,
    const torch::Tensor& pos,
    int64_t ratio
) {
    auto blk_c = blocks.contiguous();
    auto pos_c = pos.contiguous();
    const int Q_rows = static_cast<int>(pos_c.size(0));
    const int K = static_cast<int>(pos_c.size(1));
    const int B = static_cast<int>(blk_c.size(1));
    auto out = torch::empty(
        {Q_rows, K}, torch::TensorOptions().dtype(torch::kInt64).device(pos_c.device()));
    const int total = Q_rows * K;
    if (total > 0) {
        constexpr int threads = 256;
        dim3 grid((total + threads - 1) / threads);
        auto stream = at::cuda::getCurrentCUDAStream();
        if (blk_c.scalar_type() == torch::kInt32) {
            hipLaunchKernelGGL(
                gather_logical_ids_from_blocks_kernel<int32_t>, grid, dim3(threads), 0, stream,
                blk_c.data_ptr<int32_t>(), pos_c.data_ptr<int32_t>(), out.data_ptr<int64_t>(),
                Q_rows, B, static_cast<int>(ratio), K);
        } else {
            hipLaunchKernelGGL(
                gather_logical_ids_from_blocks_kernel<int64_t>, grid, dim3(threads), 0, stream,
                blk_c.data_ptr<int64_t>(), pos_c.data_ptr<int32_t>(), out.data_ptr<int64_t>(),
                Q_rows, B, static_cast<int>(ratio), K);
        }
    }
    return out;
}

}  // namespace lightop::csa2
