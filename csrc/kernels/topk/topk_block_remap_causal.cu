// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/all.h>

#include <cstdint>
#include <type_traits>

namespace at {
namespace native {

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    if (v != v) return 0u;
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

__device__ __forceinline__ int block_inclusive_scan_256(int val, int tid, int* s_wave) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    const int lane = tid & 63;
    const int wave = tid >> 6;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        int x = __shfl_up(val, d);
        if (lane >= d) val += x;
    }
    if (lane == 63) s_wave[wave] = val;
    __syncthreads();
    int off = 0;
    if (wave > 0) off += s_wave[0];
    if (wave > 1) off += s_wave[1];
    if (wave > 2) off += s_wave[2];
    __syncthreads();
    return val + off;
#else
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int x = __shfl_up_sync(0xffffffffu, val, d);
        if (lane >= d) val += x;
    }
    if (lane == 31) s_wave[warp] = val;
    __syncthreads();
    int off = 0;
    for (int w = 0; w < warp; ++w) off += s_wave[w];
    __syncthreads();
    return val + off;
#endif
}

template <int E_PER_THREAD>
__global__ void topk_remap_block_candidates_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ blocks,
    int64_t* __restrict__ out,
    int cols,
    int scores_stride,
    int blocks_stride,
    int out_stride,
    int topk,
    int ratio) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ int s_hist[256];
    __shared__ int s_rev[256];
    __shared__ int s_wave[8];
    __shared__ int s_chosen_bin;
    __shared__ int s_chosen_excl;

    const float* scores_row = scores + static_cast<int64_t>(row) * scores_stride;
    const int32_t* blocks_row = blocks + static_cast<int64_t>(row) * blocks_stride;
    int64_t* out_row = out + static_cast<int64_t>(row) * out_stride;

    uint32_t keys[E_PER_THREAD];
    const int base_col = tid * E_PER_THREAD;

    if constexpr (E_PER_THREAD == 4) {
        if (base_col + 3 < cols) {
            float4 v = reinterpret_cast<const float4*>(scores_row)[tid];
            keys[0] = float_to_ordered_u32(v.x);
            keys[1] = float_to_ordered_u32(v.y);
            keys[2] = float_to_ordered_u32(v.z);
            keys[3] = float_to_ordered_u32(v.w);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int c = base_col + j;
                keys[j] = (c < cols) ? float_to_ordered_u32(scores_row[c]) : 0u;
            }
        }
    } else if constexpr (E_PER_THREAD == 8) {
        if (base_col + 7 < cols) {
            const float4* p4 = reinterpret_cast<const float4*>(scores_row);
            float4 v0 = p4[tid * 2];
            float4 v1 = p4[tid * 2 + 1];
            keys[0] = float_to_ordered_u32(v0.x);
            keys[1] = float_to_ordered_u32(v0.y);
            keys[2] = float_to_ordered_u32(v0.z);
            keys[3] = float_to_ordered_u32(v0.w);
            keys[4] = float_to_ordered_u32(v1.x);
            keys[5] = float_to_ordered_u32(v1.y);
            keys[6] = float_to_ordered_u32(v1.z);
            keys[7] = float_to_ordered_u32(v1.w);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c = base_col + j;
                keys[j] = (c < cols) ? float_to_ordered_u32(scores_row[c]) : 0u;
            }
        }
    }

    uint32_t prefix = 0u;
    uint32_t mask_hi = 0u;
    int remaining = topk;

    #pragma unroll
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0;
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < E_PER_THREAD; ++j) {
            if (base_col + j < cols && (keys[j] & mask_hi) == prefix) {
                atomicAdd(&s_hist[(keys[j] >> shift) & 0xFFu], 1);
            }
        }
        __syncthreads();
        int cnt = s_hist[255 - tid];
        s_rev[tid] = cnt;
        __syncthreads();
        int incl = block_inclusive_scan_256(cnt, tid, s_wave);
        int excl = incl - cnt;
        if (excl < remaining && remaining <= incl) {
            s_chosen_bin = 255 - tid;
            s_chosen_excl = excl;
        }
        __syncthreads();
        int b = s_chosen_bin;
        remaining -= s_chosen_excl;
        prefix |= (static_cast<uint32_t>(b) << shift);
        mask_hi |= (0xFFu << shift);
        __syncthreads();
    }

    const uint32_t threshold = prefix;
    const int eq_budget = remaining;

    int my_eq = 0;
    #pragma unroll
    for (int j = 0; j < E_PER_THREAD; ++j) {
        if (base_col + j < cols && keys[j] == threshold) ++my_eq;
    }
    int eq_incl = block_inclusive_scan_256(my_eq, tid, s_wave);
    int eq_pos = eq_incl - my_eq;

    bool sel[E_PER_THREAD];
    int my_sel = 0;
    #pragma unroll
    for (int j = 0; j < E_PER_THREAD; ++j) {
        bool s = false;
        if (base_col + j < cols) {
            if (keys[j] > threshold) {
                s = true;
            } else if (keys[j] == threshold) {
                if (eq_pos < eq_budget) s = true;
                ++eq_pos;
            }
        }
        sel[j] = s;
        if (s) ++my_sel;
    }

    int out_incl = block_inclusive_scan_256(my_sel, tid, s_wave);
    int out_pos = out_incl - my_sel;

    #pragma unroll
    for (int j = 0; j < E_PER_THREAD; ++j) {
        if (sel[j]) {
            int col = base_col + j;
            int32_t blk = blocks_row[col / ratio];
            int64_t tok = (blk >= 0) ? (static_cast<int64_t>(blk) * ratio + (col % ratio)) : -1LL;
            out_row[out_pos++] = tok;
        }
    }
}

at::Tensor topk_remap_block_candidates(
    const at::Tensor& scores,
    const at::Tensor& blocks,
    int64_t topk,
    int64_t ratio) {
    TORCH_CHECK(scores.is_cuda() && blocks.is_cuda(), "scores and blocks must be CUDA tensors");
    TORCH_CHECK(scores.scalar_type() == at::kFloat, "scores must be float32");
    TORCH_CHECK(blocks.scalar_type() == at::kInt, "blocks must be int32");
    TORCH_CHECK(scores.dim() == 2 && blocks.dim() == 2, "scores and blocks must be 2D");
    TORCH_CHECK(scores.stride(1) == 1 && blocks.stride(1) == 1, "scores and blocks must be row-contiguous");
    const int64_t rows = scores.size(0);
    const int64_t cols = scores.size(1);
    TORCH_CHECK(blocks.size(0) == rows, "row count mismatch");
    TORCH_CHECK(ratio > 0 && cols == blocks.size(1) * ratio, "cols must equal blocks.size(1) * ratio");
    TORCH_CHECK(cols > 0 && cols <= 2048, "cols must be in (0, 2048]");
    TORCH_CHECK(topk > 0 && topk <= cols, "topk must be in (0, cols]");

    auto out = at::empty({rows, topk}, blocks.options().dtype(at::kLong));
    if (rows == 0) return out;

    const c10::cuda::CUDAGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (cols <= 1024) {
        topk_remap_block_candidates_kernel<4><<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
            scores.data_ptr<float>(),
            blocks.data_ptr<int32_t>(),
            out.data_ptr<int64_t>(),
            static_cast<int>(cols),
            static_cast<int>(scores.stride(0)),
            static_cast<int>(blocks.stride(0)),
            static_cast<int>(out.stride(0)),
            static_cast<int>(topk),
            static_cast<int>(ratio));
    } else {
        topk_remap_block_candidates_kernel<8><<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
            scores.data_ptr<float>(),
            blocks.data_ptr<int32_t>(),
            out.data_ptr<int64_t>(),
            static_cast<int>(cols),
            static_cast<int>(scores.stride(0)),
            static_cast<int>(blocks.stride(0)),
            static_cast<int>(out.stride(0)),
            static_cast<int>(topk),
            static_cast<int>(ratio));
    }
    return out;
}

__device__ __forceinline__ float load_score_f32(const float* p, int idx) { return p[idx]; }
__device__ __forceinline__ float load_score_f32(const c10::BFloat16* p, int idx) { return static_cast<float>(p[idx]); }

template <typename T>
__global__ __launch_bounds__(256, 2) void topk_causal_row_indices_kernel(
    const T* __restrict__ scores,
    const int32_t* __restrict__ lengths,
    int64_t* __restrict__ out,
    int cols,
    int64_t scores_stride,
    int64_t out_stride,
    int topk) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int raw_len = lengths[row]; const int row_len = raw_len < 0 ? 0 : (raw_len > cols ? cols : raw_len);
    int64_t* out_row = out + static_cast<int64_t>(row) * out_stride;

    if (row_len <= topk) {
        if (tid < topk) {
            out_row[tid] = (tid < row_len) ? static_cast<int64_t>(tid) : -1LL;
        }
        return;
    }

    const T* s_row = scores + static_cast<int64_t>(row) * scores_stride;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_cand_key[2048];
    __shared__ int32_t s_cand_col[2048];
    __shared__ int32_t s_sel_cols[256];
    __shared__ uint32_t s_wave[8];
    __shared__ int32_t s_gt_cnt;
    __shared__ int32_t s_cand_cnt;
    __shared__ uint32_t s_thresh_hi;
    __shared__ uint32_t s_low_hist[256];

    // Zero 2048-bin top-11-bit histogram
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    if (tid == 0) { s_gt_cnt = 0; s_cand_cnt = 0; }
    __syncthreads();

    // Pass 1: 11-bit top histogram (vectorized float4 when T == float)
    if constexpr (std::is_same_v<T, float>) {
        int vec_end = row_len & ~3;
        for (int c = tid * 4; c < vec_end; c += 1024) {
            float4 v = *reinterpret_cast<const float4*>(s_row + c);
            atomicAdd(&s_hist[float_to_ordered_u32(v.x) >> 21], 1u);
            atomicAdd(&s_hist[float_to_ordered_u32(v.y) >> 21], 1u);
            atomicAdd(&s_hist[float_to_ordered_u32(v.z) >> 21], 1u);
            atomicAdd(&s_hist[float_to_ordered_u32(v.w) >> 21], 1u);
        }
        for (int c = vec_end + tid; c < row_len; c += 256) {
            atomicAdd(&s_hist[float_to_ordered_u32(s_row[c]) >> 21], 1u);
        }
    } else {
        for (int c = tid; c < row_len; c += 256) {
            atomicAdd(&s_hist[float_to_ordered_u32(load_score_f32(s_row, c)) >> 21], 1u);
        }
    }
    __syncthreads();

    // Reverse scan 2048 bins (each thread owns 8 contiguous reversed bins)
    uint32_t local_sum = 0u;
    int rev_base = tid * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        local_sum += s_hist[2047 - (rev_base + j)];
    }
    uint32_t incl = static_cast<uint32_t>(block_inclusive_scan_256(static_cast<int>(local_sum), tid, reinterpret_cast<int*>(s_wave)));
    uint32_t excl = incl - local_sum;
    if (excl < static_cast<uint32_t>(topk) && incl >= static_cast<uint32_t>(topk)) {
        uint32_t acc = excl;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int bin = 2047 - (rev_base + j);
            uint32_t cnt = s_hist[bin];
            if (acc + cnt >= static_cast<uint32_t>(topk)) {
                s_thresh_hi = static_cast<uint32_t>(bin);
                break;
            }
            acc += cnt;
        }
    }
    __syncthreads();

    const uint32_t thresh_hi = s_thresh_hi;
    const uint32_t bucket_cnt = s_hist[thresh_hi];

    // Pass 2: collect strictly-greater cols directly into s_sel_cols and bucket cols into s_cand_* (if <= 2048)
    const bool use_lds_cand = (bucket_cnt <= 2048u);
    if (use_lds_cand) {
        if constexpr (std::is_same_v<T, float>) {
            int vec_end = row_len & ~3;
            for (int c = tid * 4; c < vec_end; c += 1024) {
                float4 v = *reinterpret_cast<const float4*>(s_row + c);
                float arr[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t k = float_to_ordered_u32(arr[j]);
                    uint32_t hi = k >> 21;
                    if (hi > thresh_hi) {
                        int pos = atomicAdd(&s_gt_cnt, 1);
                        if (pos < topk) s_sel_cols[pos] = c + j;
                    } else if (hi == thresh_hi) {
                        int pos = atomicAdd(&s_cand_cnt, 1);
                        if (pos < 2048) { s_cand_key[pos] = k; s_cand_col[pos] = c + j; }
                    }
                }
            }
            for (int c = vec_end + tid; c < row_len; c += 256) {
                uint32_t k = float_to_ordered_u32(s_row[c]);
                uint32_t hi = k >> 21;
                if (hi > thresh_hi) {
                    int pos = atomicAdd(&s_gt_cnt, 1);
                    if (pos < topk) s_sel_cols[pos] = c;
                } else if (hi == thresh_hi) {
                    int pos = atomicAdd(&s_cand_cnt, 1);
                    if (pos < 2048) { s_cand_key[pos] = k; s_cand_col[pos] = c; }
                }
            }
        } else {
            for (int c = tid; c < row_len; c += 256) {
                uint32_t k = float_to_ordered_u32(load_score_f32(s_row, c));
                uint32_t hi = k >> 21;
                if (hi > thresh_hi) {
                    int pos = atomicAdd(&s_gt_cnt, 1);
                    if (pos < topk) s_sel_cols[pos] = c;
                } else if (hi == thresh_hi) {
                    int pos = atomicAdd(&s_cand_cnt, 1);
                    if (pos < 2048) { s_cand_key[pos] = k; s_cand_col[pos] = c; }
                }
            }
        }
        __syncthreads();

        int gt_cnt = s_gt_cnt;
        int need = topk - gt_cnt;
        int cand_n = s_cand_cnt;
        if (need > 0 && cand_n > 0) {
            // 3-pass radix on remaining 21 bits (7 bits: 14..20, 7 bits: 7..13, 7 bits: 0..6) in LDS!
            uint32_t prefix = thresh_hi << 21;
            uint32_t mask = 0xFFE00000u;
            int rem = need;
            #pragma unroll
            for (int p = 0; p < 3; ++p) {
                int shift = 14 - p * 7;
                if (tid < 128) s_low_hist[tid] = 0u;
                __syncthreads();
                for (int i = tid; i < cand_n; i += 256) {
                    uint32_t k = s_cand_key[i];
                    if ((k & mask) == prefix) {
                        atomicAdd(&s_low_hist[(k >> shift) & 0x7Fu], 1u);
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    int acc = 0;
                    uint32_t chosen = 0u;
                    for (int b = 127; b >= 0; --b) {
                        int c = static_cast<int>(s_low_hist[b]);
                        if (acc + c >= rem) {
                            chosen = static_cast<uint32_t>(b);
                            rem -= acc;
                            break;
                        }
                        acc += c;
                    }
                    s_low_hist[255] = chosen;
                    s_low_hist[254] = static_cast<uint32_t>(rem);
                }
                __syncthreads();
                prefix |= (s_low_hist[255] << shift);
                mask |= (0x7Fu << shift);
                rem = static_cast<int>(s_low_hist[254]);
            }
            const uint32_t exact_thresh = prefix;
            // Collect strictly > exact_thresh, and track ties == exact_thresh
            if (tid == 0) { s_low_hist[253] = 0u; }
            __syncthreads();
            for (int i = tid; i < cand_n; i += 256) {
                if (s_cand_key[i] > exact_thresh) {
                    int pos = atomicAdd(&s_gt_cnt, 1);
                    if (pos < topk) s_sel_cols[pos] = s_cand_col[i];
                }
            }
            __syncthreads();
            int eq_need = topk - s_gt_cnt;
            if (eq_need > 0) {
                // Deterministic smaller-col tie break among s_cand_key[i] == exact_thresh:
                // Compact tied cols into s_cand_key[0..tie_n-1] (reusing s_cand_key as int32 col buffer)
                for (int i = tid; i < cand_n; i += 256) {
                    if (s_cand_key[i] == exact_thresh) {
                        int p = atomicAdd(&s_low_hist[253], 1u);
                        if (p < 2048) s_hist[p] = static_cast<uint32_t>(s_cand_col[i]);
                    }
                }
                __syncthreads();
                int tie_n = static_cast<int>(s_low_hist[253]);
                // Bitonic sort tie_n (or simple parallel rank for small tie_n <= 2048)
                for (int i = tid; i < tie_n; i += 256) {
                    uint32_t my_c = s_hist[i];
                    int rnk = 0;
                    for (int j = 0; j < tie_n; ++j) {
                        rnk += (s_hist[j] < my_c) ? 1 : 0;
                    }
                    if (rnk < eq_need) {
                        s_sel_cols[s_gt_cnt + rnk] = static_cast<int32_t>(my_c);
                    }
                }
                __syncthreads();
            }
        }
    } else {
        // Fallback when >2048 elements share the exact same top-11-bit bucket:
        // 3 streaming 7-bit passes in global memory + deterministic smaller-col tie break
        uint32_t prefix = thresh_hi << 21;
        uint32_t mask = 0xFFE00000u;
        // Count strictly greater than thresh_hi
        int gt_local = 0;
        for (int c = tid; c < row_len; c += 256) {
            if ((float_to_ordered_u32(load_score_f32(s_row, c)) >> 21) > thresh_hi) ++gt_local;
        }
        int gt_total = block_inclusive_scan_256(gt_local, tid, reinterpret_cast<int*>(s_wave));
        if (tid == 255) s_low_hist[254] = static_cast<uint32_t>(topk - gt_total);
        __syncthreads();
        int rem = static_cast<int>(s_low_hist[254]);
        for (int p = 0; p < 3; ++p) {
            int shift = 14 - p * 7;
            if (tid < 128) s_low_hist[tid] = 0u;
            __syncthreads();
            for (int c = tid; c < row_len; c += 256) {
                uint32_t k = float_to_ordered_u32(load_score_f32(s_row, c));
                if ((k & mask) == prefix) atomicAdd(&s_low_hist[(k >> shift) & 0x7Fu], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                uint32_t chosen = 0u;
                for (int b = 127; b >= 0; --b) {
                    int cnt = static_cast<int>(s_low_hist[b]);
                    if (acc + cnt >= rem) { chosen = static_cast<uint32_t>(b); rem -= acc; break; }
                    acc += cnt;
                }
                s_low_hist[255] = chosen;
                s_low_hist[254] = static_cast<uint32_t>(rem);
            }
            __syncthreads();
            prefix |= (s_low_hist[255] << shift);
            mask |= (0x7Fu << shift);
            rem = static_cast<int>(s_low_hist[254]);
        }
        const uint32_t exact_thresh = prefix;
        // Streaming write of strictly > exact_thresh and first eq_budget ties in ascending col order
        int gt_c = 0;
        for (int c = tid; c < row_len; c += 256) {
            if (float_to_ordered_u32(load_score_f32(s_row, c)) > exact_thresh) ++gt_c;
        }
        int gt_all = block_inclusive_scan_256(gt_c, tid, reinterpret_cast<int*>(s_wave));
        if (tid == 255) s_low_hist[253] = static_cast<uint32_t>(topk - gt_all);
        __syncthreads();
        const int eq_budget = static_cast<int>(s_low_hist[253]);
        int eq_seen = 0;
        int out_pos = 0;
        for (int base = 0; base < row_len; base += 256) {
            int c = base + tid;
            uint32_t k = (c < row_len) ? float_to_ordered_u32(load_score_f32(s_row, c)) : 0u;
            int is_gt = (c < row_len && k > exact_thresh) ? 1 : 0;
            int is_eq = (c < row_len && k == exact_thresh) ? 1 : 0;
            int eq_incl = block_inclusive_scan_256(is_eq, tid, reinterpret_cast<int*>(s_wave));
            int take = is_gt || (is_eq && (eq_seen + eq_incl - 1) < eq_budget);
            int sel_incl = block_inclusive_scan_256(take, tid, reinterpret_cast<int*>(s_wave));
            if (take && (out_pos + sel_incl - 1) < topk) {
                s_sel_cols[out_pos + sel_incl - 1] = c;
            }
            if (tid == 255) {
                s_low_hist[252] = static_cast<uint32_t>(eq_seen + eq_incl);
                s_low_hist[251] = static_cast<uint32_t>(out_pos + sel_incl);
            }
            __syncthreads();
            eq_seen = static_cast<int>(s_low_hist[252]);
            out_pos = static_cast<int>(s_low_hist[251]);
        }
    }

    // Bitonic sort 256 selected column indices in ascending order in LDS
    __syncthreads();
    if (use_lds_cand) {
        for (int k = 2; k <= 256; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                int ixj = tid ^ j;
                if (ixj > tid) {
                    int32_t a = s_sel_cols[tid];
                    int32_t b = s_sel_cols[ixj];
                    bool asc = ((tid & k) == 0);
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_sel_cols[tid] = b;
                        s_sel_cols[ixj] = a;
                    }
                }
                __syncthreads();
            }
        }
    }
    if (tid < topk) {
        out_row[tid] = static_cast<int64_t>(s_sel_cols[tid]);
    }
}

at::Tensor topk_causal_row_indices(
    const at::Tensor& scores,
    const at::Tensor& lengths,
    int64_t topk) {
    TORCH_CHECK(scores.is_cuda() && lengths.is_cuda(), "scores and lengths must be CUDA tensors");
    TORCH_CHECK(scores.dim() == 2 && lengths.dim() == 1, "expected 2D scores and 1D lengths");
    TORCH_CHECK(scores.stride(1) == 1 && lengths.is_contiguous(), "scores must be row-contiguous and lengths contiguous");
    TORCH_CHECK(lengths.scalar_type() == at::kInt, "lengths must be int32");
    TORCH_CHECK(topk == 256, "topk_causal_row_indices supports topk=256");
    const int64_t rows = scores.size(0);
    const int64_t cols = scores.size(1);
    TORCH_CHECK(lengths.size(0) == rows, "row count mismatch");
    auto out = at::empty({rows, topk}, scores.options().dtype(at::kLong));
    if (rows == 0) return out;
    const c10::cuda::CUDAGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (scores.scalar_type() == at::kFloat) {
        topk_causal_row_indices_kernel<float><<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
            scores.data_ptr<float>(),
            lengths.data_ptr<int32_t>(),
            out.data_ptr<int64_t>(),
            static_cast<int>(cols),
            scores.stride(0),
            out.stride(0),
            static_cast<int>(topk));
    } else {
        TORCH_CHECK(scores.scalar_type() == at::kBFloat16, "scores must be float32 or bfloat16");
        topk_causal_row_indices_kernel<c10::BFloat16><<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
            scores.data_ptr<c10::BFloat16>(),
            lengths.data_ptr<int32_t>(),
            out.data_ptr<int64_t>(),
            static_cast<int>(cols),
            scores.stride(0),
            out.stride(0),
            static_cast<int>(topk));
    }
    return out;
}

}  // namespace native
}  // namespace at
