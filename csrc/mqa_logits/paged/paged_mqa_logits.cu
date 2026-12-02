// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "paged_mqa_logits.h"
#include "paged_mqa_logits_prefill.h"
#include "paged_mqa_logits_impl.hpp"
#include "paged_mqa_logits_fp8_impl.hpp"
#include "paged_mqa_logits_int8_impl.hpp"

#include "hip/hip_runtime.h"
#include "hip/hip_fp16.h"
#include "ATen/Dispatch.h"

#include "device_runtime.h"
#include "exception.h"
#include "utils.h"

#include <mutex>
#include <string_view>
#include <limits>
#include <c10/cuda/CUDAException.h>
#include <c10/core/DeviceGuard.h>
#include <unordered_map>

namespace lightop {
namespace deep_gemm {

#define USE_CLEAN_LOGITS 1

#define DISPATCH_ALIGNED_BATCH(ALIGNED_BATCH, SMS) \
    case ALIGNED_BATCH: \
        paged_mqa_logits_metadata<ALIGNED_BATCH, split_kv, SMS><<<grid, block, smem_size, stream>>>( \
            batch_size, context_lens.data_ptr<int>(), schedule_metadata.data_ptr<int>()); \
        break;

#define DISPATCH_SMS(SMS_VAL) \
    switch (aligned_batch_size) { \
        DISPATCH_ALIGNED_BATCH(64, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(128, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(192, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(256, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(320, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(384, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(448, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(512, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(576, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(640, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(704, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(768, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(832, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(896, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(960, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(1024, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(2048, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(4096, SMS_VAL) \
        DISPATCH_ALIGNED_BATCH(8192, SMS_VAL) \
        default: LIGHTOP_HOST_UNREACHABLE("unsupported aligned batch size\n"); \
    }

#define DISPATCH_MULTI_NEXT_N(next_n, NEXT_N, ...)                  \
    [&]() {                                                         \
        if (next_n == 1) {                                          \
            constexpr int NEXT_N = 1;                               \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (next_n == 2) {                                   \
            constexpr int NEXT_N = 2;                               \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (next_n == 3) {                                   \
            constexpr int NEXT_N = 3;                               \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (next_n == 4) {                                   \
            constexpr int NEXT_N = 4;                               \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (next_n == 5) {                                   \
            constexpr int NEXT_N = 5;                               \
            __VA_ARGS__();                                          \
            return;                                                 \
        }                                                           \
        LIGHTOP_HOST_UNREACHABLE("unsupported next_n size\n");      \
    }()

#define DISPATCH_NEXT_N(next_n, NEXT_N, ...)                        \
    [&]() {                                                         \
        if (next_n == 1) {                                          \
            constexpr int NEXT_N = 1;                               \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (next_n == 2) {                                   \
            constexpr int NEXT_N = 2;                               \
            grid.x *= next_n;                                       \
            __VA_ARGS__();                                          \
            return;                                                 \
        }                                                           \
        LIGHTOP_HOST_UNREACHABLE("unsupported next_n size\n");      \
    }()

#define DISPATCH_NUM_HEADS(num_heads, NUM_HEADS, ...)               \
    [&]() {                                                         \
        if (num_heads == 8) {                                       \
            constexpr int NUM_HEADS = 8;                            \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (num_heads == 16) {                               \
            constexpr int NUM_HEADS = 16;                           \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (num_heads == 32) {                               \
            constexpr int NUM_HEADS = 32;                           \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (num_heads == 64) {                               \
            constexpr int NUM_HEADS = 64;                           \
            __VA_ARGS__();                                          \
            return;                                                 \
        }                                                           \
        LIGHTOP_HOST_UNREACHABLE("unsupported head size\n");        \
    }()

#define DISPATCH_BLOCK_KV(block_kv, BLOCK_KV, ...)                  \
    [&]() {                                                         \
        if (block_kv == 4) {                                        \
            constexpr int BLOCK_KV = 4;                             \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (block_kv == 8) {                                 \
            constexpr int BLOCK_KV = 8;                             \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (block_kv == 16) {                                \
            constexpr int BLOCK_KV = 16;                            \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (block_kv == 32) {                                \
            constexpr int BLOCK_KV = 32;                            \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (block_kv == 64) {                                \
            constexpr int BLOCK_KV = 64;                            \
            __VA_ARGS__();                                          \
            return;                                                 \
        }                                                           \
        LIGHTOP_HOST_UNREACHABLE("unsupported block_kv size\n");    \
    }()

#define DISPATCH_FP8_TYPES(scalar_type, FP8_TYPE, ...)              \
    [&]() {                                                         \
        if (scalar_type == at::ScalarType::Float8_e4m3fn) {         \
            using FP8_TYPE = at::Float8_e4m3fn;                     \
            __VA_ARGS__();                                          \
            return;                                                 \
        } else if (scalar_type == at::ScalarType::Float8_e5m2) {    \
            using FP8_TYPE = at::Float8_e5m2;                       \
            __VA_ARGS__();                                          \
            return;                                                 \
        }                                                           \
        LIGHTOP_HOST_UNREACHABLE("unsupported fp8 type\n");         \
    }()

int get_sms_info() {
    int device_id = 0;
    if (hipGetDevice(&device_id) != hipSuccess) {
        throw std::runtime_error("Failed to get current HIP device");
    }

    // The scheduler calls this for every metadata plan.  Device properties are
    // immutable for the lifetime of a worker, so do the HIP property query once
    // per device instead of paying it on every C1/C2/publish invocation.
    static std::mutex cache_mutex;
    static std::unordered_map<int, int> sms_cache;
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        auto cached = sms_cache.find(device_id);
        if (cached != sms_cache.end()) {
            return cached->second;
        }
    }

    hipDeviceProp_t prop;
    if (hipGetDeviceProperties(&prop, device_id) != hipSuccess) {
        throw std::runtime_error("Failed to get HIP device properties");
    }

    int num_cus = device_runtime->get_num_sms();
    int sms = 0;

    std::string arch(prop.gcnArchName);  

    if (arch.rfind("gfx936", 0) == 0 && num_cus == 80) {
        sms = 320;
    } 
    else if (arch.rfind("gfx938", 0) == 0 && num_cus == 64) {
        sms = 128;
    }
    else if (arch.rfind("gfx938", 0) == 0 && num_cus == 72) {
        sms = 144;
    }
    else if ((arch.rfind("gfx928", 0) == 0 || arch.rfind("gfx92a", 0) == 0) && num_cus == 120) {
        sms = 240;
    } else {
        std::cerr << "Unsupported device config: " << arch
                  << ", CU=" << num_cus << std::endl;
        throw std::runtime_error("Unsupported device configuration");
    }

    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        // Another worker thread may have filled the entry while this thread
        // queried the properties; both values are deterministic.
        sms_cache.emplace(device_id, sms);
    }
    return sms;
}

torch::Tensor get_paged_mqa_logits_metadata(const torch::Tensor& context_lens, int block_kv, int num_sms) {
    const auto& [batch_size] = get_shape<1>(context_lens);
    LIGHTOP_HOST_ASSERT(context_lens.scalar_type() == torch::kInt32);
    LIGHTOP_HOST_ASSERT(context_lens.is_contiguous());
    LIGHTOP_HOST_ASSERT(device_runtime->get_num_sms() == num_sms);

    constexpr int num_math_warpgroups = 4;
    const int aligned_batch_size = align(batch_size, 64);

    int sms = get_sms_info();
    auto schedule_metadata = torch::empty({sms + 1, 2}, context_lens.options());

    // Calculate shared memory size
    const int smem_size = aligned_batch_size * static_cast<int>(sizeof(int));

    // Dispatch implementation
    dim3 grid = {1, 1, 1};
    dim3 block = {WARP_SIZE_GPU, 1, 1};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    DISPATCH_BLOCK_KV(block_kv, BLOCK_KV, [&] {
        constexpr int split_kv = BLOCK_KV * num_math_warpgroups;
        switch (sms) {
            case 128:  DISPATCH_SMS(128)  break;
            case 144:  DISPATCH_SMS(144)  break;
            case 320: DISPATCH_SMS(320) break;
            case 240: DISPATCH_SMS(240) break;
            default: LIGHTOP_HOST_UNREACHABLE("unsupported SMS value\n");
        }
    });

    return schedule_metadata;
}

torch::Tensor paged_mqa_logits(const torch::Tensor& q,
                               const torch::Tensor& fused_kv_cache,
                               const torch::Tensor& weights,
                               const torch::Tensor& context_lens,
                               const torch::Tensor& block_table,
                               std::optional<torch::Tensor>& schedule_meta,
                               const int& max_context_len,
                               const bool& clean_logits,
                               const bool& is_prefill) {
    if (is_prefill) {
        return paged_mqa_logits_prefill(q, fused_kv_cache, weights, context_lens, block_table,
                                        schedule_meta, max_context_len, clean_logits);
    }

    // Declare these variables explicitly to avoid mis-binding in kernel launch lambdas
    int batch_size, next_n, num_heads, head_dim;
    int num_kv_blocks, block_kv, num_heads_kv, head_dim_with_sf;
    bool use_meta = schedule_meta.has_value();

    std::tie(batch_size, next_n, num_heads, head_dim) = get_shape<4>(q);
    std::tie(num_kv_blocks, block_kv, num_heads_kv, head_dim_with_sf) = get_shape<4>(fused_kv_cache);
    const auto& [batch_size_] = get_shape<1>(context_lens);
    const auto& [batch_size_next_n, num_heads_] = get_shape<2>(weights);
    const auto& [batch_size__, max_block_len] = get_shape<2>(block_table);
    const auto& num_sms = device_runtime->get_num_sms();
    const auto& kv_cache_stride_bytes = fused_kv_cache.stride(0);
    const auto& block_table_stride = block_table.stride(0);

    if (use_meta) {
        unsigned int BW_SMS = get_sms_info();
        auto& schedule_meta_ = schedule_meta.value();
        const auto& [schedule_meta_size, meta_info_size] = get_shape<2>(schedule_meta_);
        LIGHTOP_HOST_ASSERT(schedule_meta_.is_contiguous());
        LIGHTOP_HOST_ASSERT(schedule_meta_size == BW_SMS + 1 and meta_info_size == 2);
        LIGHTOP_HOST_ASSERT(schedule_meta_.scalar_type() == torch::kInt32);
    }

    LIGHTOP_HOST_ASSERT(batch_size == batch_size_ and batch_size == batch_size__);
    LIGHTOP_HOST_ASSERT(batch_size_next_n == batch_size * next_n);
    LIGHTOP_HOST_ASSERT(num_heads == num_heads_ and num_heads_kv == 1);

    LIGHTOP_HOST_ASSERT(next_n >= 1 and next_n <= 5);
    LIGHTOP_HOST_ASSERT(block_kv == 4 or block_kv == 8 or block_kv == 16 or block_kv == 32 or block_kv == 64);

    LIGHTOP_HOST_ASSERT(q.is_contiguous());
    LIGHTOP_HOST_ASSERT(kv_cache_stride_bytes % sizeof(float) == 0);
    LIGHTOP_HOST_ASSERT(fused_kv_cache.stride(1) == head_dim_with_sf);
    LIGHTOP_HOST_ASSERT(fused_kv_cache.stride(2) == head_dim_with_sf);
    LIGHTOP_HOST_ASSERT(fused_kv_cache.stride(3) == 1);
    LIGHTOP_HOST_ASSERT(weights.is_contiguous());
    LIGHTOP_HOST_ASSERT(context_lens.is_contiguous());
    LIGHTOP_HOST_ASSERT(block_table.stride(1) == 1);

    LIGHTOP_HOST_ASSERT(weights.scalar_type() == torch::kFloat);
    LIGHTOP_HOST_ASSERT(context_lens.scalar_type() == torch::kInt32);
    LIGHTOP_HOST_ASSERT(block_table.scalar_type() == torch::kInt32);

    torch::Tensor kv_cache_scales;
    torch::Tensor kv_cache;
    const bool q_is_fp8 = q.scalar_type() == torch::kFloat8_e4m3fn || q.scalar_type() == torch::kFloat8_e5m2;
    const bool kv_is_fp8 = fused_kv_cache.scalar_type() == torch::kByte;
    const bool q_is_int8 = q.scalar_type() == torch::kInt8;
    const bool kv_is_int8 = fused_kv_cache.scalar_type() == torch::kInt8;
    const bool kv_is_quantized = kv_is_fp8 || kv_is_int8;

    if (kv_is_quantized) {
        LIGHTOP_HOST_ASSERT(head_dim_with_sf == head_dim + static_cast<int>(sizeof(float)));
        LIGHTOP_HOST_ASSERT(kv_is_int8 ? q_is_int8 : (q_is_fp8 || q.scalar_type() == torch::kBFloat16));
        const auto kv_dtype = kv_is_int8 ? torch::kInt8 : torch::kFloat8_e4m3fn;

        kv_cache = torch::from_blob(
            fused_kv_cache.data_ptr(),
            {num_kv_blocks, block_kv, head_dim},
            {kv_cache_stride_bytes, head_dim, 1},
            torch::TensorOptions().dtype(kv_dtype)
        );

        kv_cache_scales = torch::from_blob(
            reinterpret_cast<uint8_t*>(fused_kv_cache.data_ptr()) + block_kv * head_dim,
            {num_kv_blocks, block_kv},
            {kv_cache_stride_bytes / static_cast<int>(sizeof(float)), 1},
            torch::TensorOptions().dtype(torch::kFloat32)
        );
    } else {
        LIGHTOP_HOST_ASSERT(!q_is_fp8 && !q_is_int8);
        LIGHTOP_HOST_ASSERT(fused_kv_cache.scalar_type() == torch::kFloat16 ||
                            fused_kv_cache.scalar_type() == torch::kBFloat16);
        kv_cache = torch::from_blob(
            fused_kv_cache.data_ptr(),
            {num_kv_blocks, block_kv, head_dim},
            {kv_cache_stride_bytes, head_dim, 1},
            torch::TensorOptions().dtype(torch::kFloat16)
        );
    }

    constexpr int num_math_warp_groups = 4;
    constexpr int mmac_row_tile = 16;
    constexpr int kTokensPerWarp = 64;
    constexpr int kTokensPerCta = kTokensPerWarp * num_math_warp_groups;

    const bool use_bf16_q_fp8_kv = kv_is_fp8 && q.scalar_type() == torch::kBFloat16;
    const int aligned_max_context_len = block_kv < mmac_row_tile ?
        align(max_context_len, kTokensPerCta) : align(max_context_len, block_kv);

    // Allocate output
    torch::Tensor logits;
    if (clean_logits) {
        #if USE_CLEAN_LOGITS
        logits = torch::empty({batch_size * next_n, aligned_max_context_len}, q.options().dtype(torch::kFloat));
        #else
        constexpr float neg_inf = -std::numeric_limits<float>::infinity();
        logits = torch::full({batch_size * next_n, aligned_max_context_len}, neg_inf, q.options().dtype(torch::kFloat));
        #endif
    } else {
        logits = torch::empty({batch_size * next_n, aligned_max_context_len}, q.options().dtype(torch::kFloat));
    }
    logits = logits.slice(-1, 0, max_context_len);

    // Calculate shared memory size
    constexpr int num_q_stages = 1, num_kv_stages = 1;

    constexpr int smem_q_size_per_stage = 0;
    constexpr int aligned_smem_weight_size_per_stage = 0;
    constexpr int smem_q_pipe_size = num_q_stages * (smem_q_size_per_stage + aligned_smem_weight_size_per_stage);

    // for fp8: prefetch_seq_kv_stage = 2, k_tile = 64;
    // for fp16: prefetch_seq_kv_stage = 1, k_tile = 32;
    // smem_per_warp = prefetch_seq_kv_stage * head_dim * seq_kv_tile(16) * sizeof(T) = 32 * head_dim
    const int smem_kv_pipe_size = num_kv_stages * num_math_warp_groups * 32 * head_dim;
    const int smem_q_cache_size = num_heads * head_dim * static_cast<int>(q.element_size());
    // The BF16/FP16 kernels reuse the Q cache for weights when a full four-wave H64 Q tile fills LDS. Quantized-Q
    // kernels retain Q, weights, and scales together until all three have been consumed.
    const bool weights_reuse_q_cache = !q_is_fp8 && !q_is_int8 && num_heads >= mmac_row_tile * num_math_warp_groups;
    const int smem_weight_cache_size =
        weights_reuse_q_cache ? 0 : num_heads * static_cast<int>(sizeof(float));
    const int smem_scale_cache_size =
        (q_is_fp8 || q_is_int8) ? num_math_warp_groups * 64 * static_cast<int>(sizeof(float)) : 0;
    const int smem_cache_size = smem_q_cache_size + smem_weight_cache_size + smem_scale_cache_size;

    const int smem_size = smem_q_pipe_size +
        (block_kv < 16 ? (smem_kv_pipe_size > smem_cache_size ? smem_kv_pipe_size : smem_cache_size)
                       : smem_kv_pipe_size);
    // The regular native-FP8 kernel reuses the first 8 KiB for Q, metadata, scales, and wave-private KV tiles. Its
    // 1 KiB result scratch starts at offset 8 KiB, so no LDS above 9 KiB is addressable by this kernel.
    constexpr int fp8_regular_tile_smem_size = num_math_warp_groups * mmac_row_tile * 128 * sizeof(uint8_t);
    constexpr int fp8_regular_result_smem_size = kTokensPerCta * static_cast<int>(sizeof(float));
    constexpr int fp8_regular_smem_size = fp8_regular_tile_smem_size + fp8_regular_result_smem_size;
    const int max_chunk_size = ceil_div(max_context_len, kTokensPerCta);

    // Dispatch implementation
    dim3 grid = {(uint32_t)max_chunk_size, (uint32_t)batch_size, 1};
    const dim3 multi_next_grid = {(uint32_t)max_chunk_size, (uint32_t)batch_size, 1};
    const auto make_multi_next_legacy_grid = [&](int dispatched_next_n) {
        return dim3{(uint32_t)(max_chunk_size * dispatched_next_n), (uint32_t)batch_size, 1};
    };
    dim3 block = {(uint32_t)(num_math_warp_groups * WARP_SIZE_GPU), 1, 1};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (!kv_is_quantized) {
        AT_DISPATCH_FLOATING_TYPES_AND2(
                at::ScalarType::Half,
                at::ScalarType::BFloat16,
                q.scalar_type(),
                "paged_mqa_float16",
                ([&] {
                    DISPATCH_BLOCK_KV(block_kv, BLOCK_KV, [&] {
                        DISPATCH_MULTI_NEXT_N(next_n, NEXT_N, [&] {
                            const dim3 legacy_grid = make_multi_next_legacy_grid(NEXT_N);
                            DISPATCH_NUM_HEADS(num_heads, NUM_HEADS, [&] {
                                constexpr bool kPageMajor = BLOCK_KV >= 16;
                                constexpr bool kSmallHead = NUM_HEADS <= 16;
                                constexpr bool kUseRegKv =
                                    kPageMajor && kSmallHead && (NEXT_N == 3 || NEXT_N == 4);
                                constexpr bool kUseLdsKv =
                                    kPageMajor && NEXT_N >= 2 && (NEXT_N <= 3 || kSmallHead);
                                // The one-CTA multi-next launch regresses stably for
                                // N2/H64, so this new optimization keeps that shape
                                // on the pre-existing legacy path.
                                constexpr bool kN2WideHeadNeedsLegacy =
                                    NEXT_N == 2 && NUM_HEADS == 64;
                                constexpr bool kUseLdsKvMultiNext =
                                    kUseLdsKv && !kN2WideHeadNeedsLegacy;

                                if constexpr (kUseRegKv) {
                                    dim3 multi_next_block = {(uint32_t)(4 * WARP_SIZE_GPU), 1, 1};
                                    paged_mqa_logits_multi_next_reg_qw<
                                        scalar_t, NEXT_N, NUM_HEADS, 128, BLOCK_KV, true>
                                        <<<multi_next_grid, multi_next_block, 0, stream>>>(
                                            reinterpret_cast<scalar_t*>(q.data_ptr()),
                                            reinterpret_cast<scalar_t*>(kv_cache.data_ptr()),
                                            weights.data_ptr<float>(), batch_size,
                                            num_kv_blocks, kv_cache_stride_bytes, aligned_max_context_len,
                                            block_table_stride, context_lens.data_ptr<int32_t>(),
                                            logits.data_ptr<float>(),
                                            block_table.data_ptr<int32_t>(),
                                            use_meta ? schedule_meta.value().data_ptr<int32_t>() : nullptr);
                                } else if constexpr (kUseLdsKvMultiNext) {
                                    dim3 multi_next_block = {(uint32_t)(4 * WARP_SIZE_GPU), 1, 1};
                                    constexpr int multi_next_smem_size = 4 * 16 * 128 * sizeof(scalar_t);
                                    paged_mqa_logits_multi_next_reg_qw<
                                        scalar_t, NEXT_N, NUM_HEADS, 128, BLOCK_KV>
                                        <<<multi_next_grid, multi_next_block, multi_next_smem_size, stream>>>(
                                            reinterpret_cast<scalar_t*>(q.data_ptr()),
                                            reinterpret_cast<scalar_t*>(kv_cache.data_ptr()),
                                            weights.data_ptr<float>(), batch_size,
                                            num_kv_blocks, kv_cache_stride_bytes, aligned_max_context_len,
                                            block_table_stride, context_lens.data_ptr<int32_t>(),
                                            logits.data_ptr<float>(),
                                            block_table.data_ptr<int32_t>(),
                                            use_meta ? schedule_meta.value().data_ptr<int32_t>() : nullptr);
                                } else if constexpr (BLOCK_KV < 16) {
                                    paged_mqa_logits_small_block<
                                        scalar_t, NEXT_N, NUM_HEADS, 128, BLOCK_KV,
                                        kTokensPerWarp, num_math_warp_groups><<<legacy_grid, block, smem_size, stream>>>(
                                        reinterpret_cast<scalar_t*>(q.data_ptr()),
                                        reinterpret_cast<scalar_t*>(kv_cache.data_ptr()),
                                        weights.data_ptr<float>(), batch_size,
                                        num_kv_blocks, kv_cache_stride_bytes, aligned_max_context_len,
                                        block_table_stride, context_lens.data_ptr<int32_t>(),
                                        logits.data_ptr<float>(),
                                        block_table.data_ptr<int32_t>(),
                                        use_meta ? schedule_meta.value().data_ptr<int32_t>() : nullptr);
                                } else {
                                    constexpr int split_kv = BLOCK_KV * 4;
                                    paged_mqa_logits<
                                        scalar_t, NEXT_N, NUM_HEADS, 128, BLOCK_KV, split_kv,
                                        num_math_warp_groups, kTokensPerWarp><<<legacy_grid, block, smem_size, stream>>>(
                                        reinterpret_cast<scalar_t*>(q.data_ptr()),
                                        reinterpret_cast<scalar_t*>(kv_cache.data_ptr()),
                                        weights.data_ptr<float>(), batch_size,
                                        num_kv_blocks, kv_cache_stride_bytes, aligned_max_context_len,
                                        block_table_stride, context_lens.data_ptr<int32_t>(),
                                        logits.data_ptr<float>(),
                                        block_table.data_ptr<int32_t>(),
                                        use_meta ? schedule_meta.value().data_ptr<int32_t>() : nullptr);
                                }
                            });
                        });
                    });
                })
        );
    } else if (use_bf16_q_fp8_kv) {
        const int bf16_fp8_num_kv_stages = num_heads == 64 ? 2 : 1;
        const int bf16_fp8_raw_kv_smem_size = bf16_fp8_num_kv_stages * num_math_warp_groups * mmac_row_tile * head_dim;
        const int bf16_fp8_q_smem_size = num_heads * head_dim * static_cast<int>(sizeof(at::BFloat16));
        const int bf16_fp8_cache_smem_size = num_heads >= mmac_row_tile * num_math_warp_groups
                                                 ? bf16_fp8_q_smem_size
                                                 : bf16_fp8_q_smem_size + smem_weight_cache_size;
        const int bf16_fp8_smem_size =
            bf16_fp8_raw_kv_smem_size > bf16_fp8_cache_smem_size ? bf16_fp8_raw_kv_smem_size : bf16_fp8_cache_smem_size;

        DISPATCH_BLOCK_KV(block_kv, BLOCK_KV, [&] {
            DISPATCH_NEXT_N(next_n, NEXT_N, [&] {
                DISPATCH_NUM_HEADS(num_heads, NUM_HEADS, [&] {
                    if constexpr (BLOCK_KV < 16) {
                        paged_mqa_logits_bf16_fp8_kv_small_block<NEXT_N, NUM_HEADS, BLOCK_KV,
                                                                 kTokensPerWarp, num_math_warp_groups>
                            <<<grid, block, bf16_fp8_smem_size, stream>>>(
                                reinterpret_cast<at::BFloat16*>(q.data_ptr()),
                                reinterpret_cast<uint8_t*>(kv_cache.data_ptr()), kv_cache_scales.data_ptr<float>(),
                                weights.data_ptr<float>(), kv_cache_stride_bytes, aligned_max_context_len,
                                block_table_stride, context_lens.data_ptr<int32_t>(), logits.data_ptr<float>(),
                                block_table.data_ptr<int32_t>());
                    } else {
                        paged_mqa_logits_bf16_fp8_kv<NEXT_N, NUM_HEADS, BLOCK_KV, num_math_warp_groups,
                                                     kTokensPerWarp>
                            <<<grid, block, bf16_fp8_smem_size, stream>>>(
                                reinterpret_cast<at::BFloat16*>(q.data_ptr()),
                                reinterpret_cast<uint8_t*>(kv_cache.data_ptr()), kv_cache_scales.data_ptr<float>(),
                                weights.data_ptr<float>(), kv_cache_stride_bytes, aligned_max_context_len,
                                block_table_stride, context_lens.data_ptr<int32_t>(), logits.data_ptr<float>(),
                                block_table.data_ptr<int32_t>());
                    }
                });
            });
        });
    } else if (kv_is_int8) {
        DISPATCH_BLOCK_KV(block_kv, BLOCK_KV, [&] {
            DISPATCH_MULTI_NEXT_N(next_n, NEXT_N, [&] {
                const dim3 legacy_grid = make_multi_next_legacy_grid(NEXT_N);
                DISPATCH_NUM_HEADS(num_heads, NUM_HEADS, [&] {
                    // N1 remains on the unchanged legacy kernel.  Page-major H8/H16
                    // multi-next cases use Register-QW: it loads every KV tile once
                    // and reuses it for every next query without LDS Q/weight reads.
                    // B4/B8 and H32/H64 retain their established kernels.
                    constexpr bool kUseRegisterQwMultiNextKernel =
                        NEXT_N >= 2 && BLOCK_KV >= 16 && NUM_HEADS <= 16;
                    if constexpr (kUseRegisterQwMultiNextKernel) {
                        dim3 multi_next_block = {(uint32_t)(4 * WARP_SIZE_GPU), 1, 1};
                        paged_mqa_logits_int8_multi_next_reg_qw<int8_t, NEXT_N, NUM_HEADS, 128, BLOCK_KV>
                            <<<multi_next_grid, multi_next_block, 0, stream>>>(
                                q.data_ptr<int8_t>(), kv_cache.data_ptr<int8_t>(), kv_cache_scales.data_ptr<float>(),
                                weights.data_ptr<float>(), batch_size, num_kv_blocks, kv_cache_stride_bytes,
                                aligned_max_context_len, block_table_stride, context_lens.data_ptr<int32_t>(),
                                logits.data_ptr<float>(), block_table.data_ptr<int32_t>(), nullptr);
                    } else if constexpr (BLOCK_KV < 16) {
                        paged_mqa_logits_int8_small_block<
                            int8_t, NEXT_N, NUM_HEADS, 128, BLOCK_KV, kTokensPerWarp, num_math_warp_groups>
                            <<<legacy_grid, block, smem_size, stream>>>(
                                q.data_ptr<int8_t>(), kv_cache.data_ptr<int8_t>(), kv_cache_scales.data_ptr<float>(),
                                weights.data_ptr<float>(), batch_size, num_kv_blocks, kv_cache_stride_bytes,
                                aligned_max_context_len, block_table_stride, context_lens.data_ptr<int32_t>(),
                                logits.data_ptr<float>(), block_table.data_ptr<int32_t>(), nullptr);
                    } else {
                        constexpr int split_kv = BLOCK_KV * num_math_warp_groups;
                        paged_mqa_logits_int8<
                            int8_t, NEXT_N, NUM_HEADS, 128, BLOCK_KV, split_kv, num_math_warp_groups, kTokensPerWarp>
                            <<<legacy_grid, block, smem_size, stream>>>(
                                q.data_ptr<int8_t>(), kv_cache.data_ptr<int8_t>(), kv_cache_scales.data_ptr<float>(),
                                weights.data_ptr<float>(), batch_size, num_kv_blocks, kv_cache_stride_bytes,
                                aligned_max_context_len, block_table_stride, context_lens.data_ptr<int32_t>(),
                                logits.data_ptr<float>(), block_table.data_ptr<int32_t>(), nullptr);
                    }
                });
            });
        });
    } else {
        DISPATCH_FP8_TYPES(q.scalar_type(), FP8_TYPE, [&] {
               DISPATCH_BLOCK_KV(block_kv, BLOCK_KV, [&] {
                   DISPATCH_NEXT_N(next_n, NEXT_N, [&] {
                        DISPATCH_NUM_HEADS(num_heads, NUM_HEADS, [&] {
                           if constexpr (BLOCK_KV < 16) {
                               paged_mqa_logits_fp8_small_block<
                                   FP8_TYPE, NEXT_N, NUM_HEADS, 128, BLOCK_KV,
                                   kTokensPerWarp, num_math_warp_groups><<<grid, block,smem_size, stream>>>(
                                   reinterpret_cast<FP8_TYPE*>(q.data_ptr()),
                                   reinterpret_cast<FP8_TYPE*>(kv_cache.data_ptr()),
                                   kv_cache_scales.data_ptr<float>(), weights.data_ptr<float>(),
                                   batch_size, num_kv_blocks, kv_cache_stride_bytes,
                                   aligned_max_context_len, block_table_stride,
                                   context_lens.data_ptr<int32_t>(), logits.data_ptr<float>(),
                                   block_table.data_ptr<int32_t>(),
                                   use_meta ? schedule_meta.value().data_ptr<int32_t>() : nullptr);
                           } else {
                               constexpr int split_kv = BLOCK_KV * 4;
                               paged_mqa_logits_fp8<
                                   FP8_TYPE, NEXT_N, NUM_HEADS, 128, BLOCK_KV, split_kv,
                                   num_math_warp_groups, kTokensPerWarp>
                                   <<<grid, block, fp8_regular_smem_size, stream>>>(
                                   reinterpret_cast<FP8_TYPE*>(q.data_ptr()),
                                   reinterpret_cast<FP8_TYPE*>(kv_cache.data_ptr()),
                                   kv_cache_scales.data_ptr<float>(), weights.data_ptr<float>(),
                                   batch_size, num_kv_blocks, kv_cache_stride_bytes,
                                   aligned_max_context_len, block_table_stride,
                                   context_lens.data_ptr<int32_t>(), logits.data_ptr<float>(),
                                   block_table.data_ptr<int32_t>(),
                                   use_meta ? schedule_meta.value().data_ptr<int32_t>() : nullptr);
                           }
                       });
                   });
               });
        });
    }

    hipError_t result = hipGetLastError();
    if (result != hipSuccess) {
        printf("launch compute logits kernel error: %d\n", (int)result);
    }

    return logits;
}

}
}

namespace lightop {
namespace deep_gemm {
namespace {

// The MMAC and subgroup layout below require gfx936 wave64. Cache the
// hardware check per host thread/device, including when called via lightop.op.
void require_x3_index_device(int device) {
    static thread_local int checked = -1;
    if (device != checked) {
        hipDeviceProp_t prop{};
        TORCH_CHECK(hipGetDeviceProperties(&prop, device) == hipSuccess, "cannot read X3 index device");
        const std::string_view name(prop.gcnArchName);
        TORCH_CHECK(name.substr(0, name.find(':')) == "gfx936" && prop.warpSize == 64,
                    "X3 native paged INT8 index requires gfx936 wave64");
        checked = device;
    }
}

__device__ __forceinline__ int64_t load_index(const void* base, bool wide, int64_t offset) {
    return wide ? static_cast<const int64_t*>(base)[offset] : static_cast<const int32_t*>(base)[offset];
}

// LightOp's paged INT8 MMAC maps one wave to 16 physical keys and 16 heads.
// X3 uses the same mapping twice for H32, gathering rows from its ratio-4 token
// table and reading K and scale through separate (possibly interleaved) views.
template<typename TableIndex>
__global__ void x3_paged_mqa_logits_int8_kernel(
        const int8_t* __restrict__ q, const int8_t* __restrict__ keys, const float* __restrict__ scales,
        const float* __restrict__ weights, const void* positions, bool wide_pos, const void* requests,
        bool wide_req, const bool* __restrict__ valid, const TableIndex* __restrict__ table,
        int64_t num_requests, int64_t table_stride, int64_t slots, int64_t key_stride, int64_t scale_stride,
        int width, int batch, float* __restrict__ scores, int32_t* __restrict__ lengths) {
    const int row = blockIdx.z * gridDim.y + blockIdx.y;
    if (row >= batch) return;
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int token = lane % 16, part = lane / 16;
    const int first = blockIdx.x * 64 + wave * 16;
    const int64_t req = load_index(requests, wide_req, row);
    const int64_t pos = load_index(positions, wide_pos, row);
    const int64_t last = int64_t(width) * 4 - 1;
    const int length = valid[row] && req >= 0 && req < num_requests && pos >= 0
        ? static_cast<int>(((pos < last ? pos : last) + 1) / 4) : 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) lengths[row] = length;
    // The selector masks by length; the suffix in scores is unspecified.
    if (first >= length) return;
    const int col = first + token;
    const int64_t raw = col < length ? table[req * table_stride + int64_t(col) * 4 + 3] : -1;
    const int64_t slot = raw >= 0 ? raw / 4 : -1;
    const bool keep = slot >= 0 && slot < slots;

    int32x4_t dots[2] = {};
#pragma unroll
    for (int stage = 0; stage < 2; ++stage) {
        const int segment = stage * 64 + part * 16;
        i8x16_t key = {};
        if (keep) __builtin_memcpy(&key, keys + slot * key_stride + segment, sizeof(key));
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            i8x16_t query;
            __builtin_memcpy(&query, q + int64_t(row) * 4096 + (half * 16 + token) * 128 + segment, sizeof(query));
            builtin_i8_mmac(key.front, query.front, dots[half]);
            builtin_i8_mmac(key.rear, query.rear, dots[half]);
        }
    }
    // The ordinary paged epilogue reduces four partial sums. X3 shares the
    // head-by-head FP32 FMA order with prefill, including at Top256 ties.
    float sum = 0.f;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int item = 0; item < 4; ++item) {
#pragma unroll
            for (int group = 0; group < 4; ++group) {
                int dot = __shfl(dots[half][item], group * 16 + token, 64);
                float w = weights[row * 32 + half * 16 + item * 4 + group];
                sum = fmaf(fmaxf(static_cast<float>(dot), 0.f), w, sum);
            }
        }
    }
    if (part == 0 && col < length) {
        scores[int64_t(row) * width + col] = keep ? sum * scales[slot * scale_stride] : -INFINITY;
    }
}

// The selector already sorts logical IDs. Compact holes in that order, with
// the padding on the left as in the prefill Top256 contract.
__global__ void x3_paged_filter_top256_kernel(
        const int64_t* ids, const float* scores, const int32_t* lengths, int width, int64_t* output) {
    int row=blockIdx.x, lane=threadIdx.x;
    bool keep[4];
    int64_t ids_local[4];
    uint64_t masks[4];
    int count=0;
#pragma unroll
    for(int i=0;i<4;++i) {
        int64_t id=ids[int64_t(row)*256+i*64+lane];
        ids_local[i]=id;
        keep[i]=id>=0 && id<lengths[row] && id<width && scores[int64_t(row)*width+id]!=-INFINITY;
        masks[i]=__ballot(keep[i]);
        count+=__popcll(masks[i]);
    }
    int dest=256-count;
#pragma unroll
    for(int i=0;i<4;++i) {
        const int j=i*64+lane;
        if(j<256-count) output[int64_t(row)*256+j]=-1;
        if(keep[i]) {
            int prefix=__popcll(masks[i]&((uint64_t(1)<<lane)-1));
            output[int64_t(row)*256+dest+prefix]=ids_local[i];
        }
        dest+=__popcll(masks[i]);
    }
}

template<typename T>
__global__ void x3_index_rms_squares_kernel(const T* x, float* squares, int64_t n) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n) {float v=static_cast<float>(x[i]); squares[i]=v*v;}
}

template<typename T>
__global__ void x3_index_rms_output_kernel(const T* x, const float* mean, T* out,
                                            int cols, int64_t n, float eps) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n) {
        float inverse=static_cast<float>(1.0/sqrt(static_cast<double>(mean[i/cols]+eps)));
        out[i]=static_cast<T>(static_cast<float>(x[i])*inverse);
    }
}

} // namespace

torch::Tensor x3_filter_paged_top256(const torch::Tensor& ids, const torch::Tensor& scores,
                                   const torch::Tensor& lengths) {
    TORCH_CHECK(ids.is_cuda() && ids.dim()==2 && ids.size(1)==256 && ids.is_contiguous() &&
                ids.scalar_type()==at::kLong && scores.device()==ids.device() &&
                scores.dim()==2 && scores.size(0)==ids.size(0) && scores.is_contiguous() &&
                scores.scalar_type()==at::kFloat && lengths.device()==ids.device() &&
                lengths.dim()==1 && lengths.size(0)==ids.size(0) && lengths.is_contiguous() &&
                lengths.scalar_type()==at::kInt, "invalid X3 Top256 inputs");
    const c10::DeviceGuard guard(ids.device());
    require_x3_index_device(ids.get_device());
    auto output=torch::empty_like(ids);
    if (ids.size(0)) x3_paged_filter_top256_kernel<<<ids.size(0),64,0,at::cuda::getCurrentCUDAStream()>>>(
        ids.data_ptr<int64_t>(),scores.data_ptr<float>(),lengths.data_ptr<int32_t>(),
        scores.size(1),output.data_ptr<int64_t>());
    TORCH_CHECK(hipGetLastError()==hipSuccess,"X3 Top256 filter launch failed");
    return output;
}

torch::Tensor x3_index_rms(const torch::Tensor& x, double eps) {
    TORCH_CHECK(x.is_cuda() && x.dim()==2 && x.is_contiguous() && x.size(1)>0 &&
                (x.scalar_type()==at::kFloat || x.scalar_type()==at::kBFloat16), "invalid X3 index RMS input");
    const c10::DeviceGuard guard(x.device());
    require_x3_index_device(x.get_device());
    auto out=torch::empty_like(x);
    if (!x.numel()) return out;
    auto squares=torch::empty(x.sizes(),x.options().dtype(at::kFloat));
    auto stream=at::cuda::getCurrentCUDAStream();
    const auto grid=(x.numel()+255)/256;
    auto apply=[&](auto ptr) {
        x3_index_rms_squares_kernel<<<grid,256,0,stream>>>(ptr,squares.data_ptr<float>(),x.numel());
        auto means=squares.mean(-1,true);
        using value_type=std::remove_pointer_t<decltype(ptr)>;
        x3_index_rms_output_kernel<<<grid,256,0,stream>>>(ptr,means.data_ptr<float>(),out.data_ptr<value_type>(),
                                                          x.size(1),x.numel(),static_cast<float>(eps));
    };
    if(x.scalar_type()==at::kFloat) apply(x.data_ptr<float>()); else apply(x.data_ptr<at::BFloat16>());
    TORCH_CHECK(hipGetLastError()==hipSuccess,"X3 index RMS launch failed");
    return out;
}

std::vector<torch::Tensor> x3_paged_mqa_logits_int8(
        const torch::Tensor& q, const torch::Tensor& keys, const torch::Tensor& scales,
        const torch::Tensor& weights, const torch::Tensor& positions, const torch::Tensor& requests,
        const torch::Tensor& valid, const torch::Tensor& table, int64_t width) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type()==at::kChar && q.dim()==3 && q.size(1)==32 &&
                q.size(2)==128 && q.is_contiguous(), "expected contiguous INT8 queries [B,32,128]");
    const int64_t batch=q.size(0);
    TORCH_CHECK(batch>0 && batch<=std::numeric_limits<int32_t>::max()/256 && width>0 && width<=std::numeric_limits<int32_t>::max()/4,
                "unsupported X3 index batch or width");
    for (const auto* v : {&keys,&scales,&weights,&positions,&requests,&valid,&table})
        TORCH_CHECK(v->device()==q.device(), "X3 MQA operands must share one GPU");
    TORCH_CHECK(keys.scalar_type()==at::kChar && keys.dim()==2 && keys.size(1)==128 &&
                keys.stride(1)==1 && keys.stride(0)>=128 && scales.scalar_type()==at::kFloat &&
                scales.dim()==1 && scales.size(0)==keys.size(0) && scales.stride(0)>0,
                "expected strided INT8 keys and FP32 row scales");
    TORCH_CHECK(weights.scalar_type()==at::kFloat && weights.dim()==2 && weights.size(0)==batch &&
                weights.size(1)==32 && weights.is_contiguous(), "invalid X3 index weights");
    auto integer=[](const torch::Tensor& t){return t.scalar_type()==at::kInt || t.scalar_type()==at::kLong;};
    TORCH_CHECK(integer(positions) && integer(requests) && valid.scalar_type()==at::kBool &&
                integer(table) && table.dim()==2 && table.size(1)>=width*4 && table.stride(1)==1 &&
                table.stride(0)>=width*4, "invalid X3 positions, request table or lengths");
    for (const auto* v : {&positions,&requests,&valid})
        TORCH_CHECK(v->dim()==1 && v->size(0)==batch && v->is_contiguous(),"invalid X3 batch metadata");
    const c10::DeviceGuard guard(q.device());
    require_x3_index_device(q.get_device());
    auto scores=torch::empty({batch,width},q.options().dtype(at::kFloat));
    auto lengths=torch::empty({batch},q.options().dtype(at::kInt));
    const int grid_rows=static_cast<int>(std::min<int64_t>(batch,65535));
    const dim3 grid((width+63)/64,grid_rows,(batch+grid_rows-1)/grid_rows);
    auto stream=at::cuda::getCurrentCUDAStream();
    auto launch=[&](auto table_ptr) {
        x3_paged_mqa_logits_int8_kernel<<<grid,256,0,stream>>>(
            q.data_ptr<int8_t>(), keys.data_ptr<int8_t>(), scales.data_ptr<float>(), weights.data_ptr<float>(),
            positions.data_ptr(), positions.scalar_type()==at::kLong, requests.data_ptr(),
            requests.scalar_type()==at::kLong, valid.data_ptr<bool>(), table_ptr,table.size(0),table.stride(0),
            keys.size(0),keys.stride(0),scales.stride(0),width,batch,scores.data_ptr<float>(),lengths.data_ptr<int32_t>());
    };
    if(table.scalar_type()==at::kInt) launch(table.data_ptr<int32_t>()); else launch(table.data_ptr<int64_t>());
    TORCH_CHECK(hipGetLastError()==hipSuccess, "X3 paged MQA launch failed");
    return {scores,lengths};
}

namespace {

template <typename TableIndex>
__global__ void gather_paged_index_rows_kernel(
    const int8_t* keys, const float* scales, const TableIndex* table,
    const void* requests, bool requests_wide, const int32_t* lengths,
    c10::BFloat16* output, int64_t rows, int64_t key_stride,
    int64_t scale_stride, int64_t table_stride, int64_t request_count,
    int64_t batch, int64_t first, int64_t count) {
    constexpr int64_t width = 128;
    const int64_t entry = static_cast<int64_t>(blockIdx.x) * 2 + threadIdx.x / width;
    if (entry >= batch * count) return;
    const int64_t row = entry / count;
    const int64_t col = first + entry % count;
    const int64_t request = max(int64_t{0},
                                min(load_index(requests, requests_wide, row), request_count - 1));
    int64_t key = col < lengths[row] ? table[request * table_stride + col * 4 + 3] >> 2 : 0;
    if (key < 0) key += rows;
    const int64_t lane = threadIdx.x % width;
    const float value = key >= 0 && key < rows
        ? static_cast<float>(keys[key * key_stride + lane]) * scales[key * scale_stride]
        : 0.0f;
    output[entry * width + lane] = c10::BFloat16(value);
}

} // namespace

at::Tensor gather_paged_index_rows(
    const at::Tensor& keys, const at::Tensor& scales, const at::Tensor& table,
    const at::Tensor& requests, const at::Tensor& lengths, int64_t first, int64_t count) {
    TORCH_CHECK(keys.is_cuda() && keys.scalar_type() == at::kChar && keys.dim() == 2 &&
                keys.size(1) == 128 && keys.stride(1) == 1 && keys.stride(0) >= 128,
                "expected row-major INT8 keys [rows, 128]");
    for (const auto* tensor : {&keys, &scales, &table, &requests, &lengths}) {
        TORCH_CHECK(tensor->device() == keys.device() && !tensor->is_neg(),
                    "paged index operands must share a device and must not be negative views");
    }
    TORCH_CHECK(scales.scalar_type() == at::kFloat && scales.dim() == 1 &&
                scales.size(0) == keys.size(0) && scales.stride(0) > 0,
                "expected one FP32 scale per key");
    TORCH_CHECK(table.dim() == 2 && table.size(0) > 0 && table.stride(1) == 1 &&
                (table.scalar_type() == at::kInt || table.scalar_type() == at::kLong),
                "expected row-major INT32 or INT64 request table");
    TORCH_CHECK(first >= 0 && first <= table.size(1) / 4 &&
                count >= 0 && count <= table.size(1) / 4 - first,
                "requested logical key range is outside the table");
    TORCH_CHECK(requests.dim() == 1 && requests.is_contiguous() &&
                (requests.scalar_type() == at::kInt || requests.scalar_type() == at::kLong) &&
                lengths.sizes() == requests.sizes() && lengths.is_contiguous() &&
                lengths.scalar_type() == at::kInt,
                "expected contiguous INT32 or INT64 requests and INT32 lengths");
    const c10::DeviceGuard guard(keys.device());
    auto output = at::empty({requests.numel(), count, 128}, keys.options().dtype(at::kBFloat16));
    if (!output.numel()) return output;
    const int64_t blocks = (output.numel() / 128 + 1) / 2;
    TORCH_CHECK(blocks <= std::numeric_limits<int>::max(), "too many key rows to gather");
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto launch = [&](const auto* table_data) {
        gather_paged_index_rows_kernel<<<blocks, 256, 0, stream>>>(
            keys.data_ptr<int8_t>(), scales.data_ptr<float>(), table_data,
            requests.data_ptr(), requests.scalar_type() == at::kLong, lengths.data_ptr<int32_t>(),
            output.data_ptr<c10::BFloat16>(), keys.size(0), keys.stride(0), scales.stride(0),
            table.stride(0), table.size(0), requests.numel(), first, count);
    };
    if (table.scalar_type() == at::kInt) {
        launch(table.data_ptr<int32_t>());
    } else {
        launch(table.data_ptr<int64_t>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

} // namespace deep_gemm
} // namespace lightop
