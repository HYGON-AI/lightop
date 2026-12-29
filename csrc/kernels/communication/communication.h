// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>
#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <optional>
#include <string>

namespace lightop::communication {

void ipc_barrier(const at::Tensor& peers, int64_t local_address, int64_t rank);

void ipc_all_gather_stage(const at::Tensor& input, int64_t local_address, int64_t slot_words,
                          int64_t block);
void ipc_all_gather_pull(const at::Tensor& peers, const at::Tensor& output, int64_t slot_words,
                         int64_t words, int64_t block, int64_t local_rank, int64_t row_words,
                         bool expand_bf16);
void ipc_pull_rank_major(const at::Tensor& output, const at::Tensor& input,
                         int64_t local_slot_address, const at::Tensor& peers,
                         int64_t signal_address, int64_t rank, int64_t slot_offset,
                         int64_t blocks_per_peer = 8);
void ipc_copy_local(int64_t local_address, const at::Tensor& output);

int64_t moe_int8_dispatch_workspace_bytes(int64_t hidden_size = 4096);
void moe_int8_dispatch(const at::Tensor& peers, int64_t address, int64_t rank,
                       const at::Tensor& x, const at::Tensor& ids, const at::Tensor& y,
                       const at::Tensor& scales, const at::Tensor& counts, const at::Tensor& src,
                       const at::Tensor& ranges, const std::optional<at::Tensor>& weights,
                       int64_t meta, int64_t meta_bytes, int64_t workspace_bytes,
                       bool wave_prefix);
void moe_int8_combine_compact(const at::Tensor& peer_meta, const at::Tensor& peer_data,
                              const at::Tensor& peer_epoch, int64_t meta, int64_t data,
                              int64_t epoch, const at::Tensor& down, const at::Tensor& src,
                              const at::Tensor& ranges, const at::Tensor& ids,
                              const at::Tensor& weights, const at::Tensor& out, int64_t rank,
                              int64_t capacity, int64_t meta_bytes, int64_t data_bytes,
                              int64_t epoch_bytes, bool published);

void moe_int8_combine_send(const at::Tensor& peers, const at::Tensor& inverse,
                           const at::Tensor& weights, const at::Tensor& down, int64_t cap,
                           int64_t hidden, int64_t rank, int64_t topk, int64_t groups_per_cta,
                           int64_t waves, bool per_token = false);
void moe_int8_combine_receive(int64_t local_address, const at::Tensor& ids,
                              const at::Tensor& output,
                              const std::optional<at::Tensor>& shared_output,
                              double routed_scaling_factor, int64_t cap, int64_t experts_per_rank,
                              int64_t topk, int64_t receive_block, bool per_token = false);

#ifdef LIGHTOP_HAS_RCCL
std::string multinode_all_gather_unique_id();
int64_t multinode_all_gather_init(const std::string& encoded_id, int64_t node, int64_t device,
                                  int64_t nodes = 2);
void multinode_all_gather_destroy(int64_t communicator);
void multinode_all_gather(const at::Tensor& output, const at::Tensor& shard,
                          const at::Tensor& peers, const at::Tensor& flags, int64_t communicator,
                          int64_t staging_address, int64_t flag_address, int64_t slot_bytes,
                          int64_t local_rank, bool interleave, int64_t nodes = 2);
#endif

void vocab_embedding_scatter(const at::Tensor& ids, const at::Tensor& weight,
                             const at::Tensor& peers, int64_t vocab_start, int64_t vocab_end,
                             int64_t vocab_size, int64_t rank, int64_t waves);

namespace tp {
// Opaque AITER handle and registered input owned by the TP group.
// Keep AITER headers out of the public API and ordinary IPC builds.
struct PeerGroup {
    const uintptr_t* ipc;
    uintptr_t handle, input;
    int world;
};
bool fabric_available();

void add_rmsnorm_int8_quant_out(
    hipStream_t stream, void* x, void* routed, void* residual, void* weight, void* summed,
    void* quant, void* scales, void* counters, int rows, int stride, float eps);

void add_rmsnorm_quant_all_gather_out(
    hipStream_t stream, PeerGroup group, int rank, void* shared, void* routed,
    void* residual, void* weight, void* summed, void* result, void* scales, void* counters,
    int rows, int stride, float eps, int offset, bool defer_end, int replicas);

void int8_all_gather_out(
    hipStream_t stream, PeerGroup group, int rank, int world, void* output, void* scales,
    int rows, int width, int tokens);

void reduce_scatter_rmsnorm_quant_out(
    hipStream_t stream, PeerGroup group, int rank, void* residual, void* weight, void* summed,
    void* norm, void* quant, void* scales, int rows, int residual_stride, float eps, int offset,
    bool defer_end);

// Source compatibility for callers of the original TP launchers.
inline constexpr auto& owner_add_norm_out = add_rmsnorm_int8_quant_out;
inline constexpr auto& owner_gather_release_out = add_rmsnorm_quant_all_gather_out;
inline constexpr auto& dispatch_quant_gather = int8_all_gather_out;
inline constexpr auto& rs_norm_out = reduce_scatter_rmsnorm_quant_out;
}  // namespace tp

}  // namespace lightop::communication
