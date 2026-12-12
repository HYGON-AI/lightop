// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>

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
void ipc_copy_local(int64_t local_address, const at::Tensor& output);

void vocab_embedding_scatter(const at::Tensor& ids, const at::Tensor& weight,
                             const at::Tensor& peers, int64_t vocab_start, int64_t vocab_end,
                             int64_t vocab_size, int64_t rank, int64_t waves);

}  // namespace lightop::communication
