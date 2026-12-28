// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../../beta/params.h"
#include <hip/hip_runtime.h>

namespace lightop::mqa_fp8 {
// The caller owns all workspaces on the current PyTorch stream.
hipError_t launch_causal(MqaFp8Params p, float *weights, uint8_t *packed, hipStream_t stream);
} // namespace lightop::mqa_fp8
