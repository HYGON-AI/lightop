// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <hip/hip_runtime_api.h>

extern "C" int step5_router_shared_gateup(const short* x, const signed char* xq,
                           const void* router, const void* shared, int* parts,
                           int rows, hipStream_t stream);
