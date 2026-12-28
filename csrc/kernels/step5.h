// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <hip/hip_runtime_api.h>

struct WindowRange;
using u8 = unsigned char;
using ID = unsigned long long;

extern "C" int step5_router_shared_gateup(const short* x, const signed char* xq,
                           const void* router, const void* shared, int* parts,
                           int rows, hipStream_t stream);
extern "C" int step5_swa_window_ranges(int rows, int n, const int *cu, const int *l,
                                  const int *table, int sb, WindowRange *dst,
                                  hipStream_t stream);
extern "C" int step5_swa_attention_gate_quant(int rows, int n, const u8 *q, const u8 *kcache,
                                 const u8 *vcache, const int *cu, const int *l,
                                 const int *table, const short *gate,
                                 signed char *xq, float *xs, float scale,
                                 int sq, int sb, int gs, hipStream_t stream,
                                 const WindowRange *plan);
extern "C" int step5_swa_qk_norm_rope_cache(int tokens, int ns, int stride, const short *qkv,
                               const long *pos, const float *qw,
                               const float *kw, const short *cs, float eps,
                               const long *slots, u8 *q, u8 *k, u8 *v,
                               hipStream_t stream);
extern "C" int step5_dsa_sparse_attention_split(int rows, int splits, int slots,
                                    const short *q, const u8 *k, const u8 *v,
                                    const ID *ids, const int *c, const int *l,
                                    float *o, float *lse, float scale,
                                    hipStream_t stream);
extern "C" int step5_dsa_sparse_attention_merge(int code, int n, const float *o,
                                   const float *m, short *y, float *z,
                                   hipStream_t st);
