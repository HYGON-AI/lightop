// SPDX-License-Identifier: Apache-2.0
#include "ihc_math.cuh"

namespace {
// Give each token its own block per split. Project the BF16 residual
// exactly as stored after the optional cap.
template <bool Shared>
__global__ __launch_bounds__(256) void post_reduce(
    const B4 *__restrict__ hidden, const B4 *__restrict__ residual,
    const float *__restrict__ post, const F4 *__restrict__ weight,
    const B4 *__restrict__ extra, B4 *__restrict__ updated,
    float *__restrict__ partial, float *__restrict__ squares) {
  const int t = threadIdx.x, split = blockIdx.x, r = blockIdx.y;
  const int off = split * 256 + t, h = r * (D / 4) + (split % 7) * 256 + t;
  __shared__ float sums[9][4];
  B4 x = hidden[h], v = residual[r * D + off], add;
  if constexpr (Shared)
    add = extra[h];
  const float k = post[4 * r + split / 7];
  asm volatile("" ::: "memory");
  F4 w[8];
#pragma unroll
  for (int g = 0; g < 8; ++g)
    w[g] = weight[g * D + off];
  F4 a;
#pragma unroll
  for (int j = 0; j < 4; j += 2) {
    B2 u = {x[j], x[j + 1]};
    if constexpr (Shared)
      u = pack(add_ordered(2.0f * fp(u[0]), fp(add[j])),
               add_ordered(2.0f * fp(u[1]), fp(add[j + 1])));
    B2 b = pack(add_ordered(fp(v[j]), mul_ordered(fp(u[0]), k)),
                add_ordered(fp(v[j + 1]), mul_ordered(fp(u[1]), k)));
    b = soften(b);
    v[j] = b[0];
    v[j + 1] = b[1];
    a[j] = fp(b[0]);
    a[j + 1] = fp(b[1]);
  }
  updated[r * D + off] = v;
#pragma unroll
  for (int g = 0; g < 9; ++g) {
    float s = wave_sum(ordered_dot(a, g == 8 ? a : w[g]));
    if ((t & 63) == 63)
      sums[g][t / 64] = s;
  }
  __syncthreads();
  if (t < 9) {
    const int g = t;
    const float *p = sums[g];
    float s = add_ordered(p[3], add_ordered(p[2], add_ordered(p[0], p[1])));
    int dest = r * Splits + split;
    if (g == 8)
      squares[dest] = s;
    else
      partial[dest * 8 + g] = s;
  }
}
} // namespace

extern "C" int lightop_ihc_reduce(const B4 *h, const B4 *r, const float *p,
                                 const F4 *w, const B4 *extra, B4 *out,
                                 float *part, float *sq, hipStream_t stream) {
  dim3 grid(Splits, 6);
  if (extra)
    post_reduce<true>
        <<<grid, 256, 0, stream>>>(h, r, p, w, extra, out, part, sq);
  else
    post_reduce<false>
        <<<grid, 256, 0, stream>>>(h, r, p, w, extra, out, part, sq);
  return hipGetLastError();
}
