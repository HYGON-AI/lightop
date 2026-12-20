// SPDX-License-Identifier: Apache-2.0
#include "ihc_math.cuh"

namespace {
// Share each 128-bit weight load between adjacent tokens. The projection
// reads exactly the BF16 residual that is stored after the optional cap.
template <bool Shared>
__global__ __launch_bounds__(256) void post_reduce(
    const B4 *__restrict__ hidden, const B4 *__restrict__ residual,
    const float *__restrict__ post, const F4 *__restrict__ weight,
    const B4 *__restrict__ extra, B4 *__restrict__ updated,
    float *__restrict__ partial, float *__restrict__ squares) {
  int t = threadIdx.x, split = blockIdx.x, first = blockIdx.y * 2;
  int off = split * 256 + t, h = (split % 7) * 256 + t;
  __shared__ float sums[2][9][4];
  // In the six-row verify path, issue both residual reads before the
  // eight weight vectors. The compiler fence orders loads, not waves.
  B4 xs[2], residuals[2], extras[2];
  float gates[2];
  {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int r = first + i;
      xs[i] = hidden[r * (D / 4) + h];
      residuals[i] = residual[r * D + off];
      if constexpr (Shared)
        extras[i] = extra[r * (D / 4) + h];
      gates[i] = post[4 * r + split / 7];
    }
    asm volatile("" ::: "memory");
  }
  F4 w[8];
#pragma unroll
  for (int g = 0; g < 8; ++g)
    w[g] = weight[g * D + off];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int r = first + i;
    B4 x = xs[i], v = residuals[i];
    float k = gates[i];
    F4 a;
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      B2 u = {x[j], x[j + 1]};
      if constexpr (Shared)
        u = pack(add_ordered(2.0f * fp(u[0]), fp(extras[i][j])),
                 add_ordered(2.0f * fp(u[1]), fp(extras[i][j + 1])));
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
        sums[i][g][t / 64] = s;
    }
  }
  __syncthreads();
  int g = t % 16, i = t / 16;
  if (t < 32 && g < 9) {
    const float *p = sums[i][g];
    float s = add_ordered(p[3], add_ordered(p[2], add_ordered(p[0], p[1])));
    int dest = (first + i) * Splits + split;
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
  // Three pairs of rows; only shared-expert addition is optional.
  dim3 grid(Splits, 3);
  if (extra)
    post_reduce<true>
        <<<grid, 256, 0, stream>>>(h, r, p, w, extra, out, part, sq);
  else
    post_reduce<false>
        <<<grid, 256, 0, stream>>>(h, r, p, w, extra, out, part, sq);
  return hipGetLastError();
}
