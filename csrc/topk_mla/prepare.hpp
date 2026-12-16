// SPDX-License-Identifier: Apache-2.0
using chunks8 = uint16_t __attribute__((ext_vector_type(8)));
struct JointArgs {
  const chunks8* q;
  const int *positions, *origins;
  chunks8* replicas;
  int *raw, *aligned, *totals;
  int batch;
  static constexpr int slots = 65547, parts = 4;
};
__device__ __forceinline__ int physical_row(int row, int part, const JointArgs& a) {
  return ((row % 6) * 4 + part) * a.batch + row / 6;
}
__device__ __forceinline__ int64_t position(int row, const JointArgs& a) {
  return a.positions[row];
}
__device__ __forceinline__ int64_t raw_origin(int req, const JointArgs& a) {
  return a.origins[req];
}
__device__ __forceinline__ void replicate(int row, const JointArgs& a) {
  const int i = threadIdx.x;
  auto frag = a.q[row * 1024 + i];
  for (int part = 0; part < a.parts; ++part)
    a.replicas[physical_row(row, part, a) * 1024 + i] = frag;
  if (i < 3) {
    const int64_t pos = position(row, a), visible = (pos + 1) / 2, origin = raw_origin(row / 6, a);
    const int64_t key = (visible > 0 ? visible * 2 - 2 : 0) + i;
    a.raw[row * 1027 + i] =
        (key <= pos && key >= origin && key - origin < 8) ? int(key - origin) : -1;
  }
}
template <bool Fast, bool Partition>
__global__ __launch_bounds__(1024) void finish_and_group(const float* scores, const int* lengths,
                                                         const uint64_t* pool, const int* counts,
                                                         int* chosen, JointArgs data) {
  const int rows = data.batch * 6, row = blockIdx.x;
  if (row >= rows) {
    replicate(row - rows, data);
    return;
  }
  const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
  if (lengths[row] <= 0) {
    chosen[row * 1024 + tid] = -1;
    data.raw[row * 1027 + 3 + tid] = -1;
    data.aligned[physical_row(row, tid / 256, data) * 256 + tid % 256] = -1;
    return;
  }
  __shared__ int ranked[1024];
  rank_row<Fast, Partition>(scores, lengths, pool, counts, ranked, data.totals);
  __syncthreads();
  const int id = ranked[tid];
  chosen[row * 1024 + tid] = id;
  const bool valid = id >= 0 && id < (position(row, data) + 1) / 2 && id < data.slots - 8;
  const int key = valid ? id + 8 : -1;
  data.raw[row * 1027 + 3 + tid] = key;
  const unsigned bucket = valid ? unsigned(key) >> 13 : 15;
  __shared__ unsigned counts_by_bucket[256];
  const auto b0 = __ballot(bucket & 1u), b1 = __ballot(bucket & 2u);
  const auto b2 = __ballot(bucket & 4u), b3 = __ballot(bucket & 8u);
  auto members = [&](unsigned k) {
    return ((k & 1) ? b0 : ~b0) & ((k & 2) ? b1 : ~b1) & ((k & 4) ? b2 : ~b2) &
           ((k & 8) ? b3 : ~b3);
  };
  const auto matching = members(bucket);
  if (lane < 16) counts_by_bucket[lane * 16 + wave] = __popcll(members(lane));
  __syncthreads();
  if (wave == 0) {
    const unsigned a = counts_by_bucket[lane * 4], b = counts_by_bucket[lane * 4 + 1];
    const unsigned c = counts_by_bucket[lane * 4 + 2], d = counts_by_bucket[lane * 4 + 3];
    const unsigned local = a + b + c + d;
    unsigned inclusive = local;
#pragma unroll
    for (int delta = 1; delta < 64; delta *= 2) {
      unsigned previous = __shfl_up(inclusive, delta, 64);
      if (lane >= delta) inclusive += previous;
    }
    const unsigned first = inclusive - local;
    counts_by_bucket[lane * 4] = first;
    counts_by_bucket[lane * 4 + 1] = first + a;
    counts_by_bucket[lane * 4 + 2] = first + a + b;
    counts_by_bucket[lane * 4 + 3] = first + a + b + c;
  }
  __syncthreads();
  unsigned offset = counts_by_bucket[bucket * 16 + wave];
  offset = __builtin_amdgcn_mbcnt_lo(uint32_t(matching), offset);
  offset = __builtin_amdgcn_mbcnt_hi(uint32_t(matching >> 32), offset);
  const int width = 1024 / data.parts;
  data.aligned[physical_row(row, offset / width, data) * width + offset % width] =
      valid ? row / 6 * data.slots + key : -1;
}
