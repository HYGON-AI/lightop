// SPDX-License-Identifier: Apache-2.0
// Use the registered IPC pool and per-block protocol of all_reduce_mhc_hip.cuh.
// Never register a graph allocation on gfx938.
#include "ihc_math.cuh"
#include <custom_all_reduce.cuh>

// The iHC producer writes three planes to the local registered input buffer.
// Each block reads the same peer and slice on all ranks, as required by the
// per-block AITER start/end protocol. The outputs are separate dense tensors.
namespace {
using IpcPack = uint32_t __attribute__((ext_vector_type(4)));
constexpr int kRows = 6, kThreads = 192, kPeers = 4;
constexpr int kPacks = kRows * D / sizeof(IpcPack); // INT8 plane
static_assert(kPacks == 14 * kThreads && 14 * kPeers <= aiter::kMaxBlocks);

__global__ __launch_bounds__(kThreads) void ipc_gather_ihc_quant(
    aiter::RankData *peers, aiter::RankSignals signals, aiter::Signal *local,
    int rank, IpcPack *__restrict__ out, IpcPack *__restrict__ quant,
    float *__restrict__ scale) {
  int peer = blockIdx.x % kPeers;
  int i = blockIdx.x / kPeers * kThreads + threadIdx.x;
  const auto *src = static_cast<const IpcPack *>(peers->ptrs[peer]);
  aiter::start_sync<kPeers>(signals, local, rank);
  if (i < kRows)
    scale[peer * kRows + i] =
        reinterpret_cast<const float *>(src + 3 * kPacks)[i];
  IpcPack lo = src[i], hi = src[i + kPacks], q = src[i + 2 * kPacks];
  out[peer * 2 * kPacks + i] = lo;
  out[peer * 2 * kPacks + i + kPacks] = hi;
  quant[peer * kPacks + i] = q;
  aiter::end_sync<kPeers, true>(signals, local, rank);
}

// KDA consumes only the prequantized operand. Each TP rank publishes
// [6,7168] INT8 followed by six FP32 scales, without a BF16 staging plane.
__global__ __launch_bounds__(kThreads) void ipc_gather_ihc_int8(
    aiter::RankData *peers, aiter::RankSignals signals, aiter::Signal *local,
    int rank, IpcPack *__restrict__ quant, float *__restrict__ scale) {
  const int peer = blockIdx.x % kPeers;
  const int i = blockIdx.x / kPeers * kThreads + threadIdx.x;
  const auto *src = static_cast<const IpcPack *>(peers->ptrs[peer]);
  aiter::start_sync<kPeers>(signals, local, rank);
  if (i < kRows)
    scale[peer * kRows + i] = reinterpret_cast<const float *>(src + kPacks)[i];
  quant[peer * kPacks + i] = src[i];
  aiter::end_sync<kPeers, true>(signals, local, rank);
}

// Reuse the registered input for the entire batch. Keep the number of
// synchronizing blocks independent of the row count, including partial
// stripes. Every rank assigns exactly the same slices to each block.
template <bool Both>
__global__ __launch_bounds__(kThreads) void ipc_gather_ihc_rows(
    aiter::RankData *peers, aiter::RankSignals signals, aiter::Signal *local,
    int rank, IpcPack *__restrict__ out, IpcPack *__restrict__ quant,
    float *__restrict__ scale, int rows) {
  const int peer = blockIdx.x % kPeers;
  const int first = blockIdx.x / kPeers * kThreads + threadIdx.x;
  const int stride = gridDim.x / kPeers * kThreads;
  const int packs = rows * (D / sizeof(IpcPack));
  const auto *src = static_cast<const IpcPack *>(peers->ptrs[peer]);
  const auto *q = src + (Both ? 2 * packs : 0);
  const auto *s = reinterpret_cast<const float *>(q + packs);
  aiter::start_sync<kPeers>(signals, local, rank);
  for (int i = first; i < rows; i += stride)
    scale[peer * rows + i] = s[i];
  for (int i = first; i < packs; i += stride) {
    if constexpr (Both) {
      out[peer * 2 * packs + i] = src[i];
      out[peer * 2 * packs + i + packs] = src[i + packs];
    }
    quant[peer * packs + i] = q[i];
  }
  aiter::end_sync<kPeers, true>(signals, local, rank);
}

// A wave reads 2 x 8 BF16 values per lane: seven full waves per row.
// Assign three waves per CTA across row boundaries, always on one peer.
// The exact row absmax is available, so there is no inter-wave reduction.
using BF8 = uint16_t __attribute__((ext_vector_type(8)));
using Q8 = int8_t __attribute__((ext_vector_type(8)));
constexpr int kWave = 64, kWavesPerRow = D / (2 * 8 * kWave);
constexpr int kWavesPerBlock = kThreads / kWave;
constexpr int kGatherBlocks = kRows * kWavesPerRow / kWavesPerBlock * kPeers;
static_assert(kWavesPerRow == 7 && kRows * kWavesPerRow % kWavesPerBlock == 0);
static_assert(kGatherBlocks <= aiter::kMaxBlocks);

__device__ __forceinline__ void pull_absmax(int peer, const BF8 *src, BF8 *out,
                                            Q8 *quant, float *scale) {
  constexpr int width = D / 8;
  int lane = threadIdx.x % kWave;
  int wave = blockIdx.x / kPeers * kWavesPerBlock + threadIdx.x / kWave;
  int src_row = wave / kWavesPerRow, part = wave % kWavesPerRow;
  int row = peer * kRows + src_row;
  float m = reinterpret_cast<const float *>(src + kRows * width)[src_row];
  BF8 x[2];
#pragma unroll
  for (int j = 0; j < 2; ++j)
    x[j] = src[src_row * width + (part * 2 + j) * kWave + lane];
  if (!lane && !part)
    scale[row] = m / 127.f;
  float inv = 127.f / m;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int dest = row * width + (part * 2 + j) * kWave + lane;
    out[dest] = x[j];
    Q8 q;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      q[i] = static_cast<int8_t>(nearbyintf(fp(x[j][i]) * inv));
    quant[dest] = q;
  }
}

__global__ __launch_bounds__(kThreads) void ipc_gather_ihc_absmax(
    aiter::RankData *peers, aiter::RankSignals signals, aiter::Signal *local,
    int rank, BF8 *__restrict__ out, Q8 *__restrict__ quant,
    float *__restrict__ scale) {
  int peer = blockIdx.x % kPeers;
  auto *src = static_cast<const BF8 *>(peers->ptrs[peer]);
  aiter::start_sync<kPeers>(signals, local, rank);
  pull_absmax(peer, src, out, quant, scale);
  aiter::end_sync<kPeers, true>(signals, local, rank);
}

// Dedicated two-slot transport, inspired by LightOp IpcPeerBuffer. The
// publication barrier and the pull share one grid. For block b, rank r reads
// (r+b)%4 and signals only its reader (r-b)%4. Every rank still consumes
// all peers before completing this grid, for all three wire formats. The
// stream orders every N read before publishing N+1, so a producer cannot
// reuse the slot for N+2 until all its readers have finished N.
constexpr int kSlotBytes = 128 * 1024;
constexpr int kFlagBase = 129152; // 129024 BF16 + INT8, 6 FP32, padded
constexpr int kRingBlocks = kPeers * (kPacks / kThreads);
static_assert(kFlagBase >= kRows * (3 * D + sizeof(float)));
static_assert(kFlagBase + 8 * sizeof(uint32_t) * kRingBlocks <= kSlotBytes);

__device__ __forceinline__ uint32_t *ring_flags(char *ptr, int block) {
  return reinterpret_cast<uint32_t *>(ptr + kFlagBase) + 8 * block;
}

enum class RingFormat { Int8, Absmax, Both };
template <RingFormat Mode>
__global__ __launch_bounds__(kThreads) void ipc_gather_ihc_ring(
    const aiter::RankData *peers, char **next, int rank,
    IpcPack *__restrict__ out, IpcPack *__restrict__ quant,
    float *__restrict__ scale) {
  const int b = blockIdx.x, t = threadIdx.x;
  const int peer = (b + rank) % kPeers;
  const int i = b / kPeers * kThreads + t;
  auto *self = static_cast<char *>(const_cast<void *>(peers->ptrs[rank]));
  auto *flags = ring_flags(self, b);
  // All waves snapshot the local epoch before the single barrier below.
  const uint32_t old = static_cast<volatile uint32_t *>(flags)[kPeers];
  const uint32_t epoch = old + 1;
  auto *src = reinterpret_cast<const IpcPack *>(
      static_cast<const char *>(peers->ptrs[peer]) + (old & 1) * kSlotBytes);
  if (!t && peer != rank) {
    const int reader = (rank + kPeers - b % kPeers) % kPeers;
    auto *remote = ring_flags(
        static_cast<char *>(const_cast<void *>(peers->ptrs[reader])), b);
    __hip_atomic_store(remote + rank, epoch, __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_SYSTEM);
    // A peer may be one publication ahead, including across UINT32_MAX.
    while (
        static_cast<int32_t>(__hip_atomic_load(flags + peer, __ATOMIC_ACQUIRE,
                                               __HIP_MEMORY_SCOPE_SYSTEM) -
                             epoch) < 0) {
    }
  }
  __syncthreads();
  if (!t) {
    flags[kPeers] = epoch;
    if (!b)
      *next = self + (epoch & 1) * kSlotBytes;
  }
  if constexpr (Mode == RingFormat::Absmax) {
    pull_absmax(peer, reinterpret_cast<const BF8 *>(src),
                reinterpret_cast<BF8 *>(out), reinterpret_cast<Q8 *>(quant),
                scale);
  } else {
    constexpr int offset = Mode == RingFormat::Both ? 2 * kPacks : 0;
    if (i < kRows)
      scale[peer * kRows + i] =
          reinterpret_cast<const float *>(src + offset + kPacks)[i];
    if constexpr (Mode == RingFormat::Both) {
      out[peer * 2 * kPacks + i] = src[i];
      out[peer * 2 * kPacks + i + kPacks] = src[i + kPacks];
    }
    quant[peer * kPacks + i] = src[offset + i];
  }
}

} // namespace

extern "C" int lightop_ihc_ipc_gather_quant(aiter::CustomAllreduce *comm,
                                           void *pool, IpcPack *out,
                                           IpcPack *quant, float *scale,
                                           int use_absmax, hipStream_t stream) {
  if (!comm || comm->world_size_ != kPeers || !comm->input_buffer.count(pool) ||
      !quant || !scale)
    return hipErrorInvalidValue;
  auto *peers = comm->get_buffer_RD(stream, pool);
  if (!out) {
    if (use_absmax)
      return hipErrorInvalidValue;
    ipc_gather_ihc_int8<<<kPeers *(kPacks / kThreads), kThreads, 0, stream>>>(
        peers, comm->sg_, comm->self_sg_, comm->rank_, quant, scale);
    return hipGetLastError();
  }
  if (use_absmax) {
    ipc_gather_ihc_absmax<<<kGatherBlocks, kThreads, 0, stream>>>(
        peers, comm->sg_, comm->self_sg_, comm->rank_,
        reinterpret_cast<BF8 *>(out), reinterpret_cast<Q8 *>(quant), scale);
    return hipGetLastError();
  }
  ipc_gather_ihc_quant<<<kPeers *(kPacks / kThreads), kThreads, 0, stream>>>(
      peers, comm->sg_, comm->self_sg_, comm->rank_, out, quant, scale);
  return hipGetLastError();
}

extern "C" int lightop_ihc_ipc_gather_rows(aiter::CustomAllreduce *comm,
                                          void *pool, IpcPack *out,
                                          IpcPack *quant, float *scale,
                                          int rows, hipStream_t stream) {
  if (!comm || comm->world_size_ != kPeers || !comm->input_buffer.count(pool) ||
      !quant || !scale || rows <= 0 || rows > INT32_MAX / (kPeers * D))
    return hipErrorInvalidValue;
  auto *peers = comm->get_buffer_RD(stream, pool);
  auto launch = [&]<bool Both>() {
    ipc_gather_ihc_rows<Both><<<kRingBlocks, kThreads, 0, stream>>>(
        peers, comm->sg_, comm->self_sg_, comm->rank_, out, quant, scale, rows);
  };
  if (out)
    launch.operator()<true>();
  else
    launch.operator()<false>();
  return hipGetLastError();
}

extern "C" int lightop_ihc_ipc_gather_ring(aiter::CustomAllreduce *comm,
                                          void *pool, char **next, IpcPack *out,
                                          IpcPack *quant, float *scale,
                                          int use_absmax, hipStream_t stream) {
  if (!comm || comm->world_size_ != kPeers || !comm->input_buffer.count(pool) ||
      !next || !quant || !scale || (!out && use_absmax))
    return hipErrorInvalidValue;
  auto *peers = comm->get_buffer_RD(stream, pool);
  auto launch = [&]<RingFormat Mode>() {
    ipc_gather_ihc_ring<Mode><<<kRingBlocks, kThreads, 0, stream>>>(
        peers, next, comm->rank_, out, quant, scale);
  };
  if (!out)
    launch.operator()<RingFormat::Int8>();
  else if (use_absmax)
    launch.operator()<RingFormat::Absmax>();
  else
    launch.operator()<RingFormat::Both>();
  return hipGetLastError();
}

// Resolve the four registered mappings once outside graph capture. Each
// rank sees a different virtual address for the KDA region of each peer.
namespace {
__global__ void kda_peer_table(const aiter::RankData *peers,
                               uintptr_t *addresses, int offset) {
  int i = threadIdx.x;
  if (i < kPeers)
    addresses[i] = reinterpret_cast<uintptr_t>(peers->ptrs[i]) + offset;
}
} // namespace

extern "C" int lightop_ihc_ipc_peers(aiter::CustomAllreduce *comm, void *pool,
                                    uintptr_t *addresses, int offset,
                                    hipStream_t stream) {
  if (!comm || comm->world_size_ != kPeers || !comm->input_buffer.count(pool) ||
      !addresses || offset != 2 * kSlotBytes)
    return hipErrorInvalidValue;
  kda_peer_table<<<1, 64, 0, stream>>>(comm->get_buffer_RD(stream, pool),
                                       addresses, offset);
  return hipGetLastError();
}
