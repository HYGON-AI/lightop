// SPDX-License-Identifier: Apache-2.0
#include "tp_collective.cuh"

namespace lightop::communication::tp {
// Input per rank: contiguous INT8 rows, contiguous FP32 scales, padding.
// Output: contiguous global INT8 rows and FP32 scales. No arithmetic on data.
template <int ngpus, typename Peers>
__global__ void __launch_bounds__(512, 1)
    allgather_quant_soa(Peers peers, uint4 *result, uint32_t *scales,
                        int rank, int rows, int width, int tokens) {
    constexpr int lanes = 512 / ngpus;
    const int source_rank = threadIdx.x / lanes;
    const int lane = threadIdx.x % lanes;
    const int tid = blockIdx.x * lanes + lane;
    const int stride = gridDim.x * lanes;
    const int vectors = rows * (width / 16);
    const uint4 *input = reinterpret_cast<const uint4 *>(peers[source_rank]);
    const uint32_t *input_scales = reinterpret_cast<const uint32_t *>(input + vectors);
    sync_peers<ngpus, Phase::Start>(peers, rank);
    for (int idx = tid; idx < vectors; idx += stride) {
        const int out_idx = source_rank * vectors + idx;
        if (out_idx < tokens * (width / 16))
            result[out_idx] = input[idx];
    }
    for (int row = tid; row < rows; row += stride) {
        const int out_row = source_rank * rows + row;
        if (out_row < tokens)
            scales[out_row] = input_scales[row];
    }
    sync_peers<ngpus, Phase::Finish>(peers, rank);
}

void dispatch_quant_gather(
    hipStream_t stream, PeerGroup group, int rank, int world, void *output, void *scales,
    int rows, int width, int tokens) {
    if (rows <= 0 || width <= 0 || width % 16 || tokens <= 0 ||
        rows != (tokens + world - 1) / world)
        throw std::invalid_argument("invalid quantized gather layout");
    int vectors = rows * (width / 16);
    int lanes = 512 / world;
    dim3 grid(std::min((vectors + lanes - 1) / lanes, 80));
    dim3 block(512);
    dispatch_peers(group, rank, [&](auto peers) {
        switch (world) {
        case 2:
            allgather_quant_soa<2><<<grid, block, 0, stream>>>(
                peers, static_cast<uint4 *>(output), static_cast<uint32_t *>(scales),
                rank, rows, width, tokens);
            break;
        case 4:
            allgather_quant_soa<4><<<grid, block, 0, stream>>>(
                peers, static_cast<uint4 *>(output), static_cast<uint32_t *>(scales),
                rank, rows, width, tokens);
            break;
        case 8:
            allgather_quant_soa<8><<<grid, block, 0, stream>>>(
                peers, static_cast<uint4 *>(output), static_cast<uint32_t *>(scales),
                rank, rows, width, tokens);
            break;
        default:
            throw std::invalid_argument("unsupported IPC world size");
        }
    });
}
}  // namespace lightop::communication::tp
