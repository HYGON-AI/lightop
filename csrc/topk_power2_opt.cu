// Ported from custom_ops/custom_topk_hip.hip for lightop P1.
// HIP runtime APIs rewritten to CUDA-style for lightop hipify build.

#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <limits>
#include <type_traits>
#include <vector>

template <typename T> struct CmpType { using type = T; };
template <> struct CmpType<at::BFloat16> { using type = float; };
// fp16 -> fp32 is exact, so comparing in fp32 loses nothing and lets every
// variant share the same NaN-aware ordering.
template <> struct CmpType<at::Half> { using type = float; };

template <typename T> struct VecWidth { static constexpr int value = 1; };
template <> struct VecWidth<float> { static constexpr int value = 4; };
template <> struct VecWidth<at::Half> { static constexpr int value = 8; };
template <> struct VecWidth<at::BFloat16> { static constexpr int value = 8; };

template <typename scalar_t, int VW>
__device__ __forceinline__ void load_vec(const scalar_t* ptr, scalar_t* out) {
    #pragma unroll
    for (int i = 0; i < VW; ++i) out[i] = ptr[i];
}

template<typename T>
__device__ __forceinline__ T neg_inf() {
    return -std::numeric_limits<T>::infinity();
}

template<typename T>
__device__ __forceinline__ T pos_inf() {
    return std::numeric_limits<T>::infinity();
}

// torch.topk(largest=True) ranks NaN above +inf. Empty slots use index -1 and
// rank below every real element, including -inf, so a real -inf always wins a
// merge against an unfilled lane and can legitimately be part of the result.
template <typename cmp_t>
__device__ __forceinline__ bool topk_is_nan(cmp_t v) { return v != v; }

template <typename cmp_t>
__device__ __forceinline__ bool topk_above(cmp_t av, int ai, cmp_t bv, int bi) {
    if (ai < 0) return false;
    if (bi < 0) return true;
    // Put the common finite comparison first; only unordered/equal pairs pay
    // for the NaN classification.
    if (av > bv) return true;
    if (bv > av) return false;
    return topk_is_nan(av) && !topk_is_nan(bv);
}

template <typename cmp_t>
__device__ __forceinline__ bool topk_below(cmp_t av, int ai, cmp_t bv, int bi) {
    return topk_above(bv, bi, av, ai);
}

// Same order for two slots already known to hold real elements.
template <typename cmp_t>
__device__ __forceinline__ bool topk_above_valid(cmp_t av, cmp_t bv) {
    // NaN ranks above every real value, including +inf.
    if (av > bv) return true;
    if (bv > av) return false;
    return topk_is_nan(av) && !topk_is_nan(bv);
}

// Cheap admission test against the running threshold. A value is worth the
// full NaN-aware insertion when it is "not below" the threshold: that also
// admits NaN (torch ranks it above every number) and equal values, which the
// insertion pass either keeps or drops, so the result stays correct. Rejected
// elements cost a single comparison here, unlike the three-to-four of
// topk_above_valid; that filter runs once per element and dominates long rows.
template <typename cmp_t>
__device__ __forceinline__ bool topk_may_admit(cmp_t val, cmp_t min_val) {
    return !(val <= min_val);
}

template <typename scalar_t, int K>
__device__ __forceinline__ void bitonic_sort(scalar_t* vals, int* idxs) {
    #pragma unroll
    for (int size = 2; size <= K; size <<= 1) {
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            #pragma unroll
            for (int i = 0; i < K; ++i) {
                int partner = i ^ stride;
                if (partner > i) {
                    bool ascending = ((i & size) == 0);
                    bool do_swap = ascending
                        ? topk_above(vals[partner], idxs[partner], vals[i], idxs[i])
                        : topk_above(vals[i], idxs[i], vals[partner], idxs[partner]);
                    if (do_swap) {
                        scalar_t tv = vals[i]; vals[i] = vals[partner]; vals[partner] = tv;
                        int ti = idxs[i]; idxs[i] = idxs[partner]; idxs[partner] = ti;
                    }
                }
            }
        }
    }
}

// Merge two halves of length H into all 2*H slots. k=16 uses this to combine
// its two HALF_K buffers without dropping the second half.
template <typename cmp_t, int H>
__device__ __forceinline__ void merge_two_sorted_full(
    const cmp_t* a_vals, const int* a_idxs,
    const cmp_t* b_vals, const int* b_idxs,
    cmp_t* out_vals, int* out_idxs)
{
    int ai = 0, bi = 0;
    #pragma unroll
    for (int i = 0; i < 2 * H; ++i) {
        bool take_a = (bi >= H) ||
            ((ai < H) && !topk_above(b_vals[bi], b_idxs[bi], a_vals[ai], a_idxs[ai]));
        if (take_a) {
            out_vals[i] = a_vals[ai]; out_idxs[i] = a_idxs[ai]; ++ai;
        } else {
            out_vals[i] = b_vals[bi]; out_idxs[i] = b_idxs[bi]; ++bi;
        }
    }
}

template <typename scalar_t, int K>
__device__ __forceinline__ void merge_two_sorted(
    const scalar_t* a_vals, const int* a_idxs,
    const scalar_t* b_vals, const int* b_idxs,
    scalar_t* out_vals, int* out_idxs)
{
    int ai = 0, bi = 0;
    #pragma unroll
    for (int i = 0; i < K; ++i) {
        bool take_a = (bi >= K) ||
            ((ai < K) && !topk_above(b_vals[bi], b_idxs[bi], a_vals[ai], a_idxs[ai]));
        if (take_a) {
            out_vals[i] = a_vals[ai]; out_idxs[i] = a_idxs[ai]; ++ai;
        } else {
            out_vals[i] = b_vals[bi]; out_idxs[i] = b_idxs[bi]; ++bi;
        }
    }
}

constexpr int WARP_SIZE = 64;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int BLOCK_SIZE = WARP_SIZE * WARPS_PER_BLOCK;

constexpr int K2_F32_PEAK_DIM = 8192;
constexpr int K2_F16_PEAK_DIM = 16384;

constexpr int WARPS_PER_ROW_LARGE = 4;
constexpr int BLOCK_SIZE_MW = WARP_SIZE * WARPS_PER_ROW_LARGE;

constexpr int WARPS_PER_ROW_XL = 8;
constexpr int BLOCK_SIZE_MW_XL = WARP_SIZE * WARPS_PER_ROW_XL;

constexpr int K2_F32_LARGE_DIM = 65536;
constexpr int K2_F16_LARGE_DIM = 131072;

constexpr int K4_UNROLL_THRESHOLD = 32768;
constexpr int K8_UNROLL_THRESHOLD = 32768;

// Number of lanes that can hold a real element for one row, rounded up to a
// power of two. The vector loop covers lanes [0, vec_dim) and the scalar tail
// covers lanes [0, remainder); every lane beyond this bound holds only the
// empty (-inf, -1) sentinel. Starting the merge tree here skips rounds that
// would merge empty buffers, which dominates the fixed cost for short rows,
// while still reducing over every lane that can carry data.
__device__ __forceinline__ int topk_merge_lanes(int vec_dim, int remainder) {
    int lanes = vec_dim < WARP_SIZE ? vec_dim : WARP_SIZE;
    int tail = remainder < WARP_SIZE ? remainder : WARP_SIZE;
    if (tail > lanes) lanes = tail;
    int pow2 = 1;
    while (pow2 < lanes && pow2 < WARP_SIZE) pow2 <<= 1;
    return pow2;
}

// Replace the lowest-ranked slot of the running top-K buffer with `val` and
// return the buffer's new minimum. `filled` distinguishes empty slots from real
// -inf elements; a value sentinel cannot, because -inf is itself a legal top-K
// value. Only the evicted slot changes, hence new_min = min(second_min, val);
// tracking (min, argmin, second_min) in the same pass costs no extra scan.
// Keeping a stale (smaller) threshold instead would admit values below the true
// minimum, evicting a legitimate top-K element and silently corrupting the result.
template <typename cmp_t, int K>
__device__ __forceinline__ cmp_t buffer_insert_min(
    cmp_t* vals, int* idxs, int& filled, cmp_t val, int idx,
    cmp_t* evicted_val = nullptr, int* evicted_idx = nullptr)
{
    if (filled < K) {
        int slot = filled++;
        vals[slot] = val;
        idxs[slot] = idx;
        cmp_t new_min = vals[0];
        int new_min_idx = idxs[0];
        #pragma unroll
        for (int i = 1; i < K; ++i) {
            if (i < filled && topk_below(vals[i], idxs[i], new_min, new_min_idx)) {
                new_min = vals[i];
                new_min_idx = idxs[i];
            }
        }
        return new_min;
    }
    int mp = 0;
    cmp_t cur_min = vals[0];
    // Start from +inf so the scan yields the smallest slot other than `mp` even when
    // vals[0] itself holds the minimum.
    cmp_t second_min = pos_inf<cmp_t>();
    #pragma unroll
    for (int i = 1; i < K; ++i) {
        if (topk_below(vals[i], idxs[i], cur_min, mp)) {
            second_min = cur_min;
            cur_min = vals[i];
            mp = i;
        } else if (topk_above_valid(second_min, vals[i])) {
            second_min = vals[i];
        }
    }
    if (evicted_val != nullptr && evicted_idx != nullptr) {
        *evicted_val = vals[mp];
        *evicted_idx = idxs[mp];
    }
    vals[mp] = val;
    idxs[mp] = idx;
    return topk_above_valid(second_min, val) ? val : second_min;
}

// Insert into an already descending-sorted buffer. Used by k=4 and k=8: the
// shift only touches the positions above the insertion point (cheaper than the
// min/second-min rescan plus a final bitonic pass) and leaves the buffer
// sorted for the warp merge.
template <typename cmp_t, int K>
__device__ __forceinline__ cmp_t sorted_insert(
    cmp_t* vals, int* idxs, int& filled, cmp_t val, int idx)
{
    if (filled < K) {
        int p = filled;
        while (p > 0 && topk_above(val, idx, vals[p - 1], idxs[p - 1])) {
            vals[p] = vals[p - 1];
            idxs[p] = idxs[p - 1];
            --p;
        }
        vals[p] = val;
        idxs[p] = idx;
        ++filled;
        return filled == K ? vals[K - 1] : neg_inf<cmp_t>();
    }
    if (!topk_above_valid(val, vals[K - 1])) return vals[K - 1];
    int p = K - 1;
    while (p > 0 && topk_above(val, idx, vals[p - 1], idxs[p - 1])) {
        vals[p] = vals[p - 1];
        idxs[p] = idxs[p - 1];
        --p;
    }
    vals[p] = val;
    idxs[p] = idx;
    return vals[K - 1];
}

// Keep the two best values seen by one lane. `i0 < 0` marks the first empty
// slot, so a real -inf is accepted instead of being mistaken for a sentinel.
template <typename cmp_t>
__device__ __forceinline__ void top2_consider(
    cmp_t val, int idx, cmp_t& v0, int& i0, cmp_t& v1, int& i1, cmp_t& vmin)
{
    if (i0 < 0) {
        v0 = val; i0 = idx;
        return;
    }
    if (i1 < 0) {
        if (topk_above_valid(val, v0)) {
            v1 = v0; i1 = i0;
            v0 = val; i0 = idx;
        } else {
            v1 = val; i1 = idx;
        }
        vmin = v1;
        return;
    }
    if (!topk_above_valid(val, vmin)) return;
    if (topk_above_valid(val, v0)) {
        v1 = v0; i1 = i0;
        v0 = val; i0 = idx;
        vmin = v1;
    } else {
        v1 = val; i1 = idx;
        vmin = val;
    }
}

template <typename scalar_t, typename index_t>
__global__ void topk_kernel_k2_dedicated(
    const scalar_t* __restrict__ src,
    scalar_t* __restrict__ value,
    index_t* __restrict__ indice,
    int batch_size,
    int dim_size)
{
    constexpr int VW = VecWidth<scalar_t>::value;
    using cmp_t = typename CmpType<scalar_t>::type;

    __shared__ cmp_t smem_vals[BLOCK_SIZE * 2];
    __shared__ int smem_idxs[BLOCK_SIZE * 2];

    // b is uniform inside a 64-lane wave, so a wave is either fully active or
    // fully out of range. Each wave owns its own smem slice (tid*K) and only
    // merges with lanes of the same wave, so wave-level sync is both sufficient
    // and required here: a block-wide __syncthreads() would be reached by only
    // part of the block when batch_size is not a multiple of WARPS_PER_BLOCK.
    int b = (blockIdx.x * WARPS_PER_BLOCK) + (threadIdx.x / WARP_SIZE);
    if (b >= batch_size) return;

    int lane = threadIdx.x % WARP_SIZE;
    int tid_in_block = threadIdx.x;
    const scalar_t* row = src + (int64_t)b * dim_size;

    cmp_t v0 = neg_inf<cmp_t>();
    cmp_t v1 = neg_inf<cmp_t>();
    int i0 = -1, i1 = -1;
    cmp_t vmin = neg_inf<cmp_t>();

    int vec_dim = dim_size / VW;

    for (int j = lane; j < vec_dim; j += WARP_SIZE) {
        scalar_t vals[VW];
        load_vec<scalar_t, VW>(&row[j * VW], vals);
        #pragma unroll
        for (int v = 0; v < VW; ++v) {
            top2_consider<cmp_t>(
                static_cast<cmp_t>(vals[v]), j * VW + v, v0, i0, v1, i1, vmin);
        }
    }

    for (int j = vec_dim * VW + lane; j < dim_size; j += WARP_SIZE) {
        top2_consider<cmp_t>(static_cast<cmp_t>(row[j]), j, v0, i0, v1, i1, vmin);
    }

    cmp_t buf_vals[2] = {v0, v1};
    int buf_idxs[2] = {i0, i1};

    smem_vals[tid_in_block * 2] = buf_vals[0]; smem_idxs[tid_in_block * 2] = buf_idxs[0];
    smem_vals[tid_in_block * 2 + 1] = buf_vals[1]; smem_idxs[tid_in_block * 2 + 1] = buf_idxs[1];
    __syncwarp();

    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        if (lane < offset) {
            int neighbor = tid_in_block + offset;
            cmp_t rv[2] = {smem_vals[neighbor * 2], smem_vals[neighbor * 2 + 1]};
            int ri[2] = {smem_idxs[neighbor * 2], smem_idxs[neighbor * 2 + 1]};
            cmp_t mv[2]; int mi[2];
            merge_two_sorted<cmp_t, 2>(buf_vals, buf_idxs, rv, ri, mv, mi);
            buf_vals[0] = mv[0]; buf_vals[1] = mv[1];
            buf_idxs[0] = mi[0]; buf_idxs[1] = mi[1];
        }
        smem_vals[tid_in_block * 2] = buf_vals[0]; smem_idxs[tid_in_block * 2] = buf_idxs[0];
        smem_vals[tid_in_block * 2 + 1] = buf_vals[1]; smem_idxs[tid_in_block * 2 + 1] = buf_idxs[1];
        __syncwarp();
    }

    if (lane == 0) {
        value[(int64_t)b * 2]     = static_cast<scalar_t>(buf_vals[0]); indice[(int64_t)b * 2]     = static_cast<index_t>(buf_idxs[0]);
        value[(int64_t)b * 2 + 1] = static_cast<scalar_t>(buf_vals[1]); indice[(int64_t)b * 2 + 1] = static_cast<index_t>(buf_idxs[1]);
    }
}

template <typename scalar_t, typename index_t, int WARPS_PER_ROW>
__global__ void topk_kernel_k2_multiwarp(
    const scalar_t* __restrict__ src,
    scalar_t* __restrict__ value,
    index_t* __restrict__ indice,
    int batch_size,
    int dim_size)
{
    constexpr int VW = VecWidth<scalar_t>::value;
    using cmp_t = typename CmpType<scalar_t>::type;

    int b = blockIdx.x;
    if (b >= batch_size) return;

    int warp_id = threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    const scalar_t* row = src + (int64_t)b * dim_size;

    int vec_dim = dim_size / VW;
    int vecs_per_warp = vec_dim / WARPS_PER_ROW;
    int vec_start = warp_id * vecs_per_warp;
    int vec_end = (warp_id == WARPS_PER_ROW - 1) ? vec_dim : vec_start + vecs_per_warp;
    bool handle_scalar_rem = (warp_id == WARPS_PER_ROW - 1);

    cmp_t v0 = neg_inf<cmp_t>();
    cmp_t v1 = neg_inf<cmp_t>();
    int i0 = -1, i1 = -1;
    cmp_t vmin = neg_inf<cmp_t>();

    int j = vec_start + lane;
    int stride = WARP_SIZE;
    int stride4 = stride * 4;

    for (; j + stride * 3 < vec_end; j += stride4) {
        scalar_t va[VW], vb[VW], vc[VW], vd[VW];
        load_vec<scalar_t, VW>(&row[j * VW], va);
        load_vec<scalar_t, VW>(&row[(j + stride) * VW], vb);
        load_vec<scalar_t, VW>(&row[(j + stride * 2) * VW], vc);
        load_vec<scalar_t, VW>(&row[(j + stride * 3) * VW], vd);

        #pragma unroll
        for (int v = 0; v < VW; ++v) {
            top2_consider<cmp_t>(static_cast<cmp_t>(va[v]), j * VW + v, v0, i0, v1, i1, vmin);
        }
        #pragma unroll
        for (int v = 0; v < VW; ++v) {
            top2_consider<cmp_t>(static_cast<cmp_t>(vb[v]), (j + stride) * VW + v, v0, i0, v1, i1, vmin);
        }
        #pragma unroll
        for (int v = 0; v < VW; ++v) {
            top2_consider<cmp_t>(static_cast<cmp_t>(vc[v]), (j + stride * 2) * VW + v, v0, i0, v1, i1, vmin);
        }
        #pragma unroll
        for (int v = 0; v < VW; ++v) {
            top2_consider<cmp_t>(static_cast<cmp_t>(vd[v]), (j + stride * 3) * VW + v, v0, i0, v1, i1, vmin);
        }
    }

    for (; j < vec_end; j += stride) {
        scalar_t vals[VW];
        load_vec<scalar_t, VW>(&row[j * VW], vals);
        #pragma unroll
        for (int v = 0; v < VW; ++v) {
            top2_consider<cmp_t>(static_cast<cmp_t>(vals[v]), j * VW + v, v0, i0, v1, i1, vmin);
        }
    }

    if (handle_scalar_rem) {
        int scalar_start = vec_dim * VW;
        for (int s = scalar_start + lane; s < dim_size; s += WARP_SIZE) {
            top2_consider<cmp_t>(static_cast<cmp_t>(row[s]), s, v0, i0, v1, i1, vmin);
        }
    }

    __shared__ cmp_t smem_vals[WARPS_PER_ROW * WARP_SIZE * 2];
    __shared__ int smem_idxs[WARPS_PER_ROW * WARP_SIZE * 2];

    int tid = threadIdx.x;
    cmp_t buf_vals[2] = {v0, v1};
    int buf_idxs[2] = {i0, i1};

    smem_vals[tid * 2] = buf_vals[0]; smem_idxs[tid * 2] = buf_idxs[0];
    smem_vals[tid * 2 + 1] = buf_vals[1]; smem_idxs[tid * 2 + 1] = buf_idxs[1];
    __syncthreads();

    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        if (lane < offset) {
            int neighbor = tid + offset;
            cmp_t rv[2] = {smem_vals[neighbor * 2], smem_vals[neighbor * 2 + 1]};
            int ri[2] = {smem_idxs[neighbor * 2], smem_idxs[neighbor * 2 + 1]};
            cmp_t mv[2]; int mi[2];
            merge_two_sorted<cmp_t, 2>(buf_vals, buf_idxs, rv, ri, mv, mi);
            buf_vals[0] = mv[0]; buf_vals[1] = mv[1];
            buf_idxs[0] = mi[0]; buf_idxs[1] = mi[1];
        }
        smem_vals[tid * 2] = buf_vals[0]; smem_idxs[tid * 2] = buf_idxs[0];
        smem_vals[tid * 2 + 1] = buf_vals[1]; smem_idxs[tid * 2 + 1] = buf_idxs[1];
        __syncthreads();
    }

    __shared__ cmp_t warp_vals[WARPS_PER_ROW * 2];
    __shared__ int warp_idxs[WARPS_PER_ROW * 2];

    if (lane == 0) {
        warp_vals[warp_id * 2] = buf_vals[0];
        warp_idxs[warp_id * 2] = buf_idxs[0];
        warp_vals[warp_id * 2 + 1] = buf_vals[1];
        warp_idxs[warp_id * 2 + 1] = buf_idxs[1];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        cmp_t final_vals[2] = {warp_vals[0], warp_vals[1]};
        int final_idxs[2] = {warp_idxs[0], warp_idxs[1]};
        #pragma unroll
        for (int w = 1; w < WARPS_PER_ROW; ++w) {
            cmp_t wv[2] = {warp_vals[w * 2], warp_vals[w * 2 + 1]};
            int wi[2] = {warp_idxs[w * 2], warp_idxs[w * 2 + 1]};
            cmp_t mv[2]; int mi[2];
            merge_two_sorted<cmp_t, 2>(final_vals, final_idxs, wv, wi, mv, mi);
            final_vals[0] = mv[0]; final_vals[1] = mv[1];
            final_idxs[0] = mi[0]; final_idxs[1] = mi[1];
        }
        value[(int64_t)b * 2] = static_cast<scalar_t>(final_vals[0]);
        indice[(int64_t)b * 2] = static_cast<index_t>(final_idxs[0]);
        value[(int64_t)b * 2 + 1] = static_cast<scalar_t>(final_vals[1]);
        indice[(int64_t)b * 2 + 1] = static_cast<index_t>(final_idxs[1]);
    }
}

template <typename scalar_t, typename index_t>
__global__ void topk_kernel_k4(
    const scalar_t* __restrict__ src,
    scalar_t* __restrict__ value,
    index_t* __restrict__ indice,
    int batch_size,
    int dim_size)
{
    constexpr int VW = VecWidth<scalar_t>::value;
    using cmp_t = typename CmpType<scalar_t>::type;

    __shared__ cmp_t smem_vals[BLOCK_SIZE * 4];
    __shared__ int smem_idxs[BLOCK_SIZE * 4];

    int b = (blockIdx.x * WARPS_PER_BLOCK) + (threadIdx.x / WARP_SIZE);
    if (b >= batch_size) return;

    int lane = threadIdx.x % WARP_SIZE;
    int tid_in_block = threadIdx.x;
    const scalar_t* row = src + (int64_t)b * dim_size;

    cmp_t buf_vals[4]; int buf_idxs[4];
    int filled = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { buf_vals[i] = neg_inf<cmp_t>(); buf_idxs[i] = -1; }
    cmp_t buf_min = neg_inf<cmp_t>();

    int vec_dim = dim_size / VW;
    int merge_lanes = topk_merge_lanes(vec_dim, dim_size - vec_dim * VW);
    for (int j = lane; j < vec_dim; j += WARP_SIZE) {
        scalar_t vals[VW];
        load_vec<scalar_t, VW>(&row[j * VW], vals);
        #pragma unroll
        for (int v = 0; v < VW; ++v) {
            cmp_t val = static_cast<cmp_t>(vals[v]);
            if (filled < 4 || topk_may_admit(val, buf_min)) {
                buf_min = sorted_insert<cmp_t, 4>(buf_vals, buf_idxs, filled, val, j * VW + v);
            }
        }
    }
    for (int j = vec_dim * VW + lane; j < dim_size; j += WARP_SIZE) {
        cmp_t val = static_cast<cmp_t>(row[j]);
        if (filled < 4 || topk_may_admit(val, buf_min)) {
            buf_min = sorted_insert<cmp_t, 4>(buf_vals, buf_idxs, filled, val, j);
        }
    }


    if (lane < merge_lanes) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) { smem_vals[tid_in_block*4+i]=buf_vals[i]; smem_idxs[tid_in_block*4+i]=buf_idxs[i]; }
    }
    __syncwarp();

    for (int offset = merge_lanes/2; offset > 0; offset >>= 1) {
        if (lane < offset) {
            int neighbor = tid_in_block + offset;
            cmp_t rv[4]; int ri[4];
            #pragma unroll
            for (int i=0;i<4;++i){rv[i]=smem_vals[neighbor*4+i];ri[i]=smem_idxs[neighbor*4+i];}
            cmp_t mv[4]; int mi[4];
            merge_two_sorted<cmp_t,4>(buf_vals,buf_idxs,rv,ri,mv,mi);
            #pragma unroll
            for (int i=0;i<4;++i){buf_vals[i]=mv[i];buf_idxs[i]=mi[i];}
        }
        if (lane < merge_lanes) {
            #pragma unroll
            for (int i=0;i<4;++i){smem_vals[tid_in_block*4+i]=buf_vals[i];smem_idxs[tid_in_block*4+i]=buf_idxs[i];}
        }
        __syncwarp();
    }

    if (lane == 0) {
        #pragma unroll
        for (int i=0;i<4;++i){value[(int64_t)b*4+i]=static_cast<scalar_t>(buf_vals[i]);indice[(int64_t)b*4+i]=static_cast<index_t>(buf_idxs[i]);}
    }
}

template <typename scalar_t, typename index_t>
__global__ void topk_kernel_k4_unroll4(
    const scalar_t* __restrict__ src,
    scalar_t* __restrict__ value,
    index_t* __restrict__ indice,
    int batch_size,
    int dim_size)
{
    constexpr int K = 4;
    constexpr int VW = VecWidth<scalar_t>::value;
    using cmp_t = typename CmpType<scalar_t>::type;

    __shared__ cmp_t smem_vals[BLOCK_SIZE * K];
    __shared__ int smem_idxs[BLOCK_SIZE * K];

    int b = (blockIdx.x * WARPS_PER_BLOCK) + (threadIdx.x / WARP_SIZE);
    if (b >= batch_size) return;

    int lane = threadIdx.x % WARP_SIZE;
    int tid_in_block = threadIdx.x;
    const scalar_t* row = src + (int64_t)b * dim_size;

    cmp_t buf_vals[K]; int buf_idxs[K];
    int filled = 0;
    #pragma unroll
    for (int i=0;i<K;++i){buf_vals[i]=neg_inf<cmp_t>();buf_idxs[i]=-1;}
    cmp_t buf_min = neg_inf<cmp_t>();

    int vec_dim = dim_size / VW;
    int merge_lanes = topk_merge_lanes(vec_dim, dim_size - vec_dim * VW);
    int stride = WARP_SIZE;
    int stride4 = stride * 4;

    int j = lane;
    for (; j+stride*3<vec_dim; j+=stride4) {
        scalar_t va[VW],vb[VW],vc[VW],vd[VW];
        load_vec<scalar_t,VW>(&row[j*VW],va);
        load_vec<scalar_t,VW>(&row[(j+stride)*VW],vb);
        load_vec<scalar_t,VW>(&row[(j+stride*2)*VW],vc);
        load_vec<scalar_t,VW>(&row[(j+stride*3)*VW],vd);

        #pragma unroll
        for (int v=0;v<VW;++v){cmp_t val=static_cast<cmp_t>(va[v]);if(filled<K || topk_may_admit(val,buf_min)){buf_min=sorted_insert<cmp_t,K>(buf_vals,buf_idxs,filled,val,j*VW+v);}}
        #pragma unroll
        for (int v=0;v<VW;++v){cmp_t val=static_cast<cmp_t>(vb[v]);if(filled<K || topk_may_admit(val,buf_min)){buf_min=sorted_insert<cmp_t,K>(buf_vals,buf_idxs,filled,val,(j+stride)*VW+v);}}
        #pragma unroll
        for (int v=0;v<VW;++v){cmp_t val=static_cast<cmp_t>(vc[v]);if(filled<K || topk_may_admit(val,buf_min)){buf_min=sorted_insert<cmp_t,K>(buf_vals,buf_idxs,filled,val,(j+stride*2)*VW+v);}}
        #pragma unroll
        for (int v=0;v<VW;++v){cmp_t val=static_cast<cmp_t>(vd[v]);if(filled<K || topk_may_admit(val,buf_min)){buf_min=sorted_insert<cmp_t,K>(buf_vals,buf_idxs,filled,val,(j+stride*3)*VW+v);}}
    }

    for (;j<vec_dim;j+=stride){
        scalar_t vals[VW];load_vec<scalar_t,VW>(&row[j*VW],vals);
        #pragma unroll
        for(int v=0;v<VW;++v){cmp_t val=static_cast<cmp_t>(vals[v]);if(filled<K || topk_may_admit(val,buf_min)){buf_min=sorted_insert<cmp_t,K>(buf_vals,buf_idxs,filled,val,j*VW+v);}}}

    for(int s=vec_dim*VW+lane;s<dim_size;s+=WARP_SIZE){
        cmp_t val=static_cast<cmp_t>(row[s]);if(filled<K || topk_may_admit(val,buf_min)){buf_min=sorted_insert<cmp_t,K>(buf_vals,buf_idxs,filled,val,s);}}

    if (lane < merge_lanes) {
        #pragma unroll
        for(int i=0;i<K;++i){smem_vals[tid_in_block*K+i]=buf_vals[i];smem_idxs[tid_in_block*K+i]=buf_idxs[i];}
    }
    __syncwarp();

    for(int offset=merge_lanes/2;offset>0;offset>>=1){
        if(lane<offset){
            int neighbor=tid_in_block+offset;
            cmp_t rv[K];int ri[K];
            #pragma unroll
            for(int i=0;i<K;++i){rv[i]=smem_vals[neighbor*K+i];ri[i]=smem_idxs[neighbor*K+i];}
            cmp_t mv[K];int mi[K];
            merge_two_sorted<cmp_t,K>(buf_vals,buf_idxs,rv,ri,mv,mi);
            #pragma unroll
            for(int i=0;i<K;++i){buf_vals[i]=mv[i];buf_idxs[i]=mi[i];}
        }
        if (lane < merge_lanes) {
            #pragma unroll
            for(int i=0;i<K;++i){smem_vals[tid_in_block*K+i]=buf_vals[i];smem_idxs[tid_in_block*K+i]=buf_idxs[i];}
        }
        __syncwarp();
    }

    if(lane==0){
        #pragma unroll
        for(int i=0;i<K;++i){value[(int64_t)b*K+i]=static_cast<scalar_t>(buf_vals[i]);indice[(int64_t)b*K+i]=static_cast<index_t>(buf_idxs[i]);}
    }
}

template <typename scalar_t, typename index_t>
__global__ void topk_kernel_k8(
    const scalar_t* __restrict__ src,
    scalar_t* __restrict__ value,
    index_t* __restrict__ indice,
    int batch_size,
    int dim_size)
{
    constexpr int K=8;
    constexpr int VW=VecWidth<scalar_t>::value;
    using cmp_t=typename CmpType<scalar_t>::type;

    __shared__ cmp_t smem_vals[BLOCK_SIZE*K];
    __shared__ int smem_idxs[BLOCK_SIZE*K];

    int b=(blockIdx.x*WARPS_PER_BLOCK)+(threadIdx.x/WARP_SIZE);
    if(b>=batch_size) return;

    int lane=threadIdx.x%WARP_SIZE;
    int tid_in_block=threadIdx.x;
    const scalar_t* row=src+(int64_t)b*dim_size;

    cmp_t buf_vals[K];int buf_idxs[K];
    int filled=0;
    #pragma unroll
    for(int i=0;i<K;++i){buf_vals[i]=neg_inf<cmp_t>();buf_idxs[i]=-1;}
    cmp_t buf_min=neg_inf<cmp_t>();

    int vec_dim=dim_size/VW;
    int merge_lanes=topk_merge_lanes(vec_dim,dim_size-vec_dim*VW);
    for(int j=lane;j<vec_dim;j+=WARP_SIZE){
        scalar_t vals[VW];load_vec<scalar_t,VW>(&row[j*VW],vals);
        #pragma unroll
        for(int v=0;v<VW;++v){cmp_t val=static_cast<cmp_t>(vals[v]);
            if(filled<K || topk_may_admit(val,buf_min)){buf_min=sorted_insert<cmp_t,K>(buf_vals,buf_idxs,filled,val,j*VW+v);}}
    }
    for(int j=vec_dim*VW+lane;j<dim_size;j+=WARP_SIZE){
        cmp_t val=static_cast<cmp_t>(row[j]);
        if(filled<K || topk_may_admit(val,buf_min)){buf_min=sorted_insert<cmp_t,K>(buf_vals,buf_idxs,filled,val,j);}
    }

    if (lane < merge_lanes) {
        #pragma unroll
        for(int i=0;i<K;++i){smem_vals[tid_in_block*K+i]=buf_vals[i];smem_idxs[tid_in_block*K+i]=buf_idxs[i];}
    }
    __syncwarp();

    for(int offset=merge_lanes/2;offset>0;offset>>=1){
        if(lane<offset){
            int neighbor=tid_in_block+offset;
            cmp_t rv[K];int ri[K];
            #pragma unroll
            for(int i=0;i<K;++i){rv[i]=smem_vals[neighbor*K+i];ri[i]=smem_idxs[neighbor*K+i];}
            cmp_t mv[K];int mi[K];
            merge_two_sorted<cmp_t,K>(buf_vals,buf_idxs,rv,ri,mv,mi);
            #pragma unroll
            for(int i=0;i<K;++i){buf_vals[i]=mv[i];buf_idxs[i]=mi[i];}
        }
        if (lane < merge_lanes) {
            #pragma unroll
            for(int i=0;i<K;++i){smem_vals[tid_in_block*K+i]=buf_vals[i];smem_idxs[tid_in_block*K+i]=buf_idxs[i];}
        }
        __syncwarp();
    }

    if(lane==0){
        #pragma unroll
        for(int i=0;i<K;++i){value[(int64_t)b*K+i]=static_cast<scalar_t>(buf_vals[i]);indice[(int64_t)b*K+i]=static_cast<index_t>(buf_idxs[i]);}
    }
}

template <typename scalar_t, typename index_t>
__global__ void topk_kernel_k8_unroll4(
    const scalar_t* __restrict__ src,
    scalar_t* __restrict__ value,
    index_t* __restrict__ indice,
    int batch_size,
    int dim_size)
{
    constexpr int K=8;
    constexpr int VW=VecWidth<scalar_t>::value;
    using cmp_t=typename CmpType<scalar_t>::type;

    __shared__ cmp_t smem_vals[BLOCK_SIZE*K];
    __shared__ int smem_idxs[BLOCK_SIZE*K];

    int b=(blockIdx.x*WARPS_PER_BLOCK)+(threadIdx.x/WARP_SIZE);
    if(b>=batch_size) return;

    int lane=threadIdx.x%WARP_SIZE;
    int tid_in_block=threadIdx.x;
    const scalar_t* row=src+(int64_t)b*dim_size;

    cmp_t buf_vals[K];int buf_idxs[K];
    int filled=0;
    #pragma unroll
    for(int i=0;i<K;++i){buf_vals[i]=neg_inf<cmp_t>();buf_idxs[i]=-1;}
    cmp_t buf_min=neg_inf<cmp_t>();

    int vec_dim=dim_size/VW;
    int merge_lanes=topk_merge_lanes(vec_dim,dim_size-vec_dim*VW);
    int stride=WARP_SIZE;
    int stride4=stride*4;

    int j=lane;
    for(;j+stride*3<vec_dim;j+=stride4){
        scalar_t va[VW],vb[VW],vc[VW],vd[VW];
        load_vec<scalar_t,VW>(&row[j*VW],va);
        load_vec<scalar_t,VW>(&row[(j+stride)*VW],vb);
        load_vec<scalar_t,VW>(&row[(j+stride*2)*VW],vc);
        load_vec<scalar_t,VW>(&row[(j+stride*3)*VW],vd);

        #pragma unroll
        for(int v=0;v<VW;++v){cmp_t val=static_cast<cmp_t>(va[v]);
            if(filled<K || topk_may_admit(val,buf_min)){buf_min=sorted_insert<cmp_t,K>(buf_vals,buf_idxs,filled,val,j*VW+v);}}

        #pragma unroll
        for(int v=0;v<VW;++v){cmp_t val=static_cast<cmp_t>(vb[v]);
            if(filled<K || topk_may_admit(val,buf_min)){buf_min=sorted_insert<cmp_t,K>(buf_vals,buf_idxs,filled,val,(j+stride)*VW+v);}}

        #pragma unroll
        for(int v=0;v<VW;++v){cmp_t val=static_cast<cmp_t>(vc[v]);
            if(filled<K || topk_may_admit(val,buf_min)){buf_min=sorted_insert<cmp_t,K>(buf_vals,buf_idxs,filled,val,(j+stride*2)*VW+v);}}

        #pragma unroll
        for(int v=0;v<VW;++v){cmp_t val=static_cast<cmp_t>(vd[v]);
            if(filled<K || topk_may_admit(val,buf_min)){buf_min=sorted_insert<cmp_t,K>(buf_vals,buf_idxs,filled,val,(j+stride*3)*VW+v);}}
    }

    for(;j<vec_dim;j+=stride){
        scalar_t vals[VW];load_vec<scalar_t,VW>(&row[j*VW],vals);
        #pragma unroll
        for(int v=0;v<VW;++v){cmp_t val=static_cast<cmp_t>(vals[v]);
            if(filled<K || topk_may_admit(val,buf_min)){buf_min=sorted_insert<cmp_t,K>(buf_vals,buf_idxs,filled,val,j*VW+v);}}
    }

    for(int s=vec_dim*VW+lane;s<dim_size;s+=WARP_SIZE){
        cmp_t val=static_cast<cmp_t>(row[s]);
        if(filled<K || topk_may_admit(val,buf_min)){buf_min=sorted_insert<cmp_t,K>(buf_vals,buf_idxs,filled,val,s);}
    }

    if (lane < merge_lanes) {
        #pragma unroll
        for(int i=0;i<K;++i){smem_vals[tid_in_block*K+i]=buf_vals[i];smem_idxs[tid_in_block*K+i]=buf_idxs[i];}
    }
    __syncwarp();

    for(int offset=merge_lanes/2;offset>0;offset>>=1){
        if(lane<offset){
            int neighbor=tid_in_block+offset;
            cmp_t rv[K];int ri[K];
            #pragma unroll
            for(int i=0;i<K;++i){rv[i]=smem_vals[neighbor*K+i];ri[i]=smem_idxs[neighbor*K+i];}
            cmp_t mv[K];int mi[K];
            merge_two_sorted<cmp_t,K>(buf_vals,buf_idxs,rv,ri,mv,mi);
            #pragma unroll
            for(int i=0;i<K;++i){buf_vals[i]=mv[i];buf_idxs[i]=mi[i];}
        }
        if (lane < merge_lanes) {
            #pragma unroll
            for(int i=0;i<K;++i){smem_vals[tid_in_block*K+i]=buf_vals[i];smem_idxs[tid_in_block*K+i]=buf_idxs[i];}
        }
        __syncwarp();
    }

    if(lane==0){
        #pragma unroll
        for(int i=0;i<K;++i){value[(int64_t)b*K+i]=static_cast<scalar_t>(buf_vals[i]);indice[(int64_t)b*K+i]=static_cast<index_t>(buf_idxs[i]);}
    }
}

template <typename scalar_t, typename index_t>
__global__ void topk_kernel_k16(
    const scalar_t* __restrict__ src,
    scalar_t* __restrict__ value,
    index_t* __restrict__ indice,
    int batch_size,
    int dim_size)
{
    constexpr int K=16;
    constexpr int HALF_K=8;
    constexpr int VW=VecWidth<scalar_t>::value;
    using cmp_t=typename CmpType<scalar_t>::type;

    __shared__ cmp_t smem_vals[BLOCK_SIZE*K];
    __shared__ int smem_idxs[BLOCK_SIZE*K];

    int b=(blockIdx.x*WARPS_PER_BLOCK)+(threadIdx.x/WARP_SIZE);
    if(b>=batch_size) return;

    int lane=threadIdx.x%WARP_SIZE;
    int tid_in_block=threadIdx.x;
    const scalar_t* row=src+(int64_t)b*dim_size;

    if(dim_size<=64){
        cmp_t buf[K];int idx[K];
        int filled=0;
        #pragma unroll
        for(int i=0;i<K;++i){buf[i]=neg_inf<cmp_t>();idx[i]=-1;}
        cmp_t buf_min=neg_inf<cmp_t>();

        int vec_dim=dim_size/VW;
        for(int j=lane;j<vec_dim;j+=WARP_SIZE){
            scalar_t vals[VW];load_vec<scalar_t,VW>(&row[j*VW],vals);
            #pragma unroll
            for(int v=0;v<VW;++v){cmp_t val=static_cast<cmp_t>(vals[v]);
                if(filled<K || topk_above_valid(val,buf_min)){buf_min=buffer_insert_min<cmp_t,K>(buf,idx,filled,val,j*VW+v);}}
        }
        for(int j=vec_dim*VW+lane;j<dim_size;j+=WARP_SIZE){
            cmp_t val=static_cast<cmp_t>(row[j]);
            if(filled<K || topk_above_valid(val,buf_min)){buf_min=buffer_insert_min<cmp_t,K>(buf,idx,filled,val,j);}
        }

        bitonic_sort<cmp_t,K>(buf,idx);
        #pragma unroll
        for(int i=0;i<K;++i){smem_vals[tid_in_block*K+i]=buf[i];smem_idxs[tid_in_block*K+i]=idx[i];}
    } else {
        cmp_t buf_a[HALF_K],buf_b[HALF_K];
        int idx_a[HALF_K],idx_b[HALF_K];
        #pragma unroll
        for(int i=0;i<HALF_K;++i){buf_a[i]=neg_inf<cmp_t>();idx_a[i]=-1;buf_b[i]=neg_inf<cmp_t>();idx_b[i]=-1;}

        int filled_a=0, filled_b=0;
        cmp_t min_a=neg_inf<cmp_t>(),min_b=neg_inf<cmp_t>();
        int vec_dim=dim_size/VW;

        for(int j=lane;j<vec_dim;j+=WARP_SIZE){
            scalar_t vals[VW];load_vec<scalar_t,VW>(&row[j*VW],vals);
            #pragma unroll
            for(int v=0;v<VW;++v){
                cmp_t val=static_cast<cmp_t>(vals[v]);int idx_val=j*VW+v;
                if(filled_a<HALF_K || topk_above_valid(val,min_a)){
                    bool was_full_a=(filled_a==HALF_K);
                    cmp_t evicted_val;int evicted_idx;
                    min_a=buffer_insert_min<cmp_t,HALF_K>(buf_a,idx_a,filled_a,val,idx_val,
                        was_full_a?&evicted_val:nullptr, was_full_a?&evicted_idx:nullptr);
                    if(was_full_a && (filled_b<HALF_K || topk_above_valid(evicted_val,min_b))){
                        min_b=buffer_insert_min<cmp_t,HALF_K>(buf_b,idx_b,filled_b,evicted_val,evicted_idx);
                    }
                }
                else if(filled_b<HALF_K || topk_above_valid(val,min_b)){min_b=buffer_insert_min<cmp_t,HALF_K>(buf_b,idx_b,filled_b,val,idx_val);}
            }
        }
        for(int j=vec_dim*VW+lane;j<dim_size;j+=WARP_SIZE){
            cmp_t val=static_cast<cmp_t>(row[j]);
            if(filled_a<HALF_K || topk_above_valid(val,min_a)){
                bool was_full_a=(filled_a==HALF_K);
                cmp_t evicted_val;int evicted_idx;
                min_a=buffer_insert_min<cmp_t,HALF_K>(buf_a,idx_a,filled_a,val,j,
                    was_full_a?&evicted_val:nullptr, was_full_a?&evicted_idx:nullptr);
                if(was_full_a && (filled_b<HALF_K || topk_above_valid(evicted_val,min_b))){
                    min_b=buffer_insert_min<cmp_t,HALF_K>(buf_b,idx_b,filled_b,evicted_val,evicted_idx);
                }
            }
            else if(filled_b<HALF_K || topk_above_valid(val,min_b)){min_b=buffer_insert_min<cmp_t,HALF_K>(buf_b,idx_b,filled_b,val,j);}
        }

        bitonic_sort<cmp_t,HALF_K>(buf_a,idx_a);
        bitonic_sort<cmp_t,HALF_K>(buf_b,idx_b);

        cmp_t merged[K];int merged_idx[K];
        merge_two_sorted_full<cmp_t,HALF_K>(buf_a,idx_a,buf_b,idx_b,merged,merged_idx);
        #pragma unroll
        for(int i=0;i<K;++i){smem_vals[tid_in_block*K+i]=merged[i];smem_idxs[tid_in_block*K+i]=merged_idx[i];}
    }

    __syncwarp();

    cmp_t final_vals[K];int final_idxs[K];
    #pragma unroll
    for(int i=0;i<K;++i){final_vals[i]=smem_vals[tid_in_block*K+i];final_idxs[i]=smem_idxs[tid_in_block*K+i];}

    for(int offset=WARP_SIZE/2;offset>0;offset>>=1){
        if(lane<offset){
            int neighbor=tid_in_block+offset;
            cmp_t rv[K];int ri[K];
            #pragma unroll
            for(int i=0;i<K;++i){rv[i]=smem_vals[neighbor*K+i];ri[i]=smem_idxs[neighbor*K+i];}
            cmp_t mv[K];int mi[K];
            merge_two_sorted<cmp_t,K>(final_vals,final_idxs,rv,ri,mv,mi);
            #pragma unroll
            for(int i=0;i<K;++i){final_vals[i]=mv[i];final_idxs[i]=mi[i];}
        }
        #pragma unroll
        for(int i=0;i<K;++i){smem_vals[tid_in_block*K+i]=final_vals[i];smem_idxs[tid_in_block*K+i]=final_idxs[i];}
        __syncwarp();
    }

    if(lane==0){
        #pragma unroll
        for(int i=0;i<K;++i){value[(int64_t)b*K+i]=static_cast<scalar_t>(final_vals[i]);indice[(int64_t)b*K+i]=static_cast<index_t>(final_idxs[i]);}
    }
}

#ifdef USE_ROCM
// A short row fits in one shuffle group. Sort one value per lane and write
// directly from the first k lanes, avoiding shared-memory candidate merges.
template <typename scalar_t, typename index_t, int Width>
__global__ void topk_short_row_kernel(
    const scalar_t* src, scalar_t* values, index_t* indices,
    int batch, int dim, int k)
{
    using cmp_t = typename CmpType<scalar_t>::type;
    const int lane = threadIdx.x % Width;
    const int row = blockIdx.x * (BLOCK_SIZE / Width) + threadIdx.x / Width;
    if (row >= batch) return;

    int index = lane < dim ? lane : -1;
    cmp_t value = index >= 0
        ? static_cast<cmp_t>(src[static_cast<int64_t>(row) * dim + index])
        : neg_inf<cmp_t>();

    #pragma unroll
    for (int size = 2; size <= Width; size *= 2) {
        #pragma unroll
        for (int stride = size / 2; stride > 0; stride /= 2) {
            const cmp_t peer_value = __shfl_xor(value, stride, Width);
            const int peer_index = __shfl_xor(index, stride, Width);
            // Break ties by index so distinct equal inputs never get duplicated.
            const bool peer_above = topk_above(peer_value, peer_index, value, index)
                || (!topk_above(value, index, peer_value, peer_index) && peer_index < index);
            const bool keep_larger = ((lane & size) == 0) == ((lane & stride) == 0);
            if (peer_above == keep_larger) {
                value = peer_value;
                index = peer_index;
            }
        }
    }

    if (lane < k) {
        const int64_t offset = static_cast<int64_t>(row) * k + lane;
        values[offset] = static_cast<scalar_t>(value);
        indices[offset] = static_cast<index_t>(index);
    }
}

template <typename T>
struct TopKSortKey;

template <>
struct TopKSortKey<float> {
    using key_t = uint32_t;
    static __device__ __forceinline__ key_t to_key(float v) {
        if (v != v) return 0xFFFFFFFFu;
        uint32_t u = __float_as_uint(v);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    }
};

template <>
struct TopKSortKey<at::Half> {
    using key_t = uint32_t;
    static __device__ __forceinline__ key_t to_key(at::Half v) {
        uint16_t u = v.x;
        if ((u & 0x7FFFu) > 0x7C00u) return 0xFFFFu;
        return (u & 0x8000u) ? static_cast<uint32_t>(~u & 0xFFFFu)
                             : static_cast<uint32_t>(u | 0x8000u);
    }
};

template <>
struct TopKSortKey<at::BFloat16> {
    using key_t = uint32_t;
    static __device__ __forceinline__ key_t to_key(at::BFloat16 v) {
        uint16_t u = v.x;
        if ((u & 0x7FFFu) > 0x7F80u) return 0xFFFFu;
        return (u & 0x8000u) ? static_cast<uint32_t>(~u & 0xFFFFu)
                             : static_cast<uint32_t>(u | 0x8000u);
    }
};

template <>
struct TopKSortKey<double> {
    using key_t = uint64_t;
    static __device__ __forceinline__ key_t to_key(double v) {
        if (v != v) return 0xFFFFFFFFFFFFFFFFull;
        uint64_t u = static_cast<uint64_t>(__double_as_longlong(v));
        return (u & 0x8000000000000000ull) ? ~u : (u | 0x8000000000000000ull);
    }
};

template <typename key_t>
__device__ __forceinline__ bool topk_key_above(key_t ak, int ai, key_t bk, int bi) {
    return (ak > bk) || (ak == bk && ai < bi);
}

template <typename key_t, int Width>
__device__ __forceinline__ void topk_key_exchange(
    key_t& key, int& index, int stride, bool keep_larger)
{
    const key_t peer_key = __shfl_xor(key, stride, Width);
    const int peer_index = __shfl_xor(index, stride, Width);
    if (topk_key_above(peer_key, peer_index, key, index) == keep_larger) {
        key = peer_key;
        index = peer_index;
    }
}

template <typename key_t, int Width>
__device__ __forceinline__ void warp_bitonic_sort_keys(key_t& key, int& index, int lane) {
    #pragma unroll
    for (int size = 2; size <= Width; size *= 2) {
        #pragma unroll
        for (int stride = size / 2; stride > 0; stride /= 2) {
            const bool keep_larger = ((lane & size) == 0) == ((lane & stride) == 0);
            topk_key_exchange<key_t, Width>(key, index, stride, keep_larger);
        }
    }
}

// Sort two 64-element halves in opposite directions using sortable keys.
// The larger element of each cross-half pair leaves a bitonic sequence
// containing the top 64.
template <typename scalar_t, typename index_t>
__global__ void topk_two_half_kernel(
    const scalar_t* __restrict__ src, scalar_t* __restrict__ values,
    index_t* __restrict__ indices, int batch, int dim, int k)
{
    using key_t = typename TopKSortKey<scalar_t>::key_t;
    const int lane = threadIdx.x % WARP_SIZE;
    const int row = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / WARP_SIZE;
    if (row >= batch) return;

    const scalar_t* row_src = src + static_cast<int64_t>(row) * dim;
    int first_index = lane;
    int second_index = lane + WARP_SIZE < dim ? lane + WARP_SIZE : -1;
    key_t first = TopKSortKey<scalar_t>::to_key(row_src[first_index]);
    key_t second = second_index >= 0
        ? TopKSortKey<scalar_t>::to_key(row_src[second_index]) : static_cast<key_t>(0);

    #pragma unroll
    for (int size = 2; size <= WARP_SIZE; size *= 2) {
        #pragma unroll
        for (int stride = size / 2; stride > 0; stride /= 2) {
            const bool keep_larger = ((lane & size) == 0) == ((lane & stride) == 0);
            topk_key_exchange<key_t, WARP_SIZE>(first, first_index, stride, keep_larger);
            topk_key_exchange<key_t, WARP_SIZE>(second, second_index, stride, !keep_larger);
        }
    }
    if (topk_key_above(second, second_index, first, first_index)) {
        first = second;
        first_index = second_index;
    }
    #pragma unroll
    for (int stride = WARP_SIZE / 2; stride > 0; stride /= 2) {
        topk_key_exchange<key_t, WARP_SIZE>(first, first_index, stride, (lane & stride) == 0);
    }
    if (lane < k) {
        const int64_t offset = static_cast<int64_t>(row) * k + lane;
        values[offset] = row_src[first_index];
        indices[offset] = static_cast<index_t>(first_index);
    }
}

// Four 64-element quarters (128 < dim <= 256): sort (q0, q1) and (q2, q3) in
// opposite directions, merge each pair into top-64 bitonic sequences, sort the
// two top-64 halves in opposite directions, and extract the final top-K.
template <typename scalar_t, typename index_t>
__global__ void topk_four_quarter_kernel(
    const scalar_t* __restrict__ src, scalar_t* __restrict__ values,
    index_t* __restrict__ indices, int batch, int dim, int k)
{
    using key_t = typename TopKSortKey<scalar_t>::key_t;
    const int lane = threadIdx.x % WARP_SIZE;
    const int row = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / WARP_SIZE;
    if (row >= batch) return;

    const scalar_t* row_src = src + static_cast<int64_t>(row) * dim;
    int i0 = lane;
    int i1 = lane + WARP_SIZE;
    int i2 = lane + 2 * WARP_SIZE < dim ? lane + 2 * WARP_SIZE : -1;
    int i3 = lane + 3 * WARP_SIZE < dim ? lane + 3 * WARP_SIZE : -1;

    key_t k0 = TopKSortKey<scalar_t>::to_key(row_src[i0]);
    key_t k1 = TopKSortKey<scalar_t>::to_key(row_src[i1]);
    key_t k2 = i2 >= 0 ? TopKSortKey<scalar_t>::to_key(row_src[i2]) : static_cast<key_t>(0);
    key_t k3 = i3 >= 0 ? TopKSortKey<scalar_t>::to_key(row_src[i3]) : static_cast<key_t>(0);

    #pragma unroll
    for (int size = 2; size <= WARP_SIZE; size *= 2) {
        #pragma unroll
        for (int stride = size / 2; stride > 0; stride /= 2) {
            const bool keep_larger = ((lane & size) == 0) == ((lane & stride) == 0);
            topk_key_exchange<key_t, WARP_SIZE>(k0, i0, stride, keep_larger);
            topk_key_exchange<key_t, WARP_SIZE>(k1, i1, stride, !keep_larger);
            topk_key_exchange<key_t, WARP_SIZE>(k2, i2, stride, keep_larger);
            topk_key_exchange<key_t, WARP_SIZE>(k3, i3, stride, !keep_larger);
        }
    }
    if (topk_key_above(k1, i1, k0, i0)) { k0 = k1; i0 = i1; }
    if (topk_key_above(k3, i3, k2, i2)) { k2 = k3; i2 = i3; }
    #pragma unroll
    for (int stride = WARP_SIZE / 2; stride > 0; stride /= 2) {
        const bool keep_larger = (lane & stride) == 0;
        topk_key_exchange<key_t, WARP_SIZE>(k0, i0, stride, keep_larger);
        topk_key_exchange<key_t, WARP_SIZE>(k2, i2, stride, !keep_larger);
    }
    if (topk_key_above(k2, i2, k0, i0)) { k0 = k2; i0 = i2; }
    #pragma unroll
    for (int stride = WARP_SIZE / 2; stride > 0; stride /= 2) {
        topk_key_exchange<key_t, WARP_SIZE>(k0, i0, stride, (lane & stride) == 0);
    }
    if (lane < k) {
        const int64_t offset = static_cast<int64_t>(row) * k + lane;
        values[offset] = row_src[i0];
        indices[offset] = static_cast<index_t>(i0);
    }
}

template <typename scalar_t, int VW>
__device__ __forceinline__ void load_vec_aligned16(const scalar_t* ptr, scalar_t* out) {
    if constexpr (sizeof(scalar_t) * VW == sizeof(uint4)) {
        uint4 v = *reinterpret_cast<const uint4*>(ptr);
        *reinterpret_cast<uint4*>(out) = v;
    } else {
        #pragma unroll
        for (int i = 0; i < VW; ++i) out[i] = ptr[i];
    }
}

template <typename key_t, int K>
__device__ __forceinline__ void warp_consider_key(
    key_t cand_key, int cand_idx,
    key_t& top_key, int& top_idx, key_t& threshold, int lane)
{
    unsigned long long mask = static_cast<unsigned long long>(__ballot(cand_key > threshold));
    while (mask != 0) {
        int src_lane = __ffsll(mask) - 1;
        mask &= mask - 1;
        key_t ck = __shfl(cand_key, src_lane);
        if (ck <= threshold) continue;
        int ci = __shfl(cand_idx, src_lane);
        unsigned long long beat_mask = static_cast<unsigned long long>(__ballot(lane < K && ck > top_key));
        int pos = __ffsll(beat_mask) - 1;
        key_t prev_key = __shfl_up(top_key, 1);
        int prev_idx = __shfl_up(top_idx, 1);
        if (lane == pos) {
            top_key = ck;
            top_idx = ci;
        } else if (lane > pos && lane < K) {
            top_key = prev_key;
            top_idx = prev_idx;
        }
        threshold = __shfl(top_key, K - 1);
    }
}

template <typename scalar_t, int K>
__device__ __forceinline__ void warp_stream_scan_range(
    const scalar_t* __restrict__ row,
    int vec_start, int vec_end,
    int scalar_start, int scalar_end,
    bool aligned16, int lane,
    typename TopKSortKey<scalar_t>::key_t& top_key,
    int& top_idx,
    typename TopKSortKey<scalar_t>::key_t& threshold)
{
    constexpr int VW = VecWidth<scalar_t>::value;
    using key_t = typename TopKSortKey<scalar_t>::key_t;

    if (aligned16 && sizeof(scalar_t) * VW == sizeof(uint4)) {
        for (int j = vec_start + lane; j < vec_end; j += WARP_SIZE) {
            scalar_t vals[VW];
            load_vec_aligned16<scalar_t, VW>(&row[j * VW], vals);
            key_t keys[VW];
            key_t best = 0;
            #pragma unroll
            for (int v = 0; v < VW; ++v) {
                keys[v] = TopKSortKey<scalar_t>::to_key(vals[v]);
                if (keys[v] > best) best = keys[v];
            }
            if (__ballot(best > threshold) != 0) {
                int base = j * VW;
                #pragma unroll
                for (int v = 0; v < VW; ++v) {
                    warp_consider_key<key_t, K>(keys[v], base + v, top_key, top_idx, threshold, lane);
                }
            }
        }
        for (int j = scalar_start + lane; j < scalar_end; j += WARP_SIZE) {
            key_t ck = TopKSortKey<scalar_t>::to_key(row[j]);
            warp_consider_key<key_t, K>(ck, j, top_key, top_idx, threshold, lane);
        }
    } else {
        int start = vec_start * VW;
        int end = scalar_end > vec_end * VW ? scalar_end : vec_end * VW;
        for (int j = start + lane; j < end; j += WARP_SIZE) {
            key_t ck = TopKSortKey<scalar_t>::to_key(row[j]);
            warp_consider_key<key_t, K>(ck, j, top_key, top_idx, threshold, lane);
        }
    }
}

// Single-warp streaming top-K with shared warp-wide threshold and zero LDS.
template <typename scalar_t, typename index_t, int K>
__global__ void topk_warp_stream_kernel(
    const scalar_t* __restrict__ src,
    scalar_t* __restrict__ value,
    index_t* __restrict__ indice,
    int batch_size,
    int dim_size)
{
    constexpr int VW = VecWidth<scalar_t>::value;
    using key_t = typename TopKSortKey<scalar_t>::key_t;

    const int b = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / WARP_SIZE;
    if (b >= batch_size) return;

    const int lane = threadIdx.x % WARP_SIZE;
    const scalar_t* row = src + static_cast<int64_t>(b) * dim_size;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15) == 0;
    const int vec_dim = dim_size / VW;

    key_t top_key = 0;
    int top_idx = -1;
    key_t threshold = 0;

    warp_stream_scan_range<scalar_t, K>(
        row, 0, vec_dim, vec_dim * VW, dim_size, aligned16, lane, top_key, top_idx, threshold);

    if (lane < K) {
        const int64_t out_off = static_cast<int64_t>(b) * K + lane;
        value[out_off] = row[top_idx];
        indice[out_off] = static_cast<index_t>(top_idx);
    }
}

// Multi-warp streaming top-K for wide rows: each warp maintains a register-only
// warp-wide top-K, then warp 0 merges WARPS_PER_ROW * K candidates via bitonic sort.
template <typename scalar_t, typename index_t, int K, int WARPS_PER_ROW>
__global__ void topk_multiwarp_stream_kernel(
    const scalar_t* __restrict__ src,
    scalar_t* __restrict__ value,
    index_t* __restrict__ indice,
    int batch_size,
    int dim_size)
{
    constexpr int VW = VecWidth<scalar_t>::value;
    constexpr int MERGE_W = WARPS_PER_ROW * K;
    using key_t = typename TopKSortKey<scalar_t>::key_t;

    const int b = blockIdx.x;
    if (b >= batch_size) return;

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const scalar_t* row = src + static_cast<int64_t>(b) * dim_size;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15) == 0;

    const int vec_dim = dim_size / VW;
    const int vecs_per_warp = vec_dim / WARPS_PER_ROW;
    const int vec_start = warp_id * vecs_per_warp;
    const int vec_end = (warp_id == WARPS_PER_ROW - 1) ? vec_dim : (vec_start + vecs_per_warp);
    const int scalar_start = vec_dim * VW;
    const int scalar_end = (warp_id == WARPS_PER_ROW - 1) ? dim_size : scalar_start;

    key_t top_key = 0;
    int top_idx = -1;
    key_t threshold = 0;

    warp_stream_scan_range<scalar_t, K>(
        row, vec_start, vec_end, scalar_start, scalar_end, aligned16, lane, top_key, top_idx, threshold);

    __shared__ key_t smem_keys[MERGE_W];
    __shared__ int smem_idxs[MERGE_W];

    if (lane < K) {
        smem_keys[warp_id * K + lane] = top_key;
        smem_idxs[warp_id * K + lane] = top_idx;
    }
    __syncthreads();

    if (warp_id == 0) {
        key_t mk = lane < MERGE_W ? smem_keys[lane] : static_cast<key_t>(0);
        int mi = lane < MERGE_W ? smem_idxs[lane] : -1;
        warp_bitonic_sort_keys<key_t, MERGE_W>(mk, mi, lane);
        if (lane < K) {
            const int64_t out_off = static_cast<int64_t>(b) * K + lane;
            value[out_off] = row[mi];
            indice[out_off] = static_cast<index_t>(mi);
        }
    }
}

#endif

template <typename scalar_t, typename index_t>
void launch_topk_kernel(
    const scalar_t* src,
    scalar_t* value,
    index_t* indice,
    int batch_size,
    int dim_size,
    int k,
    cudaStream_t stream)
{
    constexpr bool is_f32 = std::is_same<scalar_t, float>::value;
    int num_blocks_4warp = (batch_size + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;

#ifdef USE_ROCM
    if ((k == 4 || k == 8) && dim_size <= 64) {
        const int rows_per_block = dim_size <= 32 ? BLOCK_SIZE / 32 : BLOCK_SIZE / 64;
        const int blocks = (batch_size - 1) / rows_per_block + 1;
        if (dim_size <= 32) {
            topk_short_row_kernel<scalar_t, index_t, 32><<<blocks, BLOCK_SIZE, 0, stream>>>(
                src, value, indice, batch_size, dim_size, k);
        } else {
            topk_short_row_kernel<scalar_t, index_t, 64><<<blocks, BLOCK_SIZE, 0, stream>>>(
                src, value, indice, batch_size, dim_size, k);
        }
        return;
    }
    if ((k == 4 || k == 8) && dim_size <= 128) {
        topk_two_half_kernel<scalar_t, index_t><<<num_blocks_4warp, BLOCK_SIZE, 0, stream>>>(
            src, value, indice, batch_size, dim_size, k);
        return;
    }
    if ((k == 4 || k == 8) && dim_size <= 256) {
        topk_four_quarter_kernel<scalar_t, index_t><<<num_blocks_4warp, BLOCK_SIZE, 0, stream>>>(
            src, value, indice, batch_size, dim_size, k);
        return;
    }
    if (k == 4) {
        if (dim_size <= 4096) {
            topk_warp_stream_kernel<scalar_t, index_t, 4><<<num_blocks_4warp, BLOCK_SIZE, 0, stream>>>(
                src, value, indice, batch_size, dim_size);
        } else if (dim_size <= 16384) {
            topk_multiwarp_stream_kernel<scalar_t, index_t, 4, 4><<<batch_size, BLOCK_SIZE_MW, 0, stream>>>(
                src, value, indice, batch_size, dim_size);
        } else {
            topk_multiwarp_stream_kernel<scalar_t, index_t, 4, 8><<<batch_size, BLOCK_SIZE_MW_XL, 0, stream>>>(
                src, value, indice, batch_size, dim_size);
        }
        return;
    }
    if (k == 8) {
        if (dim_size <= 4096) {
            topk_warp_stream_kernel<scalar_t, index_t, 8><<<num_blocks_4warp, BLOCK_SIZE, 0, stream>>>(
                src, value, indice, batch_size, dim_size);
        } else if (dim_size <= 16384) {
            topk_multiwarp_stream_kernel<scalar_t, index_t, 8, 4><<<batch_size, BLOCK_SIZE_MW, 0, stream>>>(
                src, value, indice, batch_size, dim_size);
        } else {
            topk_multiwarp_stream_kernel<scalar_t, index_t, 8, 8><<<batch_size, BLOCK_SIZE_MW_XL, 0, stream>>>(
                src, value, indice, batch_size, dim_size);
        }
        return;
    }
#endif

    if (k == 2) {
        int threshold = is_f32 ? K2_F32_PEAK_DIM : K2_F16_PEAK_DIM;

        if (dim_size <= threshold) {
            topk_kernel_k2_dedicated<scalar_t,index_t><<<num_blocks_4warp, BLOCK_SIZE, 0, stream>>>(
                src, value, indice, batch_size, dim_size);
        } else {
            int large_threshold = is_f32 ? K2_F32_LARGE_DIM : K2_F16_LARGE_DIM;

            if (dim_size < large_threshold) {
                topk_kernel_k2_multiwarp<scalar_t, index_t, WARPS_PER_ROW_LARGE>
                    <<<batch_size, BLOCK_SIZE_MW, 0, stream>>>(
                    src, value, indice, batch_size, dim_size);
            } else {
                topk_kernel_k2_multiwarp<scalar_t, index_t, WARPS_PER_ROW_XL>
                    <<<batch_size, BLOCK_SIZE_MW_XL, 0, stream>>>(
                    src, value, indice, batch_size, dim_size);
            }
        }
    } else if (k == 4) {
        if (dim_size <= K4_UNROLL_THRESHOLD) {
            topk_kernel_k4<scalar_t,index_t><<<num_blocks_4warp, BLOCK_SIZE, 0, stream>>>(
                src, value, indice, batch_size, dim_size);
        } else {
            topk_kernel_k4_unroll4<scalar_t,index_t><<<num_blocks_4warp, BLOCK_SIZE, 0, stream>>>(
                src, value, indice, batch_size, dim_size);
        }
    } else if (k == 8) {
        if (is_f32 && dim_size > K8_UNROLL_THRESHOLD) {
            topk_kernel_k8_unroll4<scalar_t,index_t><<<num_blocks_4warp, BLOCK_SIZE, 0, stream>>>(
                src, value, indice, batch_size, dim_size);
        } else {
            topk_kernel_k8<scalar_t,index_t><<<num_blocks_4warp, BLOCK_SIZE, 0, stream>>>(
                src, value, indice, batch_size, dim_size);
        }
    } else {
        topk_kernel_k16<scalar_t,index_t><<<num_blocks_4warp, BLOCK_SIZE, 0, stream>>>(
            src, value, indice, batch_size, dim_size);
    }
}

namespace at {
namespace native {

std::vector<torch::Tensor> topk_power2_opt(
    torch::Tensor& value,
    torch::Tensor& indice,
    torch::Tensor& src,
    int64_t k)
{
    TORCH_CHECK(src.is_cuda(), "src must be a CUDA tensor");
    TORCH_CHECK(value.is_cuda(), "value must be a CUDA tensor");
    TORCH_CHECK(indice.is_cuda(), "indice must be a CUDA tensor");
    TORCH_CHECK(src.dim() >= 1, "src must have at least one dimension");
    TORCH_CHECK(value.device() == src.device(), "value must be on the same device as src");
    TORCH_CHECK(indice.device() == src.device(), "indice must be on the same device as src");
    TORCH_CHECK(src.is_contiguous(), "src must be contiguous");
    TORCH_CHECK(value.is_contiguous(), "value must be contiguous");
    TORCH_CHECK(indice.is_contiguous(), "indice must be contiguous");
    TORCH_CHECK(value.scalar_type() == src.scalar_type(),
                "value dtype must match src dtype");
    TORCH_CHECK(indice.scalar_type() == at::kLong || indice.scalar_type() == at::kInt,
                "indice must be int32 or int64");
    // Keep k=16 support for direct callers. Python dispatches this fast path
    // only for k=2/4/8 because k=16 performs better through the fallback.
    TORCH_CHECK(k == 2 || k == 4 || k == 8 || k == 16, "Only k=2,4,8,16 are supported");

    const int64_t dim_size = src.size(-1);
    // A row shorter than k cannot produce k valid indices; rejecting it here
    // prevents the -1 empty-slot sentinel from ever reaching the caller.
    TORCH_CHECK(dim_size >= k,
                "topk: k must be <= input.size(-1), got k=", k, ", size=", dim_size);

    std::vector<int64_t> expected(src.sizes().begin(), src.sizes().end());
    expected.back() = k;
    TORCH_CHECK(value.sizes().equals(expected),
                "value must have shape input.shape[:-1] + (k,)");
    TORCH_CHECK(indice.sizes().equals(expected),
                "indice must have shape input.shape[:-1] + (k,)");

    const int64_t batch_size = src.numel() / dim_size;
    TORCH_CHECK(dim_size <= std::numeric_limits<int>::max(),
                "last dimension is too large for the int kernel indices");
    TORCH_CHECK(batch_size <= std::numeric_limits<int>::max() - WARPS_PER_BLOCK,
                "input has too many rows for the int kernel launch");
    const int bs_int = static_cast<int>(batch_size);
    const int ds_int = static_cast<int>(dim_size);
    if (bs_int == 0) return {value, indice};

    const c10::cuda::CUDAGuard device_guard(src.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        src.scalar_type(), "topk_power2_opt", [&] {
            if (indice.scalar_type() == at::kLong) {
                launch_topk_kernel<scalar_t, int64_t>(
                    src.data_ptr<scalar_t>(),
                    value.data_ptr<scalar_t>(),
                    indice.data_ptr<int64_t>(),
                    bs_int, ds_int,
                    static_cast<int>(k),
                    stream);
            } else {
                launch_topk_kernel<scalar_t, int32_t>(
                    src.data_ptr<scalar_t>(),
                    value.data_ptr<scalar_t>(),
                    indice.data_ptr<int32_t>(),
                    bs_int, ds_int,
                    static_cast<int>(k),
                    stream);
            }
        });

    return {value, indice};
}

}  // namespace native
}  // namespace at
