// Included in the native FP4 translation unit after score_split.
namespace request_pipeline {

constexpr int Rows = 6;
constexpr int Heads = 32;
constexpr int PageWords = 64 * 68 / sizeof(unsigned);
constexpr int MaxRequests = 32;

__host__ __device__ inline int clipped(int n, int cap) {
    return n < 0 ? 0 : (n < cap ? n : cap);
}

__host__ __device__ inline int64_t cumulative(const int* lengths, int split,
                                               int tokens, bool weighted) {
    if (!weighted) return split;
    const int64_t limit = (int64_t)split * (tokens / 16);
    int64_t shared = 0, per_row = 0;
    for (int j = 0; j < Rows; ++j) {
        const int64_t tiles = ((int64_t)lengths[j] + 15) / 16;
        const int64_t used = tiles < limit ? tiles : limit;
        shared = shared < used ? used : shared;
        per_row += used;
    }
    return shared + per_row;
}

__global__ void make_plan(const int* lens, int requests, int cap, int tokens,
                          int ctas, bool weighted, int2* meta) {
    __shared__ int lengths[MaxRequests][Rows], splits[MaxRequests];
    __shared__ int64_t prefix[MaxRequests + 1];
    const int i = threadIdx.x;
    if (i < requests) {
        int largest = 0;
        for (int j = 0; j < Rows; ++j) {
            int n = clipped(lens[i * Rows + j], cap);
            lengths[i][j] = n;
            largest = max(largest, n);
        }
        splits[i] = (int)(((int64_t)largest + tokens - 1) / tokens);
        prefix[i + 1] = cumulative(lengths[i], splits[i], tokens, weighted);
    }
    __syncthreads();
    if (i == 0) {
        prefix[0] = 0;
        for (int r = 1; r <= requests; ++r) prefix[r] += prefix[r - 1];
    }
    __syncthreads();
    if (i > ctas) return;
    const int64_t target = i * prefix[requests] / ctas;
    int r = 0;
    while (r < requests && prefix[r + 1] <= target) ++r;
    int s = 0;
    if (r < requests) {
        const int64_t local = target - prefix[r];
        if (!weighted) s = static_cast<int>(local);
        else {
            int hi = splits[r];
            while (s < hi) {
                const int mid = s + (hi - s + 1) / 2;
                if (cumulative(lengths[r], mid, tokens, true) <= local) s = mid;
                else hi = mid - 1;
            }
        }
    }
    meta[i] = make_int2(r, s);
}

struct Page {
    alignas(16) unsigned data[PageWords];
    unsigned unsafe;
};

// Restrict the fast path to a sufficient subset of the parent's native guard:
// exponents in [65,184] guarantee Q+K in [130,368]. All other pages use the parent.
__device__ inline bool ordinary(unsigned word) {
    for (int g = 0; g < 4; ++g) {
        unsigned e = (word >> (g * 8)) & 255;
        if (e < 65 || e > 184) return false;
    }
    return true;
}

__device__ inline void produce(Page& dst, const Args& a, int request, int logical,
                               int longest, int n, int lane, bool unsafe_q,
                               uint8_t* flags, int pages_per_request) {
    if ((int64_t)logical * 64 >= n) return;
    int physical = a.block_table[((int64_t)request * Rows + longest) * a.bt_stride + logical];
    const uint8_t* src = a.kv + (int64_t)physical * a.kv_page_stride;
    const auto* vec = reinterpret_cast<const uint4*>(src);
    auto* out = reinterpret_cast<uint4*>(dst.data);
    for (int i = lane; i < PageWords / 4; i += 64) out[i] = vec[i];
    unsigned scale = reinterpret_cast<const unsigned*>(src + 4096)[lane];
    bool unsafe = __ballot((int64_t)logical * 64 + lane < n && !ordinary(scale)) != 0;
    if (!lane) {
        dst.unsafe = unsafe || unsafe_q;
        flags[(int64_t)request * pages_per_request + logical] = dst.unsafe;
    }
}

struct Query {
    alignas(16) unsigned packed[Rows * Heads * 16];
    unsigned scales[Rows * Heads];
    float weights[Rows * Heads];
    int lengths[Rows], longest;
    unsigned unsafe_groups[3];
};

__device__ inline void consume(const Page& page, const Query& q, const Args& a,
                               int request, int logical, int consumer, int lane,
                               unsigned* scratch) {
#if defined(__gfx946__)
    const int group = lane / 16, row = lane % 16;
    const int start_row = consumer / 4 * 3;
    for (int tile = 0; tile < 4; ++tile) {
        const int token = tile * 16 + row;
        const auto* k = reinterpret_cast<const intx2*>(&page.data[token * 16 + group * 2]);
        const intx2 k0 = k[0], k1 = k[4];
        const unsigned ks = page.data[1024 + token];
#pragma clang loop unroll(disable)
        for (int r = start_row; r < start_row + 3; ++r) {
            floatx4 acc[2];
            float weights[2][4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int base = r * Heads + h * 16;
                const auto* qp = reinterpret_cast<const intx2*>(&q.packed[(base + row) * 16 + group * 2]);
#pragma unroll
                for (int j = 0; j < 4; ++j) weights[h][j] = q.weights[base + j * 4 + group];
                const unsigned word = lane < 16 ? ks : lane < 32 ? q.scales[base + row] : 0x7f7f7f7fu;
                auto init = stage_fp4_scales(scratch, word, consumer, lane, floatx4{});
                auto dot = __builtin_hcu_mmac_scale_f32_16x16x64_fp4_lit_lts(k0, qp[0], init, false, false, 0, 4);
                acc[h] = __builtin_hcu_mmac_scale_f32_16x16x64_fp4_lit_lts(k1, qp[4], dot, false, false, 2, 6);
                asm volatile("s_nop 3" : "+v"(acc[h]) :: "memory");
                __builtin_amdgcn_sched_barrier(0);
            }
            float score = head_sum<2>(acc, weights);
            int64_t col = (int64_t)logical * 64 + token;
            if (!group && col < q.lengths[r])
                a.out[((int64_t)request * Rows + r) * a.out_stride + col] = score;
        }
    }
#endif
}

__global__ __launch_bounds__(768)
#if defined(__gfx946__)
__attribute__((hcu_scale_buffer_size(8)))
#endif
void score_pages(Args a, const int2* meta, int tokens, int cap,
                 uint8_t* flags, int pages_per_request) {
    __shared__ Page buffers[2][4];
    __shared__ Query q;
    __shared__ unsigned scratch[8][64];
    int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    int2 begin = meta[blockIdx.x], end = meta[blockIdx.x + 1];
    if (begin.x == end.x && begin.y == end.y) return;
    for (int r = begin.x; r < end.x || (r == end.x && end.y); ++r) {
        int first = r * Rows;
        if (tid < Rows) q.lengths[tid] = clipped(a.context_lens[first + tid], cap);
        const auto* input = reinterpret_cast<const unsigned*>(a.q_fp4) + (int64_t)first * Heads * 16;
        for (int i = tid; i < Rows * Heads * 16; i += blockDim.x) q.packed[i] = input[i];
        if (tid < Rows * Heads) {
            unsigned word = (unsigned)a.q_sf[first * Heads + tid];
            q.scales[tid] = word;
            q.weights[tid] = a.weights[(first + tid / Heads) * a.w_stride + tid % Heads];
            bool unsafe = __ballot(!ordinary(word)) != 0;
            if (!lane) q.unsafe_groups[wave] = unsafe;
        }
        __syncthreads();
        if (!tid) {
            int jmax = 0;
            for (int j = 1; j < Rows; ++j)
                if (q.lengths[j] > q.lengths[jmax]) jmax = j;
            q.longest = jmax;
        }
        __syncthreads();
        const int longest = q.longest, n = q.lengths[longest];
        const int first_round = (r == begin.x ? begin.y : 0) * (tokens / 256);
        const int total_rounds = (int)(((int64_t)n + 255) / 256);
        const int stop = r == end.x ? min(total_rounds, end.y * (tokens / 256)) : total_rounds;
        bool unsafe_q = q.unsafe_groups[0] || q.unsafe_groups[1] || q.unsafe_groups[2];
        if (first_round < stop && wave < 4)
            produce(buffers[0][wave], a, r, first_round * 4 + wave, longest, n, lane, unsafe_q, flags, pages_per_request);
        __syncthreads();
        for (int round = first_round; round < stop; ++round) {
            const int stage = (round - first_round) & 1;
            if (wave < 4) {
                if (round + 1 < stop)
                    produce(buffers[stage ^ 1][wave], a, r, (round + 1) * 4 + wave, longest, n, lane, unsafe_q, flags, pages_per_request);
            } else {
                int logical = round * 4 + wave % 4;
                const Page& current = buffers[stage][wave % 4];
                if ((int64_t)logical * 64 < n && !current.unsafe)
                    consume(current, q, a, r, logical, wave - 4, lane, scratch[wave - 4]);
            }
            // All loads/stores to the next stage and both readers of the current
            // page complete here, including empty tail pages and the final round.
            __syncthreads();
        }
    }
}

// Separate dispatch keeps the parent's four-wave scale-buffer layout intact.
__global__ __launch_bounds__(256)
#if defined(__gfx946__)
__attribute__((hcu_scale_buffer_size(4)))
#endif
void exceptional_pages(Args a, const uint8_t* flags, int pages_per_request, int cap) {
    int row_id = blockIdx.y, wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    int page = blockIdx.x * 4 + wave;
    int visible = clipped(a.context_lens[row_id], cap);
    if ((int64_t)page * 64 >= visible || !flags[(int64_t)(row_id / Rows) * pages_per_request + page]) return;
    RowQ<Heads> q;
    q.load(a.q_fp4, a.q_sf, a.weights, a.w_stride, row_id, lane % 16, lane / 16);
    score_split<Heads, 64, 1>(a, &q, row_id, blockIdx.x, &visible, wave, lane % 16, lane / 16);
}
#if defined(__gfx946__)
__device__ __forceinline__ void copy_scale_slot(const unsigned* lds, int slot) {
    const unsigned addr = static_cast<unsigned>(reinterpret_cast<uintptr_t>(lds));
    const int scale_row = __builtin_amdgcn_readfirstlane(slot * 16);
    asm volatile("s_mov_b32 m0, 0\n\ts_nop 1\n\t"
                 "ds_scale_copy_ds2buf %0, %1 op_ctrl0:2\n\t"
                 "s_waitcnt lgkmcnt(0)"
                 :: "v"(addr), "s"(scale_row) : "memory", "m0");
}
#endif

#if defined(__gfx946__)
struct WaveQuery {
    intx2 packed[2][2];
    float weights[2][4];
};

// Each lane supplies two K64 fragments for one token and one K32 group.
// The two head groups share the tile's K scale rows, with separate Q rows.
struct TileDots {
    floatx4 first_heads, last_heads;
};

template<int Tile>
__device__ __forceinline__ TileDots wave_dots(intx2 k0, intx2 k1, const WaveQuery& q, floatx4 init) {
    auto x = __builtin_hcu_mmac_scale_f32_16x16x64_fp4_lit_lts(k0, q.packed[0][0], init, false, false, Tile * 4, 0);
    auto y = __builtin_hcu_mmac_scale_f32_16x16x64_fp4_lit_lts(k0, q.packed[1][0], init, false, false, Tile * 4, 4);
    x = __builtin_hcu_mmac_scale_f32_16x16x64_fp4_lit_lts(k1, q.packed[0][1], x, false, false, Tile * 4 + 2, 2);
    y = __builtin_hcu_mmac_scale_f32_16x16x64_fp4_lit_lts(k1, q.packed[1][1], y, false, false, Tile * 4 + 2, 6);
    return {x, y};
}

// Advance independent FP32 accumulator chains together. An explicit +0 in
// the first pair of FMAs preserves the original rounding and signed zero.
__device__ __forceinline__ void weighted_pair(const TileDots& left, const TileDots& right,
                                              const WaveQuery& q, float& a, float& b) {
    using f32x2 = float __attribute__((ext_vector_type(2)));
    f32x2 x{}, y{};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const auto u = h ? left.last_heads : left.first_heads;
        const auto v = h ? right.last_heads : right.first_heads;
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
            const f32x2 rx = {__int_as_float(max(__float_as_int(u[i]), 0)),
                              __int_as_float(max(__float_as_int(u[i+1]), 0))};
            const f32x2 ry = {__int_as_float(max(__float_as_int(v[i]), 0)),
                              __int_as_float(max(__float_as_int(v[i+1]), 0))};
            const f32x2 w = {q.weights[h][i], q.weights[h][i+1]};
            if (h == 0 && i == 0) {
                asm("v_pk_fma_f32 %0, %2, %4, 0\n\tv_pk_fma_f32 %1, %3, %4, 0"
                    : "=&v"(x), "=&v"(y) : "v"(rx), "v"(ry), "v"(w));
            } else {
                asm("v_pk_fma_f32 %0, %2, %4, %0\n\tv_pk_fma_f32 %1, %3, %4, %1"
                    : "+&v"(x), "+&v"(y) : "v"(rx), "v"(ry), "v"(w));
            }
        }
    }
    a = x[0] + x[1];
    b = y[0] + y[1];
}

// Issue both independent token tiles before the MMAC-to-VALU wait.
template<int Tile>
__device__ __forceinline__ void score_pair(const intx2 (&k0)[4], const intx2 (&k1)[4],
                                           const WaveQuery& q, floatx4 init, float& a, float& b) {
    auto left = wave_dots<Tile>(k0[Tile], k1[Tile], q, init);
    auto right = wave_dots<Tile+1>(k0[Tile+1], k1[Tile+1], q, init);
    asm volatile("s_nop 3" : "+v"(left.first_heads), "+v"(left.last_heads),
                 "+v"(right.first_heads), "+v"(right.last_heads) :: "memory");
    __builtin_amdgcn_sched_barrier(0);
    weighted_pair(left, right, q, a, b);
}
#endif

__global__ __launch_bounds__(256)
#if defined(__gfx946__)
__attribute__((hcu_scale_buffer_size(7)))
#endif
void wave_pages(Args a, const int2* meta, int tokens, int cap,
                uint8_t* flags, int pages_per_request, int parts) {
#if defined(__gfx946__)
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int group = lane / 16, row = lane % 16;
    const int range = blockIdx.x / parts, part = blockIdx.x % parts;
    const int2 begin = meta[range], end = meta[range + 1];
    if (begin.x == end.x && begin.y == end.y) return;
    __shared__ unsigned qs[Rows * Heads], unsafe_groups[3], ks[4][64];
    for (int req = begin.x; req < end.x || (req == end.x && end.y); ++req) {
        int visible[Rows], longest = 0, max_len = 0;
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            visible[r] = clipped(a.context_lens[req * Rows + r], cap);
            if (visible[r] > max_len) { longest = r; max_len = visible[r]; }
        }
        const int rounds = (static_cast<int64_t>(max_len) + 255) / 256;
        const int first = req == begin.x ? begin.y * (tokens / 256) : 0;
        const int stop = req == end.x ? min(rounds, end.y * (tokens / 256)) : rounds;
        const int count = max(stop - first, 0);
        const int lo = first + static_cast<int64_t>(count) * part / parts;
        const int hi = first + static_cast<int64_t>(count) * (part + 1) / parts;
        if (lo == hi) continue;
        const int tid = threadIdx.x;
        if (wave < 3) {
            unsigned word = a.q_sf[req * Rows * Heads + tid];
            qs[tid] = word;
            bool bad = __ballot(!ordinary(word)) != 0;
            if (!lane) unsafe_groups[wave] = bad;
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            copy_scale_slot(qs + tid, wave);
        }
        __syncthreads();
        const bool bad_q = unsafe_groups[0] || unsafe_groups[1] || unsafe_groups[2];
        WaveQuery q[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int qr = req * Rows + r;
                const auto* qp = reinterpret_cast<const intx2*>(a.q_fp4 + ((int64_t)qr * Heads + h*16 + row)*64 + group*8);
                q[r].packed[h][0] = qp[0];
                q[r].packed[h][1] = qp[4];
#pragma unroll
                for (int w = 0; w < 4; ++w)
                    q[r].weights[h][w] = a.weights[qr * a.w_stride + h*16 + w*4 + group];
            }
        }
        for (int round = lo; round < hi; ++round) {
            const int logical = round * 4 + wave;
            const int64_t col = (int64_t)logical * 64;
            if (col >= max_len) break;
            const int page = a.block_table[(req * Rows + longest) * a.bt_stride + logical];
            const uint8_t* ptr = a.kv + (int64_t)page * a.kv_page_stride;
            unsigned word = reinterpret_cast<const unsigned*>(ptr + 4096)[lane];
            // Each physical page owns all 64 slots. Issue independent K reads
            // while the scale guard and scale-buffer transfer are outstanding.
            intx2 k0[4], k1[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const auto* kp = reinterpret_cast<const intx2*>(ptr + (t*16 + row)*64 + group*8);
                k0[t] = kp[0];
                k1[t] = kp[4];
            }
            // Keep the reads together before the exceptional-page branch without
            // volatile global loads, which serialize each memory transaction.
            asm volatile("" :: "v"(k0[0]), "v"(k1[0]), "v"(k0[1]), "v"(k1[1]),
                               "v"(k0[2]), "v"(k1[2]), "v"(k0[3]), "v"(k1[3]));
            const bool bad_k = __ballot(col+lane < max_len && !ordinary(word)) != 0;
            if (!lane) flags[(int64_t)req * pages_per_request + logical] = bad_q || bad_k;
            if (bad_q || bad_k) continue;
            ks[wave][lane] = word;
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            copy_scale_slot(&ks[wave][lane], wave + 3);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const int selector = __builtin_amdgcn_readfirstlane(((wave+3)*16) | ((8*r)<<16));
                floatx4 init{};
                asm volatile("s_mov_b32 m0, %1\n\ts_nop 1" : "+v"(init) : "s"(selector) : "memory","m0");
                float s0, s1, s2, s3;
                score_pair<0>(k0, k1, q[r], init, s0, s1);
                score_pair<2>(k0, k1, q[r], init, s2, s3);
                // Swap alternate 16-lane head groups between tile registers.
                // Each add now reduces the same token without an LDS shuffle.
                asm("v_permlane16_swap_b32 %0, %1" : "+v"(s0), "+v"(s1));
                asm("v_permlane16_swap_b32 %0, %1" : "+v"(s2), "+v"(s3));
                float lo = s0 + s1;
                float hi = s2 + s3;
                asm("v_permlane32_swap_b32 %0, %1" : "+v"(lo), "+v"(hi));
                const float score = lo + hi;
                const int64_t x = col + lane;
                if (x < visible[r]) a.out[(req * Rows + r) * a.out_stride + x] = score;
            }
        }
        __syncthreads();
    }
#endif
}

// Most requests have no exceptional pages. One wave tests sixteen page flags
// at once; for a set bit it scores the page's six independently masked rows.
__global__ __launch_bounds__(256)
#if defined(__gfx946__)
__attribute__((hcu_scale_buffer_size(4)))
#endif
void exceptional_groups(Args a, const uint8_t* flags, int pages_per_request, int cap) {
    const int request = blockIdx.y, wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int base = blockIdx.x * 64 + wave;
    const int n = lane < Rows ? clipped(a.context_lens[request * Rows + lane], cap) : 0;
    const int longest = wave_max(n);
    const int check_page = base + 4 * lane;
    unsigned mask = (unsigned)__ballot(lane < 16 && (int64_t)check_page * 64 < longest &&
                                      flags[(int64_t)request * pages_per_request + check_page]);
    if (!mask) return;
    for (int r = 0; r < Rows; ++r) {
        const int visible = __shfl(n, r, 64);
        if ((int64_t)base * 64 >= visible) continue;
        RowQ<Heads> q;
        const int first = request * Rows + r;
        q.load(a.q_fp4, a.q_sf, a.weights, a.w_stride, first, lane % 16, lane / 16);
        for (unsigned todo = mask; todo; todo &= todo - 1) {
            const int page = base + 4 * (__ffs(todo) - 1);
            if ((int64_t)page * 64 < visible)
                score_split<Heads,64,1>(a, &q, first, page / 4, &visible, wave, lane % 16, lane / 16);
        }
    }
}

}  // namespace request_pipeline
