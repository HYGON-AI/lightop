// SPDX-License-Identifier: Apache-2.0
// gfx938 ratio-2 CSA. Compile with -ffp-contract=off. One main block per token,
// one wave per index key or query row.
#include <hip/hip_runtime.h>
#include <stdint.h>
using bf = uint16_t;
using byte = uint8_t;
using idx = int64_t;
template <class T, int N>
using Vec = T __attribute__((ext_vector_type(N)));
#define DEV __device__ __forceinline__
#define UNROLL _Pragma("unroll")
struct Branch {
  const bf* x;
  bf* ring;
  const float *ape, *weight;
  bf* stash;
  idx xs, rs, rr, ss;
  float eps;
};
struct Params {
  Branch main, index;
  const void *slots, *prefix, *loc, *track;
  const bool* mask;
  void *keys, *raw;
  byte* pages;
  const bf* query;
  const void* weights;
  byte* output;
  float* votes;
  idx ks, rawq, raww;
  int count, chain, rows, page, flags;
  float mult, score;
};
enum {
  SLOT64 = 1,
  POS64 = 2,
  LOC64 = 4,
  TRACK64 = 8,
  ADVANCE = 16,
  WEIGHT32 = 32,
  KEY8 = 64,
  RAW8 = 128,
  ROUND = 256
};
DEV idx at(const void* p, int i, bool wide) {
  idx val =
      wide ? static_cast<const idx*>(p)[i] : static_cast<const int*>(p)[i];
  uint64_t low = __builtin_amdgcn_readfirstlane(unsigned(val));
  uint64_t high = __builtin_amdgcn_readfirstlane(unsigned(uint64_t(val) >> 32));
  return idx(low | (high << 32));
}
DEV float fp(bf x) { return __uint_as_float(unsigned(x) << 16); }
DEV bf rn(float x) {
  unsigned y;
  asm("v_cvt_bf16_f32 %0, %1" : "=v"(y) : "v"(x));
  return bf(y);
}
DEV float roundbf(float x) { return fp(rn(x)); }
DEV unsigned pack8(float x, float y) {
  return __builtin_hcu_cvt_pk_fp8_f32(x, y, 0, false);
}
DEV float clip(float x) { return fminf(448.f, fmaxf(-448.f, x)); }
DEV int lane() { return threadIdx.x & 63; }
template <int C, int Mask = 15>
DEV float dpp(float v) {
  unsigned x = __float_as_uint(v);
  return __uint_as_float(__builtin_amdgcn_update_dpp(x, x, C, Mask, 15, true));
}
template <int Bit>
DEV float exchange(float v) {
  if constexpr (Bit == 1) return dpp<177>(v);
  if constexpr (Bit == 2) return dpp<78>(v);
  if constexpr (Bit == 4) return dpp<27>(dpp<321>(v));
  if constexpr (Bit == 8) return dpp<320>(dpp<321>(v));
  return __shfl_xor(v, Bit);
}
DEV float maximum(float x) {
  x = fmaxf(x, dpp<280>(x));
  x = fmaxf(x, dpp<276>(x));
  x = fmaxf(x, dpp<274>(x));
  x = fmaxf(x, dpp<273>(x));
  x = fmaxf(x, dpp<322, 10>(x));
  x = fmaxf(x, dpp<323>(x));
  return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(x), 63));
}
// Keep the exact reduction tree of the 64-lane Triton layout, including
// the order of the final partial sums. Adjacent columns live in registers.
template <int D, int Bit>
DEV float sum_step(float x) {
  if constexpr (Bit >= D / 64 && Bit < D) x += exchange<Bit / (D / 64)>(x);
  return x;
}
template <int D>
DEV float norm_inv(const float (&v)[D / 64], float eps) {
  constexpr int V = D / 64;
  float partial[V];
  UNROLL for (int j = 0; j < V; ++j) {
    float x = v[j] * v[j];
    x = sum_step<D, 8>(x);
    x = sum_step<D, 4>(x);
    x = sum_step<D, 2>(x);
    x = sum_step<D, 1>(x);
    partial[j] = x;
  }
  UNROLL for (int k = V / 2; k; k >>= 1) UNROLL for (int j = 0; j < k; ++j)
      partial[j] += partial[j + k];
  float s = sum_step<D, 16>(partial[0]);
  s = sum_step<D, 32>(s);
  s = sum_step<D, 256>(s);
  s = sum_step<D, 128>(s);
  s = sum_step<D, 64>(s);
  return __builtin_amdgcn_rsqf(fmaf(s, 1.f / D, eps));
}
template <int D, int Bit>
DEV void rotate(float (&v)[D / 64]) {
  if constexpr (Bit < D) {
    constexpr int V = D / 64;
    UNROLL for (int i = 0; i < V; i++) {
      if constexpr (Bit < V) {
        if (!(i & Bit)) {
          float a = v[i], b = v[i + Bit];
          v[i] = a + b;
          v[i + Bit] = a - b;
        }
      } else {
        float y = exchange<Bit / V>(v[i]);
        v[i] = (lane() & (Bit / V)) ? y - v[i] : y + v[i];
      }
    }
    rotate<D, Bit * 2>(v);
  }
}
template <int D, bool Q>
DEV void quant(float (&v)[D / 64], byte* output, float* scale, const Params& p,
               int row) {
  constexpr int V = D / 64;
  float vote = 0;
  if constexpr (Q)
    vote = p.flags & WEIGHT32
               ? static_cast<const float*>(p.weights)[row] * p.score
               : roundbf(fp(static_cast<const bf*>(p.weights)[row]) * p.score);
  // Keep the weight load ahead of the Hadamard exchange chain.
  if constexpr (Q) asm volatile("" : "+v"(vote));
  rotate<D, 1>(v);
  float hi = 1e-4f;
  bool nan = false;
  UNROLL for (int i = 0; i < V; i++) {
    v[i] = roundbf(v[i] * float(1. / __builtin_sqrt(double(D))));
    hi = fmaxf(hi, fabsf(v[i]));
    nan |= isnan(v[i]);
  }
  hi = maximum(hi);
  if (__any(nan)) hi = __uint_as_float(0x7fc00000u);
  // Only Q has a power-of-two scale. Keep correctly rounded division for K.
  float s;
  if constexpr (Q) {
    s = __builtin_amdgcn_exp2f(
        ceilf(__builtin_amdgcn_logf(hi * (1.f / 448.f))));

    if (!lane()) *scale = vote * s;
  } else {
    s = hi / 448.f;
    if (!lane()) *scale = s;
  }
  UNROLL for (int i = 0; i < V; i++) {
    float t = v[i] * (Q ? __builtin_amdgcn_rcpf(s) : 1.f / s);
    v[i] = isnan(t) ? __uint_as_float(0x7fc00000u) : clip(t);
  }
  Vec<bf, V / 2> packed;
  UNROLL for (int j = 0; j < V; j += 2) packed[j / 2] = pack8(v[j], v[j + 1]);
  *reinterpret_cast<Vec<bf, V / 2>*>(output + lane() * V) = packed;
}
template <int D>
DEV void query(const Params& p, int row) {
  constexpr int V = D / 64;
  auto src =
      *reinterpret_cast<const Vec<bf, V>*>(p.query + idx(row) * D + lane() * V);
  float x[V];
  UNROLL for (int j = 0; j < V; ++j) x[j] = fp(src[j]);
  quant<D, true>(x, p.output + idx(row) * D, p.votes + row, p, row);
}
struct Token {
  int q, b, offset;
  idx slot, pos, loc;
  DEV Token(const Params& p, int n)
      : q(n),
        b(n / p.chain),
        offset(n % p.chain),
        slot(at(p.slots, b, p.flags & SLOT64)),
        pos(at(p.prefix, b, p.flags & POS64) + offset),
        loc(at(p.loc, n, p.flags & LOC64)) {}
  DEV bool valid() const { return slot > 0 && loc > 0; }
  DEV int ring_row(int back) const {
    // For n >= 0, high64(n * ceil(2^65 / 3)) >> 1 is floor(n / 3).
    auto n = static_cast<unsigned long long>(pos);
    int cur = int(n - 3 * (__umul64hi(n, 0xaaaaaaaaaaaaaaabULL) >> 1));
    return cur < back ? cur + 3 - back : cur - back;
  }
  DEV const bf* source(const Branch& a, int back) const {
    return back <= offset ? a.x + idx(q - back) * a.xs
                          : a.ring + slot * a.rs + ring_row(back) * a.rr;
  }
};
template <int V>
DEV void copy_vec(bf* to, const bf* from) {
  *reinterpret_cast<Vec<bf, V>*>(to) =
      *reinterpret_cast<const Vec<bf, V>*>(from);
}
template <int D>
DEV void copy_row(const Branch& a, const Token& t, bf* dst) {
  constexpr int V = D / 64;
  Vec<bf, V> v[4];
  UNROLL for (int j = 0; j < 4; j++) v[j] =
      *reinterpret_cast<const Vec<bf, V>*>(a.x + idx(t.q) * a.xs + j * D +
                                           lane() * V);
  UNROLL for (int j = 0; j < 4; j++) *
      reinterpret_cast<Vec<bf, V>*>(dst + j * D + lane() * V) = v[j];
}
template <int D>
DEV void advance(const Params& p, const Branch& a, const Token& t) {
  int cur = t.pos % 3;
  bf* ring = a.ring + t.slot * a.rs;
  copy_row<D>(a, t, ring + cur * a.rr);
  if (p.mask && p.mask[t.b]) {
    idx id = at(p.track, t.b, p.flags & TRACK64);
    if (id > 0) {
      constexpr int V = D / 64;
      UNROLL for (int r = 0; r < 3; r++)
          UNROLL for (int part = 0; part < 4; part++) {
        int c = part * D + lane() * V;
        copy_vec<V>(a.ring + id * a.rs + r * a.rr + c, ring + r * a.rr + c);
      }
    }
  }
}
template <int D>
DEV void normalize(float (&x)[D / 64], const Branch& a) {
  constexpr int V = D / 64;
  float inv = norm_inv<D>(x, a.eps);
  UNROLL for (int j = 0; j < V; ++j) x[j] =
      (x[j] * inv) * a.weight[lane() * V + j];
}
DEV float exp_score(float delta) {
  float x = delta * 0x1.715476p+0f;
  int shift = x < -126.f ? 64 : 0;
  return __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f(x + float(shift)),
                                 -shift);
}
template <int D, int N, int V = D / 64>
DEV void pool(float (&x)[V], const Branch& a, const Token& t) {
  int column = V == 1 ? int(threadIdx.x) : lane() * V;
  Vec<bf, V> val[N], logit[N];
  float score[N][V];
  UNROLL for (int k = 0; k < N; k++) {
    constexpr int base = 4 - N;
    int c = ((base + k) / 2) * D + column;
    auto src = t.source(a, N - 1 - k);
    val[k] = *reinterpret_cast<const Vec<bf, V>*>(src + c);
    logit[k] = *reinterpret_cast<const Vec<bf, V>*>(src + c + 2 * D);
    UNROLL for (int j = 0; j < V; j++) score[k][j] =
        fp(logit[k][j]) + a.ape[(base + k) * D + column + j];
  }
  UNROLL for (int j = 0; j < V; j++) {
    float m = fmaxf(score[0][j], score[1][j]);
    if constexpr (N == 4) m = fmaxf(m, fmaxf(score[2][j], score[3][j]));
    float e = exp_score(score[0][j] - m), den = e, num = e * fp(val[0][j]);
    UNROLL for (int k = 1; k < N; k++) {
      e = exp_score(score[k][j] - m);
      den += e;
      num += e * fp(val[k][j]);
    }
    x[j] = roundbf(num / den);
  }
}
template <int D>
DEV void index_block(const Params& p, const Token& t) {
  const Branch& a = p.index;
  if (a.stash) copy_row<D>(a, t, a.stash + t.q * a.ss);
  if (!t.valid()) return;
  if (t.pos & 1) {
    float x[D / 64];
    if (t.pos >= 3)
      pool<D, 4>(x, a, t);
    else
      pool<D, 2>(x, a, t);
    normalize<D>(x, a);
    {
      UNROLL for (int j = 0; j < D / 64; j++) x[j] = roundbf(x[j]);
      idx k = t.loc / 2, offset = k % p.page;
      byte* page = p.pages + (k / p.page) * p.page * (D + 4);
      quant<D, false>(x, page + offset * D,
                      reinterpret_cast<float*>(page + p.page * D) + offset, p,
                      0);
    }
  }
  if (p.flags & ADVANCE) advance<D>(p, a, t);
}
template <int D>
DEV void padding(const Params& p) {
  if (p.chain == 1) {
    bool opened = false;
    for (int i = 0; i < p.count; ++i)
      opened |= at(p.slots, i, p.flags & SLOT64) <= 0 ||
                at(p.loc, i, p.flags & LOC64) <= 0 ||
                !(at(p.prefix, i, p.flags & POS64) & 1);
    if (!opened) return;
  }
  UNROLL for (int i = lane(); i < D; i += 64) p.pages[i] = 0;
  if (!lane()) *reinterpret_cast<float*>(p.pages + p.page * D) = 1e-4f / 448.f;
}
DEV float wave_sum(float x) {
  x += dpp<280>(x);
  x += dpp<276>(x);
  x += dpp<274>(x);
  x += dpp<273>(x);
  x += dpp<322, 10>(x);
  x += dpp<323>(x);
  return x;
}
template <int W>
DEV float merge(float x) {
  if constexpr (W >= 8) x += exchange<4>(x);
  if constexpr (W >= 4) x += exchange<2>(x);
  if constexpr (W >= 2) x += exchange<1>(x);
  return x;
}
DEV void single(void* buffer, idx address, float x, bool fp8, bool rounded,
                float mult) {
  if (fp8) {
    float value = clip((rounded ? roundbf(x) : x) * mult);
    static_cast<byte*>(buffer)[address] = pack8(value, value);
  } else
    static_cast<bf*>(buffer)[address] = rn(x);
}
template <int D>
DEV void main_block(const Params& p, const Token& t) {
  constexpr int W = D / 64;
  __shared__ float sums[4][W];
  const Branch& a = p.main;
  int col = threadIdx.x;
  auto cur = a.x + t.q * a.xs;
  bf parts[4];
  UNROLL for (int j = 0; j < 4; j++) { parts[j] = cur[j * D + col]; }
  if (a.stash)
    UNROLL for (int j = 0; j < 4; j++) a.stash[t.q * a.ss + j * D + col] =
        parts[j];
  float v[4] = {};
  bool valid = t.valid(), close = valid && (t.pos & 1);
  int end = t.pos == 0 ? 0 : 2 - (t.pos & 1);
  if (valid) {
    UNROLL for (int j = 0; j < 3; j++) {
      int back = end - j;
      if (back >= 0) v[j] = fp(back ? t.source(a, back)[D + col] : parts[1]);
    }
    if (close) {
      float key[1];
      if (t.pos >= 3)
        pool<D, 4, 1>(key, a, t);
      else
        pool<D, 2, 1>(key, a, t);
      v[3] = key[0];
    }
  }
  // Only lane 63 has the complete DPP sum. Combine four vectors at one barrier.
  UNROLL for (int j = 0; j < 4; j++) {
    float sum = wave_sum(v[j] * v[j]);
    if (lane() == 63) sums[j][col / 64] = sum;
  }
  __syncthreads();
  float w = a.weight[col];
  float partial[4];
  UNROLL for (int j = 0; j < 4; j++) partial[j] = sums[j][col % W];
  UNROLL for (int j = 0; j < 4; j++) {
    float sum = merge<W>(partial[j]);
    float x = (v[j] * __builtin_amdgcn_rsqf(fmaf(sum, 1.f / D, a.eps))) * w;
    if (j < 3)
      single(p.raw, t.q * p.rawq + j * p.raww + col,
             valid && j <= end ? x : 0.f, p.flags & RAW8, false, p.mult);
    else if (close)
      single(p.keys, (t.loc / 2) * p.ks + col, x, p.flags & KEY8,
             p.flags & ROUND, p.mult);
  }
  if (valid && (p.flags & ADVANCE)) {
    int cur_ring = t.pos % 3;
    bf* ring = a.ring + t.slot * a.rs;
    UNROLL for (int j = 0; j < 4; j++) ring[cur_ring * a.rr + j * D + col] =
        parts[j];
    if (p.mask && p.mask[t.b]) {
      idx dest = at(p.track, t.b, p.flags & TRACK64);
      if (dest > 0) {
        UNROLL for (int r = 0; r < 3; r++) UNROLL for (int j = 0; j < 4; j++)
            a.ring[dest * a.rs + r * a.rr + j * D + col] =
            r == cur_ring ? parts[j] : ring[r * a.rr + j * D + col];
      }
    }
  }
}
template <int D, int I, int W>
__global__ __launch_bounds__(W * 64) void chain(Params p) {
  p.chain = CSA_CHAIN_LEN;
  p.page = CSA_PAGE_SIZE;
  p.flags = CSA_STATIC_FLAGS;
  // Issue the longest paths first. No inter-block dependencies.
  int task = blockIdx.x, n = p.count;
  if (task < n) {
    main_block<D>(p, Token(p, task));
    return;
  }

  if (task < 2 * n) {
    if (threadIdx.x < 64) {
      index_block<I>(p, Token(p, task - n));
    }
    // Wave 1 in the first index block owns the reserved zero row.
    else if (task == n && threadIdx.x < 128)
      padding<I>(p);
    return;
  }
  int row = (task - 2 * n) * W + threadIdx.x / 64;
  if (row < p.rows) query<I>(p, row);
}
extern "C" int launch_csa_chain(const Params* h, hipStream_t stream) {
  if (h->chain != CSA_CHAIN_LEN) return -2;
  if (h->page != CSA_PAGE_SIZE) return -3;
  if (h->flags != CSA_STATIC_FLAGS) return -4;
  constexpr int W = CSA_DIM / 64;
  int blocks = 2 * h->count + (h->rows + W - 1) / W;
  hipLaunchKernelGGL((chain<CSA_DIM, CSA_INDEX_DIM, W>), dim3(blocks),
                     dim3(W * 64), 0, stream, *h);
  return int(hipGetLastError());
}
