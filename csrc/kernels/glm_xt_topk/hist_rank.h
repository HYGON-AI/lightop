// SPDX-License-Identifier: Apache-2.0
// Ported from GLM-XT xt-operators-current/operators/verify_topk_hist_rank.hpp
// Source SHA256: ae6fe1bf79d9580d8aed39268e2689a3fea6bca782bc59b725f1ab264871db12
// Intentionally included once per score-width namespace.
// All candidate keys are unique; score ties are ordered by the inverted logical ID.
template<int T,int Slots,int Bins>
__device__ __noinline__ bool histogram_rank(const uint64_t* pool,int valid,int* out,uint64_t* grouped) {
    static_assert(Bins%64==0 && Bins<=T);
    constexpr int Items=Slots/T;
    constexpr int IdBits=XT_SCORE_WIDTH == 65600 ? 17 : 16;
    constexpr uint32_t IdMask=(1u << IdBits)-1;
    const int tid=threadIdx.x,lane=tid%64;
    __shared__ unsigned bins[Bins],ends[Bins],totals[Bins/64],lo,hi,cutoff;
    if(tid<Bins) bins[tid]=0;
    if(tid<64) {
        unsigned v=pool[(tid*valid)/64]>>32,small=v,large=v;
        #pragma unroll
        for(int step=32;step;step/=2){
            small=min(small,__shfl_xor(small,step,64)); large=max(large,__shfl_xor(large,step,64));
        }
        if(!tid){lo=small;hi=large;}
    }
    __syncthreads();
    const unsigned low=lo,high=hi;
    if(high==low) return false;
    auto value=[](unsigned k){return __uint_as_float(k&0x80000000u ? k^0x80000000u : ~k);};
    // Integer bins preserve ordering on either side of zero. When the
    // sample straddles zero, the ordered FP32 encodings have a large gap.
    const bool cross_zero=((low^high)>>31)!=0;
    const float minimum=value(low),span=value(high)-minimum;
    if(cross_zero && (!(span>0.f) || !__builtin_isfinite(span) || !__builtin_isfinite(float(Bins)/span))) return false;
    constexpr int logbins=__builtin_ctz(Bins);
    const int shift=max(0,32-__clz(high-low)-logbins);
    uint64_t keys[Items];unsigned where[Items],local[Items];
    #pragma unroll
    for(int i=0;i<Items;++i) {
        int pos=tid+i*T;
        keys[i]=pos<valid ? pool[pos] : 0;
        if(pos<valid) {
            const unsigned k=keys[i]>>32;
            unsigned bin;
            if(cross_zero) {
                float scaled=(value(k)-minimum)*(float(Bins)/span);
                bin=unsigned(fminf(float(Bins-1),fmaxf(0.f,scaled)));
            } else bin=min(Bins-1u,(max(low,k)-low)>>shift);
            where[i]=Bins-1-bin;
            local[i]=atomicAdd(bins+where[i],1u);
        }
    }
    __syncthreads();
    if(tid<Bins) {
        unsigned x=bins[tid];
#if XT_SCORE_WIDTH == 66048
        x += __builtin_amdgcn_mov_dpp(x, 0x111, 15, 15, true);
        x += __builtin_amdgcn_mov_dpp(x, 0x112, 15, 15, true);
        x += __builtin_amdgcn_mov_dpp(x, 0x114, 15, 15, true);
        x += __builtin_amdgcn_mov_dpp(x, 0x118, 15, 15, true);
        const unsigned p0=__shfl(x,15), p1=__shfl(x,31), p2=__shfl(x,47);
        x+=(lane>=16 ? p0 : 0)+(lane>=32 ? p1 : 0)+(lane>=48 ? p2 : 0);
#else
        #pragma unroll
        for(int d=1;d<64;d*=2){unsigned p=__shfl_up(x,d,64);if(lane>=d)x+=p;}
#endif
        ends[tid]=x;
        if(lane==63)totals[tid/64]=x;
    }
    __syncthreads();
    if(tid<Bins){
        unsigned x=ends[tid];
        for(int w=0;w<tid/64;++w)x+=totals[w];
        ends[tid]=x;
    }
    __syncthreads();
    // A long bin uses the original exact merge sort for the complete pool.
    if(__syncthreads_or(tid<Bins && bins[tid]>128 && ends[tid]-bins[tid]<1024)) return false;
    if(tid<Bins && ends[tid]>=1024 && ends[tid]-bins[tid]<1024) cutoff=ends[tid];
    #pragma unroll
    for(int i=0;i<Items;++i) if(tid+i*T<valid){
        unsigned bin=where[i],first=ends[bin]-bins[bin];
        if(first<1024) grouped[first+local[i]]=(keys[i]&(0xffffffff00000000ull|IdMask))|(uint64_t(bin)<<IdBits);
    }
    __syncthreads();
    // Full scores decide membership and order. The embedded bucket occupies
    // spare bits above the logical position. 128K verify requires 17 bits.
    for(int pos=tid;pos<cutoff;pos+=T){
        uint64_t key=grouped[pos];
        unsigned bin=uint32_t(key)>>IdBits,end=ends[bin],first=end-bins[bin],rank=first;
        for(unsigned j=first;j<end;++j) rank+=grouped[j]>key;
        if(rank<1024) out[rank]=int((~uint32_t(key))&IdMask);
    }
    return true;
}
