// SPDX-License-Identifier: Apache-2.0
// Ported from GLM-XT xt-operators-current/operators/verify_topk_finish.hip
// Source SHA256: e64dfcb4352b8e62acaba0d4ad0b61c1821c4d7f345bf2ccaae5eb3224c933d0
// Intentionally included once per score-width namespace.
__device__ __forceinline__ uint32_t ordered(float x) {
    if (!__builtin_isfinite(x)) return 0;
    uint32_t u = __float_as_uint(x == 0.f ? 0.f : x);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

struct Scratch {
    unsigned hist[256];
    unsigned threshold, remaining, emitted, equal_seen, keep_all;
    unsigned wave_counts[16];
    uint64_t pool[1024];
};

template<int Threads>
__device__ __noinline__ void exact_pool(const float* scores,int n,Scratch& s) {
    const int tid=threadIdx.x, lane=tid%64, wave=tid/64;
    if (!tid) {s.threshold=0;s.remaining=1024;s.emitted=0;s.equal_seen=0;s.keep_all=0;}
    for (int i=tid;i<1024;i+=Threads) s.pool[i]=0;
    __syncthreads();
    uint32_t mask=0;
    for (int shift=24;shift>=0;shift-=8) {
        for (int bin=tid;bin<256;bin+=Threads) s.hist[bin]=0;
        __syncthreads();
        const uint32_t prefix=s.threshold;
#if XT_FAST_EXACT
        for (int base=0;base<n;base+=Threads) {
            const int pos=base+tid;
            const uint32_t k=pos<n ? ordered(scores[pos]) : 0;
            const bool eligible=k && (k&mask)==prefix;
            const unsigned bin=(k>>shift)&255;
            const unsigned long long votes=__ballot(eligible);
            if (votes) {
                const unsigned first=__ffsll(votes)-1;
                const unsigned first_bin=__shfl(bin,first,64);
                if (__ballot(eligible && bin!=first_bin)==0) {
                    if (lane==first) atomicAdd(s.hist+bin,static_cast<unsigned>(__popcll(votes)));
                } else if (eligible) atomicAdd(s.hist+bin,1u);
            }
        }
#else
        for (int pos=tid;pos<n;pos+=Threads) {
            uint32_t k=ordered(scores[pos]);
            if (k && (k&mask)==prefix) atomicAdd(s.hist+((k>>shift)&255),1u);
        }
#endif
        __syncthreads();
#if XT_FAST_EXACT
        if (wave==0) {
            const int high=255-4*lane;
            const unsigned need=s.remaining;
            unsigned group=0;
            for(int j=0;j<4;++j) group+=s.hist[high-j];
            unsigned inclusive=group;
            for(int delta=1;delta<64;delta*=2) {
                const unsigned prev=__shfl_up(inclusive,delta,64);
                if(lane>=delta) inclusive+=prev;
            }
            if(lane==63 && inclusive<need) s.keep_all=1;
            if(inclusive-group<need && need<=inclusive) {
                unsigned left=need-(inclusive-group);
                for(int j=0;j<4;++j) {
                    const unsigned count=s.hist[high-j];
                    if(left<=count) {
                        s.threshold=prefix|(uint32_t(high-j)<<shift);
                        s.remaining=left;
                        break;
                    }
                    left-=count;
                }
            }
        }
#else
        if (!tid) {
            bool found=false;
            for(int bin=255;bin>=0;--bin) {
                if(s.remaining<=s.hist[bin]) {
                    s.threshold |= uint32_t(bin)<<shift;
                    found=true;
                    break;
                }
                s.remaining-=s.hist[bin];
            }
            if (!found) s.keep_all=1;
        }
#endif
        __syncthreads();
        if (s.keep_all) break;
        mask |= uint32_t(255)<<shift;
    }
    // The remaining equals are accepted in ascending original logical position.
    for (int start=0;start<n;start+=Threads) {
        int pos=start+tid;
        uint32_t k=pos<n ? ordered(scores[pos]) : 0;
        bool equal=k && k==s.threshold;
        unsigned long long votes=__ballot(equal);
        if (!lane) s.wave_counts[wave]=__popcll(votes);
        __syncthreads();
        unsigned offset=s.equal_seen;
        for (int w=0;w<wave;++w) offset+=s.wave_counts[w];
        unsigned low=__builtin_amdgcn_mbcnt_lo(uint32_t(votes),0);
        unsigned before=__builtin_amdgcn_mbcnt_hi(uint32_t(votes>>32),low);
        bool take=(k>s.threshold)||(equal && offset+before<s.remaining);
        if (take) {
            unsigned dest=atomicAdd(&s.emitted,1u);
            if (dest<1024) s.pool[dest]=(uint64_t(k)<<32)|~uint32_t(pos);
        }
        __syncthreads();
        if (!tid) {
            for(int w=0;w<Threads/64;++w) s.equal_seen+=s.wave_counts[w];
        }
        __syncthreads();
#if XT_FAST_EXACT
        if(s.emitted>=1024) break;
#endif
    }
}

template<int T,int Slots>
__device__ void sort_pool(const uint64_t* pool,int valid,int* out,void* storage) {
    constexpr int items=Slots/T;
    uint64_t v[items];
    #pragma unroll
    for(int j=0;j<items;++j) {
        int pos=threadIdx.x+j*T;
        v[j]=pos<valid ? pool[pos] : 0;
    }
    __syncthreads();
    #if XT_SORT_KIND >= 2
    constexpr auto algorithm=XT_SORT_KIND==2 ? rocprim::block_sort_algorithm::bitonic_sort
                                             : rocprim::block_sort_algorithm::merge_sort;
    using Sort=rocprim::block_sort<uint64_t,T,items,rocprim::empty_type,algorithm>;
    Sort().sort(v,*static_cast<typename Sort::storage_type*>(storage),rocprim::greater<uint64_t>());
    #pragma unroll
    for(int j=0;j<items;++j) {
        int pos=threadIdx.x*items+j;
        if(pos<1024) out[pos]=int(~uint32_t(v[j]));
    }
    #else
    using Sort=rocprim::block_radix_sort<uint64_t,T,items>;
    #pragma unroll
    for(int j=0;j<items;++j) v[j]=((v[j]>>32)<<17)|(v[j]&0x1ffffu);
    Sort().sort_desc_to_striped(v,*static_cast<typename Sort::storage_type*>(storage),0,49);
    #pragma unroll
    for(int j=0;j<1024/T;++j) out[threadIdx.x+j*T]=v[j] ? int((~v[j])&0x1ffffu) : -1;
    #endif
}

#if XT_SCORE_WIDTH==51264 || XT_SCORE_WIDTH==66048 || (XT_SCORE_WIDTH==65600 && defined(XT_TOPK_MLA_EPILOGUE))
#include "hist_rank.h"
#endif
#if XT_SCORE_WIDTH==51264 || XT_SCORE_WIDTH==66048

#endif

template<int T>
__device__ __noinline__ bool emit_uniform_scores(const float* scores,int n,int* out,Scratch& work) {
    const int tid=threadIdx.x,lane=tid%64,wave=tid/64;
    const uint32_t expected=ordered(scores[0]);
    if(!expected) return false;
    uint32_t k=tid<n ? ordered(scores[tid]) : 0;
    if(__syncthreads_or(k && k!=expected)) return false;
    bool mismatch=false;
    for(int pos=tid+T;pos<n;pos+=T) {
        k=ordered(scores[pos]);
        mismatch|=k && k!=expected;
    }
    if(__syncthreads_or(mismatch)) return false;
    if(!tid) work.emitted=0;
    __syncthreads();
    // All finite keys tie, so emit their earliest logical positions first.
    for(int base=0;base<n;base+=T) {
        const int pos=base+tid;
        const bool take=pos<n && __builtin_isfinite(scores[pos]);
        const auto votes=__ballot(take);
        if(!lane) work.wave_counts[wave]=__popcll(votes);
        __syncthreads();
        unsigned offset=work.emitted;
        for(int w=0;w<wave;++w) offset+=work.wave_counts[w];
        unsigned before=__builtin_amdgcn_mbcnt_lo(uint32_t(votes),0);
        before=__builtin_amdgcn_mbcnt_hi(uint32_t(votes>>32),before);
        if(take && offset+before<1024) out[offset+before]=pos;
        __syncthreads();
        if(!tid) for(int w=0;w<T/64;++w) work.emitted+=work.wave_counts[w];
        __syncthreads();
        if(work.emitted>=1024) break;
    }
#if XT_SCORE_WIDTH==51264 || XT_SCORE_WIDTH==66048
    // A uniform-sample hint does not guarantee even 1024 finite keys.
    const unsigned used=work.emitted;
    for(unsigned i=used+tid;i<1024;i+=T) out[i]=-1;
#endif
    return true;
}

template<int T>
__device__ __noinline__ int recover_small_pool(const float* scores,int n,uint64_t* pool,
                                               unsigned& cutoff,unsigned& count) {
    // A secondary sample supplies a more permissive threshold on underfilled rows.
    // The full scan validates the resulting count before any sorted IDs are accepted.
    using Sort=rocprim::block_sort<uint32_t,T,1,rocprim::empty_type,rocprim::block_sort_algorithm::merge_sort>;
    static_assert(sizeof(typename Sort::storage_type)<=4096*sizeof(uint64_t));
    const int tid=threadIdx.x,lane=tid%64;
    uint32_t key=ordered(scores[tid*n/T]);
    uint32_t sample[1]={key};
    Sort().sort(sample,*reinterpret_cast<typename Sort::storage_type*>(pool),rocprim::greater<uint32_t>());
    const int rank=min(T-1,max(0,(T*2304+n-1)/n-1));
    if(tid==rank) cutoff=sample[0];
    if(tid==0) count=0;
    __syncthreads();
    const uint32_t threshold=cutoff;
    for(int base=0;base<n;base+=T) {
        const int i=base+tid;
        const uint32_t v=i<n ? ordered(scores[i]) : 0;
        const bool take=v && v>=threshold;
        const auto mask=__ballot(take);
        if(mask) {
            unsigned start=0;
            if(!lane) start=atomicAdd(&count,static_cast<unsigned>(__popcll(mask)));
            start=__shfl(start,0,64);
            unsigned before=__builtin_amdgcn_mbcnt_lo(uint32_t(mask),0);
            before=__builtin_amdgcn_mbcnt_hi(uint32_t(mask>>32),before);
            if(take && start+before<4096) pool[start+before]=(uint64_t(v)<<32)|~uint32_t(i);
        }
    }
    __syncthreads();
    return count;
}

// The best 1024 entries in the saved prefix are a lower bound on the full
// row's 1024th (score, inverse ID). At most valid-4096 keys were discarded.
// Rescanning the row at this bound therefore fits in 4096 slots for valid<=7168.
template<int T>
__device__ __noinline__ int recover_bounded_overflow(const float* scores,int n,
        const uint64_t* saved,uint64_t* pool,void* sort_storage,uint64_t& cutoff,unsigned& count) {
    using Sort=rocprim::block_sort<uint64_t,T,4096/T,rocprim::empty_type,rocprim::block_sort_algorithm::merge_sort>;
    constexpr int Items=4096/T;
    uint64_t keys[Items];
    #pragma unroll
    for(int j=0;j<Items;++j) keys[j]=saved[threadIdx.x+j*T];
    Sort().sort(keys,*static_cast<typename Sort::storage_type*>(sort_storage),rocprim::greater<uint64_t>());
    if(threadIdx.x==1023/Items) cutoff=keys[1023%Items];
    if(threadIdx.x==0) count=0;
    __syncthreads();
    const uint64_t lower=cutoff;
    const unsigned lane=threadIdx.x%64;
    for(int base=0;base<n;base+=4*T) {
        const int first=base+4*threadIdx.x;
        uint64_t values[4];
        unsigned bits=0;
        // The physical row width is a multiple of four and n is clamped to it.
        const float4 v=first<n ? *reinterpret_cast<const float4*>(scores+first) : float4{};
        #pragma unroll
        for(int j=0;j<4;++j){
            uint32_t k=ordered(j==0?v.x:j==1?v.y:j==2?v.z:v.w);
            values[j]=(uint64_t(k)<<32)|~uint32_t(first+j);
            bits|=unsigned(first+j<n && k && values[j]>=lower)<<j;
        }
        const unsigned hits=__popc(bits);
        unsigned rank=0,total=0;
        #pragma unroll
        for(int bit=0;bit<3;++bit){
            const auto mask=__ballot((hits>>bit)&1u);
            unsigned before=__builtin_amdgcn_mbcnt_lo(uint32_t(mask),0);
            before=__builtin_amdgcn_mbcnt_hi(uint32_t(mask>>32),before);
            rank+=before<<bit;
            total+=__popcll(mask)<<bit;
        }
        if(total){
            unsigned start=0;
            if(!lane) start=atomicAdd(&count,total);
            unsigned slot=__shfl(start,0,64)+rank;
            #pragma unroll
            for(int j=0;j<4;++j) if(bits&(1u<<j)){
                if(slot<4096) pool[slot]=values[j];
                ++slot;
            }
        }
    }
    __syncthreads();
    return count;
}

// Recover an overflowing partition directly from the original scores. In the
// normal path only the contiguous candidate prefix of each partition is read.
__device__ __forceinline__ void refill_tile(const float* row,int n,int tile,int tiles,
                                            float pivot,uint64_t* dest) {
    const int lane=threadIdx.x%64, part=65536/tiles;
    unsigned count=0;
    for(int base=tile*part;base<min((tile+1)*part,n);base+=64) {
        int pos=base+lane;
        float x=pos<n ? row[pos] : -INFINITY;
        const bool keep=__builtin_isfinite(x) && x>=pivot;
        const auto votes=__ballot(keep);
        unsigned j=__builtin_amdgcn_mbcnt_lo(uint32_t(votes),0);
        j=__builtin_amdgcn_mbcnt_hi(uint32_t(votes>>32),j);
        if(keep) dest[count+j]=(uint64_t(ordered(x))<<32)|~uint32_t(pos);
        count+=__popcll(votes);
    }
    int pos=65536+tile+lane*tiles;
    float x=pos<n ? row[pos] : -INFINITY;
    bool keep=__builtin_isfinite(x) && x>=pivot;
    auto votes=__ballot(keep);
    unsigned j=__builtin_amdgcn_mbcnt_lo(uint32_t(votes),0);
    j=__builtin_amdgcn_mbcnt_hi(uint32_t(votes>>32),j);
    if(keep) dest[count+j]=(uint64_t(ordered(x))<<32)|~uint32_t(pos);
}

template<int T,bool Compact=false,bool RowPool=false>
#ifdef XT_TOPK_MLA_EPILOGUE
__device__ __forceinline__ void finish_dense_candidates(
#else
__global__ void dense_rows(
#endif
const float* scores,const int* lengths,const uint64_t* keys,const int* counts,
                           int* out,int tiles,int stride,const float* pivots=nullptr) {
    #if XT_SORT_KIND >= 2
    constexpr auto algorithm=XT_SORT_KIND==2 ? rocprim::block_sort_algorithm::bitonic_sort
                                             : rocprim::block_sort_algorithm::merge_sort;
    using S4=rocprim::block_sort<uint64_t,T,4096/T,rocprim::empty_type,algorithm>;
    using S2=rocprim::block_sort<uint64_t,T,2048/T,rocprim::empty_type,algorithm>;
    #else
    using S4=rocprim::block_radix_sort<uint64_t,T,4096/T>;
    using S2=rocprim::block_radix_sort<uint64_t,T,2048/T>;
    #endif
    __shared__ union {uint64_t dense[4096];Scratch exact;typename S4::storage_type s4;
                      typename S2::storage_type s2;} shared;
    __shared__ int offsets[129];
    const int row=blockIdx.x,tid=threadIdx.x,n=max(0,min(XT_SCORE_WIDTH == 66048 ? 65536 : XT_SCORE_WIDTH,lengths[row]));
    // The fused caller gives one block-local row to the shared ranking implementation.
    #ifdef XT_TOPK_LOCAL_RANK
    int* row_out=out;
    #else
    int* row_out=out+row*1024;
    #endif
    // Prefixes cover at most two waves. Each warp copies complete candidate runs.
    if(!RowPool && tid<64) {
        int first=tid<tiles ? counts[row*tiles+tid] : 0;
        int second=tid+64<tiles ? counts[row*tiles+tid+64] : 0;
        #pragma unroll
        for(int step=1;step<64;step*=2) {
            int a=__shfl_up(first,step,64),b=__shfl_up(second,step,64);
            if(tid>=step){first+=a;second+=b;}
        }
        const int first_total=__shfl(first,63,64);
        if(tid==0) offsets[0]=0;
        if(tid<tiles) offsets[tid+1]=first;
        if(tid+64<tiles) offsets[tid+65]=first_total+second;
    }
    if constexpr(!RowPool) __syncthreads();
    const int valid=RowPool ? counts[row] : offsets[tiles];
#if XT_FAST_EXACT >= 2
#if XT_SCORE_WIDTH == 51264
    if constexpr(RowPool && T==1024) {
        // 4097 is also the uniform-sample sentinel and may have no saved keys.
        if(valid>4097 && valid<=7168) {
            __shared__ uint64_t boundary;
            __shared__ unsigned kept;
            int count=recover_bounded_overflow<T>(scores+row*XT_SCORE_WIDTH,n,
                keys+int64_t(row)*4096,shared.dense,&shared.s4,boundary,kept);
            if(count>=1024 && count<=4096) {
                if(count<=2048) sort_pool<T,2048>(shared.dense,count,row_out,&shared);
                else sort_pool<T,4096>(shared.dense,count,row_out,&shared);
                return;
            }
        }
    }
#endif
    if(valid>4096 && emit_uniform_scores<T>(scores+row*XT_SCORE_WIDTH,n,row_out,shared.exact)) return;
#endif
#if XT_FAST_EXACT
    if(n<=2048) {
        for(int i=tid;i<n;i+=T) {
            const uint32_t k=ordered(scores[row*XT_SCORE_WIDTH+i]);
            shared.dense[i]=k ? (uint64_t(k)<<32)|~uint32_t(i) : 0;
        }
        __syncthreads();
        sort_pool<T,2048>(shared.dense,n,row_out,&shared);
        return;
    }
#endif
    if(valid>=1024 && valid<=4096) {
        if constexpr(RowPool) {
            const uint64_t* pool=keys+int64_t(row)*4096;
#if XT_SCORE_WIDTH==51264 || XT_SCORE_WIDTH==66048 || (XT_SCORE_WIDTH==65600 && defined(XT_TOPK_MLA_EPILOGUE))
            if constexpr(T==1024) {
                const bool complete=valid<=2048
                    ? histogram_rank<T,2048,512>(pool,valid,row_out,shared.dense)
                    : histogram_rank<T,4096,512>(pool,valid,row_out,shared.dense);
                if(complete) return;
            }
#endif
            if(valid<=2048) sort_pool<T,2048>(pool,valid,row_out,&shared);
            else sort_pool<T,4096>(pool,valid,row_out,&shared);
            return;
        }
        for(int i=tid/64;i<tiles;i+=T/64) {
            int begin=offsets[i],size=offsets[i+1]-begin;
            if constexpr(Compact) {
                if(size>stride) {
                    refill_tile(scores+row*XT_SCORE_WIDTH,n,i,tiles,pivots[row],shared.dense+begin);
                    continue;
                }
            }
            for(int j=tid%64;j<size;j+=64) shared.dense[begin+j]=keys[(row*tiles+i)*stride+j];
        }
        __syncthreads();
        if(valid<=2048) sort_pool<T,2048>(shared.dense,valid,row_out,&shared);
        else sort_pool<T,4096>(shared.dense,valid,row_out,&shared);
    } else {
#if XT_FAST_EXACT >= 3
        if(valid<1024 && n>2048) {
            __shared__ unsigned cutoff,recovered;
            const int count=recover_small_pool<T>(scores+row*XT_SCORE_WIDTH,n,shared.dense,cutoff,recovered);
            if(count>=1024 && count<=4096) {
                if(count<=2048) sort_pool<T,2048>(shared.dense,count,row_out,&shared);
                else sort_pool<T,4096>(shared.dense,count,row_out,&shared);
                return;
            }
        }
#endif
        exact_pool<T>(scores+row*XT_SCORE_WIDTH,n,shared.exact);
        sort_pool<T,2048>(shared.exact.pool,1024,row_out,&shared);
    }
}
