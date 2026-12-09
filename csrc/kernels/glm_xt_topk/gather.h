// SPDX-License-Identifier: Apache-2.0
// Ported from GLM-XT xt-operators-current/operators/verify_topk_gather.hip
// Source SHA256: 27cd431dfa7cc3323bebf68e5490c1f73d546eefb9c9e45edb95cd87ef070a83
// Intentionally included once per score-width namespace.
// Bounded candidate pool shared by tiles of one query. One global reservation per wave.
template<int Waves,int MaxPool>
__global__ void gather_row_pool(const float* scores,const int* lengths,const float* pivots,
                                uint64_t* keys,int* counts) {
    constexpr int tiles=(XT_SCORE_WIDTH+1023)/1024;
    const int row=blockIdx.y;
    const int tile=blockIdx.x*Waves+threadIdx.x/64;
    if(tile>=tiles) return;
    const int lane=threadIdx.x%64;
    const int start=tile*1024;
    const int n=min(XT_SCORE_WIDTH,max(0,lengths[row]));
    if(start>=n) return;
    const float pivot=pivots[row];
    const float* src=scores+int64_t(row)*XT_SCORE_WIDTH;
    float4 values[4];
    unsigned take[4],ranks[4],total=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        const int pos=start+j*256+4*lane;
        float4 v=pos<n?*reinterpret_cast<const float4*>(src+pos):float4{};
        values[j]=v;
        unsigned bits=(pos<n && __builtin_isfinite(v.x) && v.x>=pivot);
        bits|=(pos+1<n && __builtin_isfinite(v.y) && v.y>=pivot)<<1;
        bits|=(pos+2<n && __builtin_isfinite(v.z) && v.z>=pivot)<<2;
        bits|=(pos+3<n && __builtin_isfinite(v.w) && v.w>=pivot)<<3;
        take[j]=bits;
        const int hits=__popc(bits);
        unsigned rank=total;
#if XT_POOL_SPARSE_RANK
        auto mask=__ballot(hits!=0);
        rank=__builtin_amdgcn_mbcnt_lo(uint32_t(mask),rank);
        rank=__builtin_amdgcn_mbcnt_hi(uint32_t(mask>>32),rank);
        total+=__popcll(mask);
        mask=__ballot(hits>=2);
        if(mask){
            rank=__builtin_amdgcn_mbcnt_lo(uint32_t(mask),rank);
            rank=__builtin_amdgcn_mbcnt_hi(uint32_t(mask>>32),rank);
            total+=__popcll(mask);
            #pragma unroll
            for(int level=3;level<=4;level++){
                auto upper=__ballot(hits>=level);
                rank=__builtin_amdgcn_mbcnt_lo(uint32_t(upper),rank);
                rank=__builtin_amdgcn_mbcnt_hi(uint32_t(upper>>32),rank);
                total+=__popcll(upper);
            }
        }
#else
        #pragma unroll
        for(int level=1;level<=4;level++){
            const auto mask=__ballot(hits>=level);
            rank=__builtin_amdgcn_mbcnt_lo(uint32_t(mask),rank);
            rank=__builtin_amdgcn_mbcnt_hi(uint32_t(mask>>32),rank);
            total+=__popcll(mask);
        }
#endif
        ranks[j]=rank;
    }
    if(!total) return;
    unsigned base=0;
    if(!lane) base=atomicAdd(counts+row,int(total));
    base=__shfl(base,0,64);
    if(base>=MaxPool) return;
    #pragma unroll
    for(int j=0;j<4;j++) {
        unsigned offset=base+ranks[j];
        const float4 v=values[j];
        #pragma unroll
        for(int i=0;i<4;i++){
            if(take[j]&(1u<<i)){
                const float x=i==0?v.x:i==1?v.y:i==2?v.z:v.w;
                const uint32_t u=__float_as_uint(x==0.f?0.f:x);
                const uint32_t key=u&0x80000000u?~u:u^0x80000000u;
                const int pos=start+256*j+lane*4+i;
                if(offset<MaxPool) keys[int64_t(row)*MaxPool+offset]=(uint64_t(key)<<32)|~uint32_t(pos);
                ++offset;
            }
        }
    }
}
#if XT_SCORE_WIDTH==51264 || XT_SCORE_WIDTH==66048
#include "lane_pool.h"
#include "sample.h"
int xt_sample_verify_scores(const float *scores, const int *lengths, float *pivots,
                                      int *counts, int rows, hipStream_t stream) {
    xt_sample_histogram<8,8,128,false><<<rows,512,0,stream>>>(scores,lengths,pivots,counts,XT_SCORE_WIDTH,1472);
    return hipGetLastError();
}
int xt_topk_sample_hints() {return 1;}
#elif XT_SCORE_WIDTH==65600
#include "sample.h"
int xt_sample_verify_128k(const float *scores, const int *lengths, float *pivots,
                                    int *counts, int rows, hipStream_t stream) {
    // The 128K finish ABI consumes only candidate counts, without sampler hints.
    if (rows <= 96) {
        xt_sample_histogram<8,8,128,false,false><<<rows,512,0,stream>>>(scores,lengths,pivots,counts,XT_SCORE_WIDTH,1472);
    } else {
        xt_sample_histogram<4,16,128,false,false><<<rows,256,0,stream>>>(scores,lengths,pivots,counts,XT_SCORE_WIDTH,1472);
    }
    return hipGetLastError();
}
#endif
#if XT_SCORE_WIDTH == 66048 || XT_SCORE_WIDTH == 51264 || XT_SCORE_WIDTH == 65600
#include "score_tile.h"
#endif
int gather_row_pool_rows(const float*s,const int*l,const float*p,uint64_t*k,int*c,
                                    int rows,int waves,hipStream_t stream){
#if XT_SCORE_WIDTH == 66048
    if (waves == 4) {
        xt_collect_score_tile<66048><<<dim3(16, rows), 256, 0, stream>>>(s, l, p, k, c);
        return hipGetLastError();
    }
#elif XT_SCORE_WIDTH == 65600
    if (waves == 4 && rows >= 24 && rows <= 192) {
        xt_collect_score_tile<65600><<<dim3(17, rows), 256, 0, stream>>>(s, l, p, k, c);
        return hipGetLastError();
    }
#elif XT_SCORE_WIDTH == 51264
    // At 100K, four verify requests provide 24 rows of work. Keep the short-row launch for smaller queues.
    if (waves == 4 && rows >= 24) {
        xt_collect_score_tile<51264><<<dim3(13, rows), 256, 0, stream>>>(s, l, p, k, c);
        return hipGetLastError();
    }
#endif
#if XT_SCORE_WIDTH==51264 || XT_SCORE_WIDTH==66048
    constexpr int tiles=(XT_SCORE_WIDTH+511)/512;
#define POOL(W) case W: hipLaunchKernelGGL((gather_lane_pool<W,4096>),dim3((tiles+W-1)/W,rows),dim3(W*64),0,stream,s,l,p,k,c);break;
#else
    constexpr int tiles=(XT_SCORE_WIDTH+1023)/1024;
#define POOL(W) case W: hipLaunchKernelGGL((gather_row_pool<W,4096>),dim3((tiles+W-1)/W,rows),dim3(W*64),0,stream,s,l,p,k,c);break;
#endif
    switch(waves){POOL(1) POOL(2) POOL(4) POOL(8) default:return hipErrorInvalidValue;}
#undef POOL
    return hipGetLastError();
}
