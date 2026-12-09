// SPDX-License-Identifier: Apache-2.0
// Ported from GLM-XT xt-operators-current/operators/verify_topk_sample.hpp
// Source SHA256: 1af085e89b656ffcd5a97a5c0222b153f3c2e81f89e179df87fbfcf225ce9edb
// Intentionally included once per score-width namespace.
// SPDX-License-Identifier: Apache-2.0

// One CTA estimates a score threshold. The existing gather/finish pair
// verifies cardinality and performs exact selection on underflow or overflow.
template<int Waves, int PerLane, int Bins, bool Private, bool Hints = true>
__global__ void xt_sample_histogram(const float *scores,const int *lengths,float *pivots,
                            int *counts,int width,int target) {
    const int row=blockIdx.x, tid=threadIdx.x, wave=tid/64, lane=tid%64;
    constexpr int Threads=Waves*64, Sample=Threads*PerLane;
#if XT_SCORE_WIDTH == 66048
    const int n=min(width == 66048 ? 65536 : width,max(0,lengths[row]));
#else
    const int n=min(width,max(0,lengths[row]));
#endif
    if(n<=(Hints?2048:0)) {
        if(tid==0) {pivots[row]=Hints?INFINITY:-INFINITY; counts[row]=0;}
        return;
    }
    __shared__ int bins[Private?Waves:1][Bins];
    __shared__ float lows[Waves],highs[Waves];
    __shared__ int valids[Waves];
    float values[PerLane],low=INFINITY,high=-INFINITY;
    int finite=0;
    for(int i=tid;i<(Private?Waves:1)*Bins;i+=Threads) bins[i/Bins][i%Bins]=0;
    #pragma unroll
    for(int j=0;j<PerLane;++j) {
        const int block=j*Waves+wave;
        const int at=block*n/(Sample/64)+lane;
        float x=at<n?scores[int64_t(row)*width+at]:-INFINITY;
        const bool ok=isfinite(x);
        values[j]=ok?x:-INFINITY;
        low=fminf(low,ok?x:INFINITY);high=fmaxf(high,values[j]);finite+=int(ok);
    }
    #pragma unroll
    for(int delta=32;delta;delta/=2) {
        low=fminf(low,__shfl_xor(low,delta));high=fmaxf(high,__shfl_xor(high,delta));
        finite+=__shfl_xor(finite,delta);
    }
    if(lane==0) {lows[wave]=low; highs[wave]=high; valids[wave]=finite;}
    __syncthreads();
    low=INFINITY; high=-INFINITY; finite=0;
    #pragma unroll
    for(int w=0;w<Waves;++w) {
        low=fminf(low,lows[w]);high=fmaxf(high,highs[w]);finite+=valids[w];
    }
    const float spread=high-low;
    if(!(spread>0) || !isfinite(spread)) {
        if(tid==0) {
            if constexpr (Hints) {
                const bool uniform=finite>0 && low==high;
                pivots[row]=uniform?INFINITY:(finite?high:-INFINITY);
                counts[row]=uniform?4097:0;
            } else {
                const int desired=min(Sample,(Sample*target+n-1)/n);
                pivots[row]=finite>=desired?high:-INFINITY;
                counts[row]=0;
            }
        }
        return;
    }
    const float scale=Bins/spread;
    #pragma unroll
    for(int j=0;j<PerLane;++j) {
        if(isfinite(values[j])) {
            float b=(values[j]-low)*scale;
            int bin=int(fminf(float(Bins-1),fmaxf(0.f,b)));
            atomicAdd(&bins[Private?wave:0][bin],1);
        }
    }
    __syncthreads();
    if(wave==0) {
        int prior=0;
        int desired=min(Sample,(Sample*target+n-1)/n);
        #pragma unroll
        for(int chunk=0;chunk<Bins/64;++chunk) {
            const int bin=Bins-1-chunk*64-lane;
            int num=0;
            #pragma unroll
            for(int w=0;w<(Private?Waves:1);++w) num+=bins[w][bin];
            int inc=num;
            #pragma unroll
            for(int shift=1;shift<64;shift*=2) {
                int up=__shfl_up(inc,shift);
                if(lane>=shift)inc+=up;
            }
            if(prior+inc>=desired && prior+inc-num<desired)
                pivots[row]=low+spread*(float(bin)/Bins);
            prior+=__shfl(inc,63);
        }
        if(lane==0) {if(finite<desired)pivots[row]=-INFINITY;counts[row]=0;}
    }
}
