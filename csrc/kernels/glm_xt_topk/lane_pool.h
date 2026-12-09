// SPDX-License-Identifier: Apache-2.0
// Ported from GLM-XT xt-operators-current/operators/verify_topk_lane_pool.hpp
// Source SHA256: 11ad1891ada4269a9ac5d332ad614c2a902dee43b97f53e964247ddcdb3d9d48
// Intentionally included once per score-width namespace.
// Compact 512 score positions per wave. Each lane contributes eight predicates.
template<int Waves,int Capacity>
__global__ void gather_lane_pool(const float* scores,const int* lengths,const float* pivots,
                                 uint64_t* keys,int* counts) {
    constexpr int tile_size=512;
    const int row=blockIdx.y,lane=threadIdx.x%64;
    const int tile=blockIdx.x*Waves+threadIdx.x/64;
    const int start=tile*tile_size;
    const int n=min(XT_SCORE_WIDTH == 66048 ? 65536 : XT_SCORE_WIDTH,max(0,lengths[row]));
    const float pivot=pivots[row];
    if(start>=n || pivot==INFINITY) return;
    const float* src=scores+int64_t(row)*XT_SCORE_WIDTH;
    unsigned hits_mask=0;
    #pragma unroll
    for(int j=0;j<2;++j) {
        const int pos=start+256*j+4*lane;
        const float4 v=pos<n ? *reinterpret_cast<const float4*>(src+pos) : float4{};
        unsigned bits=pos<n && __builtin_isfinite(v.x) && v.x>=pivot;
        bits|=unsigned(pos+1<n && __builtin_isfinite(v.y) && v.y>=pivot)<<1;
        bits|=unsigned(pos+2<n && __builtin_isfinite(v.z) && v.z>=pivot)<<2;
        bits|=unsigned(pos+3<n && __builtin_isfinite(v.w) && v.w>=pivot)<<3;
        hits_mask|=bits<<(4*j);
    }
    const unsigned hits=__popc(hits_mask);
    unsigned rank=0,total=0;
    #pragma unroll
    for(int bit=0;bit<4;++bit) {
        const auto votes=__ballot((hits&(1u<<bit))!=0);
        if(votes) {
            unsigned before=__builtin_amdgcn_mbcnt_lo(uint32_t(votes),0);
            before=__builtin_amdgcn_mbcnt_hi(uint32_t(votes>>32),before);
            rank+=before<<bit;
            total+=__popcll(votes)<<bit;
        }
    }
    if(!total) return;
    unsigned base=0;
    if(!lane) base=atomicAdd(counts+row,int(total));
    base=__builtin_amdgcn_readfirstlane(base);
    unsigned offset=base+rank;
    while(hits_mask && offset<Capacity) {
        const unsigned bit=__ffs(hits_mask)-1;
        const int pos=start+int(bit/4)*256+4*lane+int(bit%4);
        const float value=src[pos];
        const unsigned u=__float_as_uint(value==0.f ? 0.f : value);
        const unsigned ordered=u&0x80000000u ? ~u : u^0x80000000u;
        keys[int64_t(row)*Capacity+offset]=(uint64_t(ordered)<<32)|~uint32_t(pos);
        ++offset;
        hits_mask&=hits_mask-1;
    }
}
