# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl

from lightop import op
from lightop.gemmopt import mqa_logits

@triton.jit
def _bound(Q,W,KMax,B):
    r=tl.program_id(0)
    j=tl.arange(0,32);i=tl.arange(0,128)
    q=tl.load(Q+r*4096+j[:,None]*128+i[None,:]).to(tl.float32)
    w=tl.load(W+r*32+j)
    qnorm=tl.sqrt(tl.sum(q*q,1))
    b=0.0005*tl.load(KMax)*tl.sum(tl.abs(w)*qnorm,0)+1.e-20
    tl.store(B+r,b)


@triton.jit
def _map_and_test(rough, exact, candidates, selected, lengths, errors, output, fallback, width: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, 512)
    j = tl.arange(0, 256)
    ids = tl.load(candidates + 512 * row + c)
    estimates = tl.load(rough + width * row + ids, mask=ids >= 0, other=float('inf'))
    edge = tl.min(estimates, axis=0)
    chosen = tl.load(selected + 256 * row + j)
    logical = tl.load(candidates + 512 * row + chosen, mask=chosen >= 0, other=-1)
    scores = tl.load(exact + 512 * row + chosen, mask=chosen >= 0, other=-float('inf'))
    limiting = tl.min(scores, axis=0)
    err = tl.load(errors + row)
    n = tl.load(lengths + row)
    safe = (err >= 0) & (err < 1.e20) & ((n <= 512) | (limiting > edge + err))
    tl.store(output + 256 * row + j, logical)
    tl.store(fallback + row, (~safe).to(tl.int32))


def select_ordered_top256(q, keys, weights, lengths, maxnorm):
    n = len(q)
    width = len(keys)
    rough = mqa_logits(q, keys, weights, torch.zeros_like(lengths), lengths)
    ids = lengths.new_empty((n, 512))
    op.topk_transform_ragged_v2_interface(rough, lengths, ids, torch.zeros_like(lengths), None)
    ids = ids.sort(dim=1).values
    full = torch.full_like(lengths, 512)
    exact = op.ordered_mqa_logits_bf16(q, keys, weights, full, 512, ids, None)
    selected = op.adaptive_top256_logical_ids(exact, full, True)
    out = torch.empty_like(selected)
    err = weights.new_empty(n)
    fallback = torch.empty_like(lengths)
    _bound[(n,)](q, weights, maxnorm, err)
    _map_and_test[(n,)](rough, exact, ids, selected, lengths, err, out, fallback, width)
    missing = fallback.nonzero().flatten()
    for row_ids in missing.split(256) if len(missing) else ():
        a = q.index_select(0, row_ids)
        b = weights.index_select(0, row_ids)
        valid = lengths.index_select(0, row_ids)
        pad = 256 - len(row_ids)
        if pad:
            a = torch.nn.functional.pad(a, (0, 0, 0, 0, 0, pad))
            b = torch.nn.functional.pad(b, (0, 0, 0, pad))
            valid = torch.nn.functional.pad(valid, (0, pad))
        scores = op.ordered_mqa_logits_bf16(a, keys, b, valid, width, None, None)
        out.index_copy_(0, row_ids, op.adaptive_top256_logical_ids(scores, valid, True)[:len(row_ids)])
    return out


@triton.jit
def _read_pairs(v, g, prior_v, prior_g, pos, valid, out, D: tl.constexpr):
    row=tl.program_id(0)
    lane=tl.arange(0,2)[:,None]
    dim=tl.arange(0,D)[None,:]
    live_row=tl.load(valid+row)
    has_previous=tl.load(pos+row)>0
    keep=tl.where(lane==0,has_previous,live_row)
    prev=(row==0)&(lane==0)
    address=(row-1+lane)*2*D+lane*D+dim
    value=tl.load(v+address,mask=keep & ~prev,other=0).to(tl.float32)
    gate=tl.load(g+address,mask=keep & ~prev,other=0).to(tl.float32)
    if row==0:
        value=tl.where(prev,tl.load(prior_v+dim,mask=keep & prev,other=0),value)
        gate=tl.where(prev,tl.load(prior_g+dim,mask=keep & prev,other=0),gate)
    logits=tl.where(keep,gate,-float("inf"))
    live=tl.sum(keep.to(tl.int32),axis=0)>0
    maximum=tl.where(live,tl.max(logits,axis=0),0)
    exp=tl.where(keep,tl.exp(logits-maximum[None,:]),0)
    denom=tl.sum(exp,axis=0)
    result=tl.sum(value*exp,axis=0)/tl.where(live,denom,1)
    tl.store(out+row*D+tl.arange(0,D),result)


def pool_adjacent_rows(op, v, g, prior_v, prior_g, pos, valid):
    n=v.shape[0]
    assert v.shape==g.shape==(n,1024) and v.is_contiguous() and g.is_contiguous()
    out=torch.empty((n,512),dtype=torch.float32,device=v.device)
    _read_pairs[(n,)](v,g,prior_v,prior_g,pos,valid,out,512)
    return op.norm(out.bfloat16()).bfloat16()


@triton.jit
def _check(pos,req,prefix,valid,last,flags,WINDOW:tl.constexpr,BASE:tl.constexpr,ROWS:tl.constexpr,PAD:tl.constexpr):
    bid=tl.program_id(0)
    i=bid*WINDOW+tl.arange(0,WINDOW)
    owner=tl.load(req)
    ok=(tl.load(pos+i)==i+BASE)&(tl.load(req+i)==owner)&(tl.load(prefix+i)==BASE)&(tl.load(valid+i)!=0)
    supported=(tl.load(last)==32767)&(owner>=0)&(owner<ROWS)&(owner!=PAD)
    tl.store(flags+bid,tl.min(ok.to(tl.int32),axis=0)*supported)


@triton.jit
def _compact(flags,slots,valid,write,ordinals,pages,meta,HAS_WRITE:tl.constexpr):
    i=tl.arange(0,128)
    end=i*256+255
    mask=tl.load(valid+end)!=0
    if HAS_WRITE:
        mask=mask&(tl.load(write+end)!=0)
    j=tl.cumsum(mask.to(tl.int32),axis=0)-1
    tl.store(ordinals+j,i,mask=mask)
    tl.store(pages+j,tl.load(slots+end).to(tl.int64)//256,mask=mask)
    tl.store(meta,tl.min(tl.load(flags+i),axis=0))
    tl.store(meta+1,tl.sum(mask.to(tl.int32),axis=0))
    tl.store(meta+2,tl.sum(((i==127)&mask).to(tl.int32),axis=0))


def compact_page_writes(pos, slots, req, prefix, valid, last, write_valid, base, request_count, padding_request):
    flags = pos.new_empty(128, dtype=torch.int32)
    ordinals = pos.new_empty(128, dtype=torch.int64)
    pages = torch.empty_like(ordinals)
    meta = pos.new_empty(3, dtype=torch.int32)
    _check[(128,)](pos, req, prefix, valid, last, flags, 256, base, request_count, padding_request)
    _compact[(1,)](flags, slots, valid, valid if write_valid is None else write_valid,
                   ordinals, pages, meta, write_valid is not None)
    supported, count, final = meta.tolist()
    return supported, ordinals[:count], pages[:count], final


index_max4_norm = getattr(op, "index_max4_norm", None)
