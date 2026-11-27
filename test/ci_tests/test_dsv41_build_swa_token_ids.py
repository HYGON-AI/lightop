# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exact SWA metadata/gather checks; optional synchronized Torch comparison."""
import argparse
import json
from pathlib import Path
import statistics

import pytest
import torch


def get_op():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip('requires a HIP GPU')
    from lightop.attention import dsv41_build_swa_token_ids
    return dsv41_build_swa_token_ids


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("batch", [0, 1, 2, 17, 129])
def test_swa_ring_slots(dtype, batch):
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires a HIP GPU")
    from lightop.attention import swa_ring_slots

    # Take strided views, including negative positions used for masked/idle rows.
    data = torch.arange(batch * 3, dtype=dtype, device="cuda")
    requests = data[1::3]
    positions = (3 - data)[::3]
    for window in (1, 128, 256):
        expected = requests * window + positions.remainder(window)
        assert torch.equal(swa_ring_slots(requests, positions, window), expected)


def reference(seq, extend, req, table, mapping, window, total):
    lens = torch.minimum(seq, extend + window - 1).int()
    first = seq - lens
    offsets = torch.zeros(seq.numel() + 1, dtype=torch.int32, device=seq.device)
    offsets[1:] = lens.cumsum(0).int()
    parts = [mapping[table[r, s-n:s].long()].int()
             for r, s, n in zip(req.tolist(), seq.tolist(), lens.tolist())]
    ids = torch.cat(parts) if parts else torch.empty(0, dtype=torch.int32, device=seq.device)
    assert ids.numel() == total
    return ids, first, lens, offsets


def make_case(batch=8, width=8192, window=128, strided=False, empty=False, query_len=None):
    seq = torch.tensor([max(0, width-i*7) for i in range(batch)], device='cuda', dtype=torch.int32)
    query_len = width//2 if query_len is None else query_len
    extend = torch.tensor([max(0, query_len-i*3) for i in range(batch)], device='cuda', dtype=torch.int32)
    req = torch.arange(batch-1, -1, -1, device='cuda', dtype=torch.int32)
    if empty:
        seq.zero_(); extend.zero_()
    table = torch.arange(batch*max(1,width), device='cuda', dtype=torch.int32).view(batch,max(1,width))
    mapping = torch.arange(batch*max(1,width)+1, device='cuda', dtype=torch.int64)*3+2**31
    if strided:
        def spaced(tensor):
            output = torch.empty(tuple(2*s for s in tensor.shape), device='cuda', dtype=tensor.dtype)
            view = output[(slice(None,None,2),)*tensor.dim()]
            view.copy_(tensor)
            return view
        seq, extend, req, table, mapping = map(spaced, (seq,extend,req,table,mapping))
    total = sum(min(s,e+window-1) for s,e in zip(seq.tolist(),extend.tolist()))
    return seq,extend,req,table,mapping,window,total


def test_exact():
    op=get_op()
    for batch,width in ((0,1),(1,1),(1,127),(1,4096),(1,65536),(8,8192),(64,2048)):
        for strided in (False,True):
            for window in (1,128,256):
                args=make_case(batch,width,window,strided)
                for actual,expected in zip(op(*args),reference(*args)):
                    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    for batch in (0,1,8):
        args=make_case(batch,128,empty=True)
        for actual,expected in zip(op(*args),reference(*args)):
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    args=make_case(1,1048576,query_len=32768)
    for actual,expected in zip(op(*args),reference(*args)):
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    args=list(make_case(8,8192,strided=True))
    args[0][::3].zero_();args[1][::3].zero_()
    args[-1]=sum(min(s,e+127) for s,e in zip(args[0].tolist(),args[1].tolist()))
    for actual,expected in zip(op(*args),reference(*args)):
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)


def test_stream_and_graph():
    op=get_op()
    args=make_case()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3): actual=op(*args)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph): actual=op(*args)
    for _ in range(3):
        args[4].add_(3)
        args[1][0].sub_(1)
        args[1][1].add_(1)
        graph.replay()
        for out,expected in zip(actual,reference(*args)):
            torch.testing.assert_close(out,expected,rtol=0,atol=0)


def test_invalid_metadata():
    op=get_op()
    args=list(make_case())
    for index,bad in ((0,args[0].long()),(1,args[1][:2]),(2,args[2].cpu()),
                       (3,args[3].long()),(4,args[4].int()),(5,0),(6,-1)):
        wrong=args.copy();wrong[index]=bad
        with pytest.raises((RuntimeError,ValueError,TypeError)): op(*wrong)


def benchmark():
    op=get_op();rows=[]
    # Precompute the literal oracle's CPU lists so timing excludes test-only DtoH.
    for batch,width in ((1,8192),(1,65536),(8,8192),(64,2048)):
        args=make_case(batch,width)
        seq,extend,req,table,mapping,window,total=args
        lens_cpu=[min(s,e+window-1) for s,e in zip(seq.tolist(),extend.tolist())]
        spans=list(zip(req.tolist(),seq.tolist(),lens_cpu))
        def unfused():
            lens=torch.minimum(seq,extend+window-1).int();first=seq-lens
            offsets=torch.zeros(batch+1,device='cuda',dtype=torch.int32)
            offsets[1:]=lens.cumsum(0).int()
            ids=torch.cat([mapping[table[r,s-n:s].long()].int() for r,s,n in spans])
            return ids,first,lens,offsets
        samples={'torch':[],'lightop':[]}
        for run in (unfused,lambda:op(*args)):
            for _ in range(10):run()
        for repeat in range(5):
            order=(('torch',unfused),('lightop',lambda:op(*args)))
            for name,run in (order if repeat%2==0 else reversed(order)):
                torch.cuda.synchronize()
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(100):out=run()
                end.record();torch.cuda.synchronize()
                samples[name].append(start.elapsed_time(end)*10)
        means={name:statistics.mean(v) for name,v in samples.items()}
        logical_bytes=total*16+batch*24+4
        row=dict(batch=batch,total_swa=total,mean_us=means,samples_us=samples,
                 logical_bytes=logical_bytes,speedup=means['torch']/means['lightop'],
                 effective_GB_s={name:logical_bytes/value/1000 for name,value in means.items()})
        rows.append(row);print(json.dumps(row),flush=True)
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--benchmark',action='store_true')
    parser.add_argument('--json',type=Path);args=parser.parse_args()
    for test in (test_exact,test_stream_and_graph,test_invalid_metadata):
        test();print(test.__name__+': PASS',flush=True)
    result=dict(correctness='PASS',rows=benchmark() if args.benchmark else [])
    if args.json:args.json.write_text(json.dumps(result,indent=2))


@pytest.mark.parametrize("batch", [0, 1, 2])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("explicit", [False, True])
def test_ring_mapping_graph_and_request_order(batch, dtype, explicit):
    from lightop.kvcache import fill_swa_ring_mapping
    torch.manual_seed(131105)
    rows, columns = 8, 66000
    table_cpu = torch.randperm(rows * columns, dtype=torch.int32).view(rows, columns)
    table_cpu[5, 65024:65536] = table_cpu[3, 65024:65536]
    table = table_cpu.cuda()
    mapping = torch.full((rows * columns + 65,), -77, device="cuda", dtype=torch.int64)
    requests = torch.zeros(batch * 2, device="cuda", dtype=dtype)[::2]
    prefixes = torch.zeros(batch * 2, device="cuda", dtype=dtype)[::2]
    positions = torch.empty(batch * 8, device="cuda", dtype=torch.int64) if explicit else None
    locations = torch.empty(batch * 8, device="cuda", dtype=dtype) if explicit else None
    def update(reqs, lengths):
        requests.copy_(torch.tensor(reqs, device="cuda", dtype=dtype))
        prefixes.copy_(torch.tensor(lengths, device="cuda", dtype=dtype))
        if explicit:
            positions.copy_((prefixes.long()[:, None] + torch.arange(8, device="cuda")).flatten())
            locations.copy_(table[requests.long()[:, None], positions.view(batch, 8)].flatten())
    def invoke():
        fill_swa_ring_mapping(mapping, requests, prefixes, table, positions, locations)
    update([3, 5][:batch], [65536, 65536][:batch])
    invoke()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        invoke()
    for reqs, lengths in [([3, 5], [65536, 65536]), ([1, 4], [0, 1]), ([6, 2], [511, 513])]:
        reqs, lengths = reqs[:batch], lengths[:batch]
        update(reqs, lengths)
        expected = torch.full(mapping.shape, -77, dtype=torch.int64)
        for r, prefix in zip(reqs, lengths):
            for pos in range(prefix, prefix + 8):
                expected[int(table_cpu[r, pos])] = r * 1024 + pos % 1024
        for r, prefix in zip(reqs, lengths):
            for pos in range(max(0, prefix - 512), prefix):
                expected[int(table_cpu[r, pos])] = r * 1024 + pos % 1024
        mapping.fill_(-77)
        graph.replay()
        assert torch.equal(mapping.cpu(), expected)


def test_ring_mapping_invalid_optional_pair():
    from lightop.kvcache import fill_swa_ring_mapping
    mapping = torch.zeros(128, device="cuda", dtype=torch.int64)
    req = torch.zeros(1, device="cuda", dtype=torch.int32)
    table = torch.arange(128, device="cuda", dtype=torch.int32)[None, :]
    with pytest.raises(RuntimeError):
        fill_swa_ring_mapping(mapping, req, req, table, torch.arange(8, device="cuda"))


@pytest.mark.parametrize("cp", [2, 8])
def test_cp_sparse_query_bs2_padding(cp):
    from lightop.attention.sparse import cp_sparse_query_bs2

    for sizes in ((0, 0), (1, 32), (31196, 1536)):
        lengths = torch.tensor(sizes, device="cuda", dtype=torch.int32)
        starts = torch.tensor([0, sizes[0]], device="cuda", dtype=torch.int32)
        for rank in range(cp):
            counts = [sum(i % cp == rank for i in range(s, s + n))
                      for s, n in zip((0, sizes[0]), sizes)]
            pos = torch.arange(sum(counts) + 3, dtype=torch.int32, device="cuda")
            physical, real, sanitized = cp_sparse_query_bs2(starts, lengths, pos, cp, rank)
            assert real.tolist() == counts
            assert physical.tolist() == [counts[0], counts[1] + 3]
            assert torch.equal(sanitized[:sum(counts)], pos[:sum(counts)])
            assert sanitized[sum(counts):].tolist() == [-1] * 3


@pytest.mark.parametrize("page,ratio,dtype", [(1, 1, torch.int64), (64, 2, torch.int32)])
def test_compact_sparse_pages_bs2_strided(page, ratio, dtype):
    from lightop.attention.sparse import compact_sparse_pages_bs2

    lengths = torch.tensor([0, 1199], dtype=torch.int32, device="cuda")
    table = torch.arange(2 * 2400, dtype=dtype, device="cuda").reshape(2, -1)[:, ::2]
    table[1, 2] = -1
    swa = torch.tensor([0, 17, 35], device="cuda", dtype=torch.int32)
    n = [1, 1199 // ratio]
    ids, bases, offsets = compact_sparse_pages_bs2(table, lengths, swa, sum(n), ratio, page)
    expected = []
    for i, count in enumerate(n):
        p = torch.arange(count, device="cuda")
        expected.append((table[i, p // page].long() * page + p % page).clamp_min(0).int())
    assert torch.equal(torch.cat(expected), ids)
    assert bases.tolist() == [0, 1]
    assert offsets.tolist() == [sum(n), sum(n) + 17]
