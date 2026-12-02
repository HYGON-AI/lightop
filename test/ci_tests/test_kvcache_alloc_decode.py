"""Exact append allocation, mixed metadata types, page boundaries and replay.

The independent CPU oracle consumes free pages in request order. No SGLang
dependency: callers own input/output buffers and free-list accounting.
"""
import pytest
import torch


def get_op():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires a HIP GPU")
    from lightop.kvcache import hcu_alloc_decode_kernel
    return hcu_alloc_decode_kernel


def make_case(batch, page, seq_dtype, last_dtype):
    pre = [(0, 1, page - 1, page, page + 1, 65536, 1048576)[i % 7]
           for i in range(batch)]
    last = [(10000 + i) * page + (p - 1) % page if p else -1
            for i, p in enumerate(pre)]
    pages = torch.arange(100000, 100000 + batch, dtype=torch.int64)
    expected, used = [], 0
    for p, loc in zip(pre, last):
        if p % page == 0:
            expected.append(int(pages[used]) * page)
            used += 1
        else:
            expected.append(loc + 1)
    storage = torch.full((batch + 2,), -99, dtype=torch.int64, device="cuda")
    return dict(seq=torch.tensor([p + 1 for p in pre], dtype=seq_dtype, device="cuda"),
                last=torch.tensor(last, dtype=last_dtype, device="cuda"),
                pages=pages.cuda(), out=storage[1:-1], storage=storage,
                expected=torch.tensor(expected, dtype=torch.int64), batch=batch, page=page)


def invoke(op, c):
    return op(c['seq'], c['last'], c['pages'], c['out'], c['batch'], c['page'])


@pytest.mark.parametrize("batch", [0, 1, 7, 8, 16, 32, 63, 64, 65, 127, 128, 255, 256, 257, 1025])
@pytest.mark.parametrize("page", [1, 3, 64, 256])
@pytest.mark.parametrize("seq_dtype,last_dtype", [
    (torch.int32, torch.int32), (torch.int32, torch.int64),
    (torch.int64, torch.int32), (torch.int64, torch.int64),
])
def test_decode_exact(batch, page, seq_dtype, last_dtype):
    op = get_op();c = make_case(batch, page, seq_dtype, last_dtype)
    snapshots = [c[k].clone() for k in ['seq', 'last', 'pages']]
    invoke(op, c);torch.cuda.synchronize()
    torch.testing.assert_close(c['out'].cpu(), c['expected'], rtol=0, atol=0)
    assert c['storage'][0].item() == c['storage'][-1].item() == -99
    for key, old in zip(['seq', 'last', 'pages'], snapshots):
        torch.testing.assert_close(c[key], old, rtol=0, atol=0)


def test_decode_int64_locations():
    op = get_op();c = make_case(4, 256, torch.int64, torch.int64)
    c['last'].add_(2**40);c['pages'].add_(2**32)
    c['expected'].add_(2**40)
    invoke(op, c);torch.cuda.synchronize()
    torch.testing.assert_close(c['out'].cpu(), c['expected'], rtol=0, atol=0)


def test_decode_empty_free_list():
    op = get_op();c = make_case(8, 256, torch.int64, torch.int64)
    c['seq'].fill_(2);c['last'].fill_(256);c['pages'] = c['pages'][:0]
    invoke(op, c);torch.cuda.synchronize()
    assert torch.all(c['out'] == 257)


def test_decode_stream_and_replay():
    op = get_op();c = make_case(128, 256, torch.int64, torch.int64)
    stream = torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        invoke(op, c)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):invoke(op, c)
    graph.replay();torch.cuda.synchronize()
    torch.testing.assert_close(c['out'].cpu(), c['expected'], rtol=0, atol=0)
    # Input values change in-place without recapturing the graph.
    c['seq'].fill_(2);c['last'].fill_(256)
    graph.replay();torch.cuda.synchronize()
    assert torch.all(c['out'] == 257)
