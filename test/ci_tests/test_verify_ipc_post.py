# SPDX-License-Identifier: Apache-2.0
"""TP4 mode agreement and a registered-pool regression on four local gfx938s."""
import importlib.util
import tempfile
import time
import unittest
from contextlib import ExitStack
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lightop.verify import ipc_post as op


class TestAgreement(unittest.TestCase):
    def choose(self, cu=72, blocks=80, wide=True, peer=(80, True), capture=False, size=4):
        comm = SimpleNamespace(
            disabled=False, transport="ipc", _ptr=1, group=object(), device="cuda:0"
        )

        def gather(peers, local, group):
            self.assertIs(group, comm.group)
            peers[:] = [local, local, local, peer]

        props = SimpleNamespace(multi_processor_count=cu)
        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.cuda, "is_current_stream_capturing", return_value=capture))
            stack.enter_context(patch.object(torch.cuda, "get_device_properties", return_value=props))
            stack.enter_context(patch.object(op, "_max_blocks", return_value=blocks))
            stack.enter_context(patch.object(dist, "get_world_size", return_value=size))
            stack.enter_context(patch.object(dist, "all_gather_object", gather))
            return op.ipc_post.negotiate(comm, wide=wide)

    def test_all_ranks_must_opt_in(self):
        self.assertEqual(op.ipc_post.wide_grid.required_cus, 72)
        self.assertIs(self.choose(), op.ipc_post.wide_grid)
        self.assertIs(self.choose(cu=64), op.ipc_post)
        self.assertIs(self.choose(wide=False), op.ipc_post)
        self.assertIs(self.choose(peer=(80, False)), op.ipc_post)
        self.assertIs(self.choose(blocks=48, peer=(48, True)), op.ipc_post)

    def test_explicit_wide_entry_respects_device_limit(self):
        # Inspect launch arguments without executing an IPC kernel.
        hidden = torch.empty(4 * 9, 7168, dtype=torch.bfloat16)
        residual = hidden.view(9, -1)
        post = torch.empty(9, 4)
        weight = torch.empty(8, 28672)
        for cu, blocks, expected in ((64, 80, 0), (72, 48, 0), (72, 80, 1)):
            props = SimpleNamespace(multi_processor_count=cu)
            with ExitStack() as stack:
                stack.enter_context(patch.object(op, "gfx938", return_value=True))
                stack.enter_context(patch.object(torch.cuda, "device"))
                stack.enter_context(patch.object(torch.cuda, "get_device_properties", return_value=props))
                stack.enter_context(patch.object(op, "_module"))
                stack.enter_context(patch.object(op, "_max_blocks", return_value=blocks))
                launch = stack.enter_context(patch.object(op, "launch"))
                op.ipc_post.wide_grid(1, hidden, residual, post, weight)
                launch.assert_called_once()
                self.assertEqual(launch.call_args.args[-2:], (9, expected))

    def test_reject_before_launch(self):
        with self.assertRaisesRegex(RuntimeError, "before graph capture"):
            self.choose(capture=True)
        with self.assertRaisesRegex(ValueError, "TP4"):
            self.choose(size=2)
        for peer in (None, (64, True)):
            with self.assertRaisesRegex(RuntimeError, "Incompatible"):
                self.choose(peer=peer)


def _pool_view(comm, name, shape, dtype):
    pool = comm._pool[name]
    view = torch.empty(0, device=comm.device, dtype=dtype)
    size = shape[0] * shape[1] * view.element_size()
    assert size <= pool.max_size
    storage = torch._C._construct_storage_from_data_pointer(pool.data_ptr, comm.device, size)
    return view.set_(storage, 0, shape)


def _epochs(meta, stream):
    # No peer may start a new collective until every snapshot is complete.
    stream.synchronize()
    dist.barrier()
    snapshot = meta.cpu()
    dist.barrier()
    return snapshot


def _check_rows(comm, stream, meta, rank, rows, modes):
    d = 7168
    pool = _pool_view(comm, "input", (4 * rows, d), torch.bfloat16)
    src = torch.randn_like(pool)
    residual = torch.randn_like(pool).view(rows, 4 * d)
    post = torch.randn(rows, 4, device=comm.device)
    weight = torch.randn(8, 4 * d, device=comm.device)

    def run(fn):
        pool.copy_(src)
        return fn(comm._ptr, pool, residual, post, weight)

    graphs = []
    for fn in modes:
        run(fn)
        graph = torch.cuda.CUDAGraph()
        with patch.object(op, "launch", wraps=op.launch) as launch:
            with torch.cuda.graph(graph, stream=stream):
                outputs = run(fn)
        launch.assert_called_once()
        assert launch.call_args.args[-1] == int(fn is op.ipc_post.wide_grid)
        graphs.append((graph, outputs))

    for iteration in range(3):
        src.normal_()
        if iteration == 1:
            src[:, ::6] = 2 ** -8
            residual[:, ::2] = 1
            post[:, ::2] = -0.5

        # One row per owner at a time gives the unbatched reduction order,
        # including its BF16 rounding. Always use the same registered base.
        pieces = []
        for i in range(rows):
            pool[:4].copy_(src[i::rows])
            pieces.append(
                op.ipc_post(comm._ptr, pool[:4], residual[i : i + 1], post[i : i + 1], weight)
            )
        reference = [torch.cat(parts) for parts in zip(*pieces)]

        # Prime all slots before measuring epoch deltas, including after a
        # smaller shape or a collective that only touched a subset of slots.
        graphs[0][0].replay()
        before = _epochs(meta, stream)
        for graph, outputs in graphs:
            for out in outputs:
                out.view(torch.uint8).fill_(0xFF)
            graph.replay()
            after = _epochs(meta, stream)
            delta = after - before
            slots = min(rows * 7, 63 if op._max_blocks() >= 63 else 42)
            # Four starts, four ends and one local counter per logical slot.
            assert (delta == 2).sum().item() == slots * 9
            assert torch.count_nonzero(delta).item() == slots * 9
            assert pool.data_ptr() == comm._pool["input"].data_ptr
            for name, ref, out in zip(("updated", "partial", "squares"), reference, outputs):
                assert torch.equal(ref.view(torch.uint8), out.view(torch.uint8)), (
                    rank, rows, iteration, name
                )
            before = after
            dist.barrier()


def _worker(rank, store):
    torch.cuda.set_device(rank)
    torch.manual_seed(1280 + rank)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=120),
    )
    import aiter
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    device = torch.device("cuda", rank)
    comm = CustomAllreduce(dist.group.WORLD, device, max_size=8 * 1024**2)
    try:
        post = op.prepare()
        narrow = post.negotiate(comm, wide=False)
        assert narrow is post
        assert post.negotiate(comm, wide=rank != 0) is narrow
        agreed = post.negotiate(comm)
        cu = min(torch.cuda.get_device_properties(i).multi_processor_count for i in range(4))
        expected = post.wide_grid if cu >= 72 and op._max_blocks() >= 63 else narrow
        assert agreed is expected
        # Deliberately bypass agreement on one rank to exercise the legacy
        # mixed-grid safety net in addition to the two uniform choices.
        modes = (narrow, agreed, agreed if rank == 0 else narrow)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            meta = _pool_view(comm, "meta", (1, aiter.meta_size() // 4), torch.int32)
            for rows in (1, 6, 7, 9, 13, 65, 7):
                _check_rows(comm, stream, meta, rank, rows, modes)
            stream.synchronize()
        dist.barrier()
    finally:
        comm.close()
        dist.destroy_process_group()


class TestIpcPost(unittest.TestCase):
    def test_tp4_registered_pool(self):
        if not torch.version.hip or torch.cuda.device_count() < 4:
            self.skipTest("requires four local HCU devices")
        if any(
            torch.cuda.get_device_properties(i).gcnArchName.split(":")[0] != "gfx938"
            for i in range(4)
        ):
            self.skipTest("requires gfx938")
        if importlib.util.find_spec("aiter") is None:
            self.skipTest("requires AITER IPC")
        with tempfile.TemporaryDirectory() as tmp:
            ctx = mp.spawn(_worker, args=(f"{tmp}/store",), nprocs=4, join=False)
            deadline = time.monotonic() + 300
            while not ctx.join(timeout=5):
                if time.monotonic() >= deadline:
                    for process in ctx.processes:
                        if process.is_alive():
                            process.kill()
                        process.join(timeout=5)
                    self.fail("TP4 IPC post timed out")


if __name__ == "__main__":
    unittest.main()
