import time
import torch
import lightop
from lightop import op
from lightop.attention import (
    csa2_fused_candidate_logits_int8,
    csa2_gather_logical_ids,
    csa2_store_token_index_int8,
)


def quantize_q_int8(q, weights):
    # Per-(row, head) symmetric int8 quantization, fold q_scale into weights
    absmax = q.float().abs().amax(dim=-1).clamp_min(1e-4)
    q_scale = absmax / 127.0
    q_i8 = (q.float() / q_scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    return q_i8.contiguous(), (weights.float() * q_scale).contiguous()


def test_csa2_refine_int8():
    torch.manual_seed(42)
    Q, B, ratio, topk = 4096, 512, 4, 512
    N = 65536
    q = torch.randn(Q, 32, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(Q, 32, device="cuda", dtype=torch.float32)
    k_bf16 = torch.randn(N, 128, device="cuda", dtype=torch.bfloat16)

    # Store INT8 token index
    k_data = torch.empty((N, 128), device="cuda", dtype=torch.int8)
    k_scales = torch.empty((N,), device="cuda", dtype=torch.float32)
    slots = torch.arange(N, device="cuda", dtype=torch.int32)
    valid = torch.ones(N, device="cuda", dtype=torch.bool)
    csa2_store_token_index_int8(k_bf16, k_data, k_scales, slots, valid)

    # Verify store_token_index_int8 quantization accuracy
    deq = k_data.float() * k_scales.unsqueeze(-1)
    q_err = (deq - k_bf16.float()).abs().max().item()
    assert q_err < 0.05, f"INT8 store error too high: {q_err}"

    table = torch.arange(N, device="cuda", dtype=torch.int32).unsqueeze(0).expand(4, -1).contiguous()
    requests = torch.zeros(Q, device="cuda", dtype=torch.int32)
    blocks = torch.randint(0, N // ratio, (Q, B), device="cuda", dtype=torch.int32)
    blocks[0, 100:] = -1
    blocks[1, :] = -1

    q_i8, w_scaled = quantize_q_int8(q, w)
    scores = csa2_fused_candidate_logits_int8(
        q_i8, k_data, k_scales, w_scaled, blocks, requests, table, ratio
    )
    torch.cuda.synchronize()

    # Exact integer reference on first 32 rows
    for r in [0, 1, 2, 15]:
        blks_r = blocks[r].long()
        c_idx = torch.arange(B * ratio, device="cuda")
        b_id = blks_r[c_idx // ratio]
        log_id = torch.where(b_id >= 0, b_id * ratio + (c_idx % ratio), -1)
        valid_c = b_id >= 0
        if valid_c.any():
            sl = table[0, log_id[valid_c]].long()
            dots = torch.matmul(q_i8[r].cpu().float(), k_data[sl].cpu().float().t()).cuda()  # [32, V]
            ref_s = (dots.relu() * w_scaled[r].unsqueeze(-1)).sum(0) * k_scales[sl]
            diff = (scores[r, valid_c] - ref_s).abs().max().item()
            assert diff < 1e-3, f"row {r} score diff {diff}"
        if (~valid_c).any():
            assert torch.isneginf(scores[r, ~valid_c]).all(), f"row {r} invalid not -inf"

    # Full refine benchmark (Q=4096, C=2048 -> top512)
    lengths = torch.full((Q,), B * ratio, device="cuda", dtype=torch.int32)
    starts = torch.zeros_like(lengths)
    pos = torch.empty((Q, topk), device="cuda", dtype=torch.int32)

    def run_once():
        sc = csa2_fused_candidate_logits_int8(
            q_i8, k_data, k_scales, w_scaled, blocks, requests, table, ratio
        )
        op.topk_transform_ragged_v2_interface(sc, lengths, pos, starts, None)
        return csa2_gather_logical_ids(blocks, pos, ratio)

    for _ in range(3):
        out = run_once()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(20):
        sc = csa2_fused_candidate_logits_int8(
            q_i8, k_data, k_scales, w_scaled, blocks, requests, table, ratio
        )
    torch.cuda.synchronize()
    t_kern = (time.perf_counter() - t0) / 20 * 1000

    t0 = time.perf_counter()
    for _ in range(20):
        out = run_once()
    torch.cuda.synchronize()
    t_all = (time.perf_counter() - t0) / 20 * 1000

    print(
        f"PASS! store_err={q_err:.5f} | INT8 kernel={t_kern:.2f} ms | total_refine={t_all:.2f} ms (vs 24.70 ms -> {24.70/t_all:.2f}x!)",
        flush=True,
    )


if __name__ == "__main__":
    test_csa2_refine_int8()
