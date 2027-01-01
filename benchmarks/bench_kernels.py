"""Standalone micro-benchmarks for Phase 3 Batch A Triton kernels vs. PyTorch.

Measures median kernel latency (us), speedup, and effective HBM bandwidth (GB/s)
at Qwen3-1.7B dimensions (hidden=2048, intermediate=6144, heads=16/8, head_dim=128).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from press.kernels import (
    apply_rope,
    fused_add_rmsnorm,
    paged_attention_decode,
    rmsnorm,
    swiglu_from_gate_up,
)
from press.model.qwen3 import RotaryEmbedding, apply_rotary_pos_emb


def _bench_us(fn, warmup: int = 25, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times_ms: list[float] = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    times_ms.sort()
    return times_ms[len(times_ms) // 2] * 1000.0  # median in microseconds


def _torch_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x_f32 = x.to(torch.float32)
    return w * (x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _torch_add_rmsnorm(
    x: torch.Tensor, res: torch.Tensor, w: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    h = x + res
    return _torch_rmsnorm(h, w, eps), h


def _torch_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


def main() -> None:
    assert torch.cuda.is_available(), "bench_kernels.py requires a CUDA GPU"
    major, _ = torch.cuda.get_device_capability()
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    elem_bytes = 2
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Press Phase 3 Batch A Kernel Micro-Benchmarks ({gpu_name}, {dtype}) ===")
    print(f"{'Kernel':<34} {'Tokens':>6} | {'PyTorch':>9} {'Triton':>9} | {'Speedup':>7} | {'Eff BW':>9}")
    print("-" * 88)

    for num_tokens in (8, 512):
        # 1. SwiGLU: reads 2*6144, writes 6144 -> 3 * 6144 * num_tokens * 2 B
        gate_up = torch.randn(num_tokens, 2 * 6144, device="cuda", dtype=dtype)
        pt_us = _bench_us(lambda: _torch_swiglu(gate_up))
        tr_us = _bench_us(lambda: swiglu_from_gate_up(gate_up))
        bw_gb = (3 * num_tokens * 6144 * elem_bytes) / (tr_us * 1e-6) / 1e9
        print(
            f"{'SwiGLU (2*6144 -> 6144)':<34} {num_tokens:>6} | "
            f"{pt_us:>7.1f}us {tr_us:>7.1f}us | {pt_us / tr_us:>6.2f}x | {bw_gb:>6.1f} GB/s"
        )

        # 2. Standalone RMSNorm: reads x + w, writes out -> ~2 * num_tokens * 2048 * 2 B
        x = torch.randn(num_tokens, 2048, device="cuda", dtype=dtype)
        w = torch.ones(2048, device="cuda", dtype=dtype)
        pt_us = _bench_us(lambda: _torch_rmsnorm(x, w))
        tr_us = _bench_us(lambda: rmsnorm(x, w))
        bw_gb = ((2 * num_tokens + 1) * 2048 * elem_bytes) / (tr_us * 1e-6) / 1e9
        print(
            f"{'RMSNorm (2048)':<34} {num_tokens:>6} | "
            f"{pt_us:>7.1f}us {tr_us:>7.1f}us | {pt_us / tr_us:>6.2f}x | {bw_gb:>6.1f} GB/s"
        )

        # 3. Fused Residual Add + RMSNorm: reads x + res + w, writes norm + updated_res -> 4 * num_tokens * 2048 * 2 B
        res = torch.randn(num_tokens, 2048, device="cuda", dtype=dtype)
        pt_us = _bench_us(lambda: _torch_add_rmsnorm(x, res, w))
        tr_us = _bench_us(lambda: fused_add_rmsnorm(x, res, w))
        bw_gb = ((4 * num_tokens + 1) * 2048 * elem_bytes) / (tr_us * 1e-6) / 1e9
        print(
            f"{'Fused Residual + RMSNorm (2048)':<34} {num_tokens:>6} | "
            f"{pt_us:>7.1f}us {tr_us:>7.1f}us | {pt_us / tr_us:>6.2f}x | {bw_gb:>6.1f} GB/s"
        )

        # 4. Fused RoPE (Q: 16 heads, K: 8 heads, D=128): reads Q,K,cos,sin, writes Q,K
        q = torch.randn(1, num_tokens, 16, 128, device="cuda", dtype=dtype).transpose(1, 2)
        k = torch.randn(1, num_tokens, 8, 128, device="cuda", dtype=dtype).transpose(1, 2)
        positions = torch.arange(num_tokens, device="cuda").unsqueeze(0)
        rotary = RotaryEmbedding(head_dim=128, max_position_embeddings=2048)
        cos, sin = rotary(positions, dtype=dtype)
        pt_us = _bench_us(lambda: apply_rotary_pos_emb(q, k, cos, sin))
        tr_us = _bench_us(lambda: apply_rope(q, k, cos, sin))
        bytes_moved = (2 * (16 + 8) + 1) * num_tokens * 128 * elem_bytes
        bw_gb = bytes_moved / (tr_us * 1e-6) / 1e9
        print(
            f"{'Fused RoPE (16Q+8K, D=128)':<34} {num_tokens:>6} | "
            f"{pt_us:>7.1f}us {tr_us:>7.1f}us | {pt_us / tr_us:>6.2f}x | {bw_gb:>6.1f} GB/s"
        )
        print("-" * 88)

    # 5. Phase 3B: Batched PagedAttention Decode vs Phase 2 Python gather+SDPA loop
    print(f"\n=== Phase 3B PagedAttention Decode Micro-Benchmark (ctx_len=512, block_size=16) ===")
    print(f"{'Kernel':<34} {'Batch':>6} | {'Phase 2':>9} {'Triton':>9} | {'Speedup':>7} | {'Eff BW':>9}")
    print("-" * 88)
    block_size = 16
    ctx_len = 512
    blocks_per_seq = ctx_len // block_size
    num_blocks = 8 * blocks_per_seq
    k_cache = torch.randn(num_blocks, 8, block_size, 128, device="cuda", dtype=dtype)
    v_cache = torch.randn(num_blocks, 8, block_size, 128, device="cuda", dtype=dtype)

    def _phase2_paged_loop(q_in: torch.Tensor, raw_tables: list[list[int]]) -> torch.Tensor:
        outs = []
        for b, bt in enumerate(raw_tables):
            idx = torch.tensor(bt, dtype=torch.long, device="cuda")
            k_i = k_cache[idx].transpose(0, 1).reshape(8, -1, 128)[:, :ctx_len, :]
            v_i = v_cache[idx].transpose(0, 1).reshape(8, -1, 128)[:, :ctx_len, :]
            k_i = k_i.repeat_interleave(2, dim=0).unsqueeze(0)
            v_i = v_i.repeat_interleave(2, dim=0).unsqueeze(0)
            q_i = q_in[b].unsqueeze(1).unsqueeze(0)
            outs.append(F.scaled_dot_product_attention(q_i, k_i, v_i, is_causal=False).squeeze(0).squeeze(1))
        return torch.stack(outs, dim=0)

    for bsz in (1, 4, 8):
        q_dec = torch.randn(bsz, 16, 128, device="cuda", dtype=dtype)
        raw_tables = [list(range(b * blocks_per_seq, (b + 1) * blocks_per_seq)) for b in range(bsz)]
        bt_tensor = torch.tensor(raw_tables, dtype=torch.int32, device="cuda")
        cl_tensor = torch.full((bsz,), ctx_len, dtype=torch.int32, device="cuda")

        pt_us = _bench_us(lambda: _phase2_paged_loop(q_dec, raw_tables))
        tr_us = _bench_us(lambda: paged_attention_decode(q_dec, k_cache, v_cache, bt_tensor, cl_tensor))
        # Bytes read: 2 (K+V) * bsz * 8 kv_heads * ctx_len * 128 * 2 B
        bytes_moved = (2 * bsz * 8 * ctx_len * 128 + 2 * bsz * 16 * 128) * elem_bytes
        bw_gb = bytes_moved / (tr_us * 1e-6) / 1e9
        print(
            f"{'PagedAttention Decode (ctx=512)':<34} {bsz:>6} | "
            f"{pt_us:>7.1f}us {tr_us:>7.1f}us | {pt_us / tr_us:>6.2f}x | {bw_gb:>6.1f} GB/s"
        )
    print("-" * 88)


if __name__ == "__main__":
    main()
