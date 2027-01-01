"""Unit tests for Phase 3 Batch A Triton kernels (SwiGLU, RMSNorm, RoPE).

Runs on CPU (testing the PyTorch fallback path) and automatically exercises
the Triton GPU kernels when executed on CUDA (e.g., Colab T4/L4).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from press.kernels import (
    apply_rope,
    fused_add_rmsnorm,
    paged_attention_decode,
    rmsnorm,
    store_kv_cache,
    swiglu_from_gate_up,
)
from press.model.qwen3 import RotaryEmbedding, apply_rotary_pos_emb


def _device_and_dtypes() -> tuple[str, list[torch.dtype]]:
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        dtypes = [torch.float16, torch.float32]
        if major >= 8:
            dtypes.append(torch.bfloat16)
        return "cuda", dtypes
    return "cpu", [torch.float32]


DEVICE, DTYPES = _device_and_dtypes()


def _ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x_f32 = x.to(torch.float32)
    var = x_f32.pow(2).mean(dim=-1, keepdim=True)
    return weight * (x_f32 * torch.rsqrt(var + eps)).to(x.dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(1, 1, 12288), (2, 17, 12288), (8, 3072), (3, 1500)])
def test_swiglu_parity(dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    torch.manual_seed(0)
    gate_up = torch.randn(shape, device=DEVICE, dtype=dtype)
    got = swiglu_from_gate_up(gate_up)

    gate, up = gate_up.chunk(2, dim=-1)
    ref = F.silu(gate.float()) * up.float()
    ref = ref.to(dtype)

    atol = 2e-3 if dtype == torch.float16 else 1e-5
    assert got.shape == ref.shape and got.dtype == dtype
    assert torch.allclose(got, ref, atol=atol, rtol=1e-2)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(1, 1, 2048), (4, 19, 2048), (1, 16, 13, 128), (5, 1536)])
def test_rmsnorm_parity(dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    torch.manual_seed(1)
    x = torch.randn(shape, device=DEVICE, dtype=dtype)
    w = torch.randn(shape[-1], device=DEVICE, dtype=dtype)

    got = rmsnorm(x, w, eps=1e-6)
    ref = _ref_rmsnorm(x, w, eps=1e-6)

    atol = 2e-3 if dtype == torch.float16 else 1e-5
    assert got.shape == ref.shape and got.dtype == dtype
    assert torch.allclose(got, ref, atol=atol, rtol=1e-2)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(1, 1, 2048), (8, 2048), (2, 13, 1536)])
def test_fused_add_rmsnorm_parity(dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    torch.manual_seed(2)
    x = torch.randn(shape, device=DEVICE, dtype=dtype)
    residual = torch.randn(shape, device=DEVICE, dtype=dtype)
    w = torch.randn(shape[-1], device=DEVICE, dtype=dtype)

    got_norm, got_res = fused_add_rmsnorm(x, residual, w, eps=1e-6)
    ref_res = (x.float() + residual.float()).to(dtype)
    ref_norm = _ref_rmsnorm(ref_res, w, eps=1e-6)

    atol = 3e-3 if dtype == torch.float16 else 1e-5
    assert got_norm.shape == ref_norm.shape and got_res.shape == ref_res.shape
    assert torch.allclose(got_res, ref_res, atol=atol, rtol=1e-2)
    assert torch.allclose(got_norm, ref_norm, atol=atol, rtol=1e-2)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bsz,seq_len,head_dim", [(1, 1, 128), (1, 37, 128), (4, 1, 128), (2, 11, 96)])
def test_rope_parity(dtype: torch.dtype, bsz: int, seq_len: int, head_dim: int) -> None:
    torch.manual_seed(3)
    # Use non-contiguous .transpose(1, 2) layout just like Qwen3Attention!
    q = torch.randn(bsz, seq_len, 16, head_dim, device=DEVICE, dtype=dtype).transpose(1, 2)
    k = torch.randn(bsz, seq_len, 8, head_dim, device=DEVICE, dtype=dtype).transpose(1, 2)
    positions = torch.arange(seq_len, device=DEVICE).unsqueeze(0).expand(bsz, -1)

    rotary = RotaryEmbedding(head_dim=head_dim, max_position_embeddings=2048)
    cos, sin = rotary(positions, dtype=dtype)

    got_q, got_k = apply_rope(q, k, cos, sin)
    ref_q, ref_k = apply_rotary_pos_emb(q, k, cos, sin)

    atol = 2e-3 if dtype == torch.float16 else 1e-5
    assert got_q.shape == ref_q.shape and got_k.shape == ref_k.shape
    assert torch.allclose(got_q, ref_q, atol=atol, rtol=1e-2)
    assert torch.allclose(got_k, ref_k, atol=atol, rtol=1e-2)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("head_dim", [128, 96])
def test_store_kv_cache_parity(dtype: torch.dtype, head_dim: int) -> None:
    torch.manual_seed(4)
    num_blocks, num_kv_heads, block_size = 16, 8, 16
    total_tokens = 11

    # Non-contiguous slice view simulating qkv.split()
    qkv_buf = torch.randn(total_tokens, 2, num_kv_heads, head_dim, device=DEVICE, dtype=dtype)
    k = qkv_buf[:, 0]
    v = qkv_buf[:, 1]

    slots = torch.tensor([-1, 0, 15, 16, 33, -1, 47, 64, 127, 200, 255], dtype=torch.long, device=DEVICE)

    k_cache = torch.zeros(num_blocks, num_kv_heads, block_size, head_dim, device=DEVICE, dtype=dtype)
    v_cache = torch.zeros_like(k_cache)
    store_kv_cache(k, v, k_cache, v_cache, slots)

    k_ref = torch.zeros_like(k_cache)
    v_ref = torch.zeros_like(v_cache)
    for t, slot in enumerate(slots.tolist()):
        if slot >= 0:
            k_ref[slot // block_size, :, slot % block_size, :] = k[t]
            v_ref[slot // block_size, :, slot % block_size, :] = v[t]

    assert torch.equal(k_cache, k_ref)
    assert torch.equal(v_cache, v_ref)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("head_dim", [128, 96])
def test_paged_attention_decode_parity(dtype: torch.dtype, head_dim: int) -> None:
    torch.manual_seed(5)
    batch_size = 4
    num_q_heads, num_kv_heads = 16, 8
    block_size = 16
    num_blocks = 32
    ctx_lens_list = [1, 16, 37, 65]

    k_cache = torch.randn(num_blocks, num_kv_heads, block_size, head_dim, device=DEVICE, dtype=dtype)
    v_cache = torch.randn(num_blocks, num_kv_heads, block_size, head_dim, device=DEVICE, dtype=dtype)
    q = torch.randn(batch_size, num_q_heads, head_dim, device=DEVICE, dtype=dtype)

    # Scrambled physical block tables across sequences
    perm = torch.randperm(num_blocks).tolist()
    cursor = 0
    raw_tables: list[list[int]] = []
    for clen in ctx_lens_list:
        n_blk = (clen + block_size - 1) // block_size
        raw_tables.append(perm[cursor : cursor + n_blk])
        cursor += n_blk

    max_blks = max(len(t) for t in raw_tables)
    padded = [t + [0] * (max_blks - len(t)) for t in raw_tables]
    block_tables = torch.tensor(padded, dtype=torch.int32, device=DEVICE)
    context_lens = torch.tensor(ctx_lens_list, dtype=torch.int32, device=DEVICE)

    got = paged_attention_decode(q, k_cache, v_cache, block_tables, context_lens)

    # Reference via PyTorch SDPA
    refs = []
    num_kv_groups = num_q_heads // num_kv_heads
    for b, (clen, bt) in enumerate(zip(ctx_lens_list, raw_tables)):
        k_seq = k_cache[bt].transpose(0, 1).reshape(num_kv_heads, -1, head_dim)[:, :clen, :]
        v_seq = v_cache[bt].transpose(0, 1).reshape(num_kv_heads, -1, head_dim)[:, :clen, :]
        k_seq = k_seq.repeat_interleave(num_kv_groups, dim=0).unsqueeze(0)
        v_seq = v_seq.repeat_interleave(num_kv_groups, dim=0).unsqueeze(0)
        q_seq = q[b].unsqueeze(1).unsqueeze(0)  # [1, H_q, 1, D]
        out_b = F.scaled_dot_product_attention(q_seq, k_seq, v_seq, is_causal=False)
        refs.append(out_b.squeeze(0).squeeze(1))
    ref = torch.stack(refs, dim=0)

    atol = 3e-3 if dtype == torch.float16 else 1e-5
    assert got.shape == ref.shape and got.dtype == dtype
    assert torch.allclose(got, ref, atol=atol, rtol=1e-2)
