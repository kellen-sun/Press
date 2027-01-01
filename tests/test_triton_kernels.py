"""Unit tests for Phase 3 Batch A Triton kernels (SwiGLU, RMSNorm, RoPE).

Runs on CPU (testing the PyTorch fallback path) and automatically exercises
the Triton GPU kernels when executed on CUDA (e.g., Colab T4/L4).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from press.kernels import apply_rope, fused_add_rmsnorm, rmsnorm, swiglu_from_gate_up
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
