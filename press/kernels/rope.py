"""Fused Triton NeoX Rotary Position Embedding (RoPE) kernel for Press.

===============================================================================
REVIEW GUIDE
===============================================================================
1. Eliminating `_rotate_half` allocations (NeoX half-split RoPE)
   In eager PyTorch (`press/model/qwen3.py`), RoPE is written as:
       q_embed = (q * cos) + (_rotate_half(q) * sin)
   where `_rotate_half(x)` slices `x1 = x[..., :D//2]`, `x2 = x[..., D//2:]`,
   negates `x2`, and allocates a brand-new tensor via `torch.cat((-x2, x1))`.
   Combined with the elementwise multiply/add ops, eager PyTorch performs
   multiple global memory round-trips and temporary allocations per layer for
   both Q and K.

   In NeoX RoPE, `cos` and `sin` duplicate their first half into their second
   half (`[c, c]` and `[s, s]`), so the rotation simplifies directly to:
       out1 = x1 * c - x2 * s
       out2 = x2 * c + x1 * s
   Each Triton program loads `x1`, `x2`, `c`, and `s` once into SRAM/registers,
   computes `out1` and `out2` in fp32 for numerical accuracy, and writes them
   directly to `q_out` / `k_out` with zero intermediate tensor allocations.

2. Single kernel launch for both Q and K (2D grid fusion)
   Instead of launching one kernel for Q (`num_q_heads`) and a second kernel
   for K (`num_kv_heads`), we launch a single 2D grid:
       grid = (batch * seq_len, num_q_heads + num_kv_heads)
   Program ID axis 0 indexes the flattened `(batch, seq_len)` token position;
   axis 1 indexes the combined head dimension:
       - `pid_head < num_q_heads`  -> rotates Q head `pid_head`
       - `pid_head >= num_q_heads` -> rotates K head `pid_head - num_q_heads`
   This halves CUDA kernel launch overhead across every transformer layer
   (especially impactful during single-token decode where launches are small
   and CPU-bound).

3. Zero-copy stride handling after `.transpose(1, 2)`
   In `Qwen3Attention.forward`, Q and K arrive as:
       q = self.q_norm(q).transpose(1, 2)  # [batch, num_q_heads, seq_len, head_dim]
       k = self.k_norm(k).transpose(1, 2)  # [batch, num_kv_heads, seq_len, head_dim]
   Because of `.transpose(1, 2)`, `q` and `k` are non-contiguous views.
   Rather than calling `.contiguous()` (which would trigger an extra full-tensor
   device copy before RoPE even starts), we pass each tensor's `(b, h, s, d)`
   strides directly into `_rope_kernel`. The kernel computes exact element
   offsets on the fly and writes out contiguous `[batch, num_heads, seq_len, head_dim]`
   output tensors ready for SDPA and KV-cache updates.
===============================================================================
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Reference NeoX half-split rotation: [x1, x2] -> [-x2, x1]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch fallback matching `press/model/qwen3.py`'s `apply_rotary_pos_emb`."""
    # q, k: [batch, num_heads, seq_len, head_dim]
    # cos, sin: [batch, seq_len, head_dim] -> [batch, 1, seq_len, head_dim]
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    q_embed = (q * cos_u) + (_rotate_half(q) * sin_u)
    k_embed = (k * cos_u) + (_rotate_half(k) * sin_u)
    return q_embed, k_embed


if _HAS_TRITON:

    @triton.jit
    def _rope_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        seq_len,
        num_q_heads,
        half_dim,
        # Input Q strides: [batch, num_q_heads, seq_len, head_dim]
        q_stride_b,
        q_stride_h,
        q_stride_s,
        q_stride_d,
        # Input K strides: [batch, num_kv_heads, seq_len, head_dim]
        k_stride_b,
        k_stride_h,
        k_stride_s,
        k_stride_d,
        # Cos strides: [batch, seq_len, head_dim]
        cos_stride_b,
        cos_stride_s,
        cos_stride_d,
        # Sin strides: [batch, seq_len, head_dim]
        sin_stride_b,
        sin_stride_s,
        sin_stride_d,
        # Output Q strides: [batch, num_q_heads, seq_len, head_dim]
        qo_stride_b,
        qo_stride_h,
        qo_stride_s,
        qo_stride_d,
        # Output K strides: [batch, num_kv_heads, seq_len, head_dim]
        ko_stride_b,
        ko_stride_h,
        ko_stride_s,
        ko_stride_d,
        BLOCK_HALF: tl.constexpr,
    ) -> None:
        # REVIEW GUIDE (2D grid fusion):
        # Axis 0 flattens (batch, seq_len) into `total_tokens`.
        # Axis 1 spans `num_q_heads + num_kv_heads`, so Q and K are rotated
        # together in a single kernel launch.
        pid_tok = tl.program_id(0)
        pid_head = tl.program_id(1)

        b = (pid_tok // seq_len).to(tl.int64)
        s = (pid_tok % seq_len).to(tl.int64)

        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < half_dim

        # REVIEW GUIDE (NeoX half-split):
        # `cos` and `sin` duplicate [:half_dim] into [half_dim:], so we only
        # need to load the first `half_dim` frequencies once per (b, s) head.
        cos_base = b * cos_stride_b + s * cos_stride_s
        sin_base = b * sin_stride_b + s * sin_stride_s
        c = tl.load(cos_ptr + cos_base + offs * cos_stride_d, mask=mask, other=0.0).to(tl.float32)
        sn = tl.load(sin_ptr + sin_base + offs * sin_stride_d, mask=mask, other=0.0).to(tl.float32)

        # REVIEW GUIDE (stride-aware indexing):
        # Using explicit (b, h, s, d) strides reads directly from non-contiguous
        # `.transpose(1, 2)` views without a preceding `.contiguous()` copy.
        if pid_head < num_q_heads:
            h = pid_head.to(tl.int64)
            in_base = b * q_stride_b + h * q_stride_h + s * q_stride_s
            out_base = b * qo_stride_b + h * qo_stride_h + s * qo_stride_s

            x1 = tl.load(q_ptr + in_base + offs * q_stride_d, mask=mask, other=0.0)
            x2 = tl.load(q_ptr + in_base + (offs + half_dim) * q_stride_d, mask=mask, other=0.0)

            x1_f32 = x1.to(tl.float32)
            x2_f32 = x2.to(tl.float32)
            out1 = (x1_f32 * c - x2_f32 * sn).to(x1.dtype)
            out2 = (x2_f32 * c + x1_f32 * sn).to(x2.dtype)

            tl.store(q_out_ptr + out_base + offs * qo_stride_d, out1, mask=mask)
            tl.store(q_out_ptr + out_base + (offs + half_dim) * qo_stride_d, out2, mask=mask)
        else:
            h = (pid_head - num_q_heads).to(tl.int64)
            in_base = b * k_stride_b + h * k_stride_h + s * k_stride_s
            out_base = b * ko_stride_b + h * ko_stride_h + s * ko_stride_s

            x1 = tl.load(k_ptr + in_base + offs * k_stride_d, mask=mask, other=0.0)
            x2 = tl.load(k_ptr + in_base + (offs + half_dim) * k_stride_d, mask=mask, other=0.0)

            x1_f32 = x1.to(tl.float32)
            x2_f32 = x2.to(tl.float32)
            out1 = (x1_f32 * c - x2_f32 * sn).to(x1.dtype)
            out2 = (x2_f32 * c + x1_f32 * sn).to(x2.dtype)

            tl.store(k_out_ptr + out_base + offs * ko_stride_d, out1, mask=mask)
            tl.store(k_out_ptr + out_base + (offs + half_dim) * ko_stride_d, out2, mask=mask)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply NeoX Rotary Position Embedding to Q and K.

    Args:
        q: Query tensor of shape ``[batch, num_q_heads, seq_len, head_dim]``.
        k: Key tensor of shape ``[batch, num_kv_heads, seq_len, head_dim]``.
        cos: Cosine frequencies of shape ``[batch, seq_len, head_dim]``.
        sin: Sine frequencies of shape ``[batch, seq_len, head_dim]``.

    Returns:
        Tuple ``(q_embed, k_embed)`` with the same shapes, dtype, and device
        as ``q`` and ``k``.
    """
    if not (_HAS_TRITON and q.is_cuda and k.is_cuda and cos.is_cuda and sin.is_cuda):
        return _apply_rope_torch(q, k, cos, sin)

    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"Expected 4D q and k tensors, got q.ndim={q.ndim}, k.ndim={k.ndim}")
    if cos.ndim != 3 or sin.ndim != 3:
        raise ValueError(f"Expected 3D cos and sin tensors, got cos.ndim={cos.ndim}, sin.ndim={sin.ndim}")

    batch, num_q_heads, seq_len, head_dim = q.shape
    k_batch, num_kv_heads, k_seq_len, k_head_dim = k.shape
    if (k_batch, k_seq_len, k_head_dim) != (batch, seq_len, head_dim):
        raise ValueError(
            f"Incompatible q shape {tuple(q.shape)} and k shape {tuple(k.shape)}"
        )
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for NeoX RoPE, got {head_dim}")
    if cos.shape != (batch, seq_len, head_dim) or sin.shape != (batch, seq_len, head_dim):
        raise ValueError(
            f"Expected cos/sin shape {(batch, seq_len, head_dim)}, "
            f"got cos={tuple(cos.shape)}, sin={tuple(sin.shape)}"
        )

    q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    k_out = torch.empty(k.shape, dtype=k.dtype, device=k.device)

    total_tokens = batch * seq_len
    total_heads = num_q_heads + num_kv_heads
    if total_tokens == 0 or total_heads == 0 or head_dim == 0:
        return q_out, k_out

    half_dim = head_dim // 2
    block_half = triton.next_power_of_2(half_dim)

    grid = (total_tokens, total_heads)
    _rope_kernel[grid](
        q,
        k,
        cos,
        sin,
        q_out,
        k_out,
        seq_len,
        num_q_heads,
        half_dim,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        cos.stride(0),
        cos.stride(1),
        cos.stride(2),
        sin.stride(0),
        sin.stride(1),
        sin.stride(2),
        q_out.stride(0),
        q_out.stride(1),
        q_out.stride(2),
        q_out.stride(3),
        k_out.stride(0),
        k_out.stride(1),
        k_out.stride(2),
        k_out.stride(3),
        BLOCK_HALF=block_half,
    )
    return q_out, k_out
