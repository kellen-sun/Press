"""Triton RMSNorm and Fused Residual-Add + RMSNorm kernels for Press.

===============================================================================
REVIEW GUIDE — Triton RMSNorm & Fused Residual-Add + RMSNorm
===============================================================================

1. Why 1 Triton Program (Thread Block) Per Row?
   - RMSNorm reduces across the entire hidden dimension `N` (e.g., `N = 2048`
     for Qwen3-1.7B layer norms, or `N = 128` for Qwen3 QK-Norm):
         y = (x / sqrt(mean(x^2) + eps)) * weight
   - Launching a 1D grid `(num_rows,)` assigns one Triton program to one
     complete token vector of length `N`.
   - For `N = 2048` in `fp32`, a single row is only `2048 * 4 bytes = 8 KB`,
     which fits comfortably inside fast on-chip SRAM / thread-block registers.
   - Because the entire row stays resident in registers, the `tl.sum` reduction
     and the subsequent elementwise normalization happen with zero intermediate
     global memory (HBM) traffic and no cross-block synchronization.

2. Why Fuse `residual + x` with `RMSNorm`? (56 HBM Round-Trips Saved/Step)
   - In a Transformer decoder layer (Pre-Norm architecture like Qwen3-1.7B),
     there are 2 residual-add + RMSNorm transitions per layer:
       (a) `residual + attn_out` -> `post_attention_layernorm` (into MLP)
       (b) `residual + mlp_out`  -> next layer's `input_layernorm` (or final
           `model.norm` after the last layer)
   - Across Qwen3-1.7B's 28 layers, that is `28 * 2 = 56` residual+norm
     boundaries per decode step.
   - Unfused, PyTorch launches an elementwise `add` kernel that writes
     `h = x + residual` to HBM, and then launches a separate `rmsnorm` kernel
     that immediately reads `h` back from HBM.
   - Because decode-phase LLM inference is heavily memory-bandwidth bound,
     fusing the add and norm into `_fused_add_rmsnorm_kernel` computes
     `h = x + residual` in fp32 registers, writes `h` to `updated_residual`
     once, and immediately normalizes `h` from registers—eliminating 56 HBM
     round-trips (and 56 kernel launches) per generated token.

3. Why `BLOCK_SIZE = triton.next_power_of_2(N)` + `mask = cols < N`?
   - Triton's vector instructions, warp shuffles, and `tl.arange(0, BLOCK_SIZE)`
     require every tensor tile dimension (`BLOCK_SIZE`) to be a compile-time
     power of 2 (`tl.constexpr`).
   - When `N` is not a power of 2 (e.g., `N = 1536`, `N = 3072`, or arbitrary
     head/hidden sizes), rounding up via `triton.next_power_of_2(N)` pads the
     in-register tile to the next power of 2.
   - Pairing `cols = tl.arange(0, BLOCK_SIZE)` with `mask = cols < N` and
     `other=0.0` on `tl.load` prevents out-of-bounds memory accesses AND
     ensures padded lanes contribute `0.0` to `tl.sum(x_f32 * x_f32, axis=0)`,
     while dividing by the true `N` (not `BLOCK_SIZE`) keeps the mean exact.
===============================================================================
"""

from __future__ import annotations

import torch

# Guard Triton imports so CPU-only environments (e.g., macOS development and
# unit-testing machines) can import this module cleanly and fall back to PyTorch.
try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _rmsnorm_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_x_row,
        stride_y_row,
        N,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Row-wise RMSNorm kernel: 1 Triton program owns 1 full row of length N."""
        # REVIEW GUIDE: 1D grid `(num_rows,)` -> each program handles one token
        # row, keeping all `N` elements in on-chip registers for the reduction.
        row_idx = tl.program_id(0).to(tl.int64)

        # REVIEW GUIDE: `BLOCK_SIZE` must be a power-of-2 `tl.constexpr`.
        # `mask = cols < N` guards against OOB reads/writes when N is not a
        # power of 2, and `other=0.0` keeps padded lanes neutral in `tl.sum`.
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N

        x_val = tl.load(X_ptr + row_idx * stride_x_row + cols, mask=mask, other=0.0)
        w_val = tl.load(W_ptr + cols, mask=mask, other=0.0)

        # Compute variance and reciprocal std in fp32 to match HF Qwen3RMSNorm
        # numerical precision, then cast back to input dtype before scaling.
        x_f32 = x_val.to(tl.float32)
        var = tl.sum(x_f32 * x_f32, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        out = (x_f32 * rstd).to(x_val.dtype) * w_val

        tl.store(Y_ptr + row_idx * stride_y_row + cols, out, mask=mask)

    @triton.jit
    def _fused_add_rmsnorm_kernel(
        X_ptr,
        R_ptr,
        W_ptr,
        Y_ptr,
        R_out_ptr,
        stride_x_row,
        stride_r_row,
        stride_y_row,
        stride_r_out_row,
        N,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Fused Residual-Add + RMSNorm kernel: avoids re-reading `x + residual` from HBM."""
        row_idx = tl.program_id(0).to(tl.int64)

        # REVIEW GUIDE: Power-of-2 tile width with `mask = cols < N` handles
        # both power-of-2 (e.g., 128, 2048) and non-power-of-2 hidden sizes.
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N

        x_val = tl.load(X_ptr + row_idx * stride_x_row + cols, mask=mask, other=0.0)
        r_val = tl.load(R_ptr + row_idx * stride_r_row + cols, mask=mask, other=0.0)
        w_val = tl.load(W_ptr + cols, mask=mask, other=0.0)

        # REVIEW GUIDE: Fusing `h = x + residual` with RMSNorm keeps `h_f32`
        # resident in registers after storing `updated_residual` to HBM,
        # eliminating the HBM round-trip between residual add and RMSNorm
        # (56 round-trips saved per decode step across Qwen3-1.7B's 28 layers).
        h_f32 = x_val.to(tl.float32) + r_val.to(tl.float32)
        h_out = h_f32.to(x_val.dtype)
        tl.store(R_out_ptr + row_idx * stride_r_out_row + cols, h_out, mask=mask)

        # Normalize directly from `h_f32` in registers with zero extra HBM read.
        var = tl.sum(h_f32 * h_f32, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        normed = (h_f32 * rstd).to(x_val.dtype) * w_val

        tl.store(Y_ptr + row_idx * stride_y_row + cols, normed, mask=mask)


def _num_warps_for_block(block_size: int) -> int:
    """Choose a balanced warp count based on the power-of-2 row block size."""
    if block_size <= 1024:
        return 4
    if block_size <= 4096:
        return 8
    return 16


def _rmsnorm_pytorch(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Exact fp32-variance PyTorch fallback matching HF Qwen3RMSNorm."""
    input_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    var = x_f32.pow(2).mean(dim=-1, keepdim=True)
    normed = (x_f32 * torch.rsqrt(var + eps)).to(input_dtype)
    return (normed * weight).to(input_dtype)


def _fused_add_rmsnorm_pytorch(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32-accumulation PyTorch fallback for fused residual-add + RMSNorm."""
    input_dtype = x.dtype
    h_f32 = x.to(torch.float32) + residual.to(torch.float32)
    updated_residual = h_f32.to(input_dtype)
    var = h_f32.pow(2).mean(dim=-1, keepdim=True)
    normed = (h_f32 * torch.rsqrt(var + eps)).to(input_dtype)
    return (normed * weight).to(input_dtype), updated_residual


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply RMSNorm over the last dimension of `x`.

    Supports arbitrary leading dimensions `[..., hidden_size]` (e.g.,
    `[batch, num_heads, seq_len, head_dim]` for Qwen3 QK-Norm or
    `[batch, seq_len, hidden_size]` for layer norms) and preserves output
    shape, dtype, and device.
    """
    if weight.ndim != 1:
        raise ValueError(f"Expected 1D weight tensor, got shape {tuple(weight.shape)}")
    if x.ndim == 0 or x.shape[-1] != weight.shape[0]:
        raise ValueError(
            f"Last dimension of x ({x.shape[-1] if x.ndim > 0 else 'scalar'}) "
            f"must match weight length ({weight.shape[0]})"
        )

    if x.numel() == 0:
        return torch.empty_like(x)

    if _HAS_TRITON and x.is_cuda and weight.is_cuda:
        orig_shape = x.shape
        N = orig_shape[-1]
        x_2d = x.contiguous().reshape(-1, N)
        w_1d = weight.contiguous()
        num_rows = x_2d.shape[0]

        out_2d = torch.empty_like(x_2d)
        block_size = triton.next_power_of_2(N)
        num_warps = _num_warps_for_block(block_size)

        _rmsnorm_kernel[(num_rows,)](
            x_2d,
            w_1d,
            out_2d,
            x_2d.stride(0),
            out_2d.stride(0),
            N,
            eps,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        return out_2d.reshape(orig_shape)

    return _rmsnorm_pytorch(x, weight, eps)


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `updated_residual = x + residual` and `normed = RMSNorm(updated_residual, weight, eps)`.

    Returns `(normed, updated_residual)` as new tensors (without mutating
    caller inputs) while eliminating the intermediate HBM read of
    `updated_residual` inside the Triton kernel.

    Supports arbitrary leading dimensions `[..., hidden_size]` and preserves
    output shape, dtype, and device.
    """
    if x.shape != residual.shape:
        raise ValueError(
            f"Shape mismatch: x has shape {tuple(x.shape)} "
            f"but residual has shape {tuple(residual.shape)}"
        )
    if weight.ndim != 1:
        raise ValueError(f"Expected 1D weight tensor, got shape {tuple(weight.shape)}")
    if x.ndim == 0 or x.shape[-1] != weight.shape[0]:
        raise ValueError(
            f"Last dimension of x ({x.shape[-1] if x.ndim > 0 else 'scalar'}) "
            f"must match weight length ({weight.shape[0]})"
        )

    if x.numel() == 0:
        return torch.empty_like(x), torch.empty_like(residual)

    if _HAS_TRITON and x.is_cuda and residual.is_cuda and weight.is_cuda:
        orig_shape = x.shape
        N = orig_shape[-1]
        x_2d = x.contiguous().reshape(-1, N)
        r_2d = residual.contiguous().reshape(-1, N)
        w_1d = weight.contiguous()
        num_rows = x_2d.shape[0]

        normed_2d = torch.empty_like(x_2d)
        updated_res_2d = torch.empty_like(x_2d)
        block_size = triton.next_power_of_2(N)
        num_warps = _num_warps_for_block(block_size)

        _fused_add_rmsnorm_kernel[(num_rows,)](
            x_2d,
            r_2d,
            w_1d,
            normed_2d,
            updated_res_2d,
            x_2d.stride(0),
            r_2d.stride(0),
            normed_2d.stride(0),
            updated_res_2d.stride(0),
            N,
            eps,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        return normed_2d.reshape(orig_shape), updated_res_2d.reshape(orig_shape)

    return _fused_add_rmsnorm_pytorch(x, residual, weight, eps)
