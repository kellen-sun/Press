"""Fused Triton SwiGLU activation kernel for the Press LLM inference engine.

================================================================================
REVIEW GUIDE — Fused SwiGLU Kernel
================================================================================
1. Why fuse SwiGLU instead of calling `F.silu(gate) * up` in PyTorch?
   In eager PyTorch, `gate, up = gate_up.chunk(2, dim=-1); F.silu(gate) * up`
   launches two separate elementwise GPU kernels and round-trips an intermediate
   tensor through High Bandwidth Memory (HBM):
     - Kernel 1 (`F.silu(gate)`): reads `gate` from HBM (N elements), computes
       `gate * sigmoid(gate)`, and writes a temporary `silu_gate` tensor back
       to HBM (N elements).
     - Kernel 2 (`silu_gate * up`): reads `silu_gate` (N) and `up` (N) from HBM,
       multiplies them, and writes `out` (N) to HBM.
     Total HBM traffic (unfused): 3 reads + 2 writes = 5N elements.

   SwiGLU is strictly memory-bandwidth-bound (very low arithmetic intensity: a
   handful of FLOPs per element). By fusing both operations into a single Triton
   kernel:
     - Each program reads `gate` (N) and `up` (N) from HBM once, computes
       `silu(gate) * up` entirely in on-chip SRAM/registers, and writes `out`
       (N) to HBM once.
     Total HBM traffic (fused): 2 reads + 1 write = 3N elements (~40% less HBM
     traffic and 1 kernel launch instead of 2).

2. How does the 2D grid `(num_rows, cdiv(hidden, BLOCK_SIZE))` map to GPU
   thread blocks (Triton programs)?
   - Leading dimensions `[..., 2 * hidden]` (e.g. `[batch, seq_len, 12288]` for
     Qwen3-1.7B, where `hidden = 6144`) are flattened to `[num_rows, 2 * hidden]`,
     so each row represents one token's concatenated `[gate | up]` vector.
   - `axis=0` (`row_idx = tl.program_id(0)`) selects which token row a GPU
     thread block processes.
   - `axis=1` (`col_block_idx = tl.program_id(1)`) selects which contiguous
     chunk of `BLOCK_SIZE` (e.g., 1024) channels along `hidden` that thread
     block owns.
   - Splitting along both rows and columns exposes ample parallelism even for
     small decode batches (`num_rows = 1` still launches `cdiv(6144, 1024) = 6`
     blocks) while keeping every load/store coalesced along the inner dimension.

3. Why compute `tl.sigmoid` (and the multiply) in `fp32` before casting back?
   - `tl.sigmoid(x) = 1 / (1 + exp(-x))` involves an exponential and reciprocal.
     In `fp16`/`bf16`, `bf16` has only 7 mantissa bits (significant rounding
     error) and `fp16` has limited exponent range (easy overflow/underflow in
     `exp(-x)`).
   - Triton's `tl.sigmoid` also requires `fp32` (or `fp64`) inputs on most GPU
     targets. Upcasting `gate` and `up` to `tl.float32` in registers is
     essentially free on modern GPUs compared to HBM latency, preserves
     numerical accuracy, and casts cleanly back to `out_ptr.dtype.element_ty`
     (`fp16`/`bf16`/`fp32`) right before storing to HBM.
================================================================================
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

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
    def _swiglu_kernel(
        gate_up_ptr,
        out_ptr,
        stride_in_row,
        stride_out_row,
        hidden,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Fused SwiGLU kernel: out[row, col] = silu(gate[row, col]) * up[row, col].

        Input layout:  gate_up has shape [num_rows, 2 * hidden] (row-major).
                       gate is columns [0, hidden), up is columns [hidden, 2 * hidden).
        Output layout: out has shape [num_rows, hidden] (row-major).
        """
        # REVIEW GUIDE — 2D Grid Mapping:
        # program_id(0) indexes the flattened token row in [0, num_rows).
        # program_id(1) indexes the channel tile in [0, cdiv(hidden, BLOCK_SIZE)).
        # Cast row_idx to int64 before multiplying by row strides to avoid int32
        # pointer-offset overflow on large [batch * seq_len, 2 * hidden] tensors.
        row_idx = tl.program_id(axis=0).to(tl.int64)
        col_block_idx = tl.program_id(axis=1)

        # Contiguous column indices within this block's tile of [0, hidden).
        col_offsets = col_block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        # Boundary mask guards the tail tile when `hidden` is not a multiple of BLOCK_SIZE.
        mask = col_offsets < hidden

        # Compute base pointers for this token row in input and output tensors.
        in_row_ptr = gate_up_ptr + row_idx * stride_in_row
        out_row_ptr = out_ptr + row_idx * stride_out_row

        # REVIEW GUIDE — Single Fused HBM Pass:
        # Load both halves (`gate` from [row, col] and `up` from [row, hidden + col])
        # directly into registers; no intermediate `silu(gate)` tensor ever touches HBM.
        gate = tl.load(in_row_ptr + col_offsets, mask=mask, other=0.0)
        up = tl.load(in_row_ptr + hidden + col_offsets, mask=mask, other=0.0)

        # REVIEW GUIDE — FP32 Compute for Sigmoid & Product:
        # Compute silu(gate) = gate * sigmoid(gate) and multiply by `up` in fp32 to
        # prevent fp16 overflow / bf16 precision loss in exp(-x), then cast back to
        # the output tensor's element dtype (fp16/bf16/fp32) for the single HBM store.
        gate_f32 = gate.to(tl.float32)
        silu_gate = gate_f32 * tl.sigmoid(gate_f32)
        res = (silu_gate * up.to(tl.float32)).to(out_ptr.dtype.element_ty)

        tl.store(out_row_ptr + col_offsets, res, mask=mask)


def _swiglu_pytorch(gate_up: torch.Tensor) -> torch.Tensor:
    """Reference PyTorch SwiGLU fallback for CPU or environments without Triton."""
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


def swiglu_from_gate_up(gate_up: torch.Tensor) -> torch.Tensor:
    """Apply fused SwiGLU activation to a concatenated `[gate, up]` projection.

    Args:
        gate_up: Tensor of shape `[..., 2 * intermediate_size]`
            (e.g., `[batch, seq_len, 12288]` for Qwen3-1.7B).

    Returns:
        Tensor of shape `[..., intermediate_size]` with the same dtype and
        device as `gate_up`, containing `silu(gate) * up`.
    """
    if gate_up.ndim < 1:
        raise ValueError(f"Expected gate_up with at least 1 dimension, got shape {tuple(gate_up.shape)}")
    last_dim = gate_up.shape[-1]
    if last_dim % 2 != 0:
        raise ValueError(f"Last dimension of gate_up must be even (2 * intermediate_size), got {last_dim}")

    if not (_HAS_TRITON and gate_up.is_cuda):
        return _swiglu_pytorch(gate_up)

    orig_shape = gate_up.shape
    hidden = last_dim // 2
    num_rows = gate_up.numel() // last_dim

    if num_rows == 0 or hidden == 0:
        return torch.empty((*orig_shape[:-1], hidden), device=gate_up.device, dtype=gate_up.dtype)

    # Flatten leading dimensions to [num_rows, 2 * hidden] (contiguous for coalesced loads).
    gate_up_2d = gate_up.contiguous().view(num_rows, last_dim)
    out = torch.empty((num_rows, hidden), device=gate_up.device, dtype=gate_up.dtype)

    BLOCK_SIZE = 1024
    grid = (num_rows, triton.cdiv(hidden, BLOCK_SIZE))
    _swiglu_kernel[grid](
        gate_up_2d,
        out,
        gate_up_2d.stride(0),
        out.stride(0),
        hidden,
        BLOCK_SIZE=BLOCK_SIZE,
    )

    return out.view(*orig_shape[:-1], hidden)
