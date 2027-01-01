"""Triton PagedAttention decode and KV-cache scatter kernels for Press (Phase 3B).

===============================================================================
REVIEW GUIDE — Triton PagedAttention Decode & KV-Cache Write
===============================================================================

1. Why Replace the Phase 2 Python Gather Loop?
   - In Phase 2's eager PyTorch decode path, every attention layer paid three
     expensive overheads on every single decode step:
       (a) Per-sequence Python loop: launching separate PyTorch ops for each
           active sequence `b in range(batch_size)` adds CPU launch overhead
           that grows linearly with batch size.
       (b) `get_kv_for_sequence` HBM copies: gathering scattered physical KV
           pages (`block_tables[b]`) into a contiguous `[kv_heads, ctx_len, D]`
           buffer reads every cached K/V token from HBM and writes a full copy
           back to HBM before attention even starts.
       (c) `repeat_interleave` GQA copies: expanding `num_kv_heads` to
           `num_q_heads` (e.g., 8 -> 16 for Qwen3-1.7B, a 2x expansion; or
           8 -> 32 for Llama-3-8B, a 4x expansion) allocates and writes yet
           another full copy of K and V in HBM.
   - `_paged_attention_decode_kernel` collapses the entire batch and all query
     heads into ONE single 2D Triton launch `(batch_size, num_q_heads)` that
     streams K and V directly out of the paged physical blocks in-place—zero
     gather buffers, zero `repeat_interleave` buffers, and zero per-sequence
     Python loops.
   - Similarly, `_store_kv_cache_kernel` scatters freshly projected K/V tokens
     directly into paged KV blocks using explicit tensor strides, so non-
     contiguous views from `qkv.split` or `apply_rope` never trigger a
     `.contiguous()` HBM copy.

2. How FlashAttention Online Softmax Computes Exact Attention in 1 Pass
   - Standard attention requires two passes over the KV sequence (or storing
     the full `[ctx_len]` attention-score vector in HBM): first compute
     `m = max_j(s_j)`, then compute `exp(s_j - m)` and its sum `l = sum_j`,
     then multiply by V.
   - Online softmax maintains three running statistics in `fp32` registers
     while streaming through KV pages one block (`KV_BLOCK_SIZE` tokens) at a
     time:
       * `m_i`: running maximum logit seen so far (initialized to `-inf`)
       * `l_i`: running softmax denominator `sum(exp(s_j - m_i))` (init `0.0`)
       * `acc`: running unnormalized output `sum(exp(s_j - m_i) * v_j)`
   - When a new KV page arrives with logits `scores` and local max `block_max`:
       1. Update the global max: `m_new = max(m_i, block_max)`.
       2. Compute the rescaling factor `alpha = exp(m_i - m_new)`. Multiplying
          the previous `l_i` and `acc` by `alpha` mathematically re-bases all
          earlier exponentials from `exp(s_old - m_i)` to `exp(s_old - m_new)`
          because `exp(s_old - m_i) * exp(m_i - m_new) == exp(s_old - m_new)`.
       3. Compute the current page's unnormalized weights
          `p = exp(scores - m_new)` (masked to `0.0` for padding slots beyond
          `context_len`).
       4. Accumulate:
            `l_i = l_i * alpha + sum(p)`
            `acc = acc * alpha + sum(p[:, None] * v_tile)`
            `m_i = m_new`
   - After the final page, a single division `out = acc / l_i` yields the exact
     same result as full-sequence softmax attention without ever materializing
     an attention score matrix in HBM.

3. How Native GQA Works in Triton (Zero `repeat_interleave` Copies)
   - In Grouped-Query Attention, `num_q_heads` query heads share `num_kv_heads`
     key/value heads in contiguous groups of size
     `NUM_KV_GROUPS = num_q_heads // num_kv_heads`.
   - Because each Triton program owns one `(seq_idx, q_head_idx)` pair, it
     simply computes `kv_head_idx = q_head_idx // NUM_KV_GROUPS` and indexes
     directly into `k_cache_layer[phys_block, kv_head_idx, :, :]`.
   - Adjacent query heads in the same group read the exact same KV cache lines
     (benefiting from GPU L2 cache sharing) with zero memory duplication.
===============================================================================
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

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
    def _store_kv_cache_kernel(
        k_ptr,
        v_ptr,
        k_cache_ptr,
        v_cache_ptr,
        slot_mapping_ptr,
        stride_k_t,
        stride_k_h,
        stride_k_d,
        stride_v_t,
        stride_v_h,
        stride_v_d,
        stride_kc_b,
        stride_kc_h,
        stride_kc_s,
        stride_kc_d,
        stride_vc_b,
        stride_vc_h,
        stride_vc_s,
        stride_vc_d,
        stride_slot,
        HEAD_DIM: tl.constexpr,
        BLOCK_SIZE_KV: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Scatter K/V tokens into paged KV-cache slots with zero `.contiguous()` copy."""
        # REVIEW GUIDE: 2D grid `(total_tokens, num_kv_heads)` assigns one
        # program to a single `(token, kv_head)` vector of length `HEAD_DIM`.
        tok_idx = tl.program_id(0).to(tl.int64)
        head_idx = tl.program_id(1).to(tl.int64)

        slot = tl.load(slot_mapping_ptr + tok_idx * stride_slot).to(tl.int64)
        # REVIEW GUIDE: `slot < 0` (conventionally `-1`) marks padding or
        # skipped tokens; exiting early avoids touching the KV cache.
        if slot < 0:
            return

        # Map linear slot index to `(physical_block_id, offset_within_block)`.
        block_id = slot // BLOCK_SIZE_KV
        block_offset = slot % BLOCK_SIZE_KV

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < HEAD_DIM

        # REVIEW GUIDE: Explicit per-dimension strides let us read directly from
        # non-contiguous `qkv.split` / `apply_rope` outputs without copying.
        k_src = k_ptr + tok_idx * stride_k_t + head_idx * stride_k_h + d_offs * stride_k_d
        v_src = v_ptr + tok_idx * stride_v_t + head_idx * stride_v_h + d_offs * stride_v_d

        k_val = tl.load(k_src, mask=d_mask, other=0.0)
        v_val = tl.load(v_src, mask=d_mask, other=0.0)

        k_dst = (
            k_cache_ptr
            + block_id * stride_kc_b
            + head_idx * stride_kc_h
            + block_offset * stride_kc_s
            + d_offs * stride_kc_d
        )
        v_dst = (
            v_cache_ptr
            + block_id * stride_vc_b
            + head_idx * stride_vc_h
            + block_offset * stride_vc_s
            + d_offs * stride_vc_d
        )

        tl.store(k_dst, k_val.to(k_cache_ptr.dtype.element_ty), mask=d_mask)
        tl.store(v_dst, v_val.to(v_cache_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit
    def _paged_attention_decode_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        block_tables_ptr,
        context_lens_ptr,
        out_ptr,
        scale,
        stride_q_b,
        stride_q_h,
        stride_q_d,
        stride_kc_b,
        stride_kc_h,
        stride_kc_s,
        stride_kc_d,
        stride_vc_b,
        stride_vc_h,
        stride_vc_s,
        stride_vc_d,
        stride_bt_b,
        stride_bt_n,
        stride_ctx,
        stride_out_b,
        stride_out_h,
        stride_out_d,
        HEAD_DIM: tl.constexpr,
        KV_BLOCK_SIZE: tl.constexpr,
        NUM_KV_GROUPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused single-launch PagedAttention decode with FlashAttention online softmax."""
        # REVIEW GUIDE: 2D grid `(batch_size, num_q_heads)` launches the entire
        # decode batch in one GPU kernel call—no per-sequence Python loop.
        seq_idx = tl.program_id(0).to(tl.int64)
        q_head_idx = tl.program_id(1).to(tl.int64)

        # REVIEW GUIDE: Native GQA mapping. Query heads sharing a KV group read
        # the exact same physical KV head directly from the cache with zero
        # `repeat_interleave` HBM copies.
        kv_head_idx = q_head_idx // NUM_KV_GROUPS

        ctx_len = tl.load(context_lens_ptr + seq_idx * stride_ctx).to(tl.int32)

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < HEAD_DIM

        # Load the single decode query vector once into fp32 registers and
        # pre-multiply by `scale` so every KV page dot product is already scaled.
        q_ptrs = (
            q_ptr
            + seq_idx * stride_q_b
            + q_head_idx * stride_q_h
            + d_offs * stride_q_d
        )
        q_vec = tl.load(q_ptrs, mask=d_mask, other=0.0).to(tl.float32) * scale

        # REVIEW GUIDE: FlashAttention online-softmax accumulators in fp32
        # registers—no `[ctx_len]` score buffer is ever materialized in HBM.
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        slot_offs = tl.arange(0, KV_BLOCK_SIZE)
        num_blocks_for_seq = (ctx_len + KV_BLOCK_SIZE - 1) // KV_BLOCK_SIZE

        for blk_idx in range(0, num_blocks_for_seq):
            # Look up the physical KV page id from this sequence's block table.
            phys_block = tl.load(
                block_tables_ptr + seq_idx * stride_bt_b + blk_idx * stride_bt_n
            ).to(tl.int64)

            tok_offs = blk_idx * KV_BLOCK_SIZE + slot_offs
            tok_mask = tok_offs < ctx_len
            kv_mask = tok_mask[:, None] & d_mask[None, :]

            # Stream K and V tiles `[KV_BLOCK_SIZE, BLOCK_D]` directly from the
            # physical page—eliminating Phase 2's `get_kv_for_sequence` copies.
            k_ptrs = (
                k_cache_ptr
                + phys_block * stride_kc_b
                + kv_head_idx * stride_kc_h
                + slot_offs[:, None] * stride_kc_s
                + d_offs[None, :] * stride_kc_d
            )
            v_ptrs = (
                v_cache_ptr
                + phys_block * stride_vc_b
                + kv_head_idx * stride_vc_h
                + slot_offs[:, None] * stride_vc_s
                + d_offs[None, :] * stride_vc_d
            )
            k_tile = tl.load(k_ptrs, mask=kv_mask, other=0.0)
            v_tile = tl.load(v_ptrs, mask=kv_mask, other=0.0)

            # Scaled dot-product logits for all tokens in this KV page.
            scores = tl.sum(q_vec[None, :] * k_tile.to(tl.float32), axis=1)
            scores = tl.where(tok_mask, scores, -float("inf"))

            # REVIEW GUIDE: Online softmax update. Rescaling prior `l_i` and
            # `acc` by `alpha = exp(m_i - m_new)` keeps the running sum exact
            # across pages in a single streaming pass over the KV cache.
            block_max = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, block_max)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(tok_mask, tl.exp(scores - m_new), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile.to(tl.float32), axis=0)
            m_i = m_new

        # Final normalization and cast back to output dtype.
        out_vec = (acc / l_i).to(out_ptr.dtype.element_ty)
        out_ptrs = (
            out_ptr
            + seq_idx * stride_out_b
            + q_head_idx * stride_out_h
            + d_offs * stride_out_d
        )
        tl.store(out_ptrs, out_vec, mask=d_mask)


def _store_kv_cache_pytorch(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache_layer: torch.Tensor,
    v_cache_layer: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Pure-PyTorch fallback for scattering K/V tokens into paged KV cache."""
    block_size = k_cache_layer.shape[2]
    slots = slot_mapping.to(dtype=torch.int64)
    valid_mask = slots >= 0
    if not bool(valid_mask.any()):
        return

    valid_slots = slots[valid_mask]
    block_ids = torch.div(valid_slots, block_size, rounding_mode="floor")
    block_offsets = valid_slots % block_size

    k_valid = k[valid_mask].to(dtype=k_cache_layer.dtype)
    v_valid = v[valid_mask].to(dtype=v_cache_layer.dtype)

    # Note: indexing `[block_ids, :, block_offsets, :]` places the advanced-
    # indexed dimension first -> `[num_valid, num_kv_heads, head_dim]`.
    k_cache_layer[block_ids, :, block_offsets, :] = k_valid
    v_cache_layer[block_ids, :, block_offsets, :] = v_valid


def store_kv_cache(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache_layer: torch.Tensor,
    v_cache_layer: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write projected K/V vectors into a single layer's paged KV cache.

    Args:
        k: Key tensor of shape `[total_tokens, num_kv_heads, head_dim]`
            (arbitrary strides allowed).
        v: Value tensor of shape `[total_tokens, num_kv_heads, head_dim]`
            (arbitrary strides allowed).
        k_cache_layer: Layer key cache of shape
            `[num_blocks, num_kv_heads, block_size, head_dim]`.
        v_cache_layer: Layer value cache of shape
            `[num_blocks, num_kv_heads, block_size, head_dim]`.
        slot_mapping: 1D tensor of shape `[total_tokens]` (`int32` or `int64`)
            mapping each token to a flat cache slot
            `block_id * block_size + block_offset`. Entries with `slot < 0`
            (e.g., `-1`) are skipped.
    """
    if k.ndim != 3 or v.ndim != 3:
        raise ValueError(
            f"k and v must be 3D [total_tokens, num_kv_heads, head_dim], "
            f"got {tuple(k.shape)} and {tuple(v.shape)}"
        )
    if k.shape != v.shape:
        raise ValueError(
            f"k and v shapes must match, got {tuple(k.shape)} vs {tuple(v.shape)}"
        )
    if k_cache_layer.ndim != 4 or v_cache_layer.ndim != 4:
        raise ValueError(
            f"k_cache_layer and v_cache_layer must be 4D "
            f"[num_blocks, num_kv_heads, block_size, head_dim], "
            f"got {tuple(k_cache_layer.shape)} and {tuple(v_cache_layer.shape)}"
        )
    if k_cache_layer.shape != v_cache_layer.shape:
        raise ValueError(
            f"k_cache_layer and v_cache_layer shapes must match, "
            f"got {tuple(k_cache_layer.shape)} vs {tuple(v_cache_layer.shape)}"
        )
    if slot_mapping.ndim != 1 or slot_mapping.shape[0] != k.shape[0]:
        raise ValueError(
            f"slot_mapping must have shape ({k.shape[0]},), got {tuple(slot_mapping.shape)}"
        )

    total_tokens, num_kv_heads, head_dim = k.shape
    _, cache_kv_heads, block_size, cache_head_dim = k_cache_layer.shape
    if num_kv_heads != cache_kv_heads or head_dim != cache_head_dim:
        raise ValueError(
            f"k/v head shape ({num_kv_heads}, {head_dim}) does not match cache "
            f"({cache_kv_heads}, {cache_head_dim})"
        )

    if total_tokens == 0:
        return

    if _HAS_TRITON and k.is_cuda:
        block_d = triton.next_power_of_2(head_dim)
        grid = (total_tokens, num_kv_heads)
        _store_kv_cache_kernel[grid](
            k,
            v,
            k_cache_layer,
            v_cache_layer,
            slot_mapping,
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            k_cache_layer.stride(0),
            k_cache_layer.stride(1),
            k_cache_layer.stride(2),
            k_cache_layer.stride(3),
            v_cache_layer.stride(0),
            v_cache_layer.stride(1),
            v_cache_layer.stride(2),
            v_cache_layer.stride(3),
            slot_mapping.stride(0),
            HEAD_DIM=head_dim,
            BLOCK_SIZE_KV=block_size,
            BLOCK_D=block_d,
        )
        return

    _store_kv_cache_pytorch(k, v, k_cache_layer, v_cache_layer, slot_mapping)


def _paged_attention_decode_pytorch(
    q: torch.Tensor,
    k_cache_layer: torch.Tensor,
    v_cache_layer: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Pure-PyTorch fallback for paged decode attention using SDPA."""
    batch_size, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache_layer.shape[1]
    block_size = k_cache_layer.shape[2]
    num_kv_groups = num_q_heads // num_kv_heads

    out = torch.empty_like(q)
    for b in range(batch_size):
        ctx_len = int(context_lens[b].item())
        if ctx_len <= 0:
            raise ValueError(f"context_lens[{b}] must be >= 1, got {ctx_len}")

        num_seq_blocks = (ctx_len + block_size - 1) // block_size
        phys_blocks = block_tables[b, :num_seq_blocks].to(dtype=torch.int64)

        # Gather `[num_seq_blocks, num_kv_heads, block_size, head_dim]`
        # -> `[num_kv_heads, ctx_len, head_dim]`.
        k_seq = (
            k_cache_layer[phys_blocks]
            .transpose(0, 1)
            .reshape(num_kv_heads, num_seq_blocks * block_size, head_dim)[:, :ctx_len, :]
        )
        v_seq = (
            v_cache_layer[phys_blocks]
            .transpose(0, 1)
            .reshape(num_kv_heads, num_seq_blocks * block_size, head_dim)[:, :ctx_len, :]
        )

        if num_kv_groups > 1:
            k_seq = k_seq.repeat_interleave(num_kv_groups, dim=0)
            v_seq = v_seq.repeat_interleave(num_kv_groups, dim=0)

        q_b = q[b].unsqueeze(0).unsqueeze(2)  # [1, num_q_heads, 1, head_dim]
        k_b = k_seq.to(dtype=q.dtype).unsqueeze(0)  # [1, num_q_heads, ctx_len, head_dim]
        v_b = v_seq.to(dtype=q.dtype).unsqueeze(0)  # [1, num_q_heads, ctx_len, head_dim]

        attn_out = F.scaled_dot_product_attention(
            q_b, k_b, v_b, is_causal=False, scale=scale
        )
        out[b] = attn_out[0, :, 0, :]

    return out


def paged_attention_decode(
    q: torch.Tensor,
    k_cache_layer: torch.Tensor,
    v_cache_layer: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Compute single-token decode attention directly over paged KV-cache blocks.

    Args:
        q: Query tensor of shape `[batch_size, num_q_heads, head_dim]`.
        k_cache_layer: Layer key cache of shape
            `[num_blocks, num_kv_heads, block_size, head_dim]`.
        v_cache_layer: Layer value cache of shape
            `[num_blocks, num_kv_heads, block_size, head_dim]`.
        block_tables: Physical block table of shape
            `[batch_size, max_num_blocks]` (`int32` or `int64`).
        context_lens: Number of valid KV tokens per sequence of shape
            `[batch_size]` (`int32` or `int64`, each `>= 1`).
        scale: Softmax attention scale. Defaults to `1.0 / sqrt(head_dim)`.

    Returns:
        Attention output tensor of shape `[batch_size, num_q_heads, head_dim]`
        with the same dtype and device as `q`.
    """
    if q.ndim != 3:
        raise ValueError(
            f"q must be 3D [batch_size, num_q_heads, head_dim], got {tuple(q.shape)}"
        )
    if k_cache_layer.ndim != 4 or v_cache_layer.ndim != 4:
        raise ValueError(
            f"k_cache_layer and v_cache_layer must be 4D "
            f"[num_blocks, num_kv_heads, block_size, head_dim], "
            f"got {tuple(k_cache_layer.shape)} and {tuple(v_cache_layer.shape)}"
        )
    if k_cache_layer.shape != v_cache_layer.shape:
        raise ValueError(
            f"k_cache_layer and v_cache_layer shapes must match, "
            f"got {tuple(k_cache_layer.shape)} vs {tuple(v_cache_layer.shape)}"
        )

    batch_size, num_q_heads, head_dim = q.shape
    _, num_kv_heads, block_size, cache_head_dim = k_cache_layer.shape

    if block_tables.ndim != 2 or block_tables.shape[0] != batch_size:
        raise ValueError(
            f"block_tables must have shape ({batch_size}, max_num_blocks), "
            f"got {tuple(block_tables.shape)}"
        )
    if context_lens.ndim != 1 or context_lens.shape[0] != batch_size:
        raise ValueError(
            f"context_lens must have shape ({batch_size},), got {tuple(context_lens.shape)}"
        )
    if head_dim != cache_head_dim:
        raise ValueError(
            f"q head_dim ({head_dim}) does not match cache head_dim ({cache_head_dim})"
        )
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by "
            f"num_kv_heads ({num_kv_heads})"
        )
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(
            f"KV cache block_size must be a positive power of 2, got {block_size}"
        )

    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    if batch_size == 0:
        return torch.empty_like(q)

    if _HAS_TRITON and q.is_cuda:
        out = torch.empty_like(q)
        num_kv_groups = num_q_heads // num_kv_heads
        block_d = triton.next_power_of_2(head_dim)
        grid = (batch_size, num_q_heads)
        _paged_attention_decode_kernel[grid](
            q,
            k_cache_layer,
            v_cache_layer,
            block_tables,
            context_lens,
            out,
            float(scale),
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k_cache_layer.stride(0),
            k_cache_layer.stride(1),
            k_cache_layer.stride(2),
            k_cache_layer.stride(3),
            v_cache_layer.stride(0),
            v_cache_layer.stride(1),
            v_cache_layer.stride(2),
            v_cache_layer.stride(3),
            block_tables.stride(0),
            block_tables.stride(1),
            context_lens.stride(0),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            HEAD_DIM=head_dim,
            KV_BLOCK_SIZE=block_size,
            NUM_KV_GROUPS=num_kv_groups,
            BLOCK_D=block_d,
        )
        return out

    return _paged_attention_decode_pytorch(
        q, k_cache_layer, v_cache_layer, block_tables, context_lens, float(scale)
    )


__all__ = ["store_kv_cache", "paged_attention_decode"]
