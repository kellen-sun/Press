"""CUDA Graph capture and replay for batched decode in Press (Phase 4).

===============================================================================
REVIEW GUIDE — CUDA Graphs for Decode
===============================================================================

1. Why CUDA Graphs Eliminate ~15-20 ms/step of Launch Overhead
   - During autoregressive decode, each step processes just 1 token per active
     sequence (batch sizes 1..32). Every individual GPU kernel (RMSNorm, GEMM,
     RoPE, KV-cache scatter, PagedAttention, SwiGLU) executes in microseconds,
     so the GPU finishes work faster than the Python interpreter and PyTorch
     dispatcher can enqueue the next kernel.
   - Across Qwen3-1.7B's 28 decoder layers (~10+ kernel launches per layer =
     ~300+ launches/step), CPU-side Python dispatch + Triton/cuBLAS launch
     overhead alone costs ~15-20 ms per decode step—making small-batch decode
     severely CPU-bound even with fused Triton kernels.
   - A CUDA Graph records the entire sequence of ~300 GPU kernel launches and
     their dependencies once into an executable graph on the GPU driver. On
     subsequent decode steps, `graph.replay()` submits the entire 28-layer
     forward pass in a SINGLE driver call (~0.05 ms CPU overhead), letting the
     GPU run back-to-back at memory-bandwidth speed.

2. Why Static Buffers + Descending Capture Order + Shared `graph_pool`
   - Fixed memory addresses: CUDA Graphs bake exact GPU pointer addresses into
     the recorded kernel launch arguments. Therefore we pre-allocate static
     input/output buffers (`input_ids`, `positions`, `slot_mapping`,
     `block_tables`, `context_lens`, `logits`) sized for `max_batch_size`, and
     every replay copies the current step's dynamic inputs into slices `[:bsz]`
     of those fixed buffers before calling `replay()`.
   - Shared `graph_pool`: Each captured graph allocates intermediate activation
     tensors (e.g., QKV projections, MLP intermediates). Passing a single
     `torch.cuda.graphs.graph_pool_handle()` to every `torch.cuda.graph(...)`
     context lets all batch-size graphs share the same underlying GPU memory
     pool instead of reserving separate activation memory per bucket.
   - Descending capture order (largest batch size first, standard vLLM
     practice): Capturing `max_batch_size` first causes the shared `graph_pool`
     to allocate peak intermediate buffer memory up front; smaller batch-size
     graphs then reuse those already-allocated blocks with zero fragmentation
     and minimal extra VRAM.

3. Why `slot_mapping = -1` for Padded Rows Protects the KV Cache
   - Because CUDA Graphs require fixed tensor shapes, a dynamic batch of size
     `bsz` (e.g., 5) is padded up to the nearest captured bucket `graph_bsz`
     (e.g., 8).
   - For the padded rows `[bsz:graph_bsz]`, we fill safe dummy values:
     `input_ids=0`, `positions=0`, `block_tables=0`, `context_lens=1`, and
     critically `slot_mapping=-1`.
   - Inside `_store_kv_cache_kernel`, any token with `slot < 0` exits
     immediately without writing to `k_cache` or `v_cache`. This guarantees
     padded dummy rows never corrupt real sequences' KV blocks (including
     block 0!), while `context_lens=1` and `block_tables=0` keep the dummy
     PagedAttention reads strictly in-bounds.

4. Why `.item()` Syncs and Dynamic `torch.tensor(...)` Allocations Are Forbidden
   - During `torch.cuda.graph(...)` stream capture, CUDA records GPU work
     asynchronously without executing it.
   - Any CPU-GPU synchronization (such as `tensor.max().item()` in lazy RoPE
     cache resizing) immediately raises a CUDA capture error because the host
     cannot read a GPU value that has not executed yet. Calling
     `rotary_emb.ensure_cache(max_position_embeddings, device)` before capture
     eliminates that sync.
   - Any host-to-device copy from a Python list (such as
     `torch.tensor(paged_ctx.q_lens, device=device)`) triggers a synchronizing
     H2D allocation/transfer that is illegal or breaks graph replay. During
     decode every sequence has `q_len == 1`, so `Qwen3ForCausalLM.forward`
     skips `q_lens` indexing completely.
===============================================================================
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from press.model.qwen3 import PagedAttentionContext, Qwen3ForCausalLM

if TYPE_CHECKING:
    from press.engine.kv_cache import PagedKVCache


class CUDAGraphRunner:
    """Captures and replays CUDA Graphs for fixed-size batched decode buckets."""

    def __init__(
        self,
        model: Qwen3ForCausalLM,
        kv_cache: PagedKVCache,
        max_num_seqs: int,
        max_blocks_per_seq: int,
        batch_sizes: list[int] | None = None,
    ) -> None:
        if max_num_seqs <= 0:
            raise ValueError(f"max_num_seqs must be > 0, got {max_num_seqs}")
        if max_blocks_per_seq <= 0:
            raise ValueError(f"max_blocks_per_seq must be > 0, got {max_blocks_per_seq}")

        if batch_sizes is None:
            resolved = [b for b in (1, 2, 4, 8, 16, 32) if b <= max_num_seqs]
            if max_num_seqs not in resolved:
                resolved.append(max_num_seqs)
        else:
            resolved = [b for b in batch_sizes if b > 0]
            if not resolved:
                raise ValueError("batch_sizes must contain at least one positive integer")

        self.model = model
        self.kv_cache = kv_cache
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype

        self.batch_sizes: list[int] = sorted(set(resolved))
        self.max_batch_size: int = max(self.batch_sizes)
        self.max_blocks_per_seq: int = max_blocks_per_seq

        # REVIEW GUIDE (Static GPU Buffers):
        # Pre-allocate all decode inputs and output logits at `max_batch_size`
        # so every captured graph binds permanently to slices `[:bsz]` of these
        # fixed GPU memory addresses.
        self.input_ids = torch.zeros(self.max_batch_size, dtype=torch.long, device=self.device)
        self.positions = torch.zeros(self.max_batch_size, dtype=torch.long, device=self.device)
        self.slot_mapping = torch.full(
            (self.max_batch_size,), -1, dtype=torch.long, device=self.device
        )
        self.block_tables = torch.zeros(
            (self.max_batch_size, self.max_blocks_per_seq), dtype=torch.int32, device=self.device
        )
        self.context_lens = torch.ones(self.max_batch_size, dtype=torch.int32, device=self.device)
        self.logits = torch.empty(
            (self.max_batch_size, model.config.vocab_size), dtype=self.dtype, device=self.device
        )

        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.graph_pool = None

    def pick_batch_size(self, bsz: int) -> int | None:
        """Return the smallest captured batch-size bucket >= `bsz`, or `None`."""
        if bsz <= 0:
            return None
        for b in self.batch_sizes:
            if b >= bsz:
                return b
        return None

    def can_replay(self, bsz: int, num_blocks: int) -> bool:
        """Return True if a captured graph can handle `(bsz, num_blocks)`."""
        graph_bsz = self.pick_batch_size(bsz)
        return (
            graph_bsz is not None
            and graph_bsz in self.graphs
            and num_blocks <= self.max_blocks_per_seq
        )

    @torch.inference_mode()
    def capture(self) -> None:
        """Warm up and capture CUDA Graphs for all configured batch sizes."""
        if self.device.type != "cuda":
            return

        # REVIEW GUIDE (Eliminate `.item()` Sync Before Capture):
        # Pre-populate the RoPE cos/sin table to `max_position_embeddings` on
        # GPU so `RotaryEmbedding.forward` takes the zero-sync fast path and
        # never calls `positions.max().item()` or allocates during capture.
        self.model.model.rotary_emb.ensure_cache(
            self.model.config.max_position_embeddings, self.device
        )

        # Initialize static buffers with safe dummy values (`slot_mapping=-1`
        # ensures `store_kv_cache` skips writing during warmup & capture).
        self.input_ids.zero_()
        self.positions.zero_()
        self.slot_mapping.fill_(-1)
        self.block_tables.zero_()
        self.context_lens.fill_(1)

        # REVIEW GUIDE (Shared Pool + Descending Capture Order):
        # One shared `graph_pool` lets all buckets reuse the same intermediate
        # activation buffers; capturing largest-first reserves peak memory once.
        self.graph_pool = torch.cuda.graphs.graph_pool_handle()
        self.graphs.clear()

        for bsz in reversed(self.batch_sizes):
            paged_ctx = PagedAttentionContext(
                kv_cache=self.kv_cache,
                is_prefill=False,
                slot_mapping=self.slot_mapping[:bsz],
                q_lens=[1] * bsz,
                kv_lens=[1] * bsz,
                block_tables=[],
                block_tables_tensor=self.block_tables[:bsz],
                context_lens_tensor=self.context_lens[:bsz],
            )

            # Eager warmup compiles/caches Triton kernels and cuBLAS workspaces
            # before stream capture begins.
            for _ in range(2):
                out = self.model(
                    input_ids=self.input_ids[:bsz],
                    positions=self.positions[:bsz],
                    paged_ctx=paged_ctx,
                    last_token_only=True,
                )
                self.logits[:bsz].copy_(out)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.graph_pool):
                out = self.model(
                    input_ids=self.input_ids[:bsz],
                    positions=self.positions[:bsz],
                    paged_ctx=paged_ctx,
                    last_token_only=True,
                )
                self.logits[:bsz].copy_(out)
            self.graphs[bsz] = g

    @torch.inference_mode()
    def replay(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Copy dynamic decode inputs into static buffers, replay graph, return logits."""
        bsz = input_ids.shape[0]
        graph_bsz = self.pick_batch_size(bsz)
        if graph_bsz is None or graph_bsz not in self.graphs:
            raise ValueError(
                f"No captured CUDA Graph available for batch size {bsz} "
                f"(captured buckets: {sorted(self.graphs.keys())})"
            )

        num_blocks = block_tables.shape[1]
        if num_blocks > self.max_blocks_per_seq:
            raise ValueError(
                f"block_tables has {num_blocks} columns, exceeding "
                f"max_blocks_per_seq={self.max_blocks_per_seq}"
            )

        # Copy real batch inputs into the prefix `[:bsz]` of static buffers.
        self.input_ids[:bsz].copy_(input_ids)
        self.positions[:bsz].copy_(positions)
        self.slot_mapping[:bsz].copy_(slot_mapping)
        self.block_tables[:bsz, :num_blocks].copy_(block_tables)
        if num_blocks < self.max_blocks_per_seq:
            self.block_tables[:bsz, num_blocks:].zero_()
        self.context_lens[:bsz].copy_(context_lens)

        # REVIEW GUIDE (Padding Safety):
        # Pad unused rows `[bsz:graph_bsz]` with `slot_mapping = -1` so
        # `store_kv_cache` skips them and never corrupts any KV block, while
        # `context_lens = 1` and `block_tables = 0` keep attention reads valid.
        if bsz < graph_bsz:
            self.input_ids[bsz:graph_bsz].zero_()
            self.positions[bsz:graph_bsz].zero_()
            self.slot_mapping[bsz:graph_bsz].fill_(-1)
            self.block_tables[bsz:graph_bsz].zero_()
            self.context_lens[bsz:graph_bsz].fill_(1)

        self.graphs[graph_bsz].replay()
        return self.logits[:bsz]
