from __future__ import annotations

import torch

from press.model.config import Qwen3Config


class StaticKVCache:
    """Pre-allocated contiguous KV cache for Phase 1 single/batched decode.

    Shape per tensor: [num_layers, batch_size, num_kv_heads, max_seq_len, head_dim]
    """

    def __init__(
        self,
        config: Qwen3Config,
        batch_size: int,
        max_seq_len: int,
        device: str | torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.max_seq_len = max_seq_len
        shape = (
            config.num_hidden_layers,
            batch_size,
            config.num_key_value_heads,
            max_seq_len,
            config.head_dim,
        )
        self.k_cache = torch.empty(shape, device=device, dtype=dtype)
        self.v_cache = torch.empty(shape, device=device, dtype=dtype)

    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = k.shape[2]
        end_pos = start_pos + seq_len
        if end_pos > self.max_seq_len:
            raise ValueError(
                f"KV cache overflow: end_pos={end_pos} exceeds max_seq_len={self.max_seq_len}"
            )
        self.k_cache[layer_idx, :, :, start_pos:end_pos, :] = k
        self.v_cache[layer_idx, :, :, start_pos:end_pos, :] = v
        return (
            self.k_cache[layer_idx, :, :, :end_pos, :],
            self.v_cache[layer_idx, :, :, :end_pos, :],
        )


class PagedKVCache:
    """Block-paged KV cache for continuous batching and PagedAttention.

    Shape per tensor: [num_layers, num_blocks, num_kv_heads, block_size, head_dim]
    """

    def __init__(
        self,
        config: Qwen3Config,
        num_blocks: int,
        block_size: int = 16,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.num_layers = config.num_hidden_layers
        self.num_blocks = num_blocks
        self.num_kv_heads = config.num_key_value_heads
        self.block_size = block_size
        self.head_dim = config.head_dim
        self.device = torch.device(device)
        self.dtype = dtype

        shape = (
            self.num_layers,
            num_blocks,
            self.num_kv_heads,
            block_size,
            self.head_dim,
        )
        self.k_cache = torch.empty(shape, device=self.device, dtype=self.dtype)
        self.v_cache = torch.empty(shape, device=self.device, dtype=self.dtype)

    def write_tokens(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Write K/V tensors of shape [num_tokens, num_kv_heads, head_dim] into paged slots.

        Slots with value < 0 are skipped (e.g., already-cached prefix tokens).
        """
        if slot_mapping.numel() == 0:
            return
        valid_mask = slot_mapping >= 0
        if not bool(valid_mask.all()):
            slot_mapping = slot_mapping[valid_mask]
            if slot_mapping.numel() == 0:
                return
            k = k[valid_mask]
            v = v[valid_mask]

        block_ids = slot_mapping // self.block_size
        block_offsets = slot_mapping % self.block_size
        self.k_cache[layer_idx, block_ids, :, block_offsets, :] = k
        self.v_cache[layer_idx, block_ids, :, block_offsets, :] = v

    def get_kv_for_sequence(
        self,
        layer_idx: int,
        block_table: list[int] | torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather contiguous [num_kv_heads, seq_len, head_dim] K/V tensors for one sequence."""
        num_blocks_needed = (seq_len + self.block_size - 1) // self.block_size
        if isinstance(block_table, torch.Tensor):
            blocks = block_table[:num_blocks_needed]
        else:
            blocks = torch.tensor(block_table[:num_blocks_needed], dtype=torch.long, device=self.device)

        # [num_blocks_needed, num_kv_heads, block_size, head_dim] -> [num_kv_heads, seq_len, head_dim]
        k = (
            self.k_cache[layer_idx, blocks]
            .transpose(0, 1)
            .reshape(self.num_kv_heads, -1, self.head_dim)[:, :seq_len, :]
        )
        v = (
            self.v_cache[layer_idx, blocks]
            .transpose(0, 1)
            .reshape(self.num_kv_heads, -1, self.head_dim)[:, :seq_len, :]
        )
        return k, v
