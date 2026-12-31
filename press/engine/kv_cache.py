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
