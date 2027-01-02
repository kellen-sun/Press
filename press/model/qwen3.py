from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from press.kernels import (
    apply_rope,
    fused_add_rmsnorm,
    paged_attention_decode,
    rmsnorm,
    swiglu_from_gate_up,
)
from press.model.config import Qwen3Config

if TYPE_CHECKING:
    from press.engine.kv_cache import PagedKVCache, StaticKVCache


@dataclass
class PagedAttentionContext:
    """Per-step metadata for packed variable-length paged attention."""

    kv_cache: PagedKVCache
    is_prefill: bool
    slot_mapping: torch.Tensor      # [total_tokens], int64 (-1 skips cache write)
    q_lens: list[int]               # query token count per sequence
    kv_lens: list[int]              # total KV context length per sequence
    block_tables: list[list[int]]   # physical block IDs per sequence
    block_tables_tensor: torch.Tensor | None = None  # [B, max_blocks] int32 for batched decode
    context_lens_tensor: torch.Tensor | None = None  # [B] int32 for batched decode


class RMSNorm(nn.Module):
    """RMSNorm matching Hugging Face Qwen3RMSNorm (variance computed in fp32)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rmsnorm(x, self.weight, self.eps)


class RotaryEmbedding(nn.Module):
    """NeoX-style Rotary Position Embeddings with lazy float32 cos/sin cache."""

    def __init__(self, head_dim: int, max_position_embeddings: int, base: float = 1_000_000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        self.max_position_embeddings = max_position_embeddings
        self._cos_cache: torch.Tensor | None = None
        self._sin_cache: torch.Tensor | None = None
        self._max_seq_len_cached = 0

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim)
        )
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # [seq_len, head_dim // 2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [seq_len, head_dim]
        self._cos_cache = emb.cos()
        self._sin_cache = emb.sin()
        self._max_seq_len_cached = seq_len

    def ensure_cache(self, seq_len: int, device: torch.device | str) -> None:
        """Pre-build cos/sin tables up to `seq_len` on `device` (CUDA Graph safe)."""
        target_device = torch.device(device)
        if (
            self._cos_cache is None
            or self._cos_cache.device != target_device
            or self._max_seq_len_cached < seq_len
        ):
            self._build_cache(seq_len, device=target_device)

    def forward(self, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        # REVIEW GUIDE (Zero-Sync Fast Path for CUDA Graphs):
        # Once `ensure_cache(max_position_embeddings, device)` has pre-built the
        # full table on `positions.device`, skip `positions.max().item()` so no
        # CPU-GPU synchronization occurs inside CUDA Graph capture.
        if not (
            self._cos_cache is not None
            and self._cos_cache.device == positions.device
            and self._max_seq_len_cached >= self.max_position_embeddings
        ):
            max_pos = int(positions.max().item()) + 1
            if (
                self._cos_cache is None
                or max_pos > self._max_seq_len_cached
                or self._cos_cache.device != positions.device
            ):
                target_len = max(
                    max_pos,
                    min(self.max_position_embeddings, max(2048, self._max_seq_len_cached * 2)),
                )
                self._build_cache(target_len, device=positions.device)

        assert self._cos_cache is not None and self._sin_cache is not None
        cos = self._cos_cache[positions].to(dtype)  # [..., head_dim]
        sin = self._sin_cache[positions].to(dtype)
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [batch, num_heads, seq_len, head_dim]
    # cos, sin: [batch, seq_len, head_dim] -> [batch, 1, seq_len, head_dim]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


class Qwen3Attention(nn.Module):
    """Grouped-Query Attention with fused QKV projection and Qwen3 QK-Norm."""

    def __init__(self, config: Qwen3Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = config.num_kv_groups
        self.head_dim = config.head_dim

        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        # Fused QKV projection reduces 3 GEMM launches per layer to 1.
        self.qkv_proj = nn.Linear(
            config.hidden_size,
            self.q_size + 2 * self.kv_size,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.q_size,
            config.hidden_size,
            bias=config.attention_bias,
        )

        # Qwen3 applies per-head RMSNorm to Q and K before RoPE.
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def _forward_paged(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        paged_ctx: PagedAttentionContext,
    ) -> torch.Tensor:
        total_tokens = hidden_states.shape[0]
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        q = self.q_norm(q.view(total_tokens, self.num_heads, self.head_dim))
        k = self.k_norm(k.view(total_tokens, self.num_kv_heads, self.head_dim))
        v = v.view(total_tokens, self.num_kv_heads, self.head_dim)

        q_4d, k_4d = apply_rope(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            cos.unsqueeze(0),
            sin.unsqueeze(0),
        )
        q = q_4d.squeeze(0).transpose(0, 1)
        k = k_4d.squeeze(0).transpose(0, 1)

        paged_ctx.kv_cache.write_tokens(self.layer_idx, k, v, paged_ctx.slot_mapping)

        # REVIEW GUIDE (Phase 3B Batched PagedAttention Decode Fast Path):
        # During decode (1 query token per sequence), launch a single batched Triton
        # PagedAttention kernel over all sequences in the batch — zero Python loop,
        # zero get_kv_for_sequence() HBM copies, zero repeat_interleave GQA copies.
        if (
            not paged_ctx.is_prefill
            and paged_ctx.block_tables_tensor is not None
            and paged_ctx.context_lens_tensor is not None
        ):
            attn_out = paged_attention_decode(
                q,
                paged_ctx.kv_cache.k_cache[self.layer_idx],
                paged_ctx.kv_cache.v_cache[self.layer_idx],
                paged_ctx.block_tables_tensor,
                paged_ctx.context_lens_tensor,
            )
            return self.o_proj(attn_out.reshape(total_tokens, self.q_size))

        outputs: list[torch.Tensor] = []
        offset = 0
        for q_len, kv_len, block_table in zip(
            paged_ctx.q_lens, paged_ctx.kv_lens, paged_ctx.block_tables
        ):
            q_i = q[offset : offset + q_len].transpose(0, 1).unsqueeze(0)  # [1, H, q_len, D]
            k_i, v_i = paged_ctx.kv_cache.get_kv_for_sequence(self.layer_idx, block_table, kv_len)
            k_i = k_i.unsqueeze(0)  # [1, H_kv, kv_len, D]
            v_i = v_i.unsqueeze(0)

            if self.num_kv_groups > 1:
                k_i = k_i.repeat_interleave(self.num_kv_groups, dim=1)
                v_i = v_i.repeat_interleave(self.num_kv_groups, dim=1)

            if q_len == 1:
                out_i = F.scaled_dot_product_attention(q_i, k_i, v_i, is_causal=False)
            elif q_len == kv_len:
                out_i = F.scaled_dot_product_attention(q_i, k_i, v_i, is_causal=True)
            else:
                start_pos = kv_len - q_len
                q_pos = torch.arange(start_pos, kv_len, device=q_i.device).unsqueeze(1)
                k_pos = torch.arange(kv_len, device=q_i.device).unsqueeze(0)
                attn_mask = k_pos <= q_pos
                out_i = F.scaled_dot_product_attention(q_i, k_i, v_i, attn_mask=attn_mask)

            outputs.append(out_i.squeeze(0).transpose(0, 1).contiguous().view(q_len, self.q_size))
            offset += q_len

        attn_out = torch.cat(outputs, dim=0)
        return self.o_proj(attn_out)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: StaticKVCache | None = None,
        start_pos: int = 0,
        paged_ctx: PagedAttentionContext | None = None,
    ) -> torch.Tensor:
        if paged_ctx is not None:
            return self._forward_paged(hidden_states, cos, sin, paged_ctx)

        bsz, seq_len, _ = hidden_states.shape

        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        q = q.view(bsz, seq_len, self.num_heads, self.head_dim)
        k = k.view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        # QK-Norm before RoPE
        q = self.q_norm(q).transpose(1, 2)  # [bsz, num_heads, seq_len, head_dim]
        k = self.k_norm(k).transpose(1, 2)  # [bsz, num_kv_heads, seq_len, head_dim]
        v = v.transpose(1, 2)               # [bsz, num_kv_heads, seq_len, head_dim]

        q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v, start_pos=start_pos)

        # Expand KV heads for GQA
        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        kv_len = k.shape[2]
        if seq_len == 1:
            # Single-token decode attends to all cached tokens.
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        elif start_pos == 0 and kv_len == seq_len:
            # Standard full prefill from position 0.
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # Chunked prefill (start_pos > 0, seq_len > 1): explicit causal mask.
            q_pos = torch.arange(start_pos, start_pos + seq_len, device=q.device).unsqueeze(1)
            k_pos = torch.arange(kv_len, device=q.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos  # [seq_len, kv_len], True = attend
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.q_size)
        return self.o_proj(attn_out)


class Qwen3MLP(nn.Module):
    """SwiGLU MLP with fused gate+up projection."""

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(swiglu_from_gate_up(self.gate_up_proj(x)))


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config: Qwen3Config, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Qwen3Attention(config, layer_idx=layer_idx)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Qwen3MLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        residual: torch.Tensor | None = None,
        kv_cache: StaticKVCache | None = None,
        start_pos: int = 0,
        paged_ctx: PagedAttentionContext | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # REVIEW GUIDE (Fused Residual + RMSNorm Handoff):
        # Instead of adding `residual + mlp_out` at the end of layer `i` and
        # immediately reading it back in layer `i+1`'s `input_layernorm`, we
        # pass `(hidden_states, residual)` between layers and fuse the add into
        # the next layer's RMSNorm — eliminating 56 HBM round-trips across 28 layers.
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = fused_add_rmsnorm(
                hidden_states,
                residual,
                self.input_layernorm.weight,
                self.input_layernorm.eps,
            )

        hidden_states = self.self_attn(
            hidden_states,
            cos=cos,
            sin=sin,
            kv_cache=kv_cache,
            start_pos=start_pos,
            paged_ctx=paged_ctx,
        )

        hidden_states, residual = fused_add_rmsnorm(
            hidden_states,
            residual,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps,
        )
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3Model(nn.Module):
    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(
            head_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        kv_cache: StaticKVCache | None = None,
        start_pos: int = 0,
        paged_ctx: PagedAttentionContext | None = None,
    ) -> torch.Tensor:
        if paged_ctx is not None:
            if input_ids.ndim == 2:
                input_ids = input_ids.reshape(-1)
            if positions is None:
                raise ValueError("positions must be provided when using paged_ctx")
            hidden_states = self.embed_tokens(input_ids)
            cos, sin = self.rotary_emb(positions, dtype=hidden_states.dtype)
            residual: torch.Tensor | None = None
            for layer in self.layers:
                hidden_states, residual = layer(
                    hidden_states,
                    cos=cos,
                    sin=sin,
                    residual=residual,
                    paged_ctx=paged_ctx,
                )
            assert residual is not None
            hidden_states, _ = fused_add_rmsnorm(
                hidden_states, residual, self.norm.weight, self.norm.eps
            )
            return hidden_states

        bsz, seq_len = input_ids.shape
        hidden_states = self.embed_tokens(input_ids)

        if positions is None:
            positions = torch.arange(
                start_pos, start_pos + seq_len, device=input_ids.device, dtype=torch.long
            ).unsqueeze(0).expand(bsz, -1)

        cos, sin = self.rotary_emb(positions, dtype=hidden_states.dtype)

        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(
                hidden_states,
                cos=cos,
                sin=sin,
                residual=residual,
                kv_cache=kv_cache,
                start_pos=start_pos,
            )

        assert residual is not None
        hidden_states, _ = fused_add_rmsnorm(
            hidden_states, residual, self.norm.weight, self.norm.eps
        )
        return hidden_states


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.config = config
        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        kv_cache: StaticKVCache | None = None,
        start_pos: int = 0,
        last_token_only: bool = False,
        paged_ctx: PagedAttentionContext | None = None,
    ) -> torch.Tensor:
        hidden_states = self.model(
            input_ids=input_ids,
            positions=positions,
            kv_cache=kv_cache,
            start_pos=start_pos,
            paged_ctx=paged_ctx,
        )
        if last_token_only:
            if paged_ctx is not None:
                if paged_ctx.is_prefill:
                    last_indices = (
                        torch.cumsum(
                            torch.tensor(paged_ctx.q_lens, dtype=torch.long, device=hidden_states.device),
                            dim=0,
                        )
                        - 1
                    )
                    hidden_states = hidden_states[last_indices]
                # During decode (`not paged_ctx.is_prefill`), every sequence has
                # `q_len == 1`, so `hidden_states` already has shape
                # `[batch_size, hidden_size]` with zero dynamic tensor allocation
                # (required for CUDA Graph capture).
            else:
                hidden_states = hidden_states[:, -1:, :]
        return self.lm_head(hidden_states)
