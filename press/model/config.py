from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Qwen3Config:
    """Configuration for dense Qwen3 models (e.g., Qwen/Qwen3-1.7B)."""

    vocab_size: int = 151936
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 40960
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    eos_token_id: int | list[int] = 151645

    @property
    def num_kv_groups(self) -> int:
        assert self.num_attention_heads % self.num_key_value_heads == 0
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_json(cls, path: str | Path) -> Qwen3Config:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        # Handle both legacy rope_theta and newer rope_parameters formats.
        rope_theta = raw.get("rope_theta")
        if rope_theta is None:
            rope_params = raw.get("rope_parameters") or {}
            rope_theta = rope_params.get("rope_theta", 1_000_000.0)

        head_dim = raw.get("head_dim")
        if head_dim is None:
            head_dim = raw["hidden_size"] // raw["num_attention_heads"]

        return cls(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            num_attention_heads=raw["num_attention_heads"],
            num_key_value_heads=raw["num_key_value_heads"],
            head_dim=head_dim,
            rms_norm_eps=raw.get("rms_norm_eps", 1e-6),
            rope_theta=float(rope_theta),
            max_position_embeddings=raw.get("max_position_embeddings", 40960),
            tie_word_embeddings=raw.get("tie_word_embeddings", True),
            attention_bias=raw.get("attention_bias", False),
            eos_token_id=raw.get("eos_token_id", 151645),
        )
