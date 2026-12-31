from __future__ import annotations

from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from press.model.config import Qwen3Config
from press.model.qwen3 import Qwen3ForCausalLM


def resolve_model_dir(model_id_or_path: str | Path) -> Path:
    """Resolve a local model directory or download safetensors/config from Hugging Face."""
    path = Path(model_id_or_path)
    if path.exists():
        return path
    local_dir = snapshot_download(
        repo_id=str(model_id_or_path),
        allow_patterns=["*.safetensors", "config.json", "tokenizer*", "*.json"],
    )
    return Path(local_dir)


def load_safetensors_state_dict(model_dir: Path, config: Qwen3Config) -> dict[str, torch.Tensor]:
    """Load HF Qwen3 safetensors shards and fuse QKV and gate/up projections."""
    shard_paths = sorted(model_dir.glob("*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    raw_weights: dict[str, torch.Tensor] = {}
    for shard in shard_paths:
        with safe_open(shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                raw_weights[key] = f.get_tensor(key)

    fused: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()

    # Fuse per-layer QKV and gate/up weights
    for i in range(config.num_hidden_layers):
        attn_prefix = f"model.layers.{i}.self_attn"
        q_k, k_k, v_k = (
            f"{attn_prefix}.q_proj.weight",
            f"{attn_prefix}.k_proj.weight",
            f"{attn_prefix}.v_proj.weight",
        )
        fused[f"{attn_prefix}.qkv_proj.weight"] = torch.cat(
            [raw_weights[q_k], raw_weights[k_k], raw_weights[v_k]], dim=0
        )
        consumed.update([q_k, k_k, v_k])

        if config.attention_bias:
            qb, kb, vb = (
                f"{attn_prefix}.q_proj.bias",
                f"{attn_prefix}.k_proj.bias",
                f"{attn_prefix}.v_proj.bias",
            )
            fused[f"{attn_prefix}.qkv_proj.bias"] = torch.cat(
                [raw_weights[qb], raw_weights[kb], raw_weights[vb]], dim=0
            )
            consumed.update([qb, kb, vb])

        mlp_prefix = f"model.layers.{i}.mlp"
        gate_k, up_k = f"{mlp_prefix}.gate_proj.weight", f"{mlp_prefix}.up_proj.weight"
        fused[f"{mlp_prefix}.gate_up_proj.weight"] = torch.cat(
            [raw_weights[gate_k], raw_weights[up_k]], dim=0
        )
        consumed.update([gate_k, up_k])

    # Copy all remaining weights directly
    for key, tensor in raw_weights.items():
        if key not in consumed:
            fused[key] = tensor

    return fused


def load_qwen3_model(
    model_id_or_path: str | Path = "Qwen/Qwen3-1.7B",
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[Qwen3ForCausalLM, Path]:
    """Instantiate Qwen3ForCausalLM and load fused safetensors weights."""
    model_dir = resolve_model_dir(model_id_or_path)
    config = Qwen3Config.from_json(model_dir / "config.json")

    with torch.device("meta"):
        model = Qwen3ForCausalLM(config)

    state_dict = load_safetensors_state_dict(model_dir, config)
    if config.tie_word_embeddings and "lm_head.weight" not in state_dict:
        state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]

    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"Weight mismatch! missing={missing}, unexpected={unexpected}")

    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight

    model = model.to(device=device, dtype=dtype).eval()
    return model, model_dir
