from __future__ import annotations

import torch

from press.engine.generator import Generator, SamplingParams
from press.engine.kv_cache import StaticKVCache
from press.model.config import Qwen3Config
from press.model.qwen3 import Qwen3ForCausalLM


def _tiny_config() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        eos_token_id=255,
    )


def test_kv_cache_matches_full_forward() -> None:
    torch.manual_seed(0)
    cfg = _tiny_config()
    model = Qwen3ForCausalLM(cfg).eval()

    prompt = torch.randint(0, cfg.vocab_size, (1, 12))
    full_logits = model(prompt)

    cache = StaticKVCache(cfg, batch_size=1, max_seq_len=32, device="cpu", dtype=torch.float32)
    # Prefill first 8 tokens, then decode 4 tokens one-by-one.
    prefill_logits = model(prompt[:, :8], kv_cache=cache, start_pos=0)
    assert torch.allclose(prefill_logits, full_logits[:, :8], atol=1e-5, rtol=1e-4)

    for step in range(8, 12):
        step_logits = model(prompt[:, step : step + 1], kv_cache=cache, start_pos=step)
        assert torch.allclose(step_logits, full_logits[:, step : step + 1], atol=1e-5, rtol=1e-4)


def test_chunked_prefill_matches_full_forward() -> None:
    torch.manual_seed(42)
    cfg = _tiny_config()
    model = Qwen3ForCausalLM(cfg).eval()

    prompt = torch.randint(0, cfg.vocab_size, (1, 10))
    full_logits = model(prompt)

    cache = StaticKVCache(cfg, batch_size=1, max_seq_len=32, device="cpu", dtype=torch.float32)
    chunk1 = model(prompt[:, :4], kv_cache=cache, start_pos=0)
    chunk2 = model(prompt[:, 4:10], kv_cache=cache, start_pos=4)

    combined = torch.cat([chunk1, chunk2], dim=1)
    assert torch.allclose(combined, full_logits, atol=1e-5, rtol=1e-4)


def test_generator_greedy_deterministic() -> None:
    torch.manual_seed(7)
    cfg = _tiny_config()
    model = Qwen3ForCausalLM(cfg).eval()
    gen = Generator(model)

    prompt = [1, 5, 9, 13]
    res1 = gen.generate(prompt, SamplingParams(max_new_tokens=8, temperature=0.0))
    res2 = gen.generate(prompt, SamplingParams(max_new_tokens=8, temperature=0.0))

    assert res1.output_ids == res2.output_ids
    assert 1 <= res1.generated_tokens <= 8
