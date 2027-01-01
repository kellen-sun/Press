"""End-to-end correctness parity test against Hugging Face transformers.

Run on your Colab L4 GPU:
    pytest tests/test_correctness.py -s
"""

from __future__ import annotations

import pytest
import torch

from press.engine.generator import Generator, SamplingParams
from press.model.weights import load_qwen3_model

MODEL_ID = "Qwen/Qwen3-1.7B"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU (e.g., Colab L4)")
def test_qwen3_matches_huggingface() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    major, _ = torch.cuda.get_device_capability()
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    device = "cuda"

    press_model, model_dir = load_qwen3_model(MODEL_ID, device=device, dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    hf_model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype).to(device).eval()

    prompt = "Explain why KV caching speeds up autoregressive transformer decoding in two sentences."
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    input_ids = tokenizer.encode(text, return_tensors="pt").to(device)

    # 1. Verify prefill logits match HF
    with torch.inference_mode():
        press_logits = press_model(input_ids)
        hf_logits = hf_model(input_ids).logits

    max_diff = (press_logits - hf_logits).abs().max().item()
    print(f"\n[Parity] Prefill logits max abs diff ({dtype}): {max_diff:.5f}")
    assert torch.allclose(press_logits, hf_logits, atol=1.5e-1, rtol=2e-2)

    # 2. Verify greedy decode matches HF token-for-token
    max_new_tokens = 32
    generator = Generator(press_model)
    press_res = generator.generate(
        input_ids[0].tolist(),
        SamplingParams(max_new_tokens=max_new_tokens, temperature=0.0),
    )

    with torch.inference_mode():
        hf_out = hf_model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )
    hf_tokens = hf_out[0, input_ids.shape[1] :].tolist()

    print(f"[Parity] Press tokens: {press_res.output_ids}")
    print(f"[Parity] HF    tokens: {hf_tokens}")
    print(
        f"[Perf]   TTFT: {press_res.ttft_ms:.1f} ms | "
        f"Decode: {press_res.decode_tok_per_sec:.1f} tok/s"
    )
    assert press_res.output_ids == hf_tokens
