"""Quick CLI runner for Qwen3-1.7B on Colab L4 (or local GPU/CPU)."""

from __future__ import annotations

import argparse

import torch
from transformers import AutoTokenizer

from press.engine.generator import Generator, SamplingParams
from press.model.weights import load_qwen3_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Qwen3 inference with Press.")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B", help="HF repo ID or local path")
    parser.add_argument(
        "--prompt",
        default="Explain PagedAttention in 3 concise bullet points.",
        help="User prompt",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--thinking", action="store_true", help="Enable Qwen3 thinking mode")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        major, _ = torch.cuda.get_device_capability()
        dtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        dtype = torch.float32
    print(f"Loading {args.model} on {device} ({dtype})...")

    model, model_dir = load_qwen3_model(args.model, device=device, dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    generator = Generator(model)

    messages = [{"role": "user", "content": args.prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=args.thinking,
    )
    prompt_ids = tokenizer.encode(text)

    res = generator.generate(
        prompt_ids,
        SamplingParams(max_new_tokens=args.max_new_tokens, temperature=args.temperature),
    )

    print("\n--- Output ---")
    print(tokenizer.decode(res.output_ids, skip_special_tokens=True))
    print("\n--- Stats ---")
    print(f"Prompt tokens:    {res.prompt_tokens}")
    print(f"Generated tokens: {res.generated_tokens}")
    print(f"TTFT:             {res.ttft_ms:.1f} ms")
    print(f"Decode speed:     {res.decode_tok_per_sec:.1f} tok/s")


if __name__ == "__main__":
    main()
