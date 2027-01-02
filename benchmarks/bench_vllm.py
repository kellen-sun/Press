"""Head-to-head benchmark: Press Phase 4 (CUDA Graphs) vs. vLLM (CUDA Graphs) on Qwen3-1.7B."""

from __future__ import annotations

import gc
import time

import torch
from transformers import AutoTokenizer

from press.engine import LLMEngine, SamplingParams
from press.model.weights import load_qwen3_model

MODEL_ID = "Qwen/Qwen3-1.7B"
MAX_NEW_TOKENS = 64

QUESTIONS = [
    # batch=1 (1 prompt)
    "Explain how GPU memory bandwidth limits LLM decoding.",
    # batch=4 (4 prompts)
    "Explain what RoPE does in transformer attention.",
    "Explain Grouped-Query Attention (GQA) concisely.",
    "Explain why RMSNorm is used instead of LayerNorm.",
    "Explain what a SwiGLU MLP is.",
    # batch=8 (8 prompts)
    "Explain continuous batching in LLM serving.",
    "Explain CUDA Graphs for low-latency inference.",
    "Explain why KV caching turns O(N^2) decode into O(N).",
    "Explain how PagedAttention prevents KV cache fragmentation.",
    "Explain FlashAttention online softmax in two sentences.",
    "Explain the roofline model for GPU performance analysis.",
    "Explain speculative decoding and why it is lossless.",
    "Explain the difference between prefill and decode phases.",
]


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _format_prompts(tokenizer, questions: list[str]) -> tuple[list[str], list[list[int]]]:
    texts: list[str] = []
    token_lists: list[list[int]] = []
    for q in questions:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        texts.append(text)
        token_lists.append(tokenizer.encode(text))
    return texts, token_lists


def bench_press(
    model_dir,
    prompt_batches: dict[int, list[list[int]]],
    dtype: torch.dtype,
) -> dict[int, dict[str, float]]:
    print("\n--- Benchmarking Press Phase 4 (CUDA Graphs) ---")
    model, _ = load_qwen3_model(model_dir, device="cuda", dtype=dtype)
    t_init = time.perf_counter()
    engine = LLMEngine(
        model,
        num_kv_blocks=512,
        block_size=16,
        max_num_seqs=16,
        enable_cuda_graphs=True,
    )
    print(f"  Press engine init + CUDA Graph capture: {time.perf_counter() - t_init:.2f}s")

    params = SamplingParams(max_new_tokens=MAX_NEW_TOKENS, temperature=0.0)
    # Warmup 1 short call
    engine.generate([prompt_batches[1][0]], SamplingParams(max_new_tokens=4, temperature=0.0))

    results: dict[int, dict[str, float]] = {}
    for bsz in (1, 4, 8):
        _sync()
        t0 = time.perf_counter()
        outputs = engine.generate(prompt_batches[bsz], params)
        _sync()
        elapsed = time.perf_counter() - t0
        total_gen = sum(len(o) for o in outputs)
        agg_tps = total_gen / elapsed
        per_req_tps = agg_tps / bsz
        tpot_ms = (elapsed / (total_gen / bsz)) * 1000.0
        results[bsz] = {
            "agg_tps": agg_tps,
            "per_req_tps": per_req_tps,
            "tpot_ms": tpot_ms,
            "time_s": elapsed,
            "total_gen": total_gen,
        }
        print(
            f"  batch={bsz:2d} | total_gen={total_gen:3d} tok | time={elapsed:.2f}s | "
            f"agg={agg_tps:6.1f} tok/s | per_req={per_req_tps:5.1f} tok/s | TPOT={tpot_ms:5.2f} ms"
        )

    del engine, model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def bench_vllm(
    model_dir,
    text_batches: dict[int, list[str]],
    dtype_str: str,
) -> dict[int, dict[str, float]]:
    from vllm import LLM, SamplingParams as VLLMSamplingParams

    print(f"\n--- Benchmarking vLLM (CUDA Graphs, dtype={dtype_str}) ---")
    t_init = time.perf_counter()
    llm = LLM(
        model=str(model_dir),
        dtype=dtype_str,
        max_model_len=2048,
        gpu_memory_utilization=0.80,
        enforce_eager=False,
        disable_log_stats=True,
    )
    print(f"  vLLM init + CUDA Graph capture: {time.perf_counter() - t_init:.2f}s")

    # Warmup
    llm.generate([text_batches[1][0]], VLLMSamplingParams(temperature=0.0, max_tokens=4), use_tqdm=False)

    vllm_params = VLLMSamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)
    results: dict[int, dict[str, float]] = {}
    for bsz in (1, 4, 8):
        _sync()
        t0 = time.perf_counter()
        outputs = llm.generate(text_batches[bsz], vllm_params, use_tqdm=False)
        _sync()
        elapsed = time.perf_counter() - t0
        total_gen = sum(len(o.outputs[0].token_ids) for o in outputs)
        agg_tps = total_gen / elapsed
        per_req_tps = agg_tps / bsz
        tpot_ms = (elapsed / (total_gen / bsz)) * 1000.0
        results[bsz] = {
            "agg_tps": agg_tps,
            "per_req_tps": per_req_tps,
            "tpot_ms": tpot_ms,
            "time_s": elapsed,
            "total_gen": total_gen,
        }
        print(
            f"  batch={bsz:2d} | total_gen={total_gen:3d} tok | time={elapsed:.2f}s | "
            f"agg={agg_tps:6.1f} tok/s | per_req={per_req_tps:5.1f} tok/s | TPOT={tpot_ms:5.2f} ms"
        )

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return results


def main() -> None:
    assert torch.cuda.is_available(), "bench_vllm.py requires a CUDA GPU"
    major, _ = torch.cuda.get_device_capability()
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    dtype_str = "bfloat16" if major >= 8 else "float16"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Press vs. vLLM Head-to-Head ({gpu_name}, {dtype_str}, {MODEL_ID}) ===")

    # Resolve model once so both engines load from local cache
    from press.model.weights import resolve_model_dir

    model_dir = resolve_model_dir(MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    all_texts, all_ids = _format_prompts(tokenizer, QUESTIONS)

    text_batches = {1: all_texts[0:1], 4: all_texts[1:5], 8: all_texts[5:13]}
    id_batches = {1: all_ids[0:1], 4: all_ids[1:5], 8: all_ids[5:13]}

    press_res = bench_press(model_dir, id_batches, dtype)
    vllm_res = bench_vllm(model_dir, text_batches, dtype_str)

    print(f"\n=== Final Head-to-Head Table ({MODEL_ID}, {gpu_name}, {dtype_str}, max_new_tokens={MAX_NEW_TOKENS}) ===")
    print(f"{'Engine':<28} | {'Batch':>5} | {'Agg tok/s':>10} | {'Per-Req':>9} | {'TPOT (ms)':>9} | {'Press/vLLM':>10}")
    print("-" * 86)
    for bsz in (1, 4, 8):
        p = press_res[bsz]
        v = vllm_res[bsz]
        ratio = p["agg_tps"] / v["agg_tps"] * 100.0
        print(
            f"{'Press Phase 4 (CUDA Graphs)':<28} | {bsz:>5} | {p['agg_tps']:>10.1f} | "
            f"{p['per_req_tps']:>9.1f} | {p['tpot_ms']:>9.2f} | {ratio:>9.1f}%"
        )
        print(
            f"{'vLLM (CUDA Graphs)':<28} | {bsz:>5} | {v['agg_tps']:>10.1f} | "
            f"{v['per_req_tps']:>9.1f} | {v['tpot_ms']:>9.2f} | {'100.0%':>10}"
        )
        print("-" * 86)


if __name__ == "__main__":
    main()
