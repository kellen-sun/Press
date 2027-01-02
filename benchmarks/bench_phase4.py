"""Phase 4 final GPU benchmark: Hugging Face vs Press Eager (Phase 3B) vs Press CUDA Graphs (Phase 4).

Measures decode throughput (aggregate tok/s, per-request tok/s, TPOT) on Qwen/Qwen3-1.7B
and verifies greedy token-for-token parity between Press Eager and Press CUDA Graphs.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from press.engine import LLMEngine, SamplingParams
from press.model.weights import load_qwen3_model

MODEL_ID = "Qwen/Qwen3-1.7B"
MAX_NEW_TOKENS = 64

# 13 disjoint questions so batch=1 (0:1), batch=4 (1:5), and batch=8 (5:13)
# never share prompt prefixes across runs while using identical prompts across engines.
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
    "Explain PagedAttention and how it eliminates KV-cache fragmentation.",
    "Explain automatic prefix caching in an LLM serving engine.",
    "Explain why online softmax enables FlashAttention in SRAM.",
    "Explain the difference between compute-bound prefill and memory-bound decode.",
    "Explain what tensor cores do during matrix multiplication on a GPU.",
]

BATCH_SLICES: dict[int, slice] = {
    1: slice(0, 1),
    4: slice(1, 5),
    8: slice(5, 13),
}


@dataclass
class BenchResult:
    engine: str
    batch_size: int
    total_tokens: int
    elapsed_s: float

    @property
    def agg_tps(self) -> float:
        return self.total_tokens / self.elapsed_s

    @property
    def per_req_tps(self) -> float:
        return self.agg_tps / self.batch_size

    @property
    def tpot_ms(self) -> float:
        return 1000.0 / self.per_req_tps


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _format_chat_text(tokenizer, user_msg: str) -> str:
    messages = [{"role": "user", "content": user_msg}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _count_hf_generated_tokens(
    output_ids: torch.Tensor,
    input_len: int,
    eos_ids: set[int],
) -> int:
    total = 0
    for row in output_ids[:, input_len:].tolist():
        length = len(row)
        for idx, tok in enumerate(row):
            if tok in eos_ids:
                length = idx + 1
                break
        total += length
    return total


def _benchmark_hf(
    tokenizer,
    device: torch.device,
    dtype: torch.dtype,
    batch_sizes: tuple[int, ...] = (1, 8),
) -> dict[int, BenchResult]:
    print("\n--- 1. Hugging Face transformers (AutoModelForCausalLM.generate) ---")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    hf_model = (
        AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype)
        .to(device)
        .eval()
    )

    raw_eos = getattr(hf_model.generation_config, "eos_token_id", tokenizer.eos_token_id)
    if isinstance(raw_eos, int):
        eos_ids = {raw_eos}
    elif raw_eos is None:
        eos_ids = {tokenizer.eos_token_id}
    else:
        eos_ids = set(raw_eos)

    # Short warmup before timing
    warmup_text = _format_chat_text(tokenizer, "Hello.")
    warmup_inputs = tokenizer([warmup_text], return_tensors="pt", padding=True).to(device)
    with torch.inference_mode():
        hf_model.generate(
            **warmup_inputs,
            max_new_tokens=4,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    _sync(device)

    results: dict[int, BenchResult] = {}
    for bsz in batch_sizes:
        texts = [_format_chat_text(tokenizer, q) for q in QUESTIONS[BATCH_SLICES[bsz]]]
        inputs = tokenizer(texts, return_tensors="pt", padding=True).to(device)
        input_len = inputs["input_ids"].shape[1]

        _sync(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            outputs = hf_model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        _sync(device)
        elapsed = time.perf_counter() - t0

        total_gen = _count_hf_generated_tokens(outputs, input_len, eos_ids)
        res = BenchResult("HF transformers", bsz, total_gen, elapsed)
        results[bsz] = res
        print(
            f"  batch={bsz:2d} | total_gen={total_gen:3d} tok | time={elapsed:.2f}s | "
            f"agg={res.agg_tps:6.1f} tok/s | per_req={res.per_req_tps:5.1f} tok/s | "
            f"TPOT={res.tpot_ms:5.2f} ms/tok"
        )

    # Free VRAM completely before constructing Press engines (critical on 15 GB T4).
    del hf_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return results


def _benchmark_press(
    model,
    tokenizer,
    device: torch.device,
    *,
    label: str,
    enable_cuda_graphs: bool,
    batch_sizes: tuple[int, ...] = (1, 4, 8),
) -> tuple[dict[int, BenchResult], dict[int, list[list[int]]]]:
    print(f"\n--- {label} (enable_cuda_graphs={enable_cuda_graphs}) ---")
    t_init = time.perf_counter()
    engine = LLMEngine(
        model,
        num_kv_blocks=512,
        block_size=16,
        max_num_seqs=16,
        enable_cuda_graphs=enable_cuda_graphs,
    )
    _sync(device)
    init_s = time.perf_counter() - t_init
    print(f"  Engine init (+ graph capture if enabled): {init_s:.2f}s")

    # Warmup on a throwaway prompt
    warmup_ids = tokenizer.encode(_format_chat_text(tokenizer, "Say hi."))
    engine.generate([warmup_ids], SamplingParams(max_new_tokens=4, temperature=0.0))
    _sync(device)

    gen_params = SamplingParams(max_new_tokens=MAX_NEW_TOKENS, temperature=0.0)
    results: dict[int, BenchResult] = {}
    outputs_by_bsz: dict[int, list[list[int]]] = {}

    for bsz in batch_sizes:
        prompts = [
            tokenizer.encode(_format_chat_text(tokenizer, q))
            for q in QUESTIONS[BATCH_SLICES[bsz]]
        ]

        _sync(device)
        t0 = time.perf_counter()
        outputs = engine.generate(prompts, gen_params)
        _sync(device)
        elapsed = time.perf_counter() - t0

        total_gen = sum(len(o) for o in outputs)
        res = BenchResult(label, bsz, total_gen, elapsed)
        results[bsz] = res
        outputs_by_bsz[bsz] = outputs
        print(
            f"  batch={bsz:2d} | total_gen={total_gen:3d} tok | time={elapsed:.2f}s | "
            f"agg={res.agg_tps:6.1f} tok/s | per_req={res.per_req_tps:5.1f} tok/s | "
            f"TPOT={res.tpot_ms:5.2f} ms/tok"
        )

    del engine
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return results, outputs_by_bsz


def _print_comparison_table(
    hf_res: dict[int, BenchResult],
    eager_res: dict[int, BenchResult],
    graph_res: dict[int, BenchResult],
) -> None:
    print("\n=== Final Comparison Table (Qwen/Qwen3-1.7B, max_new_tokens=64) ===")
    header = (
        f"{'Engine':<28} | {'Batch':>5} | {'Agg tok/s':>10} | "
        f"{'Per-Req tok/s':>13} | {'TPOT (ms/tok)':>13} | "
        f"{'vs. HF':>8} | {'vs. Ph3B Eager':>14}"
    )
    sep = "-" * len(header)
    print(header)
    print(sep)

    def _row(res: BenchResult) -> None:
        bsz = res.batch_size
        hf_str = f"{res.agg_tps / hf_res[bsz].agg_tps:6.2f}x" if bsz in hf_res else "     N/A"
        eager_str = f"{res.agg_tps / eager_res[bsz].agg_tps:12.2f}x" if bsz in eager_res else "           N/A"
        print(
            f"{res.engine:<28} | {bsz:>5d} | {res.agg_tps:>10.1f} | "
            f"{res.per_req_tps:>13.1f} | {res.tpot_ms:>13.2f} | "
            f"{hf_str:>8} | {eager_str:>14}"
        )

    for bsz in (1, 4, 8):
        if bsz in hf_res:
            _row(hf_res[bsz])
        if bsz in eager_res:
            _row(eager_res[bsz])
        if bsz in graph_res:
            _row(graph_res[bsz])
        if bsz != 8:
            print(sep)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability()
        dtype = torch.bfloat16 if major >= 8 else torch.float16
        gpu_name = torch.cuda.get_device_name(0)
    else:
        dtype = torch.float32
        gpu_name = "CPU"

    print(f"=== Press Phase 4 Final Benchmark ({gpu_name}, {dtype}) ===")

    # 1. Hugging Face baseline (batch=1, 8)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    hf_results = _benchmark_hf(tokenizer, device, dtype, batch_sizes=(1, 8))

    # 2. Load Press Qwen3-1.7B once after HF VRAM is freed
    model, model_dir = load_qwen3_model(MODEL_ID, device=device, dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    # 3. Press Phase 3B (Eager)
    eager_results, eager_outputs = _benchmark_press(
        model,
        tokenizer,
        device,
        label="Press Phase 3B (Eager)",
        enable_cuda_graphs=False,
        batch_sizes=(1, 4, 8),
    )

    # 4. Press Phase 4 (CUDA Graphs)
    graph_results, graph_outputs = _benchmark_press(
        model,
        tokenizer,
        device,
        label="Press Phase 4 (CUDA Graphs)",
        enable_cuda_graphs=True,
        batch_sizes=(1, 4, 8),
    )

    # 5. Verify greedy output parity between Press Eager and Press CUDA Graphs
    print("\n--- Greedy Parity Verification (Press Eager vs Press CUDA Graphs) ---")
    for bsz in (1, 4):
        eager_out = eager_outputs[bsz]
        graph_out = graph_outputs[bsz]
        assert len(eager_out) == len(graph_out) == bsz
        for i, (e_toks, g_toks) in enumerate(zip(eager_out, graph_out)):
            assert e_toks == g_toks, (
                f"Mismatch at batch={bsz}, prompt={i}:\n"
                f"  eager={e_toks}\n"
                f"  graph={g_toks}"
            )
        print(f"  [OK] batch={bsz}: exact token-for-token greedy parity across all {bsz} prompt(s)!")

    # 6. Print final comparison table
    _print_comparison_table(hf_results, eager_results, graph_results)


if __name__ == "__main__":
    main()
