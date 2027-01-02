# Press

Press cuz u its like a printing press, printing tokens out.

A clean, hackable LLM inference engine built with **PyTorch + Triton**, targeting **Qwen3-1.7B** on a single GPU (NVIDIA T4 / L4).

## Roadmap
- [x] **Phase 1 — Correctness Baseline:** Direct `.safetensors` loader (with QKV & gate-up fusion), Qwen3 forward pass (QK-Norm, GQA, RoPE, SwiGLU), static KV cache, and exact logits/token parity tests against Hugging Face `transformers`.
- [x] **Phase 2 — Serving Engine:** PagedAttention `BlockManager` (with automatic blake2b prefix caching), `PagedKVCache`, continuous-batching `Scheduler` (with preemption), and multi-request `LLMEngine`.
- [x] **Phase 3A — Elementwise & Reduction Triton Kernels:** Fused `SwiGLU`, `RMSNorm`, `Fused Residual + RMSNorm` (56 round-trips fused across 28 layers), and stride-aware fused `RoPE` (up to 3.15× kernel speedups on T4).
- [x] **Phase 3B — Triton PagedAttention (FlashDecoding):** Batched `store_kv_cache` + `paged_attention_decode` Triton kernels using FlashAttention-style online softmax directly over non-contiguous KV pages with native GQA (**14.08×** attention speedup and **191.5 tok/s** at `batch=8` on T4).
- [x] **Phase 4 — Decode Speed & Benchmarks:** CUDA Graphs for decode (static buffers, shared `graph_pool`, safe `slot_mapping = -1` padding) + head-to-head benchmarks vs. Hugging Face (**64.1 tok/s** at `batch=1` = **2.73× HF**, **413.9 tok/s** at `batch=8` = **2.58× HF**, ~**220 GB/s** achieved on T4).

See [benchmarks/results.md](benchmarks/results.md) for all T4 parity and throughput measurements.

## Quickstart (Local CPU Smoke Test)
```bash
pip install -e ".[dev]"
pytest tests/test_model_unit.py tests/test_phase2_engine.py tests/test_triton_kernels.py
```

## Running on Google Colab (L4 GPU)
Using [`google-colab-cli`](https://github.com/googlecolab/colab-cli) from your local terminal:
```bash
uv tool install google-colab-cli
colab new --gpu L4
```
Or inside a Colab Terminal (via the VS Code Google Colab extension):
```bash
git clone <your-repo-url> Press && cd Press
pip install -e ".[dev]"
pytest tests/test_correctness.py -s
```
