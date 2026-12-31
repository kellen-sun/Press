# Press

Press cuz u its like a printing press, printing tokens out.

A clean, hackable LLM inference engine built with **PyTorch + Triton**, targeting **Qwen3-1.7B** on a single GPU (NVIDIA L4).

## Roadmap
- [x] **Phase 1 — Correctness Baseline:** Direct `.safetensors` loader (with QKV & gate-up fusion), Qwen3 forward pass (QK-Norm, GQA, RoPE, SwiGLU), static KV cache, and logits parity tests against Hugging Face `transformers`.
- [ ] **Phase 2 — Serving Engine:** PagedAttention `BlockManager`, continuous batching `Scheduler`, and multi-request `LLMEngine`.
- [ ] **Phase 3 — Triton Kernels:** Fused RMSNorm + residual, RoPE, SwiGLU, and PagedAttention decode kernel.
- [ ] **Phase 4 — Decode Speed & Benchmarks:** CUDA Graphs for decode + TTFT/TPOT/throughput benchmarks vs. HF & vLLM.

## Quickstart (Local CPU Smoke Test)
```bash
uv pip install -e ".[dev]"
pytest tests/test_model_unit.py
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
