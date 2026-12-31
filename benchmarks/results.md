# Press Benchmarks & Verification Log

Model: `Qwen/Qwen3-1.7B`

## Phase 1 — Correctness Baseline (`StaticKVCache`, Pure PyTorch)

| Date | Hardware | Dtype | Parity vs. HF (`max abs diff`) | Greedy 32-tok Match | TTFT (warm / cold) | Decode Speed | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-31 | Colab Tesla T4 (15 GB) | `bf16` (emulated on T4) | `0.00000` | 32 / 32 exact | 83.2 ms / 476.0 ms | 22.6 tok/s | Fused QKV & gate/up weights; `torch.cuda.is_bf16_supported()` uses software emulation on Turing T4. |

### Colab L4 / A100 Provisioning Note (2026-12-31)
* `colab run --gpu T4` provisioned in ~3s and auto-terminated cleanly after 1m 39s.
* `colab run --gpu L4` and `colab run --gpu A100` both returned HTTP `503 Service Unavailable` at ~30s on `POST /tun/m/assign` (and `--public-api` timed out), indicating temporary Colab capacity congestion or endpoint gating for paid GPUs via `colab-cli`.
* Next GPU run: test `fp16` on T4 (hardware Tensor Cores) and retry `L4` once capacity clears, then benchmark **Phase 2** batched throughput (`LLMEngine` with `PagedKVCache` + continuous batching).
