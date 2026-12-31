# Press Benchmarks & Verification Log

Model: `Qwen/Qwen3-1.7B`

## Phase 1 — Correctness Baseline (`StaticKVCache`, Pure PyTorch)

| Date | Hardware | Dtype | Parity vs. HF (`max abs diff`) | Greedy 32-tok Match | TTFT (warm / cold) | Decode Speed (warm / CLI) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-31 | Colab Tesla T4 (15 GB) | `bf16` (emulated on T4) | `0.00000` | 32 / 32 exact | 83.2 ms / 476.0 ms | 17.4 / 22.6 tok/s | Fused QKV & gate/up weights; `torch.cuda.is_bf16_supported()` uses software emulation on Turing T4. |
| 2026-12-31 | Colab Tesla T4 (15 GB) | `fp16` (native Tensor Cores) | `0.08594` | 32 / 32 exact | 73.6 ms / 301.4 ms | 28.2 / 23.6 tok/s | +62% warm decode speedup vs emulated `bf16`; `0.08594` logit delta across 28 layers is due to cuBLAS Tensor Core accumulation order on fused QKV/gate-up GEMMs. |

### Colab L4 / A100 Provisioning Note (2026-12-31)
* `colab run --gpu T4` provisioned in ~3s and auto-terminated cleanly after 1m 39s.
* **Root cause of L4/A100 `503`:** The initial `POST /tun/m/assign` for `L4` hit Google's 30s frontend timeout and returned HTTP `503`, *even though* Colab's backend still finished provisioning an orphaned L4 (`gpu-l4-s-ut-ass1b0-3jay901bw4ggv`). That orphaned assignment then blocked/timed out subsequent `L4`/`A100` requests until we terminated it with `colab stop -s <endpoint>`.
* **Lesson for future runs:** Always check `colab sessions` after any timed-out/cancelled `colab new`/`colab run` and kill `[?]` orphans with `colab stop -s <endpoint>`.
* Next GPU run: benchmark **Phase 2** (`LLMEngine` batched throughput with `PagedKVCache` + continuous batching) on T4 (`fp16`) or L4 (`bf16`).
