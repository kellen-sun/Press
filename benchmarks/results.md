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

---

## Phase 2 — Serving Engine (`PagedKVCache`, Continuous Batching, Prefix Caching)

Hardware: **Colab Tesla T4 (15 GB)** | Dtype: **`fp16`** | Date: **2026-12-31**

### Real-Weight Greedy Parity (`LLMEngine` vs. Phase 1 `Generator`)
* `batch=1` Prompt 0 & Prompt 1: **32 / 32 exact token-for-token match**
* `batch=2` batched: Prompt 0 `31 / 32` (1 near-tied token flip from cuBLAS `M=1` GEMV vs `M=2` GEMM accumulation), Prompt 1 `32 / 32`

### Batched Decode Throughput (`max_new_tokens=64`)

| Batch Size | Total Generated Tokens | Wall Time | Aggregate Throughput | Per-Request Speed | Scaling vs `batch=1` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 64 | 2.68 s | **23.9 tok/s** | 23.9 tok/s | 1.00× |
| 4 | 256 | 4.01 s | **63.9 tok/s** | 16.0 tok/s | **2.67×** |
| 8 | 512 | 6.36 s | **80.5 tok/s** | 10.1 tok/s | **3.37×** |

### Automatic Prefix Caching (395-token prompt, shared system prompt)
* **Cold prefill TTFT (0 cached):** `84.4 ms`
* **Warm prefill TTFT (prefix hit):** **`72.2 ms`** (**1.17× faster**; on 395 tokens Python/kernel launch overhead dominates—speedup grows sharply at 2k–4k context)

### Key Bottleneck Identified for Phase 3 (Triton Kernels)
* Notice per-request decode speed drops from `23.9` → `10.1 tok/s` at `batch=8` because Phase 2 gathers paged KV blocks per sequence in a Python loop inside `Qwen3Attention`.
* **Phase 3 targets:** Fused Triton **SwiGLU**, **Residual Add + RMSNorm**, **RoPE**, and a single batched **Triton PagedAttention** decode kernel that reads non-contiguous KV blocks directly in SRAM with zero Python loop or gather copies.
