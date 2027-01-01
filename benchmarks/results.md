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

---

## Phase 3A — Elementwise & Reduction Triton Kernels (`SwiGLU`, `RMSNorm`, `RoPE`)

Hardware: **Colab Tesla T4 (15 GB)** | Dtype: **`fp16`** | Triton: **`3.8.0`** | Date: **2027-01-01**

### Verification
* **CUDA Kernel Parity (`tests/test_triton_kernels.py`):** **30 / 30 PASSED** (`fp16` + `fp32`, including non-power-of-2 shapes & non-contiguous strides)
* **Real-Weight `Qwen/Qwen3-1.7B` Parity:** **32 / 32 exact token-for-token match** at both `batch=1` and `batch=2`

### Standalone Kernel Micro-Benchmarks (Median Latency, `fp16`)

| Kernel | Tokens | PyTorch | Triton | Speedup | Effective HBM BW |
| :--- | :---: | :---: | :---: | :---: | :---: |
| SwiGLU (`2*6144 → 6144`) | 8 | 45.6 µs | 66.0 µs | 0.69× | 4.5 GB/s |
| RMSNorm (`2048`) | 8 | 130.8 µs | **67.8 µs** | **1.93×** | 1.0 GB/s |
| Fused Residual + RMSNorm (`2048`) | 8 | 139.2 µs | **84.0 µs** | **1.66×** | 1.6 GB/s |
| Fused RoPE (`16Q + 8K, D=128`) | 8 | 178.5 µs | **86.0 µs** | **2.08×** | 1.2 GB/s |
| SwiGLU (`2*6144 → 6144`) | 512 | 239.4 µs | **123.3 µs** | **1.94×** | **153.0 GB/s** |
| RMSNorm (`2048`) | 512 | 223.4 µs | **70.8 µs** | **3.15×** | 59.3 GB/s |
| Fused Residual + RMSNorm (`2048`) | 512 | 248.2 µs | **90.0 µs** | **2.76×** | 93.3 GB/s |
| Fused RoPE (`16Q + 8K, D=128`) | 512 | 254.6 µs | **144.9 µs** | **1.76×** | 44.3 GB/s |

*(Note: At 8 tokens, Triton’s Python launch overhead (~65 µs) dominates tiny ops like SwiGLU; at 512 tokens every kernel wins **1.76×–3.15×**, and Phase 4 CUDA Graphs will eliminate Python launch overhead at small batch sizes.)*

### End-to-End `Qwen3-1.7B` Throughput (Phase 3A vs. Phase 2)

| Batch Size | Phase 2 (PyTorch) | Phase 3A (+SwiGLU/RMSNorm/RoPE) | Delta |
| :---: | :---: | :---: | :---: |
| 1 | 23.9 tok/s | **26.7 tok/s** | **+11.7%** |
| 4 | 63.9 tok/s | **65.5 tok/s** | +2.5% |
| 8 | 80.5 tok/s | **82.4 tok/s** | +2.4% |

* **Prefix caching (395-tok prompt):** Cold `83.1 ms` → Warm `74.0 ms` (1.12×).
* **Next (Phase 3B):** Replace the per-sequence Python KV gather loop with our batched **Triton KV-Store + PagedAttention Decode** kernel to unlock big `batch=4/8` gains.

---

## Phase 3B — Triton `store_kv_cache` & Batched `PagedAttention` Decode (FlashDecoding)

Hardware: **Colab Tesla T4 (15 GB)** | Dtype: **`fp16`** | Triton: **`3.8.0`** | Date: **2027-01-01**

### Verification
* **CUDA Kernel Parity (`tests/test_triton_kernels.py`):** **38 / 38 PASSED** (`fp16` + `fp32`, including `store_kv_cache` and `paged_attention_decode` with scrambled block tables & GQA)
* **Real-Weight `Qwen/Qwen3-1.7B` Parity:** Prompt 0 `31/32` (1 near-tied token between PyTorch SDPA and `fp32` online softmax), Prompt 1 `32/32`; `batch=2` matches `batch=1` **32/32** on both prompts!

### Standalone `PagedAttention` Decode Micro-Benchmark (`ctx_len=512`, `block_size=16`, `fp16`)

| Kernel | Batch Size | Phase 2 (Python Gather + SDPA) | Phase 3B (Triton FlashDecoding) | Speedup | Effective HBM BW |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PagedAttention Decode | 1 | 331.6 µs | **124.4 µs** | **2.67×** | 16.9 GB/s |
| PagedAttention Decode | 4 | 1185.8 µs | **146.2 µs** | **8.11×** | 57.6 GB/s |
| PagedAttention Decode | 8 | 2162.9 µs | **153.7 µs** | **14.08×** | **109.6 GB/s** |

### End-to-End `Qwen3-1.7B` Throughput (Phase 2 → Phase 3A → Phase 3B)

| Batch Size | Phase 2 (PyTorch) | Phase 3A (+SwiGLU/RMSNorm/RoPE) | **Phase 3B (+Triton PagedAttention)** | Per-Request Speed (3B) | **Speedup vs Phase 2** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 23.9 tok/s | 26.7 tok/s | **34.4 tok/s** | 34.4 tok/s | **1.44×** |
| 4 | 63.9 tok/s | 65.5 tok/s | **112.5 tok/s** | 28.1 tok/s | **1.76×** |
| 8 | 80.5 tok/s | 82.4 tok/s | **191.5 tok/s** | **23.9 tok/s** | **2.38×** |

* **Key win:** At `batch=8`, per-request speed jumped from `10.1` → **`23.9 tok/s`**—serving **8 concurrent users** at the exact same per-user speed Phase 2 achieved for 1 user (**8.0× total throughput** over Phase 2 `batch=1`)!
* **Next (Phase 4):** **CUDA Graphs** for decode to eliminate remaining Python/Triton kernel launch overhead (~15–20 ms/step) and push `batch=1` toward 50–70 tok/s and `batch=8` even higher.
