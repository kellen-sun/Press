# Press Phase 5 Optimization Plan — Lossless FP16/BF16 Systems & Kernel Frontier

> **Design Constraint:** **100% lossless FP16/BF16 precision** (no INT4/INT8/FP8 weight or KV-cache quantization). Every optimization below preserves bit-for-bit or mathematically equivalent FP16/BF16 outputs while pushing `Press` from **69% of Tesla T4 datasheet HBM bandwidth** toward the hardware ceiling—and then **breaking past the single-token HBM wall** via lossless speculative decoding.

---

## 0. Baseline & Roofline Context (`Qwen/Qwen3-1.7B`, Tesla T4, `fp16`)

From `benchmarks/results.md` (Phase 4, `max_new_tokens=64`):

| Metric | `batch=1` | `batch=4` | `batch=8` |
| :--- | :---: | :---: | :---: |
| **Phase 4 (CUDA Graphs) Aggregate** | **64.1 tok/s** | **227.5 tok/s** | **413.9 tok/s** |
| **Phase 4 Per-Request Speed** | **64.1 tok/s** | **56.9 tok/s** | **51.7 tok/s** |
| **TPOT (ms / step)** | **15.61 ms** | **17.59 ms** | **19.33 ms** |
| **Effective HBM BW (weights ≈ 3.44 GB)** | **220 GB/s (69%)** | — | — |

**Tesla T4 (`sm_75`) Hardware Envelope:**
- **40 SMs** | **320 GB/s** datasheet HBM2 peak | **~256 GB/s** (~80%) practical sustained cuBLAS peak | **65 TFLOPS** FP16 Tensor Cores (ridge point ≈ **203 FLOPs/byte**).
- **Single-token FP16 weight-read floor:** `3.44 GB / 320 GB/s = 10.75 ms/tok` (**93.0 tok/s**); practical cuBLAS-sustained ceiling (~256 GB/s): **~13.4 ms/tok** (**~74.5 tok/s**).
- **Why Phase 5 splits into two tiers:**
  - **Tier 1 (5.1–5.4)** eliminates every remaining software/launch/sync/allocation/SM-underutilization tax to close the `15.61 ms → ~13.5 ms` gap at `batch=1` and push `batch=8` toward **~480–510 tok/s**.
  - **Tier 2 (5.5–5.7)** attacks the hardware ceiling itself: custom Split-K FP16 GEMV beats cuBLAS at `M=1..4`, chunked prefill eliminates tail-latency spikes under mixed load, and **lossless speculative decoding** amortizes 1 weight read across $k=4$ tokens—shattering the 93 tok/s single-token HBM wall (**130–200+ tok/s** at `batch=1` with 100% identical outputs!).

---

## 1. Current Bottleneck Audit (Exact Code Locations in `Press`)

| # | Bottleneck | Exact Code Location | Root Cause | Measured / Estimated Cost |
| :-: | :--- | :--- | :--- | :--- |
| **B1** | **Hard CPU-GPU Sync on Every Decode Step** | `press/engine/llm_engine.py:157-164` (`_sample`) | `torch.argmax(logits, dim=-1).tolist()` (and `int(tok.item())` loop for non-greedy) forces a synchronous `cudaStreamSynchronize` before step `t+1` can even begin scheduling/preparing inputs. The GPU sits idle during Python scheduling + H2D prep. | **~0.4–0.8 ms/step** pipeline bubble |
| **B2** | **5 Separate Pageable H2D Transfers + 5–10 D2D Buffer Copies** | `press/engine/llm_engine.py:130-141` (`_prepare_decode`) & `press/engine/cuda_graph.py:242-259` (`replay`) | `_prepare_decode` calls `torch.tensor(..., device=self.device)` **5 separate times** from Python lists (`input_ids`, `positions`, `slot_mapping`, `block_tables`, `context_lens`), then `replay()` launches 5–10 `.copy_()`/`.zero_()`/`.fill_()` kernels into static graph buffers (including zeroing the tail of `block_tables` on every step). | **~0.3–0.6 ms/step** |
| **B3** | **60% SM Underutilization in PagedAttention Decode** | `press/kernels/paged_attention.py:482` (`paged_attention_decode`) & `L224-262` (`_paged_attention_decode_kernel`) | `grid = (batch_size, num_q_heads)` launches only **16 thread blocks** at `batch=1` (`Qwen3-1.7B` has 16 Q heads) on a **40-SM** T4—leaving **24 SMs completely idle**. Each block loops serially over all `cdiv(ctx_len, 16)` KV pages (`16.9 GB/s` at `ctx_len=512`, degrading linearly at 2k–16k context). | **~0.2 ms/step** @ short ctx; **~3–15 ms/step** @ 4k–16k ctx |
| **B4** | **4 Kernel Launches + Hidden `.contiguous()` Copies for QK-Norm → RoPE → KV-Store** | `press/model/qwen3.py:169-185` (`_forward_paged`), `press/kernels/rmsnorm.py:209`, `press/kernels/rope.py:238`, `press/kernels/paged_attention.py:293` | Every layer runs 4 separate Triton kernels (`q_norm`, `k_norm`, `apply_rope`, `store_kv_cache`) = **112 launches/step** across 28 layers, materializing `q_normed`, `k_normed`, and `k_out` in HBM. Worse: at `batch > 1`, `qkv.split([2048, 1024, 1024], dim=-1)` produces **non-contiguous** `q`/`k` views (`stride=(4096, 1)`), so `rmsnorm.py:209`'s `x.contiguous()` triggers **56 extra `aten::copy_` HBM copies/step**! | **~0.6–1.1 ms/step** (`batch=1`); **~1.2–1.8 ms/step** (`batch=8`) |
| **B5** | **Extra Residual Allocation & Untuned Triton Launch Configs** | `press/kernels/rmsnorm.py:137-143, 274-275`, `press/model/qwen3.py:390-392`, `press/kernels/swiglu.py:155` | `fused_add_rmsnorm` allocates a brand-new `updated_res_2d = torch.empty_like(x_2d)` on every call (56×/step) instead of updating `residual` in-place; final `model.norm` (`qwen3.py:390`) discards `updated_residual` yet still writes it to HBM. All kernels hardcode `BLOCK_SIZE`/`num_warps` without `@triton.autotune`. | **~0.3–0.5 ms/step** |
| **B6** | **Prefill-Stalling Scheduler & Eager Per-Seq Prefill Loop** | `press/engine/scheduler.py:34-52` (`schedule`) & `press/model/qwen3.py:202-228` (`_forward_paged`) | `schedule()` strictly prefers prefill over decode: a newly arrived 4k-token prompt stalls all running decode sequences for the entire prefill duration. Prefill attention still loops per sequence in Python with `get_kv_for_sequence()` + `repeat_interleave()` + materialized $O(L^2)$ masks. | **+300–600 ms** TPOT spike during concurrent prefill |

---

## 2. Tier 1 — High-ROI Micro-Optimizations (Closing the FP16 Gap to vLLM / TensorRT-LLM)

### 5.1 Async / Zero-Sync Decode Loop & Single Pinned-Memory H2D Transfer

**Problem:** Currently, every decode step pays 5 pageable H2D copies (`llm_engine.py:130-141`), 5–10 D2D copies into static buffers (`cuda_graph.py:242-259`), and a hard `.tolist()` stall (`llm_engine.py:159`) that prevents CPU work for step `t+1` from overlapping with GPU execution of step `t`.

**Implementation Design:**
1. **Single Packed Pinned-Memory Staging Buffer (`CUDAGraphRunner`):**
   - Pre-allocate one contiguous **page-locked (`pin_memory=True`)** CPU `int32` staging buffer (and a matching contiguous GPU buffer) holding all 5 decode metadata arrays packed back-to-back:
     `[input_ids (B) | positions (B) | slot_mapping (B) | context_lens (B) | block_tables (B * max_blocks)]`.
   - Note: Downcast `input_ids`, `positions`, and `slot_mapping` from `int64` to `int32` (halving H2D transfer bytes; `embed_tokens` and Triton kernels accept `int32` directly and cast indices to `tl.int64` internally where needed).
   - Write directly into the pinned NumPy/Torch CPU views (including padding rows `[bsz:graph_bsz]` on the CPU!) and issue **one single `non_blocking=True` H2D `.copy_()`** into the static GPU buffer. Zero intermediate GPU tensor allocations, zero D2D copies, zero tail-zeroing kernels!
2. **In-Graph Greedy Sampling + 1-Step Async Overlap:**
   - Capture greedy `argmax` (or Gumbel-max / multinomial sampling with pre-sampled uniform noise) **inside the CUDA Graph** or immediately on the compute stream, writing `next_token_ids` into a tiny pinned-memory GPU→CPU staging buffer (`[max_batch_size]`, `int32`) via `non_blocking=True` plus a `torch.cuda.Event`.
   - **1-Step Pipeline Overlap (vLLM v1 / SGLang Zero-Overhead Scheduler pattern):**
     - While the GPU replays step `t`, the CPU prepares step `t+1` metadata assuming the previous batch continues (updating `positions += 1`, `context_lens += 1`, allocating the next KV block if `(pos + 1) % block_size == 0`).
     - Wait on step `t-1`'s event only when reading `next_token_ids` to feed into step `t+1` (or feed `next_token_ids` directly on-GPU via a tiny pointer-copy / device-side update when no sequence finishes, synchronizing only to check EOS/stop conditions asynchronously).
   - Even without speculative CPU lookahead, simply fusing the 5 H2D copies into 1 pinned `non_blocking=True` transfer + overlapping `postprocess` of step `t-1` with GPU replay of step `t` removes almost the entire host bubble.

**Target Files:** `press/engine/cuda_graph.py`, `press/engine/llm_engine.py`, `press/engine/scheduler.py`.

---

### 5.2 In-Place `fused_add_rmsnorm` + Triton `@triton.autotune`

**Problem:** `fused_add_rmsnorm` (`press/kernels/rmsnorm.py:274-275`) allocates a fresh `updated_res_2d` tensor 56 times per step and performs a redundant `.contiguous()` check/copy. Meanwhile, `rmsnorm.py`, `swiglu.py`, `rope.py`, and `paged_attention.py` use fixed `BLOCK_SIZE` and default `num_warps`/`num_stages` without hardware-specific autotuning.

**Implementation Design:**
1. **In-Place Residual Update (`inplace=True` fast path):**
   - Modify `_fused_add_rmsnorm_kernel` to support `R_out_ptr == R_ptr` (writing `h = x + residual` directly back into `residual` in-place) and add an optional `STORE_RESIDUAL: tl.constexpr = True` flag so the final `model.norm` (`press/model/qwen3.py:390`) skips writing `updated_residual` to HBM entirely (saving 1 full hidden-state write per step).
   - Make `_rmsnorm_kernel` and `_fused_add_rmsnorm_kernel` **stride-aware** (`stride_x_row`, `stride_x_col` or checking `stride(-1) == 1`) so non-contiguous leading-dim views never trigger `.contiguous()`.
2. **Hardware-Specific `@triton.autotune` (T4 `sm_75` & L4 `sm_89`):**
   - Add `@triton.autotune` (keyed on `(N,)` or `(num_rows_bucket, N)`) to:
     - `_swiglu_kernel`: sweep `BLOCK_SIZE ∈ {256, 512, 1024, 2048}`, `num_warps ∈ {2, 4, 8}`. At `batch=1`, `hidden=6144`: `BLOCK_SIZE=256` launches **24 blocks** (60% of T4 SMs) vs. only **6 blocks** today with `BLOCK_SIZE=1024`!
     - `_rmsnorm_kernel` & `_fused_add_rmsnorm_kernel`: sweep `num_warps ∈ {2, 4, 8}`, `num_stages ∈ {1, 2, 3}`. For `N=2048` on T4, `num_warps=4` often beats `num_warps=8` due to lower warp-reduction sync overhead at small `num_rows`.
   - Ensure CUDA Graph warmup (`cuda_graph.py:194`) runs before capture so autotuner compilation completes during warmup and never during stream capture.

**Target Files:** `press/kernels/rmsnorm.py`, `press/kernels/swiglu.py`, `press/model/qwen3.py`.

---

### 5.3 FlashDecoding Split-K PagedAttention

**Problem:** `_paged_attention_decode_kernel` (`press/kernels/paged_attention.py:482`) launches `grid = (batch_size, num_q_heads)`. At `batch=1` for `Qwen3-1.7B`, that is only `1 × 16 = 16` thread blocks on a **40-SM** T4—leaving 60% of the GPU idle and saturating only **16.9 GB/s** (5.3% of HBM peak!) at `ctx_len=512`. At 4k–16k context lengths, attention becomes the single largest bottleneck.

**Implementation Design (2-Stage FlashDecoding):**
1. **Stage 1 — Parallel Split-K Attention (`_paged_attention_splitk_kernel`):**
   - Launch 3D grid: `grid = (batch_size, num_q_heads, num_splits)`.
   - Choose `num_splits` dynamically (or bucketed for CUDA Graph compatibility, e.g. `num_splits = 4` or `8` for `batch <= 4`, `num_splits = 2` for `batch = 8`, `num_splits = 1` for `batch >= 16`):
     - At `batch=1`, `num_splits=4` → `1 × 16 × 4 = 64` thread blocks (1.6 blocks/SM across all 40 T4 SMs!).
     - At `batch=1`, `ctx_len=4096`, `num_splits=8` → `128` thread blocks (full occupancy, ~180–240 GB/s HBM BW!).
   - Each split `(seq_idx, q_head_idx, split_idx)` processes a contiguous slice of KV blocks `[blk_start, blk_end)` using the exact same `fp32` online softmax loop, and writes:
     - `mid_out[seq_idx, q_head_idx, split_idx, :]` (`fp32`, shape `[B, H_q, num_splits, D]`)
     - `mid_lse[seq_idx, q_head_idx, split_idx]` (`fp32` log-sum-exp $m_s + \log(\ell_s)$, shape `[B, H_q, num_splits]`)
   - Empty splits (when `blk_start >= num_blocks_for_seq`) write `mid_lse = -inf` and exit immediately (safe for variable `context_lens` inside a static CUDA Graph!).
2. **Stage 2 — Log-Sum-Exp Reduction (`_paged_attention_reduce_kernel`):**
   - Launch 2D grid `(batch_size, num_q_heads)`:
   - Load `mid_lse[b, h, 0..num_splits-1]`, compute global `m_global = max(mid_lse)`, compute normalized weights `w_s = exp(mid_lse_s - m_global)`, and reduce:
     $$\text{out} = \frac{\sum_{s=0}^{S-1} w_s \cdot \text{mid\_out}_s}{\sum_{s=0}^{S-1} w_s}$$
   - Cast to `fp16`/`bf16` and store to `out[b, h, :]`.
3. **GQA-Aware L2 Cache Coalescing (Bonus):**
   - Group `NUM_KV_GROUPS` (2 for Qwen3-1.7B, 4–8 for Llama-3-8B) query heads inside a **single** thread block (`grid = (batch, num_kv_heads, num_splits)`) so each KV block is loaded from HBM **once** and reused across all Q heads in the group via Tensor Core `tl.dot` (or register broadcast)—cutting KV-cache HBM traffic by **2×** on Qwen3-1.7B (and 4×–8× on higher-GQA models)!
4. **CUDA Graph Compatibility:**
   - Pre-allocate `mid_out` and `mid_lse` in the shared `graph_pool` (or as static scratch buffers on `CUDAGraphRunner`); `num_splits` is fixed per `(graph_bsz)` bucket, so it captures cleanly with zero host syncs.

**Target Files:** `press/kernels/paged_attention.py`, `press/engine/cuda_graph.py`.

---

### 5.4 Megakernel Fusion: Fused `QK-Norm + RoPE + KV-Store`

**Problem:** In `Qwen3Attention._forward_paged` (`press/model/qwen3.py:169-185`), every layer executes **4 separate Triton kernels** (`q_norm`, `k_norm`, `apply_rope`, `store_kv_cache`) + **2 hidden `.contiguous()` copies** at `batch > 1` (because `qkv.split(..., dim=-1)` returns strided views!). Across 28 layers, that is **112–168 kernel launches/step** and 4 unnecessary HBM round-trips of Q and K.

**Implementation Design:**
Collapse all 4 operations into **one single Triton megakernel**: `fused_qkv_qk_norm_rope_kv_store(...)`.
- **Inputs:**
  - `qkv`: `[total_tokens, q_size + 2 * kv_size]` (direct output of `self.qkv_proj(hidden_states)` — **no `.split()` or `.contiguous()` ever called!**)
  - `q_norm_w`, `k_norm_w`: `[head_dim]`
  - `cos`, `sin`: `[total_tokens, head_dim]` (or pass `positions` + `cos_cache`/`sin_cache` directly to also eliminate the `rotary_emb` gather kernel!)
  - `slot_mapping`: `[total_tokens]` (`int32`)
  - `k_cache_layer`, `v_cache_layer`: `[num_blocks, num_kv_heads, block_size, head_dim]`
- **Outputs:**
  - `q_out`: `[total_tokens, num_q_heads, head_dim]` (contiguous, ready for `paged_attention_decode`)
  - `k_cache_layer`, `v_cache_layer` updated directly in-place! (During decode, `k_out` and `v_out` are **never even materialized in HBM** outside the KV cache!)
- **Grid & Program Mapping:**
  - `grid = (total_tokens, num_q_heads + num_kv_heads)` (at `batch=1`, `1 × 24 = 24` blocks; at `batch=8`, `192` blocks).
  - If `pid_head < num_q_heads` (**Q-head program**):
    1. Load `q_vec[0:D]` directly from `qkv_ptr + tok * stride_qkv_t + pid_head * D` into `fp32` registers.
    2. Apply **Q-Norm** in registers: `q = q * rsqrt(mean(q^2) + eps) * q_norm_w`.
    3. Load `cos[tok, 0:D//2]` and `sin[tok, 0:D//2]` and apply **NeoX RoPE** in registers (`out1 = q1*c - q2*s`, `out2 = q2*c + q1*s`).
    4. Store directly to `q_out[tok, pid_head, :]`.
  - Else (**KV-head program**, `h = pid_head - num_q_heads`):
    1. Load `slot = slot_mapping[tok]`.
    2. Load `k_vec[0:D]` from `qkv_ptr + tok * stride_qkv_t + (q_size + h * D)` into `fp32` registers.
    3. Apply **K-Norm** in registers (`k_norm_w`).
    4. Apply **NeoX RoPE** in registers (`cos`, `sin`).
    5. Load `v_vec[0:D]` from `qkv_ptr + tok * stride_qkv_t + (q_size + kv_size + h * D)`.
    6. If `slot >= 0`, compute `block_id = slot // BLOCK_SIZE_KV`, `block_off = slot % BLOCK_SIZE_KV` and scatter `k_rot` and `v_vec` **directly into `k_cache_layer` and `v_cache_layer`**!
- **Savings:**
  - **84 fewer kernel launches/step** (112 → 28), plus **56 fewer `.contiguous()` copies/step** at `batch > 1`.
  - Eliminates HBM writes/reads for `q_normed`, `k_normed`, and `k_out` completely.
  - Bonus: Passing `positions` + `cos_cache`/`sin_cache` directly into this kernel also removes the 2 `cos`/`sin` index-gather kernels in `RotaryEmbedding.forward` (`qwen3.py:98-99`).

**Target Files:** `press/kernels/fused_qkv_prep.py` (new), `press/model/qwen3.py`.

---

## 3. Tier 2 — Novel / Frontier Lossless FP16 Optimizations (Breaking Past Standard FP16 Ceilings)

### 5.5 Custom Split-K FP16 GEMV Kernel (`M = 1..4`)

**Why This Matters:**
After Tier 1, **>85% of the remaining ~13.5 ms decode step** is spent inside `nn.Linear` (cuBLAS `cublasGemmEx` / `cublasHgemm`) across 112 layer projections + `lm_head` (`2048 → 151,936`, which alone is **622 MB = 18% of all model weights**!).
At `M = 1..4` on Turing T4 (`sm_75`), cuBLAS GEMM heuristics suffer from:
1. **Tensor Core M-padding waste:** `mma.sync` tiles require `M ≥ 8` or `M ≥ 16`, wasting compute/register pressure at `M=1`.
2. **Wave quantization & low HBM utilization:** Standard GEMV kernels often under-saturate T4's 320 GB/s HBM2 bus (~220–250 GB/s) on tall/skinny matrices like `down_proj` (`6144 → 2048`) and `o_proj` (`2048 → 2048`).

**Implementation Design:**
Write a specialized **Split-K / Warp-Reduced Vectorized `fp16x2` (`half2` / `int4` 128-bit) GEMV** kernel (in Triton or a tiny PyTorch CUDA C++ extension via `torch.utils.cpp_extension`) dispatched when `M <= 4` and `K % 8 == 0`:
1. **128-bit Vectorized Weight Loads (`float4` / 8× FP16 per instruction):**
   - Each warp of 32 threads cooperatively computes 1–4 output rows (`N_PER_BLOCK`).
   - Across `K`, each thread issues coalesced 128-bit (`8 × fp16`) loads of `W[n, k:k+8]` and broadcasts/reuses `x[m, k:k+8]` from L1/shared memory, accumulating into `fp32` registers (`fma.rn.f32`).
   - Warp-level `__shfl_down_sync` reduction sums partial dot products with zero shared-memory bank conflicts.
2. **Split-K for `K > N` Shapes (`down_proj`: `K=6144, N=2048`):**
   - Splitting `K` across `SPLIT_K ∈ {2, 4}` blocks exposes more parallel memory streams to saturate T4's HBM2 controllers, followed by an atomic-add or tiny reduction kernel.
3. **Dispatch Policy:**
   - `M <= 4`: Custom Split-K FP16 GEMV (targets **265–290 GB/s**, i.e., **83–90% of datasheet T4 HBM peak** vs. cuBLAS's ~75–80%).
   - `M >= 5`: Fall through to cuBLAS Tensor Core GEMM.
   - **Precision:** `fp32` accumulation guarantees 100% lossless parity with cuBLAS FP16 GEMM (often *more* accurate than Tensor Core `fp16` accumulation).

**Target Files:** `press/kernels/gemv_fp16.py` (or `press/kernels/csrc/gemv_fp16.cu`), `press/model/qwen3.py`.

---

### 5.6 Chunked Prefill + Mixed Prefill/Decode Batching

**Problem:** In `press/engine/scheduler.py:34-52`, prefill and decode are mutually exclusive phases. If 7 users are decoding at 52 tok/s and a new 4,096-token prompt arrives, all 7 users freeze for ~400+ ms while the prompt prefills. Furthermore, `Qwen3Attention._forward_paged` (`qwen3.py:202-228`) runs an eager Python loop for prefill.

**Implementation Design (Sarathi-Serve / vLLM Chunked Prefill):**
1. **Token-Budgeted Mixed Scheduler (`Scheduler.schedule`):**
   - Replace the binary `(seqs, is_prefill)` return with a unified `ScheduledBatch(prefill_seqs, prefill_chunk_lens, decode_seqs)` governed by a fixed per-step token budget `max_num_batched_tokens` (e.g., `512` tokens).
   - Always schedule all running decode sequences first (cost: `B_decode` tokens, e.g. `8` tokens), then fill the remaining budget (`512 - 8 = 504` tokens) with a **chunk** of the next waiting prefill sequence (`seq.num_prefilled_tokens += chunk_len`).
   - **Why this is a massive win on T4:** Decode has arithmetic intensity ~`8 FLOPs/byte`, far below T4's `203 FLOPs/byte` ridge point. Piggybacking a 128–256 token prefill chunk onto a decode step **hides the decode weight-read latency inside the compute-bound prefill GEMMs**—keeping decode TPOT nearly flat while improving overall GPU utilization!
2. **Unified Triton Paged Prefill Attention + Mixed Dispatch:**
   - Replace the Python prefill loop in `qwen3.py:202-228` with a Triton **Chunked Paged FlashAttention** kernel (handling `q_len > 1` attending to paged `kv_len >= q_len` with causal offset `kv_len - q_len` and native GQA, zero `get_kv_for_sequence` copies, zero $O(L^2)$ mask allocation).
   - In `_forward_paged`, run **one** fused `qkv_proj` + `fused_qkv_qk_norm_rope_kv_store` across the concatenated `[prefill_tokens + decode_tokens]`, then split only for attention (chunked prefill Triton kernel for prefill slice, FlashDecoding Split-K for decode slice), then re-merge for `o_proj` and `MLP`!
   - When `prefill_tokens == 0`, dispatch straight to the Phase 4/5.1 CUDA Graph fast path with zero overhead.

**Target Files:** `press/engine/sequence.py`, `press/engine/scheduler.py`, `press/engine/llm_engine.py`, `press/kernels/paged_attention.py`, `press/model/qwen3.py`.

---

### 5.7 Lossless Speculative Decoding (Breaking the FP16 HBM Wall!)

**Why This Is the Crown Jewel of Lossless FP16:**
At `batch=1`, pure autoregressive FP16 decode can **never** exceed `320 GB/s / 3.44 GB = 93.0 tok/s` on a T4—physics forbids reading 3.44 GB of weights faster than HBM2 bandwidth.
**Speculative decoding** exploits the massive gap between `batch=1` (1 FLOP/byte) and T4's ridge point (203 FLOPs/byte): verifying $K=4$ or $K=5$ candidate tokens in **one single forward pass** reads the 3.44 GB of weights **once** and takes almost the exact same time as `batch=1` (`~16–17 ms` vs. `15.6 ms`—recall `batch=4` in Phase 4 only added `+1.98 ms`!).
With **exact rejection sampling** (Leviathan et al. / Chen et al.), the output distribution is **mathematically 100% identical** to standard autoregressive FP16 decoding (and 100% token-for-token identical for greedy decoding).

We will implement **two complementary, modular drafters** behind a single `SpeculativeRunner` interface:

#### Track A: Prompt-Lookup / N-Gram Self-Speculation (Zero Extra VRAM, Zero Extra Model)
- **How it works:** Maintain a fast CPU/hash index of $n$-grams ($n \in \{4, 3, 2\}$) over the prompt + generated tokens so far. Before each target step, look up the trailing $n$-gram; if matched, propose the next $K=4$ tokens immediately (takes `< 0.05 ms` on CPU, **0 MB extra VRAM**).
- **Where it shines:** Code editing, summarization, RAG/document Q&A, JSON/structured extraction, multi-turn chat—often achieves **60–85% acceptance rate** → **2.2×–3.5× lossless speedup** (`150–230 tok/s` at `batch=1` on T4!).
- **Zero downside:** When no $n$-gram matches, it falls back cleanly to standard 1-token CUDA Graph decode with `< 0.05 ms` overhead.

#### Track B: Draft-Model Speculation (`Qwen/Qwen3-0.6B` Drafting for `Qwen/Qwen3-1.7B`)
- **Why `Qwen3-0.6B` → `Qwen3-1.7B` is ideal:**
  - Same tokenizer, same vocabulary (`151,936`), same Qwen3 architecture (runs natively on `Press`'s exact `Qwen3ForCausalLM` + `CUDAGraphRunner`!).
  - `Qwen3-0.6B` is ~1.2 GB in FP16 (~3× smaller weights → ~`4–5 ms/tok` under CUDA Graphs, and only ~1.2 GB extra VRAM out of T4's 15 GB).
  - For $K=4$ draft steps: Draft cost ≈ `4 × 4.5 ms = 18 ms`? Wait—let's check the math carefully!
    - **Honest T4 Roofline Check for `0.6B → 1.7B`:**
      - `Qwen3-0.6B` has `~0.60B` non-embedding + tied embedding params (`~1.2 GB` in FP16). At `250 GB/s`, 1 draft step takes `~4.8 ms`, so $K=3$ draft steps take `~14.4 ms`, plus 1 target verification step (`~16.5 ms`) = `~31 ms` total.
      - With expected accepted tokens $E[\tau] \approx 3.2$ (out of $K+1 = 4$ max, since verification also yields 1 bonus token): `3.2 / 0.031 s ≈ 103 tok/s` (**~1.4–1.6×** over Tier 1 `batch=1`!).
      - For even higher draft-to-target ratios (e.g., `Qwen3-0.6B` drafting for **`Qwen3-4B`** or **`Qwen3-8B`**, or on L4/A100), draft cost is a tiny fraction of target cost and speedup jumps to **2.2×–3.0×**!
- **Unified Target Verification Engine (Required by Both Track A & Track B):**
  - **Multi-Token Causal Verification Kernel:** Extend `paged_attention_decode` (or reuse 5.6's chunked paged attention) to verify $K+1$ tokens per sequence in a **single CUDA Graph replay** (`verify_bsz = batch * (K + 1)` with causal mask within each sequence's $K+1$ window).
  - **KV-Cache Rollback (`BlockManager.truncate`):** On rejection at position $j < K$, simply decrement `seq.num_tokens` back to the last accepted position + 1 and free any trailing physical KV blocks that became empty—O(1) pointer rewind, zero KV-cache data movement!
  - **Exact Lossless Verification:**
    - Greedy (`temperature == 0`): accept longest prefix where `draft_tok[i] == argmax(target_logits[i])`, then emit `argmax(target_logits[accepted])` as the bonus/correction token.
    - Stochastic (`temperature > 0`): accept with probability $\min(1, p_{\text{target}}(x_i) / p_{\text{draft}}(x_i))$; on first rejection, resample from $\text{norm}(\max(0, p_{\text{target}} - p_{\text{draft}}))$.

**Target Files:** `press/engine/speculative.py` (new), `press/engine/block_manager.py`, `press/engine/llm_engine.py`, `press/engine/cuda_graph.py`.

---

## 4. Expected Impact Table (Tesla T4, `Qwen/Qwen3-1.7B`, Lossless `fp16`)

*Baseline (Phase 4 CUDA Graphs): `batch=1` = **64.1 tok/s** (`15.61 ms/step`), `batch=8` = **413.9 tok/s** (`19.33 ms/step`).*

| Item | Optimization | Est. Saved (`batch=1`) | Est. Saved (`batch=8`) | Cumulative Target `batch=1` | Cumulative Target `batch=8` | Difficulty | Learning Value |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5.1** | Async Decode Loop + 1 Pinned H2D | `0.6–1.0 ms` | `0.8–1.2 ms` | ~68 tok/s | ~440 tok/s | Medium | High (vLLM v1 / SGLang host-overlap) |
| **5.2** | In-Place `fused_add_rmsnorm` + `@triton.autotune` | `0.3–0.5 ms` | `0.4–0.6 ms` | ~70 tok/s | ~455 tok/s | Low | Medium (Triton tuning & zero-alloc) |
| **5.3** | FlashDecoding Split-K PagedAttention | `0.2 ms` (short) / **`3–12 ms` (4k+ ctx)** | `0.2 ms` (short) / **`2–8 ms` (4k+ ctx)** | ~71 tok/s *(2–4× faster @ 4k–16k ctx!)* | ~465 tok/s *(dramatic long-ctx win)* | Medium-High | Very High (2-stage LSE split-K) |
| **5.4** | Fused `QK-Norm + RoPE + KV-Store` Megakernel | `0.5–0.8 ms` | `1.0–1.6 ms` *(kills 56 `.contiguous()` copies!)* | **~74–76 tok/s** (`~13.3 ms`) | **~500–520 tok/s** (`~15.5 ms`) | Medium-High | Very High (Megakernel fusion) |
| **5.5** | Custom Split-K FP16 GEMV (`M=1..4`) | `0.8–1.5 ms` | `0 ms` *(cuBLAS wins at `M=8`)* | **~80–84 tok/s** (`~12.0 ms`, ~90% HBM peak!) | ~510 tok/s | High | Very High (Beat cuBLAS at skinny M) |
| **5.6** | Chunked Prefill + Mixed Batching | Flat TPOT under load | Flat TPOT under load | No decode stalls (`-85%` p99 TPOT) | Higher mixed throughput | High | Very High (Sarathi / vLLM scheduler) |
| **5.7A** | Speculative Decoding — N-Gram / Prompt-Lookup | Amortizes 1 weight read over ~2.5–3.5 toks | Modest (compute-bound at large B) | **140–220+ tok/s** *(on code/RAG/edits)* | — | Medium | High (Zero-VRAM lossless speedup) |
| **5.7B** | Speculative Decoding — `Qwen3-0.6B` Draft | Amortizes 1 weight read over ~3.2 toks | Modest | **100–120 tok/s** *(1.7B target)* / **2.2–3× on 4B–8B** | — | High | Very High (Full draft+verify engine) |

> **Summary of Trajectory (`batch=1`, `Qwen3-1.7B`, T4, Lossless `fp16`):**
> `23.5 tok/s` (HF) → `64.1 tok/s` (Phase 4) → **`~75 tok/s`** (Tier 1: 5.1–5.4) → **`~82 tok/s`** (+5.5 Custom GEMV, ~88% of datasheet HBM2 peak!) → **`105–220+ tok/s`** (+5.7 Lossless Speculative Decoding, breaking past the 93 tok/s single-token HBM ceiling!).

---

## 5. Recommended Implementation Order

Execute in **4 focused milestones**, verifying exact greedy parity (`32/32` vs. Phase 4 baseline) and T4 benchmarks after each milestone:

1. **Milestone 5A — Quick Kernel & Host Wins (`5.2` → `5.1`):**
   - Start with **5.2** (in-place `fused_add_rmsnorm` + `@triton.autotune`) — lowest risk, immediately cleans up memory traffic and warms up autotuning inside `CUDAGraphRunner`.
   - Follow with **5.1** (single packed pinned-memory H2D buffer + `int32` metadata + async overlap). Directly shrinks the `llm_engine.py` / `cuda_graph.py` hot loop before we add more kernel complexity.
2. **Milestone 5B — Attention & Megakernel Craft (`5.4` → `5.3`):**
   - Build **5.4** (`fused_qkv_qk_norm_rope_kv_store`) — eliminates 84 kernel launches/step and the 56 hidden `.contiguous()` copies at `batch=4/8`, giving the biggest `batch=8` jump (**~414 → ~500+ tok/s**).
   - Build **5.3** (FlashDecoding Split-K PagedAttention with GQA head-grouping) — unlocks full 40-SM saturation at `batch=1` and adds a dedicated **long-context (2k / 4k / 8k) decode benchmark** to `benchmarks/results.md`.
3. **Milestone 5C — Breaking the HBM Wall (`5.7A` → `5.5` → `5.7B`):**
   - Build **5.7A** (Prompt-Lookup / N-Gram Speculative Decoding + multi-token CUDA-Graph verification + O(1) KV-cache rollback). Zero extra VRAM, immediate **2×–3×** lossless speedup on code/RAG/summarization, and establishes the full verification + rollback infrastructure.
   - Build **5.5** (Custom Split-K FP16 GEMV for `M=1..4`) — pushes raw autoregressive decode past cuBLAS toward **~80–84 tok/s** (and speeds up both target verification and draft steps!).
   - Plug **5.7B** (`Qwen3-0.6B` draft model) into the already-tested 5.7A verification engine.
4. **Milestone 5D — Production Serving Systems (`5.6`):**
   - Implement **5.6** (Chunked Prefill + Mixed Prefill/Decode Batching + Triton Chunked Paged Prefill kernel) and add a **mixed-load TPOT tail-latency benchmark** (e.g., 8 active decode streams while a 4k prompt arrives).

---

## 6. Verification & Benchmarking Protocol (Lossless Gate)

Every milestone must pass before merging:
1. **Unit & Kernel Parity (`pytest`):** Max abs diff `< 1e-3` (`fp16`) against PyTorch reference across power-of-2 and non-power-of-2 shapes, scrambled block tables, and padded CUDA Graph buckets.
2. **Real-Weight Lossless Parity (`Qwen/Qwen3-1.7B`):**
   - **100% exact greedy token-for-token match** (`64/64`) vs. Phase 4 CUDA Graph baseline for `5.1`, `5.2`, `5.3`, `5.4`, `5.6`, and **5.7** (speculative decoding must produce bit-identical greedy tokens to non-speculative decoding!).
3. **Expanded T4 Benchmark Suite (`benchmarks/results.md`):**
   - Short-context decode: `batch ∈ {1, 4, 8}` (`max_new_tokens=64`).
   - Long-context decode (for **5.3**): `ctx_len ∈ {512, 2048, 4096, 8192}` at `batch=1` and `batch=4`.
   - Mixed-load serving (for **5.6**): p50/p99 TPOT with concurrent 4k-token prefill arrivals.
   - Speculative throughput (for **5.7**): acceptance rate $\alpha$, mean accepted tokens/step, and effective tok/s across general chat, code editing, and RAG prompts.
