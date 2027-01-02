"""Unit and parity tests for Phase 4 CUDA Graph decode runner.

===============================================================================
REVIEW GUIDE — What Each Test Proves
===============================================================================
1. `test_bucket_selection` (CPU):
   Proves `CUDAGraphRunner.pick_batch_size` maps any dynamic batch size `bsz`
   to the smallest captured bucket `>= bsz` (e.g., 3 -> 4, 5 -> 8) and returns
   `None` when `bsz <= 0` or `bsz > max_batch_size` so `LLMEngine` cleanly
   falls back to eager decode.

2. `test_rotary_ensure_cache_no_sync` (CPU):
   Proves `RotaryEmbedding.ensure_cache(max_pos, device)` pre-populates
   `_cos_cache` / `_sin_cache` up to `max_position_embeddings` and that
   subsequent `forward()` calls return identical `(cos, sin)` tensors without
   rebuilding or resizing the cache (eliminating `.item()` host-device syncs
   that would abort CUDA Graph stream capture).

3. `test_cuda_graph_parity_and_padding` (CUDA, fp16):
   Proves end-to-end CUDA Graph decode correctness on a non-power-of-2 batch
   of 3 prompts padded into bucket 4 with `slot_mapping = -1`:
   - Exact token-for-token greedy parity vs. eager `LLMEngine`
     (`enable_cuda_graphs=False`).
   - Zero KV-cache corruption: both active blocks (including block 0, which
     padded row 3 points to with `slot_mapping = -1`) and untouched sentinel
     blocks match the eager engine exactly.
===============================================================================
"""

from __future__ import annotations

import pytest
import torch

from press.engine.cuda_graph import CUDAGraphRunner
from press.engine.generator import SamplingParams
from press.engine.kv_cache import PagedKVCache
from press.engine.llm_engine import LLMEngine
from press.model.config import Qwen3Config
from press.model.qwen3 import Qwen3ForCausalLM, RotaryEmbedding


def _tiny_config() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        eos_token_id=255,
    )


def test_bucket_selection() -> None:
    cfg = _tiny_config()
    model = Qwen3ForCausalLM(cfg).eval()
    kv_cache = PagedKVCache(
        config=cfg,
        num_blocks=16,
        block_size=16,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    runner = CUDAGraphRunner(
        model=model,
        kv_cache=kv_cache,
        max_num_seqs=16,
        max_blocks_per_seq=8,
    )
    assert runner.batch_sizes == [1, 2, 4, 8, 16]
    assert runner.max_batch_size == 16

    expected = {
        -1: None,
        0: None,
        1: 1,
        2: 2,
        3: 4,
        4: 4,
        5: 8,
        7: 8,
        8: 8,
        9: 16,
        16: 16,
        17: None,
        32: None,
    }
    for bsz, bucket in expected.items():
        assert runner.pick_batch_size(bsz) == bucket, f"bsz={bsz}: expected {bucket}"

    # Non-power-of-2 max_num_seqs should also include max_num_seqs as the top bucket.
    runner_12 = CUDAGraphRunner(
        model=model,
        kv_cache=kv_cache,
        max_num_seqs=12,
        max_blocks_per_seq=8,
    )
    assert runner_12.batch_sizes == [1, 2, 4, 8, 12]
    assert runner_12.pick_batch_size(9) == 12
    assert runner_12.pick_batch_size(12) == 12
    assert runner_12.pick_batch_size(13) is None


def test_rotary_ensure_cache_no_sync() -> None:
    max_pos = 128
    head_dim = 16
    device = torch.device("cpu")

    rope_lazy = RotaryEmbedding(head_dim=head_dim, max_position_embeddings=max_pos)
    rope_prebuilt = RotaryEmbedding(head_dim=head_dim, max_position_embeddings=max_pos)

    rope_prebuilt.ensure_cache(max_pos, device)

    assert rope_prebuilt._cos_cache is not None
    assert rope_prebuilt._sin_cache is not None
    assert rope_prebuilt._cos_cache.shape == (max_pos, head_dim)
    assert rope_prebuilt._sin_cache.shape == (max_pos, head_dim)
    assert rope_prebuilt._cos_cache.device == device
    assert rope_prebuilt._sin_cache.device == device
    assert rope_prebuilt._max_seq_len_cached == max_pos

    cos_cache_id = id(rope_prebuilt._cos_cache)
    sin_cache_id = id(rope_prebuilt._sin_cache)

    def _forbid_rebuild(*args, **kwargs) -> None:
        raise AssertionError("_build_cache must not be called after ensure_cache(max_pos)")

    rope_prebuilt._build_cache = _forbid_rebuild  # type: ignore[method-assign]

    positions = torch.tensor([0, 1, 7, 63, 127], dtype=torch.long, device=device)
    cos_pre, sin_pre = rope_prebuilt(positions, dtype=torch.float32)
    cos_lazy, sin_lazy = rope_lazy(positions, dtype=torch.float32)

    assert torch.equal(cos_pre, cos_lazy)
    assert torch.equal(sin_pre, sin_lazy)
    assert id(rope_prebuilt._cos_cache) == cos_cache_id
    assert id(rope_prebuilt._sin_cache) == sin_cache_id


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_cuda_graph_parity_and_padding() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    cfg = _tiny_config()
    model = Qwen3ForCausalLM(cfg).to(device=device, dtype=torch.float16).eval()

    num_kv_blocks = 64
    block_size = 16
    eager_engine = LLMEngine(
        model,
        num_kv_blocks=num_kv_blocks,
        block_size=block_size,
        max_num_seqs=8,
        enable_cuda_graphs=False,
    )
    graph_engine = LLMEngine(
        model,
        num_kv_blocks=num_kv_blocks,
        block_size=block_size,
        max_num_seqs=8,
        enable_cuda_graphs=True,
    )

    assert graph_engine.cuda_graph_runner is not None
    assert graph_engine.cuda_graph_runner.pick_batch_size(3) == 4
    assert 4 in graph_engine.cuda_graph_runner.graphs

    # Fill both KV caches with a sentinel value so any stray write by padded row 3
    # (which uses slot_mapping=-1 and block_tables=0) is immediately detected.
    sentinel = 42.0
    for engine in (eager_engine, graph_engine):
        engine.kv_cache.k_cache.fill_(sentinel)
        engine.kv_cache.v_cache.fill_(sentinel)

    # 3 distinct prompts -> non-power-of-2 batch size 3 padded into bucket 4.
    prompts = [
        [1, 2, 3, 4, 5, 6],
        [10, 11, 12, 13],
        [20, 21, 22, 23, 24, 25, 26, 27],
    ]
    params = SamplingParams(max_new_tokens=12, temperature=0.0)

    eager_outputs = eager_engine.generate(prompts, params)
    graph_outputs = graph_engine.generate(prompts, params)

    assert graph_outputs == eager_outputs
    assert eager_engine.block_manager.num_free_blocks == num_kv_blocks
    assert graph_engine.block_manager.num_free_blocks == num_kv_blocks

    # Verify both written KV blocks (including block 0) and untouched sentinel
    # blocks are identical between eager and CUDA Graph execution.
    assert torch.allclose(
        graph_engine.kv_cache.k_cache,
        eager_engine.kv_cache.k_cache,
        atol=1e-3,
        rtol=1e-3,
    )
    assert torch.allclose(
        graph_engine.kv_cache.v_cache,
        eager_engine.kv_cache.v_cache,
        atol=1e-3,
        rtol=1e-3,
    )
