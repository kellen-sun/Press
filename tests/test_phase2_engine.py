from __future__ import annotations

import torch

from press.engine.block_manager import BlockManager
from press.engine.generator import Generator, SamplingParams
from press.engine.llm_engine import LLMEngine
from press.engine.sequence import Sequence, SequenceStatus
from press.model.config import Qwen3Config
from press.model.qwen3 import Qwen3ForCausalLM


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


def test_block_manager_allocate_append_deallocate_refcount() -> None:
    bm = BlockManager(num_blocks=6, block_size=4)
    assert bm.num_free_blocks == 6

    # 6 tokens -> 2 blocks (4 + 2)
    seq = Sequence([1, 2, 3, 4, 5, 6], block_size=4)
    assert seq.num_blocks == 2
    assert seq.last_block_num_tokens == 2
    assert bm.can_allocate(seq)

    bm.allocate(seq)
    assert len(seq.block_table) == 2
    assert bm.num_free_blocks == 4
    assert all(bm.blocks[b].ref_count == 1 for b in seq.block_table)

    # Append 2 tokens -> still fits in block 1 (len 7 and 8)
    for tok in (7, 8):
        seq.append_token(tok)
        assert bm.can_append(seq)
        bm.may_append(seq)
        assert len(seq.block_table) == 2
        assert bm.num_free_blocks == 4

    # Append 9th token -> needs a 3rd block; block 1 gets hashed & registered
    seq.append_token(9)
    assert bm.can_append(seq)
    bm.may_append(seq)
    assert len(seq.block_table) == 3
    assert bm.num_free_blocks == 3
    assert bm.blocks[seq.block_table[1]].hash != -1

    # Deallocate frees all 3 blocks
    bm.deallocate(seq)
    assert seq.block_table == []
    assert seq.num_cached_tokens == 0
    assert bm.num_free_blocks == 6
    assert all(b.ref_count == 0 for b in bm.blocks)


def test_block_manager_prefix_cache_hit_and_sharing() -> None:
    bm = BlockManager(num_blocks=8, block_size=4)

    prefix = [10, 11, 12, 13, 14, 15, 16, 17]  # 2 full blocks
    seq1 = Sequence(prefix + [20, 21], block_size=4)
    seq2 = Sequence(prefix + [30, 31, 32], block_size=4)

    bm.allocate(seq1)
    assert seq1.num_cached_tokens == 0
    assert len(seq1.block_table) == 3
    assert bm.num_free_blocks == 5

    # seq2 should reuse the 2 shared prefix blocks and only allocate 1 new block
    bm.allocate(seq2)
    assert seq2.num_cached_tokens == 8
    assert seq2.block_table[:2] == seq1.block_table[:2]
    assert seq2.block_table[2] != seq1.block_table[2]
    assert bm.num_free_blocks == 4
    assert bm.blocks[seq1.block_table[0]].ref_count == 2
    assert bm.blocks[seq1.block_table[1]].ref_count == 2
    assert bm.blocks[seq1.block_table[2]].ref_count == 1
    assert bm.blocks[seq2.block_table[2]].ref_count == 1

    # Deallocate seq1 -> shared blocks stay active with ref_count == 1
    shared_ids = list(seq1.block_table[:2])
    bm.deallocate(seq1)
    assert bm.num_free_blocks == 5
    assert all(bm.blocks[b].ref_count == 1 for b in shared_ids)

    # Deallocate seq2 -> all blocks freed, but hashes remain warm in prefix cache
    bm.deallocate(seq2)
    assert bm.num_free_blocks == 8
    assert all(bm.blocks[b].ref_count == 0 for b in shared_ids)

    # New seq3 with same prefix revives the cached blocks from free_block_ids
    seq3 = Sequence(prefix + [40], block_size=4)
    bm.allocate(seq3)
    assert seq3.num_cached_tokens == 8
    assert seq3.block_table[:2] == shared_ids
    assert all(bm.blocks[b].ref_count == 1 for b in shared_ids)
    assert bm.num_free_blocks == 5


def test_llm_engine_parity_variable_lengths_and_prefix_cache() -> None:
    torch.manual_seed(123)
    cfg = _tiny_config()
    model = Qwen3ForCausalLM(cfg).eval()
    gen = Generator(model)

    shared_prefix = [1, 2, 3, 4, 5, 6, 7, 8]  # 2 full blocks at block_size=4
    prompts = [
        shared_prefix + [9, 10, 11],          # len 11 (shared prefix)
        [42, 43, 44],                         # len 3  (short, unique)
        shared_prefix + [20, 21, 22, 23, 24], # len 13 (shared prefix)
        shared_prefix,                        # len 8  (exact full-block prefix match)
    ]
    params = SamplingParams(max_new_tokens=10, temperature=0.0)

    expected = [gen.generate(p, params).output_ids for p in prompts]

    engine = LLMEngine(model, num_kv_blocks=64, block_size=4, max_num_seqs=8)
    actual = engine.generate(prompts, params)

    assert actual == expected
    assert engine.block_manager.num_free_blocks == 64


def test_llm_engine_prefix_cache_across_sequential_requests() -> None:
    torch.manual_seed(99)
    cfg = _tiny_config()
    model = Qwen3ForCausalLM(cfg).eval()
    gen = Generator(model)
    params = SamplingParams(max_new_tokens=8, temperature=0.0)

    prefix = [5, 10, 15, 20, 25, 30, 35, 40]
    p1 = prefix + [1, 2, 3]
    p2 = prefix + [4, 5, 6, 7]

    engine = LLMEngine(model, num_kv_blocks=32, block_size=4, max_num_seqs=4)
    out1 = engine.generate([p1], params)[0]
    assert out1 == gen.generate(p1, params).output_ids

    # Add p2 in a subsequent call; it should hit the warm prefix cache from p1.
    seq2 = engine.add_request(p2, params)
    engine.step()  # prefill step for seq2
    assert seq2.num_cached_tokens == len(prefix)
    while not engine.scheduler.is_finished():
        engine.step()

    assert seq2.status == SequenceStatus.FINISHED
    assert seq2.completion_token_ids == gen.generate(p2, params).output_ids
    assert engine.block_manager.num_free_blocks == 32


def test_llm_engine_preemption_parity() -> None:
    torch.manual_seed(7)
    cfg = _tiny_config()
    model = Qwen3ForCausalLM(cfg).eval()
    gen = Generator(model)

    # 3 distinct prompts of length 5 (each needs 2 blocks initially at block_size=4 -> 6 blocks total).
    # With num_kv_blocks=6 and max_new_tokens=8, every sequence grows to 13 tokens (4 blocks),
    # forcing preemption during decode and subsequent re-prefill.
    prompts = [
        [10, 11, 12, 13, 14],
        [20, 21, 22, 23, 24],
        [30, 31, 32, 33, 34],
    ]
    params = SamplingParams(max_new_tokens=8, temperature=0.0)
    expected = [gen.generate(p, params).output_ids for p in prompts]

    engine = LLMEngine(model, num_kv_blocks=6, block_size=4, max_num_seqs=8)

    preempt_count = 0
    orig_preempt = engine.scheduler.preempt

    def _counting_preempt(seq: Sequence) -> None:
        nonlocal preempt_count
        preempt_count += 1
        orig_preempt(seq)

    engine.scheduler.preempt = _counting_preempt  # type: ignore[method-assign]

    actual = engine.generate(prompts, params)

    assert preempt_count > 0, "Expected at least one preemption under tight KV block budget"
    assert actual == expected
    assert engine.block_manager.num_free_blocks == 6
