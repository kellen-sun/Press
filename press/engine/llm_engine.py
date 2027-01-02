from __future__ import annotations

import torch

from press.engine.block_manager import BlockManager
from press.engine.cuda_graph import CUDAGraphRunner
from press.engine.generator import SamplingParams, sample_next_token
from press.engine.kv_cache import PagedKVCache
from press.engine.scheduler import Scheduler
from press.engine.sequence import Sequence
from press.model.qwen3 import PagedAttentionContext, Qwen3ForCausalLM


class LLMEngine:
    """Continuous-batching LLM serving engine backed by PagedKVCache and BlockManager."""

    def __init__(
        self,
        model: Qwen3ForCausalLM,
        num_kv_blocks: int = 256,
        block_size: int = 16,
        max_num_seqs: int = 32,
        max_num_batched_tokens: int = 4096,
        enable_cuda_graphs: bool = True,
        max_blocks_per_seq: int | None = None,
    ) -> None:
        self.model = model
        self.config = model.config
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.block_size = block_size

        eos = self.config.eos_token_id
        self.eos_ids: set[int] = set(eos) if isinstance(eos, list) else {eos}

        self.kv_cache = PagedKVCache(
            config=self.config,
            num_blocks=num_kv_blocks,
            block_size=block_size,
            device=self.device,
            dtype=self.dtype,
        )
        self.block_manager = BlockManager(num_blocks=num_kv_blocks, block_size=block_size)
        self.scheduler = Scheduler(
            block_manager=self.block_manager,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        )

        self.cuda_graph_runner: CUDAGraphRunner | None = None
        if enable_cuda_graphs and self.device.type == "cuda":
            resolved_max_blocks = max_blocks_per_seq or min(
                num_kv_blocks,
                (self.config.max_position_embeddings + block_size - 1) // block_size,
            )
            self.cuda_graph_runner = CUDAGraphRunner(
                model=self.model,
                kv_cache=self.kv_cache,
                max_num_seqs=max_num_seqs,
                max_blocks_per_seq=resolved_max_blocks,
            )
            self.cuda_graph_runner.capture()

    def add_request(
        self,
        prompt_ids: list[int],
        sampling_params: SamplingParams | None = None,
    ) -> Sequence:
        seq = Sequence(
            token_ids=prompt_ids,
            sampling_params=sampling_params or SamplingParams(),
            block_size=self.block_size,
        )
        self.scheduler.add(seq)
        return seq

    def _prepare_prefill(
        self, seqs: list[Sequence]
    ) -> tuple[torch.Tensor, torch.Tensor, PagedAttentionContext]:
        input_ids: list[int] = []
        positions: list[int] = []
        slot_mapping: list[int] = []
        q_lens: list[int] = []
        kv_lens: list[int] = []
        block_tables: list[list[int]] = []

        bs = self.block_size
        for seq in seqs:
            # Always run at least the last prompt token so logits are produced even on 100% prefix hit.
            start = min(seq.num_cached_tokens, seq.num_tokens - 1)
            q_len = seq.num_tokens - start
            input_ids.extend(seq.token_ids[start:])
            positions.extend(range(start, seq.num_tokens))
            for pos in range(start, seq.num_tokens):
                if pos < seq.num_cached_tokens:
                    slot_mapping.append(-1)
                else:
                    block_id = seq.block_table[pos // bs]
                    slot_mapping.append(block_id * bs + (pos % bs))
            q_lens.append(q_len)
            kv_lens.append(seq.num_tokens)
            block_tables.append(seq.block_table)

        input_ids_t = torch.tensor(input_ids, dtype=torch.long, device=self.device)
        positions_t = torch.tensor(positions, dtype=torch.long, device=self.device)
        slot_mapping_t = torch.tensor(slot_mapping, dtype=torch.long, device=self.device)
        paged_ctx = PagedAttentionContext(
            kv_cache=self.kv_cache,
            is_prefill=True,
            slot_mapping=slot_mapping_t,
            q_lens=q_lens,
            kv_lens=kv_lens,
            block_tables=block_tables,
        )
        return input_ids_t, positions_t, paged_ctx

    def _prepare_decode(
        self, seqs: list[Sequence]
    ) -> tuple[torch.Tensor, torch.Tensor, PagedAttentionContext]:
        input_ids: list[int] = []
        positions: list[int] = []
        slot_mapping: list[int] = []
        q_lens: list[int] = []
        kv_lens: list[int] = []
        block_tables: list[list[int]] = []

        bs = self.block_size
        for seq in seqs:
            pos = seq.num_tokens - 1
            block_id = seq.block_table[pos // bs]
            input_ids.append(seq.last_token)
            positions.append(pos)
            slot_mapping.append(block_id * bs + (pos % bs))
            q_lens.append(1)
            kv_lens.append(seq.num_tokens)
            block_tables.append(seq.block_table)

        input_ids_t = torch.tensor(input_ids, dtype=torch.long, device=self.device)
        positions_t = torch.tensor(positions, dtype=torch.long, device=self.device)
        slot_mapping_t = torch.tensor(slot_mapping, dtype=torch.long, device=self.device)

        # Build padded [batch_size, max_blocks] block_tables and [batch_size] context_lens
        # once per decode step so every layer launches a single batched PagedAttention kernel.
        max_blocks = max(len(bt) for bt in block_tables)
        padded_tables = [bt + [0] * (max_blocks - len(bt)) for bt in block_tables]
        block_tables_t = torch.tensor(padded_tables, dtype=torch.int32, device=self.device)
        context_lens_t = torch.tensor(kv_lens, dtype=torch.int32, device=self.device)

        paged_ctx = PagedAttentionContext(
            kv_cache=self.kv_cache,
            is_prefill=False,
            slot_mapping=slot_mapping_t,
            q_lens=q_lens,
            kv_lens=kv_lens,
            block_tables=block_tables,
            block_tables_tensor=block_tables_t,
            context_lens_tensor=context_lens_t,
        )
        return input_ids_t, positions_t, paged_ctx

    def _sample(self, logits: torch.Tensor, seqs: list[Sequence]) -> list[int]:
        if all(seq.sampling_params.temperature <= 0.0 for seq in seqs):
            return torch.argmax(logits, dim=-1).tolist()

        token_ids: list[int] = []
        for i, seq in enumerate(seqs):
            tok = sample_next_token(logits[i : i + 1], seq.sampling_params)
            token_ids.append(int(tok.item()))
        return token_ids

    @torch.inference_mode()
    def step(self) -> list[Sequence]:
        seqs, is_prefill = self.scheduler.schedule()
        if is_prefill:
            input_ids, positions, paged_ctx = self._prepare_prefill(seqs)
        else:
            input_ids, positions, paged_ctx = self._prepare_decode(seqs)

        if (
            not is_prefill
            and self.cuda_graph_runner is not None
            and paged_ctx.block_tables_tensor is not None
            and paged_ctx.context_lens_tensor is not None
            and self.cuda_graph_runner.can_replay(
                len(seqs), paged_ctx.block_tables_tensor.shape[1]
            )
        ):
            logits = self.cuda_graph_runner.replay(
                input_ids=input_ids,
                positions=positions,
                slot_mapping=paged_ctx.slot_mapping,
                block_tables=paged_ctx.block_tables_tensor,
                context_lens=paged_ctx.context_lens_tensor,
            )
        else:
            logits = self.model(
                input_ids=input_ids,
                positions=positions,
                paged_ctx=paged_ctx,
                last_token_only=True,
            )
        next_token_ids = self._sample(logits, seqs)
        return self.scheduler.postprocess(seqs, next_token_ids, self.eos_ids)

    @torch.inference_mode()
    def generate(
        self,
        prompts: list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams] | None = None,
    ) -> list[list[int]]:
        if not prompts:
            return []

        if isinstance(sampling_params, list):
            if len(sampling_params) != len(prompts):
                raise ValueError("sampling_params list length must match prompts length")
            params_list = sampling_params
        else:
            shared = sampling_params or SamplingParams()
            params_list = [shared] * len(prompts)

        seqs = [self.add_request(p, sp) for p, sp in zip(prompts, params_list)]
        while not self.scheduler.is_finished():
            self.step()
        return [seq.completion_token_ids for seq in seqs]
