from __future__ import annotations

from collections import deque

from press.engine.block_manager import BlockManager
from press.engine.sequence import Sequence, SequenceStatus


class Scheduler:
    """Continuous-batching scheduler with prefill/decode phases and preemption."""

    def __init__(
        self,
        block_manager: BlockManager,
        max_num_seqs: int = 32,
        max_num_batched_tokens: int = 4096,
    ) -> None:
        self.block_manager = block_manager
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def is_finished(self) -> bool:
        return not self.waiting and not self.running

    def preempt(self, seq: Sequence) -> None:
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        # 1. Prefill waiting sequences when capacity and KV blocks allow.
        scheduled_seqs: list[Sequence] = []
        num_batched_tokens = 0
        while self.waiting and (len(self.running) < self.max_num_seqs):
            seq = self.waiting[0]
            if scheduled_seqs and (num_batched_tokens + seq.num_tokens > self.max_num_batched_tokens):
                break
            if not self.block_manager.can_allocate(seq):
                break

            self.block_manager.allocate(seq)
            num_batched_tokens += max(1, seq.num_tokens - seq.num_cached_tokens)
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # 2. Decode running sequences, preempting from the tail if KV blocks run out.
        while self.running:
            seq = self.running.popleft()
            preempted_self = False
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    preempted_self = True
                    break
            if not preempted_self:
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)

        if not scheduled_seqs:
            raise RuntimeError(
                "Insufficient KV cache blocks to schedule any sequence; increase num_kv_blocks."
            )

        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def postprocess(
        self,
        seqs: list[Sequence],
        next_token_ids: list[int],
        eos_ids: set[int],
    ) -> list[Sequence]:
        finished: list[Sequence] = []
        for seq, token_id in zip(seqs, next_token_ids):
            seq.append_token(token_id)
            if token_id in eos_ids or seq.num_completion_tokens >= seq.sampling_params.max_new_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
                finished.append(seq)
        return finished
