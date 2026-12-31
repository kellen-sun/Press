from __future__ import annotations

from enum import Enum, auto
from itertools import count

from press.engine.generator import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    """Tracks state, tokens, and KV block table for a single generation request."""

    _counter = count()

    def __init__(
        self,
        token_ids: list[int],
        sampling_params: SamplingParams | None = None,
        block_size: int = 16,
        seq_id: int | None = None,
    ) -> None:
        if not token_ids:
            raise ValueError("token_ids must be non-empty")
        if block_size <= 0:
            raise ValueError("block_size must be positive")

        self.seq_id: int = next(Sequence._counter) if seq_id is None else seq_id
        self.token_ids: list[int] = list(token_ids)
        self.num_prompt_tokens: int = len(self.token_ids)
        self.sampling_params: SamplingParams = sampling_params or SamplingParams()
        self.block_size: int = block_size
        self.block_table: list[int] = []
        self.num_cached_tokens: int = 0
        self.status: SequenceStatus = SequenceStatus.WAITING

    def __len__(self) -> int:
        return len(self.token_ids)

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def num_completion_tokens(self) -> int:
        return len(self.token_ids) - self.num_prompt_tokens

    @property
    def prompt_token_ids(self) -> list[int]:
        return self.token_ids[: self.num_prompt_tokens]

    @property
    def completion_token_ids(self) -> list[int]:
        return self.token_ids[self.num_prompt_tokens :]

    @property
    def last_token(self) -> int:
        return self.token_ids[-1]

    @property
    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED

    @property
    def num_blocks(self) -> int:
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self) -> int:
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    @property
    def num_cached_blocks(self) -> int:
        return self.num_cached_tokens // self.block_size

    def block(self, idx: int) -> list[int]:
        if idx < 0 or idx >= self.num_blocks:
            raise IndexError(f"Block index {idx} out of range for num_blocks={self.num_blocks}")
        start = idx * self.block_size
        return self.token_ids[start : start + self.block_size]

    def append_token(self, token_id: int) -> None:
        self.token_ids.append(token_id)
