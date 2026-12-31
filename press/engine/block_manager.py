from __future__ import annotations

import hashlib
from array import array
from collections import deque
from dataclasses import dataclass, field

from press.engine.sequence import Sequence


@dataclass
class Block:
    """Metadata for a single physical KV-cache block."""

    block_id: int
    ref_count: int = 0
    hash: int = -1
    token_ids: list[int] = field(default_factory=list)

    def update(self, block_hash: int, token_ids: list[int]) -> None:
        self.hash = block_hash
        self.token_ids = list(token_ids)

    def reset(self) -> None:
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:
    """Manages physical KV-cache blocks with refcounting and automatic prefix caching."""

    def __init__(self, num_blocks: int, block_size: int = 16) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if block_size <= 0:
            raise ValueError("block_size must be positive")

        self.num_blocks = num_blocks
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = {}
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_block_ids)

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1) -> int:
        h = hashlib.blake2b(digest_size=8)
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little", signed=False))
        h.update(array("Q", token_ids).tobytes())
        return int.from_bytes(h.digest(), "little", signed=False)

    def _allocate_block(self, block_id: int) -> Block:
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return block

    def _deallocate_block(self, block_id: int) -> None:
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= seq.num_blocks

    def allocate(self, seq: Sequence) -> None:
        assert not seq.block_table
        seq.num_cached_tokens = 0
        h = -1
        cache_miss = False

        for i in range(seq.num_blocks):
            token_ids = seq.block(i)
            is_full = len(token_ids) == self.block_size
            h = self.compute_hash(token_ids, h) if is_full else -1

            block_id = self.hash_to_block_id.get(h, -1) if (h != -1 and not cache_miss) else -1
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                cache_miss = True

            if cache_miss:
                block_id = self.free_block_ids[0]
                block = self._allocate_block(block_id)
                if h != -1:
                    block.update(h, token_ids)
                    self.hash_to_block_id[h] = block_id
            else:
                seq.num_cached_tokens += self.block_size
                block = self.blocks[block_id]
                if block_id in self.used_block_ids:
                    block.ref_count += 1
                else:
                    # Revive a freed-but-still-cached block without clearing its hash/tokens.
                    assert block.ref_count == 0
                    self.free_block_ids.remove(block_id)
                    self.used_block_ids.add(block_id)
                    block.ref_count = 1

            seq.block_table.append(block_id)

    def deallocate(self, seq: Sequence) -> None:
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        needed = 1 if len(seq.block_table) < seq.num_blocks else 0
        return len(self.free_block_ids) >= needed

    def may_append(self, seq: Sequence) -> None:
        block_table = seq.block_table
        if len(block_table) < seq.num_blocks:
            # Finalize and register the previous block now that all its KV tokens are written.
            if block_table:
                prev_idx = len(block_table) - 1
                prev_block = self.blocks[block_table[prev_idx]]
                if prev_block.hash == -1:
                    token_ids = seq.block(prev_idx)
                    if len(token_ids) == self.block_size:
                        prefix = self.blocks[block_table[prev_idx - 1]].hash if prev_idx > 0 else -1
                        h = self.compute_hash(token_ids, prefix)
                        prev_block.update(h, token_ids)
                        self.hash_to_block_id[h] = prev_block.block_id

            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            block_table.append(block_id)
