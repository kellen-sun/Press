from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from press.engine.kv_cache import StaticKVCache
from press.model.qwen3 import Qwen3ForCausalLM


@dataclass
class SamplingParams:
    max_new_tokens: int = 128
    temperature: float = 0.0  # 0.0 -> greedy argmax
    top_k: int = 0
    top_p: float = 1.0


@dataclass
class GenerationResult:
    output_ids: list[int]
    prompt_tokens: int
    generated_tokens: int
    ttft_ms: float
    decode_ms: float

    @property
    def decode_tok_per_sec(self) -> float:
        if self.generated_tokens <= 1 or self.decode_ms <= 0:
            return 0.0
        return (self.generated_tokens - 1) / (self.decode_ms / 1000.0)


def sample_next_token(logits: torch.Tensor, params: SamplingParams) -> torch.Tensor:
    """Sample next token IDs from logits of shape [batch, vocab_size]."""
    if params.temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / params.temperature

    if params.top_k > 0:
        top_k = min(params.top_k, logits.shape[-1])
        threshold = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    if 0.0 < params.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        sorted_mask = cumprobs - probs > params.top_p
        sorted_logits = sorted_logits.masked_fill(sorted_mask, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_indices, sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Generator:
    """Minimal prefill + decode generator for Phase 1 benchmarking and parity testing."""

    def __init__(self, model: Qwen3ForCausalLM) -> None:
        self.model = model
        self.config = model.config
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype

        eos = self.config.eos_token_id
        self.eos_ids = set(eos) if isinstance(eos, list) else {eos}

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: list[int],
        params: SamplingParams | None = None,
    ) -> GenerationResult:
        params = params or SamplingParams()
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")

        max_seq_len = len(prompt_ids) + params.max_new_tokens
        kv_cache = StaticKVCache(
            config=self.config,
            batch_size=1,
            max_seq_len=max_seq_len,
            device=self.device,
            dtype=self.dtype,
        )

        # --- Prefill ---
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        _sync(self.device)
        t0 = time.perf_counter()
        logits = self.model(
            input_ids=input_ids,
            kv_cache=kv_cache,
            start_pos=0,
            last_token_only=True,
        )
        next_token = sample_next_token(logits[:, -1, :], params)
        _sync(self.device)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        generated: list[int] = [int(next_token.item())]
        cur_pos = len(prompt_ids)

        # --- Decode ---
        t_decode_start = time.perf_counter()
        for _ in range(params.max_new_tokens - 1):
            if generated[-1] in self.eos_ids:
                break
            logits = self.model(
                input_ids=next_token,
                kv_cache=kv_cache,
                start_pos=cur_pos,
                last_token_only=True,
            )
            next_token = sample_next_token(logits[:, -1, :], params)
            generated.append(int(next_token.item()))
            cur_pos += 1

        _sync(self.device)
        decode_ms = (time.perf_counter() - t_decode_start) * 1000.0

        return GenerationResult(
            output_ids=generated,
            prompt_tokens=len(prompt_ids),
            generated_tokens=len(generated),
            ttft_ms=ttft_ms,
            decode_ms=decode_ms,
        )
