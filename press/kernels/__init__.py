"""Custom Triton kernels for Press (with automatic PyTorch CPU fallbacks)."""

from press.kernels.paged_attention import paged_attention_decode, store_kv_cache
from press.kernels.rmsnorm import fused_add_rmsnorm, rmsnorm
from press.kernels.rope import apply_rope
from press.kernels.swiglu import swiglu_from_gate_up

__all__ = [
    "apply_rope",
    "fused_add_rmsnorm",
    "paged_attention_decode",
    "rmsnorm",
    "store_kv_cache",
    "swiglu_from_gate_up",
]
