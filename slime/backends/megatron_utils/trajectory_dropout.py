"""Trajectory Dropout (TD) for on-policy distillation, arXiv:2609.33455.

The student rollout and the teacher scores are unchanged. Only the student's
*training* forward sees a restricted view of its own response: for every
sampled source span [a, b) of response tokens, targets y_t with t >= b + w
cannot attend to the span's source positions. Predictions inside the span keep
ordinary causal access. The prompt is always visible.

Indexing in a packed THD sequence (context parallel size 1): sample i starts at
``start``; its prompt has P tokens; response token y_j (0-based) sits at
sequence position ``start + P + j`` and is predicted by the query at
``start + P + j - 1``. A span [a, b) of response sources therefore occupies key
positions [A, B) with A = start + P + a, B = start + P + b, and target t >= b + w
corresponds to query positions q >= B + w - 1. Every key position gets a
limit ``lim[kv]`` (int max for ordinary keys) and attention is allowed iff

    doc[q] == doc[kv]  and  kv <= q  and  q < lim[kv].
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

NO_LIMIT = torch.iinfo(torch.int32).max


def sample_spans(response_len: int, ratio: float, max_spans: int, generator: torch.Generator) -> list[tuple[int, int]]:
    """Sample disjoint source spans [a, b) over response positions 0..T-1.

    Total span length B = min(T-1, max(1, floor(ratio*T + 0.5))), split into
    K ~ Uniform{1..min(max_spans, B)} positive parts placed uniformly at random
    without overlap. Returns [] when the response is too short to drop anything.
    """
    T = int(response_len)
    if ratio <= 0 or T < 2:
        return []
    total = min(T - 1, max(1, math.floor(ratio * T + 0.5)))
    unmasked = T - total
    # Distinct spans need K-1 separating unmasked tokens.
    k_max = min(max_spans, total, unmasked + 1)
    k = int(torch.randint(1, k_max + 1, (1,), generator=generator))

    def positive_composition(n: int, parts: int) -> list[int]:
        """Uniformly random composition of n into `parts` positive integers."""
        if parts == 1:
            return [n]
        cuts = (torch.randperm(n - 1, generator=generator)[: parts - 1] + 1).sort().values.tolist()
        bounds = [0, *cuts, n]
        return [bounds[i + 1] - bounds[i] for i in range(parts)]

    lengths = positive_composition(total, k)
    # K+1 gaps (before, between, after); inner gaps >= 1, outer gaps >= 0.
    free = unmasked - (k - 1)
    gaps = [g - 1 for g in positive_composition(free + k + 1, k + 1)]
    for i in range(1, k):
        gaps[i] += 1
    spans = []
    pos = gaps[0]
    for i, length in enumerate(lengths):
        spans.append((pos, pos + length))
        pos += length + gaps[i + 1]
    return spans


@dataclass
class TDLayout:
    doc: torch.Tensor  # int32 [T_total]
    lim: torch.Tensor  # int32 [T_total]
    masked_sources: int
    response_tokens: int


def build_layout(
    cu_seqlens: list[int],
    total_lengths: list[int],
    response_lengths: list[int],
    spans: list[list[tuple[int, int]]],
    window: int,
    device=None,
) -> TDLayout:
    """Per-position doc ids and key limits for a packed batch (cp size 1)."""
    t_total = int(cu_seqlens[-1])
    doc = torch.full((t_total,), -1, dtype=torch.int32)
    lim = torch.full((t_total,), NO_LIMIT, dtype=torch.int32)
    for i in range(len(cu_seqlens) - 1):
        doc[cu_seqlens[i] : cu_seqlens[i + 1]] = i
    masked = 0
    for i, sample_spans in enumerate(spans):
        start = int(cu_seqlens[i])
        prompt = int(total_lengths[i]) - int(response_lengths[i])
        for a, b in sample_spans:
            A, B = start + prompt + a, start + prompt + b
            lim[A:B] = B + window - 1
            masked += b - a
    return TDLayout(doc.to(device), lim.to(device), masked, int(sum(response_lengths)))


def dense_allowed(layout: TDLayout) -> torch.Tensor:
    """Reference boolean mask [T, T] (q, kv) for tests."""
    t = layout.doc.numel()
    q = torch.arange(t, device=layout.doc.device)[:, None]
    kv = torch.arange(t, device=layout.doc.device)[None, :]
    same = layout.doc[:, None] == layout.doc[None, :]
    return same & (kv <= q) & (q < layout.lim[None, :].to(torch.int64))


# ---------------------------------------------------------------------------
# Runtime state and attention.

_CURRENT: TDLayout | None = None
_BUCKET = 1024


def set_layout(layout: TDLayout | None) -> None:
    global _CURRENT
    _CURRENT = layout


def current_layout() -> TDLayout | None:
    return _CURRENT


_compiled_flex = None


def _flex():
    global _compiled_flex
    if _compiled_flex is None:
        import torch._dynamo
        from torch.nn.attention.flex_attention import flex_attention

        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        _compiled_flex = torch.compile(flex_attention, dynamic=False)
    return _compiled_flex


def td_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, layout: TDLayout, scale: float):
    """THD attention under the TD mask.

    query [T, H, D], key/value [T, Hkv, D] -> output [T, H*D].
    T is padded to a multiple of 1024 so compiled kernels are reused.
    """
    from torch.nn.attention.flex_attention import create_block_mask

    t, h, d = query.shape
    t_pad = -(-t // _BUCKET) * _BUCKET
    pad = t_pad - t
    doc, lim = layout.doc, layout.lim
    assert doc.numel() == t, f"TD layout covers {doc.numel()} tokens, attention got {t}"
    if pad:
        doc = torch.cat([doc, doc.new_full((pad,), -2)])
        lim = torch.cat([lim, lim.new_full((pad,), NO_LIMIT)])
        query = torch.nn.functional.pad(query, (0, 0, 0, 0, 0, pad))
        key = torch.nn.functional.pad(key, (0, 0, 0, 0, 0, pad))
        value = torch.nn.functional.pad(value, (0, 0, 0, 0, 0, pad))

    def mask_mod(b, hh, q_idx, kv_idx):
        return (doc[q_idx] == doc[kv_idx]) & (kv_idx <= q_idx) & (q_idx < lim[kv_idx])

    block_mask = create_block_mask(mask_mod, None, None, t_pad, t_pad, device=query.device)
    q = query.transpose(0, 1).unsqueeze(0)
    k = key.transpose(0, 1).unsqueeze(0)
    v = value.transpose(0, 1).unsqueeze(0)
    out = _flex()(q, k, v, block_mask=block_mask, scale=scale, enable_gqa=(k.shape[1] != q.shape[1]))
    out = out.squeeze(0).transpose(0, 1)[:t]
    return out.reshape(t, h * d)


_PATCHED = False


def install_attention_patch() -> None:
    """Route Megatron's TE core attention through TD when a layout is set."""
    global _PATCHED
    if _PATCHED:
        return
    from megatron.core.extensions.transformer_engine import TEDotProductAttention

    original = TEDotProductAttention.forward

    def forward(self, query, key, value, attention_mask, attn_mask_type, attention_bias=None,
                packed_seq_params=None, num_splits=None):
        layout = _CURRENT
        if layout is None:
            return original(self, query, key, value, attention_mask, attn_mask_type,
                            attention_bias=attention_bias, packed_seq_params=packed_seq_params,
                            num_splits=num_splits)
        assert packed_seq_params is not None and packed_seq_params.qkv_format == "thd", \
            "Trajectory dropout requires packed THD inputs"
        assert attention_bias is None, "Trajectory dropout does not support attention bias"
        scale = self.softmax_scale if getattr(self, "softmax_scale", None) else 1.0 / math.sqrt(query.shape[-1])
        return td_attention(query, key, value, layout, scale)

    TEDotProductAttention.forward = forward
    _PATCHED = True
