import math

import pytest
import torch

from slime.backends.megatron_utils import trajectory_dropout as td


@pytest.mark.parametrize("T", [1, 2, 3, 5, 17, 100, 4096])
@pytest.mark.parametrize("ratio", [0.05, 0.2, 0.9])
def test_sample_spans_invariants(T, ratio):
    for seed in range(50):
        g = torch.Generator().manual_seed(seed)
        spans = td.sample_spans(T, ratio, 8, g)
        if T < 2:
            assert spans == []
            continue
        expected = min(T - 1, max(1, math.floor(ratio * T + 0.5)))
        assert sum(b - a for a, b in spans) == expected
        assert 1 <= len(spans) <= 8
        prev_end = -1
        for a, b in spans:
            assert 0 <= a < b <= T
            assert a > prev_end  # disjoint and separated by >= 1 token
            prev_end = b


def test_sample_spans_count_distribution_covers_range():
    counts = set()
    for seed in range(400):
        counts.add(len(td.sample_spans(1000, 0.2, 8, torch.Generator().manual_seed(seed))))
    assert counts == set(range(1, 9))


def _reference_allowed(cu, total_lengths, response_lengths, spans, window):
    """Mask built directly from the paper's target-indexed definition."""
    t_total = cu[-1]
    allowed = torch.zeros(t_total, t_total, dtype=torch.bool)
    for i in range(len(cu) - 1):
        s, e = cu[i], cu[i + 1]
        for q in range(s, e):
            allowed[q, s : q + 1] = True
    for i, sample in enumerate(spans):
        start = cu[i]
        prompt = total_lengths[i] - response_lengths[i]
        # Targets y_0..y_{T-1}, plus the final position (t = T), whose output
        # predicts nothing but obeys the same rule.
        for t in range(response_lengths[i] + 1):
            q = start + prompt + t - 1
            for a, b in sample:
                if t >= b + window:
                    allowed[q, start + prompt + a : start + prompt + b] = False
    return allowed


@pytest.mark.parametrize("window", [0, 1, 3])
def test_layout_matches_definition(window):
    total_lengths = [9, 14, 6]
    response_lengths = [6, 10, 2]
    cu = [0, 9, 23, 29, 32]  # last segment is packing pad
    spans = [[(1, 3)], [(0, 2), (4, 5), (7, 9)], []]
    layout = td.build_layout(cu, total_lengths, response_lengths, spans, window)
    got = td.dense_allowed(layout)
    ref = _reference_allowed(cu, total_lengths, response_lengths, spans, window)
    assert torch.equal(got, ref)
    assert layout.masked_sources == 2 + 2 + 1 + 2


def _dense_attention(q, k, v, allowed, scale):
    # q [T,H,D], k/v [T,Hkv,D]
    h, hkv = q.shape[1], k.shape[1]
    k = k.repeat_interleave(h // hkv, dim=1)
    v = v.repeat_interleave(h // hkv, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * scale
    scores = scores.masked_fill(~allowed[None], float("-inf"))
    out = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v.float())
    return out.reshape(q.shape[0], -1)


def _random_case(device, seed=0):
    g = torch.Generator().manual_seed(seed)
    total_lengths = [700, 1300, 450]
    response_lengths = [600, 1100, 300]
    cu = [0]
    for t in total_lengths:
        cu.append(cu[-1] + t)
    cu.append(cu[-1] + 50)  # pad segment
    spans = [td.sample_spans(r, 0.2, 8, g) for r in response_lengths]
    return cu, total_lengths, response_lengths, spans


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("window", [0, 2])
def test_flex_matches_dense_forward_and_backward(window):
    device = "cuda"
    cu, total_lengths, response_lengths, spans = _random_case(device)
    layout = td.build_layout(cu, total_lengths, response_lengths, spans, window, device=device)
    T, H, HKV, D = cu[-1], 8, 4, 64
    torch.manual_seed(0)
    q = torch.randn(T, H, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(T, HKV, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(T, HKV, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    scale = 1 / math.sqrt(D)
    out = td.td_attention(q, k, v, layout, scale)
    ref = _dense_attention(q, k, v, td.dense_allowed(layout), scale)
    assert out.shape == (T, H * D)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)

    grad = torch.randn_like(ref)
    gq, gk, gv = torch.autograd.grad(out.float(), (q, k, v), grad)
    rq, rk, rv = torch.autograd.grad(ref, (q, k, v), grad)
    for a, b in ((gq, rq), (gk, rk), (gv, rv)):
        torch.testing.assert_close(a.float(), b.float(), atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_flex_without_spans_matches_transformer_engine_thd():
    try:
        import transformer_engine.pytorch as te
    except (ImportError, RuntimeError) as exc:  # standalone TE import is env-sensitive; the parity smoke covers it
        pytest.skip(f"transformer_engine unavailable outside Megatron runtime: {exc}")
    device = "cuda"
    cu, total_lengths, response_lengths, _ = _random_case(device)
    spans = [[] for _ in total_lengths]
    layout = td.build_layout(cu, total_lengths, response_lengths, spans, 0, device=device)
    T, H, HKV, D = cu[-1], 16, 8, 128
    torch.manual_seed(1)
    q = torch.randn(T, H, D, device=device, dtype=torch.bfloat16)
    k = torch.randn(T, HKV, D, device=device, dtype=torch.bfloat16)
    v = torch.randn(T, HKV, D, device=device, dtype=torch.bfloat16)
    attn = te.DotProductAttention(H, D, num_gqa_groups=HKV, qkv_format="thd", attn_mask_type="padding_causal")
    cu_t = torch.tensor(cu, dtype=torch.int32, device=device)
    max_len = int((cu_t[1:] - cu_t[:-1]).max())
    te_out = attn(q, k, v, cu_seqlens_q=cu_t, cu_seqlens_kv=cu_t, max_seqlen_q=max_len, max_seqlen_kv=max_len)
    out = td.td_attention(q, k, v, layout, 1 / math.sqrt(D))
    assert te_out.shape == out.shape
    torch.testing.assert_close(out.float(), te_out.float(), atol=2e-2, rtol=2e-2)
