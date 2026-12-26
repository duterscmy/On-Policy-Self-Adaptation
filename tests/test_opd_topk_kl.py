import math

import numpy as np
import pytest
import torch

from slime.backends.megatron_utils.opd import (
    TOPK_KL_LOSS_TYPES,
    compute_opd_token_loss,
    compute_topk_kl_token_loss,
    topk_student_log_probs,
)
from slime.rollout.on_policy_distillation import _extract_teacher_response_top_k
from slime.utils.types import Sample


def _random_case(rows=7, vocab=23, top_k=5, seed=0, scale=2.0):
    generator = torch.Generator().manual_seed(seed)
    student_logits = (scale * torch.randn(rows, vocab, generator=generator, dtype=torch.float64)).requires_grad_(True)
    teacher_logits = scale * torch.randn(rows, vocab, generator=generator, dtype=torch.float64)
    teacher_log_probs = torch.log_softmax(teacher_logits, dim=-1)
    top_values, top_ids = teacher_log_probs.topk(top_k, dim=-1)
    return student_logits, teacher_log_probs, top_ids, top_values


def _loss(student_logits, top_ids, top_values, loss_type, chunk_size=3):
    student_in, student_other = topk_student_log_probs(student_logits, top_ids, chunk_size)
    token_loss, diagnostics = compute_topk_kl_token_loss(student_in, student_other, top_values, loss_type=loss_type)
    return token_loss, diagnostics, student_in, student_other


def test_student_log_probs_match_reference_and_never_use_one_minus_sum():
    student_logits, _, top_ids, _ = _random_case()
    student_in, student_other = topk_student_log_probs(student_logits, top_ids, 2)
    reference = torch.log_softmax(student_logits, dim=-1)
    assert torch.allclose(student_in, reference.gather(1, top_ids), atol=1e-12)
    mask = torch.ones_like(reference, dtype=torch.bool).scatter(1, top_ids, False)
    reference_other = torch.logsumexp(reference.masked_fill(~mask, -math.inf), dim=-1)
    assert torch.allclose(student_other, reference_other, atol=1e-12)


@pytest.mark.parametrize("loss_type", sorted(TOPK_KL_LOSS_TYPES))
def test_analytic_backward_matches_autograd_reference(loss_type):
    student_logits, _, top_ids, top_values = _random_case(seed=3)
    token_loss, *_ = _loss(student_logits, top_ids, top_values, loss_type)
    (gradient,) = torch.autograd.grad(token_loss.sum(), student_logits)

    reference_logits = student_logits.detach().clone().requires_grad_(True)
    log_probs = torch.log_softmax(reference_logits, dim=-1)
    mask = torch.ones_like(log_probs, dtype=torch.bool).scatter(1, top_ids, False)
    reference_in = log_probs.gather(1, top_ids)
    reference_other = torch.logsumexp(log_probs.masked_fill(~mask, -math.inf), dim=-1)
    reference_loss, _ = compute_topk_kl_token_loss(reference_in, reference_other, top_values, loss_type=loss_type)
    (reference_gradient,) = torch.autograd.grad(reference_loss.sum(), reference_logits)
    assert torch.allclose(gradient, reference_gradient, atol=1e-10)


def test_full_vocabulary_set_equals_full_forward_and_reverse_kl():
    # (a) K = vocabulary size: the "other" class is empty and both objectives
    # reduce to the exact full-vocabulary KL divergences.
    vocab = 19
    student_logits, teacher_log_probs, top_ids, top_values = _random_case(vocab=vocab, top_k=vocab, seed=1)
    student_log_probs = torch.log_softmax(student_logits, dim=-1)
    forward_reference = (teacher_log_probs.exp() * (teacher_log_probs - student_log_probs)).sum(dim=-1)
    reverse_reference = (student_log_probs.exp() * (student_log_probs - teacher_log_probs)).sum(dim=-1)

    forward, _, _, student_other = _loss(student_logits, top_ids, top_values, "topk_forward_kl")
    reverse, *_ = _loss(student_logits, top_ids, top_values, "topk_reverse_kl")
    assert torch.isneginf(student_other).all()
    assert torch.allclose(forward, forward_reference, atol=1e-10)
    assert torch.allclose(reverse, reverse_reference, atol=1e-10)

    (forward_gradient,) = torch.autograd.grad(forward.sum(), student_logits, retain_graph=True)
    (reference_gradient,) = torch.autograd.grad(forward_reference.sum(), student_logits, retain_graph=True)
    assert torch.allclose(forward_gradient, reference_gradient, atol=1e-10)
    (reverse_gradient,) = torch.autograd.grad(reverse.sum(), student_logits, retain_graph=True)
    (reference_gradient,) = torch.autograd.grad(reverse_reference.sum(), student_logits)
    assert torch.allclose(reverse_gradient, reference_gradient, atol=1e-10)


def test_forward_kl_gradient_on_set_logits_is_student_minus_teacher_probability():
    # (b) d/dz_j of forward KL equals p_S(j) - p_T(j) for every j in the set.
    student_logits, teacher_log_probs, top_ids, top_values = _random_case(seed=2)
    forward, *_ = _loss(student_logits, top_ids, top_values, "topk_forward_kl")
    (gradient,) = torch.autograd.grad(forward.sum(), student_logits)
    student_prob = torch.softmax(student_logits.detach(), dim=-1)
    expected = student_prob.gather(1, top_ids) - teacher_log_probs.exp().gather(1, top_ids)
    assert torch.allclose(gradient.gather(1, top_ids), expected, atol=1e-10)
    # Outside the set the gradient is the merged-class residual spread in
    # proportion to the student probability, and every row sums to zero.
    assert torch.allclose(gradient.sum(dim=-1), torch.zeros(gradient.size(0), dtype=gradient.dtype), atol=1e-10)


def test_sampled_token_only_set_matches_bernoulli_gradient():
    # (c) With S = {sampled token} the forward objective is the Bernoulli KL,
    # so its logit gradient must match the existing Bernoulli OPD loss.
    student_logits, teacher_log_probs, _, _ = _random_case(seed=4, scale=1.0)
    generator = torch.Generator().manual_seed(11)
    sampled = torch.multinomial(torch.softmax(student_logits.detach(), dim=-1), 1, generator=generator)
    teacher_sampled = teacher_log_probs.gather(1, sampled)

    forward, *_ = _loss(student_logits, sampled, teacher_sampled, "topk_forward_kl")
    (gradient,) = torch.autograd.grad(forward.sum(), student_logits)

    bernoulli_logits = student_logits.detach().clone().requires_grad_(True)
    current = torch.log_softmax(bernoulli_logits, dim=-1).gather(1, sampled).squeeze(1)
    bernoulli = compute_opd_token_loss(
        current,
        current.detach(),
        teacher_sampled.squeeze(1),
        loss_type="bernoulli",
        coef=1.0,
        geometry_alpha=0.5,
    )
    (bernoulli_gradient,) = torch.autograd.grad(bernoulli.sum(), bernoulli_logits)
    assert torch.allclose(gradient, bernoulli_gradient, atol=1e-10)
    student_prob = torch.softmax(student_logits.detach(), dim=-1).gather(1, sampled)
    assert torch.allclose(gradient.gather(1, sampled), student_prob - teacher_sampled.exp(), atol=1e-10)


@pytest.mark.parametrize("loss_type", sorted(TOPK_KL_LOSS_TYPES))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_near_deterministic_student_has_no_nan_or_inf(loss_type, dtype):
    # (d) Student probability ~1 on one token, inside or outside the set.
    vocab, top_k = 64, 8
    logits = torch.zeros(4, vocab, dtype=torch.float32)
    logits[0, 3] = 80.0  # dominant token inside the set
    logits[1, 50] = 80.0  # dominant token outside the set
    logits[2, 3] = 300.0  # FP32 probabilities saturate to exactly one
    logits[3, 50] = 300.0
    logits = logits.to(dtype).requires_grad_(True)
    top_ids = torch.arange(top_k).repeat(4, 1)
    teacher = torch.log_softmax(torch.linspace(3, -3, vocab), dim=0)[:top_k].repeat(4, 1)

    student_in, student_other = topk_student_log_probs(logits, top_ids, 2)
    assert student_in.dtype == torch.float32 and student_other.dtype == torch.float32
    token_loss, diagnostics = compute_topk_kl_token_loss(student_in, student_other, teacher, loss_type=loss_type)
    (gradient,) = torch.autograd.grad(token_loss.sum(), logits)
    assert torch.isfinite(token_loss).all()
    assert torch.isfinite(gradient).all()
    assert all(torch.isfinite(value).all() for value in diagnostics.values())


def test_teacher_other_mass_is_floored_and_teacher_gets_no_gradient():
    student_logits, _, top_ids, _ = _random_case(top_k=3, seed=5)
    # Teacher mass on the set is numerically one: "other" would be 0 without the floor.
    teacher = torch.log(torch.tensor([1.0 - 2e-9, 1e-9, 1e-9], dtype=torch.float64)).repeat(student_logits.size(0), 1)
    teacher.requires_grad_(True)
    student_in, student_other = topk_student_log_probs(student_logits, top_ids, 4)
    forward, _ = compute_topk_kl_token_loss(student_in, student_other, teacher, loss_type="topk_forward_kl")
    expected_other = 1e-6 * (math.log(1e-6) - student_other)
    in_term = (teacher.detach().exp() * (teacher.detach() - student_in)).sum(dim=-1)
    assert torch.allclose(forward, in_term + expected_other, atol=1e-12)
    forward.sum().backward()
    assert teacher.grad is None


def test_set_probabilities_are_not_renormalized_inside_the_set():
    student_logits, _, top_ids, top_values = _random_case(seed=6)
    _, diagnostics, student_in, student_other = _loss(student_logits, top_ids, top_values, "topk_forward_kl")
    assert (diagnostics["teacher_mass"] < 1).all() and (diagnostics["student_mass"] < 1).all()
    assert torch.allclose(student_in.exp().sum(dim=-1) + student_other.exp(), torch.ones(7, dtype=torch.float64))
    assert torch.allclose(diagnostics["teacher_mass"], top_values.exp().sum(dim=-1))


def test_rows_left_out_of_the_loss_receive_zero_gradient():
    student_logits, _, top_ids, top_values = _random_case(seed=7)
    token_loss, *_ = _loss(student_logits, top_ids, top_values, "topk_reverse_kl")
    (gradient,) = torch.autograd.grad(token_loss[2:5].sum(), student_logits)
    assert torch.count_nonzero(gradient[:2]) == 0 and torch.count_nonzero(gradient[5:]) == 0
    assert torch.count_nonzero(gradient[2:5]) > 0


def test_sampled_token_loss_entry_point_rejects_topk_types():
    value = torch.zeros(1)
    with pytest.raises(ValueError, match="compute_topk_kl_token_loss"):
        compute_opd_token_loss(value, value, value, loss_type="topk_forward_kl", coef=1.0, geometry_alpha=0.5)


def test_teacher_top_k_extraction_keeps_response_rows_in_rank_order():
    sample = Sample(tokens=[1, 2, 3, 4, 5], response_length=2)
    rows = [
        None,
        [[-0.1, 4, None], [-2.5, 9, None], [-4.0, 7, None]],
        [[-0.3, 8, None], [-1.5, 5, None], [-3.0, 2, None]],
    ]
    ids, log_probs = _extract_teacher_response_top_k(sample, {"meta_info": {"input_top_logprobs": rows}}, 0, 2)
    assert ids.dtype == np.int32 and log_probs.dtype == np.float32
    assert ids.tolist() == [[4, 9], [8, 5]]
    assert np.allclose(log_probs, [[-0.1, -2.5], [-0.3, -1.5]])
    with pytest.raises(ValueError, match="top-k entries"):
        _extract_teacher_response_top_k(sample, {"meta_info": {"input_top_logprobs": rows}}, 0, 4)
    with pytest.raises(ValueError, match="repeats a token"):
        duplicate = [None, [[-0.1, 4], [-0.2, 4]], [[-0.3, 8], [-1.5, 5]]]
        _extract_teacher_response_top_k(sample, {"meta_info": {"input_top_logprobs": duplicate}}, 0, 2)
