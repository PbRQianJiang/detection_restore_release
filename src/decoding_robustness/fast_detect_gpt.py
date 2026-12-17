"""Analytic Fast-DetectGPT sampling-discrepancy score.

This module is a compact implementation of the analytic formula described by
Fast-DetectGPT. It is not copied from the upstream project source.
"""

import torch


def analytic_sampling_discrepancy(reference_logits, scoring_logits, labels, eps=1e-12):
    """Compute analytic sampling discrepancy for one sequence.

    Args:
        reference_logits: Tensor shaped ``[1, sequence, vocabulary]`` defining
            the token-sampling distribution.
        scoring_logits: Tensor of the same shape used to score tokens.
        labels: Next-token IDs shaped ``[1, sequence]`` or ``[sequence]``.
        eps: Lower bound for the variance denominator.

    Returns:
        A scalar tensor. Higher values indicate that observed tokens have
        greater likelihood under the scoring model than expected under the
        reference distribution.
    """
    if reference_logits.ndim != 3 or scoring_logits.ndim != 3:
        raise ValueError("logits must have shape [batch, sequence, vocabulary]")
    if reference_logits.shape != scoring_logits.shape:
        raise ValueError("reference and scoring logits must have identical shapes")
    if reference_logits.shape[0] != 1:
        raise ValueError("analytic_sampling_discrepancy expects batch size 1")
    if labels.ndim == 1:
        labels = labels.unsqueeze(0)
    if labels.shape != reference_logits.shape[:2]:
        raise ValueError("labels must match the logits batch and sequence dimensions")

    log_probs = torch.log_softmax(scoring_logits.float(), dim=-1)
    reference_probs = torch.softmax(reference_logits.float(), dim=-1)
    labels = labels.to(device=log_probs.device, dtype=torch.long)
    observed = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    expected = (reference_probs * log_probs).sum(dim=-1)
    variance = (reference_probs * log_probs.square()).sum(dim=-1) - expected.square()
    denominator = variance.sum(dim=-1).clamp_min(eps).sqrt()
    return ((observed.sum(dim=-1) - expected.sum(dim=-1)) / denominator).mean()
