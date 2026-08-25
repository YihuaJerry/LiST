from __future__ import annotations

from typing import List

import torch


def probs_from_logits(logits: torch.Tensor, temperature: float = 1.0, eps: float = 1e-12) -> torch.Tensor:
    scaled = logits / max(float(temperature), eps)
    return torch.softmax(scaled, dim=-1).clamp_min(eps)


def entropy_from_probs(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    safe_probs = probs.clamp_min(eps)
    return -(safe_probs * torch.log(safe_probs)).sum(dim=-1)


def entropy_from_logits(logits: torch.Tensor, temperature: float = 1.0, eps: float = 1e-12) -> torch.Tensor:
    return entropy_from_probs(probs_from_logits(logits, temperature=temperature, eps=eps), eps=eps)


def mean_entropy_from_logits(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    return entropy_from_logits(logits, temperature=temperature).mean()


def js_divergence_from_probs(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    p_safe = p.clamp_min(eps)
    q_safe = q.clamp_min(eps)
    m = 0.5 * (p_safe + q_safe)
    kl_pm = torch.sum(p_safe * (torch.log(p_safe) - torch.log(m.clamp_min(eps))), dim=-1)
    kl_qm = torch.sum(q_safe * (torch.log(q_safe) - torch.log(m.clamp_min(eps))), dim=-1)
    return 0.5 * (kl_pm + kl_qm)


def mean_pairwise_js_divergence(prob_samples: List[torch.Tensor], eps: float = 1e-12) -> torch.Tensor:
    if not prob_samples:
        raise ValueError("prob_samples must not be empty.")

    if len(prob_samples) == 1:
        batch_size = int(prob_samples[0].size(0))
        return prob_samples[0].new_zeros(batch_size, dtype=torch.float32)

    total = prob_samples[0].new_zeros(prob_samples[0].size(0), dtype=torch.float32)
    count = 0
    for left_idx in range(len(prob_samples)):
        for right_idx in range(left_idx + 1, len(prob_samples)):
            total = total + js_divergence_from_probs(prob_samples[left_idx], prob_samples[right_idx], eps=eps)
            count += 1
    if count <= 0:
        return total
    return total / float(count)


def mc_regression_variance(samples: List[torch.Tensor]) -> torch.Tensor:
    if not samples:
        raise ValueError("samples must not be empty.")
    if len(samples) == 1:
        return samples[0].new_zeros(samples[0].size(0), dtype=torch.float32)
    stacked = torch.stack(samples, dim=0).to(dtype=torch.float32)
    return stacked.var(dim=0, unbiased=False)
