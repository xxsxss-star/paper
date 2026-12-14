"""Supervised contrastive loss for two dropout views."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def supervised_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    """Return SupCon loss for features shaped [batch, views, dimensions]."""
    if features.ndim != 3:
        raise ValueError("features must have shape [batch, views, dimensions]")
    batch_size, view_count, dimension_count = features.shape
    if view_count < 2:
        raise ValueError("supervised contrastive loss requires at least two views")
    if labels.ndim != 1 or len(labels) != batch_size:
        raise ValueError("labels length must equal the feature batch size")
    if float(temperature) <= 0.0:
        raise ValueError("temperature must be positive")

    normalized = F.normalize(features, dim=-1)
    anchors = normalized.reshape(batch_size * view_count, dimension_count)
    expanded_labels = labels.repeat_interleave(view_count)
    logits = anchors @ anchors.T / float(temperature)
    self_mask = torch.eye(len(anchors), dtype=torch.bool, device=anchors.device)
    positive_mask = expanded_labels[:, None].eq(expanded_labels[None, :]) & ~self_mask
    positive_counts = positive_mask.sum(dim=1)
    if torch.any(positive_counts == 0):
        raise ValueError("every anchor must have at least one positive")

    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    denominator_logits = logits.masked_fill(self_mask, float("-inf"))
    log_prob = logits - torch.logsumexp(
        denominator_logits, dim=1, keepdim=True
    )
    positive_log_prob = log_prob.masked_fill(~positive_mask, 0.0).sum(dim=1)
    loss = -(positive_log_prob / positive_counts).mean()
    if not torch.isfinite(loss):
        raise RuntimeError("supervised contrastive loss is not finite")
    return loss
