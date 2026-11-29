"""Losses for dense language-conditioned grasp prediction."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def _masked_smooth_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    loss = F.smooth_l1_loss(prediction, target, reduction="none")
    selected = mask.to(dtype=loss.dtype)
    denominator = selected.sum().clamp_min(1.0)
    return (loss * selected).sum() / denominator


def dense_grasp_loss(
    predictions: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    quality_weight: float = 1.0,
    angle_weight: float = 1.0,
    size_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute quality loss globally and regression losses only on grasp pixels."""

    required = {"quality", "cos", "sin", "width", "height"}
    missing_predictions = required.difference(predictions)
    missing_targets = required.difference(targets)
    if missing_predictions or missing_targets:
        raise KeyError(
            f"Missing prediction keys {missing_predictions}; missing target keys {missing_targets}"
        )
    quality = F.binary_cross_entropy_with_logits(predictions["quality"], targets["quality"])
    positive = targets["quality"] > 0.5
    cos_loss = _masked_smooth_l1(predictions["cos"], targets["cos"], positive)
    sin_loss = _masked_smooth_l1(predictions["sin"], targets["sin"], positive)
    width_loss = _masked_smooth_l1(predictions["width"], targets["width"], positive)
    height_loss = _masked_smooth_l1(predictions["height"], targets["height"], positive)
    angle = cos_loss + sin_loss
    size = width_loss + height_loss
    total = quality_weight * quality + angle_weight * angle + size_weight * size
    return {
        "loss": total,
        "quality_loss": quality,
        "cos_loss": cos_loss,
        "sin_loss": sin_loss,
        "width_loss": width_loss,
        "height_loss": height_loss,
    }


def spatial_ranking_loss(
    attention: torch.Tensor,
    positive_mask: torch.Tensor,
    negative_mask: torch.Tensor,
    margin: float = 0.2,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rank the correct grasp region above another target in the same scene."""

    if attention.ndim != 4 or attention.shape[1] != 1:
        raise ValueError(f"Expected attention [B,1,H,W], got {tuple(attention.shape)}")
    target_size = attention.shape[-2:]
    positive = F.interpolate(positive_mask.float(), size=target_size, mode="nearest")
    negative = F.interpolate(negative_mask.float(), size=target_size, mode="nearest")
    negative = negative * (1.0 - positive)
    dims = (1, 2, 3)
    positive_area = positive.sum(dim=dims)
    negative_area = negative.sum(dim=dims)
    positive_score = (attention * positive).sum(dim=dims) / positive_area.clamp_min(1.0)
    negative_score = (attention * negative).sum(dim=dims) / negative_area.clamp_min(1.0)
    valid = (positive_area > 0) & (negative_area > 0)
    if valid_mask is not None:
        if valid_mask.numel() != attention.shape[0]:
            raise ValueError("valid_mask must contain one value per batch element")
        valid = valid & valid_mask.reshape(-1).bool().to(valid.device)
    losses = F.relu(margin + negative_score - positive_score)
    if valid.any():
        return losses[valid].mean()
    return attention.sum() * 0.0
