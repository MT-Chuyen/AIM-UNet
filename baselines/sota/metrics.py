from __future__ import annotations

import torch
import torch.nn.functional as F

SPATIAL_DIMS = (1, 2, 3)
METRIC_KEYS = ("loss", "dice", "dice_micro", "iou", "precision", "recall", "f1")


def dice_loss(prediction: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    inter = (prediction * target).sum(dim=SPATIAL_DIMS)
    denom = prediction.sum(dim=SPATIAL_DIMS) + target.sum(dim=SPATIAL_DIMS)
    return 1 - ((2 * inter + smooth) / (denom + smooth)).mean()


def bce_dice_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 0.5 * F.binary_cross_entropy(prediction, target) + 0.5 * dice_loss(prediction, target)


def per_image_scores(predicted: torch.Tensor, target: torch.Tensor) -> dict:
    tp = (predicted & target).sum(dim=SPATIAL_DIMS).float()
    fp = (predicted & ~target).sum(dim=SPATIAL_DIMS).float()
    fn = (~predicted & target).sum(dim=SPATIAL_DIMS).float()
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    return {
        "dice": 2 * tp / (2 * tp + fp + fn + 1e-8),
        "iou": tp / (tp + fp + fn + 1e-8),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall + 1e-8),
    }


def metrics_from_totals(totals) -> dict:
    loss_sum, n_images, tp, fp, fn, dice_sum, iou_sum, precision_sum, recall_sum, f1_sum = totals
    n_images = max(n_images, 1e-8)
    return {
        "loss": loss_sum / n_images,
        "dice": dice_sum / n_images,
        "dice_micro": 2 * tp / (2 * tp + fp + fn + 1e-8),
        "iou": iou_sum / n_images,
        "precision": precision_sum / n_images,
        "recall": recall_sum / n_images,
        "f1": f1_sum / n_images,
    }


def to_prob(logits: torch.Tensor) -> torch.Tensor:
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    if logits.ndim == 4 and logits.size(1) > 1:
        logits = logits[:, 1:2]
    return torch.sigmoid(logits)
