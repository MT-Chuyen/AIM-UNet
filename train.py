"""
Train AIM-UNet with Diversity-Enhanced Segmentation Loss (DESL).

Pipeline (same idea as pretrain.py, but on AIM-UNet rather than ViM-UNet):
  1) Load ImageNet VMamba weights
  2) --pretrain on BUSBRA + BUS-UCLM
  3) Fine-tune on BUSI from that ultrasound checkpoint

DESL-v4 = λ * BCE_w + (1-λ) * Dice + λ_aux * AuxDice [+ optional hinge-div]

BCE is reweighted by stop-grad inter-branch disagreement so hard/uncertain
pixels get more gradient. Easy images (branches agree) fall back to BCE+Dice.

L_cos is the mean pairwise cosine similarity (positive). Minimizing it
increases angular dispersion. The printed minus in paper Eq. (10) is a
typesetting error: minimize -cos would collapse branches, not diversify them.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from aimunet.dataloader import make_loaders, make_pretrain_loaders

from aimunet.aim_unet import AimUNetBUSI

METRIC_KEYS = ("loss", "dice", "dice_micro", "iou", "precision", "recall", "f1")
SCORE_KEYS = ("dice", "iou", "precision", "recall", "f1")
SPATIAL_DIMS = (1, 2, 3)

DEFAULT_BUSBRA = ""
DEFAULT_UCLM = ""
DEFAULT_UCLM_LABELS = ""
DEFAULT_BACKBONE = "weights/vmamba_small_e238_ema.pth"


def dice_loss_per_image(prediction: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    intersection = (prediction * target).sum(dim=SPATIAL_DIMS)
    denom = prediction.sum(dim=SPATIAL_DIMS) + target.sum(dim=SPATIAL_DIMS)
    return 1 - ((2 * intersection + smooth) / (denom + smooth))


def dice_loss(prediction: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    return dice_loss_per_image(prediction, target, smooth=smooth).mean()


def soft_iou_loss(prediction: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    """Differentiable 1 − IoU. Directly targets the IoU metric."""
    inter = (prediction * target).sum(dim=SPATIAL_DIMS)
    union = prediction.sum(dim=SPATIAL_DIMS) + target.sum(dim=SPATIAL_DIMS) - inter
    return 1 - ((inter + smooth) / (union + smooth)).mean()


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """Jaccard gradient w.r.t. sorted errors. Berman et al., CVPR 2018."""
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1.0 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union.clamp_min(1e-6)
    if gt_sorted.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_hinge_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Binary Lovász-hinge on per-image flattened maps (probabilities → logits)."""
    logits = torch.logit(prediction.clamp(1e-6, 1.0 - 1e-6))
    losses = []
    for logit, lab in zip(logits, target):
        logit = logit.reshape(-1)
        lab = lab.reshape(-1)
        signs = 2.0 * lab - 1.0
        errors = 1.0 - logit * signs
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        grad = _lovasz_grad(lab[perm])
        losses.append(torch.dot(F.relu(errors_sorted), grad))
    return torch.stack(losses).mean()


def aux_dice_loss(aux_maps: Optional[Sequence[torch.Tensor]], target: torch.Tensor) -> torch.Tensor:
    """Deep supervision: each AIM branch predicts a coarse mask."""
    if not aux_maps:
        return target.new_zeros(())
    acc = target.new_zeros(())
    for aux in aux_maps:
        up = F.interpolate(aux, size=target.shape[-2:], mode="bilinear", align_corners=False)
        acc = acc + dice_loss(torch.sigmoid(up), target)
    return acc / len(aux_maps)


def winner_aux_loss(
    aux_maps: Optional[Sequence[torch.Tensor]],
    target: torch.Tensor,
    kernels_per_module: int = 3,
) -> torch.Tensor:
    """Deep-supervise only the stop-grad best branch per AIM module.

    Avoids 3×3/5×5/7×7 fighting each other (a failure mode of full AuxDice polish).
    """
    if not aux_maps:
        return target.new_zeros(())
    acc = target.new_zeros(())
    n_mod = 0
    for m in range(0, len(aux_maps), kernels_per_module):
        group = aux_maps[m : m + kernels_per_module]
        if not group:
            continue
        # Per-image dice scores for each branch → pick winner (stop-grad)
        scores = []
        ups = []
        for aux in group:
            up = F.interpolate(aux, size=target.shape[-2:], mode="bilinear", align_corners=False)
            prob = torch.sigmoid(up)
            ups.append(prob)
            scores.append((1.0 - dice_loss_per_image(prob, target)).detach())
        # scores[k]: [B]; winner index per image
        stack = torch.stack(scores, dim=1)  # [B, K]
        win = stack.argmax(dim=1)  # [B]
        # gather winner probs
        probs = torch.stack(ups, dim=1)  # [B, K, 1, H, W]
        b = torch.arange(probs.size(0), device=probs.device)
        chosen = probs[b, win]  # [B, 1, H, W]
        acc = acc + dice_loss(chosen, target)
        n_mod += 1
    if n_mod == 0:
        return target.new_zeros(())
    return acc / n_mod


def rf_aux_loss(
    aux_maps: Optional[Sequence[torch.Tensor]],
    target: torch.Tensor,
    boost: float = 0.5,
    small_frac: float = 0.03,
    large_frac: float = 0.10,
) -> torch.Tensor:
    """Aux Dice weighted by lesion scale vs AIM kernel RF (3x3 / 5x5 / 7x7)."""
    if not aux_maps:
        return target.new_zeros(())
    r = target.mean(dim=SPATIAL_DIMS)
    acc = target.new_zeros(())
    for i, aux in enumerate(aux_maps):
        k = i % 3
        w = torch.ones_like(r)
        if k == 0:
            w = w + float(boost) * (r < small_frac).to(r.dtype)
        elif k == 2:
            w = w + float(boost) * (r > large_frac).to(r.dtype)
        up = F.interpolate(aux, size=target.shape[-2:], mode="bilinear", align_corners=False)
        acc = acc + (w * dice_loss_per_image(torch.sigmoid(up), target)).mean()
    return acc / len(aux_maps)


def fuse_superiority_loss(
    prediction: torch.Tensor,
    aux_maps: Optional[Sequence[torch.Tensor]],
    target: torch.Tensor,
    margin: float = 0.02,
) -> torch.Tensor:
    """SK fuse must not be worse than any AIM branch: ReLU(L_hat - L_k + m)."""
    if not aux_maps:
        return prediction.new_zeros(())
    d_hat = dice_loss_per_image(prediction, target)
    acc = prediction.new_zeros(())
    for aux in aux_maps:
        up = F.interpolate(aux, size=target.shape[-2:], mode="bilinear", align_corners=False)
        d_k = dice_loss_per_image(torch.sigmoid(up), target)
        acc = acc + F.relu(d_hat - d_k + float(margin)).mean()
    return acc / len(aux_maps)


def scale_route_loss(
    gate_alphas: Optional[Sequence[torch.Tensor]],
    target: torch.Tensor,
    tau: float = 0.25,
    r_small: float = 0.03,
    r_large: float = 0.10,
    kernels_per_module: int = 3,
) -> torch.Tensor:
    """AIM geometry teacher: lesion area → preferred SK kernel (3x3/5x5/7x7).

    Unlike competence route (Dice teacher), this aligns α to lesion scale.
    """
    if not gate_alphas:
        return target.new_zeros(())
    # r in (0,1]: mean foreground fraction
    r = target.mean(dim=SPATIAL_DIMS).clamp_min(1e-6)  # [B]
    # distances in log-area space to S/M/L prototypes
    log_r = r.log()
    centers = target.new_tensor([r_small, (r_small + r_large) * 0.5, r_large]).clamp_min(1e-6).log()
    # [B, 3] higher score for nearer prototype
    scores = -(log_r.unsqueeze(1) - centers.unsqueeze(0)).abs()
    teacher = torch.softmax(scores / float(tau), dim=1)
    acc = target.new_zeros(())
    n = 0
    for alpha in gate_alphas:
        if alpha is None:
            continue
        # alpha: [B, K, C] → mean over channels
        bar = alpha.mean(dim=-1).clamp_min(1e-8)  # [B, K]
        if bar.size(1) != kernels_per_module:
            continue
        bar = bar / bar.sum(dim=1, keepdim=True).clamp_min(1e-8)
        acc = acc + (-(teacher * bar.log()).sum(dim=1)).mean()
        n += 1
    if n == 0:
        return target.new_zeros(())
    return acc / n


def sk_mix_aux_loss(
    aux_maps: Optional[Sequence[torch.Tensor]],
    gate_alphas: Optional[Sequence[torch.Tensor]],
    target: torch.Tensor,
    kernels_per_module: int = 3,
) -> torch.Tensor:
    """Dice on SK-weighted mixture of aux branch maps (gate must be usable)."""
    if not aux_maps or not gate_alphas:
        return target.new_zeros(())
    acc = target.new_zeros(())
    n = 0
    for m, alpha in enumerate(gate_alphas):
        if alpha is None:
            continue
        group = aux_maps[m * kernels_per_module : (m + 1) * kernels_per_module]
        if len(group) < kernels_per_module:
            continue
        bar = alpha.mean(dim=-1).clamp_min(1e-8)  # [B, K]
        bar = bar / bar.sum(dim=1, keepdim=True).clamp_min(1e-8)
        mix = None
        for k, aux in enumerate(group):
            up = F.interpolate(aux, size=target.shape[-2:], mode="bilinear", align_corners=False)
            prob = torch.sigmoid(up)
            w = bar[:, k].view(-1, 1, 1, 1)
            mix = prob * w if mix is None else mix + prob * w
        acc = acc + dice_loss(mix, target)
        n += 1
    if n == 0:
        return target.new_zeros(())
    return acc / n


def winner_soft_iou_loss(
    aux_maps: Optional[Sequence[torch.Tensor]],
    target: torch.Tensor,
    kernels_per_module: int = 3,
) -> torch.Tensor:
    """Soft-IoU on stop-grad winner branch per AIM module (closes IoU gate)."""
    if not aux_maps:
        return target.new_zeros(())
    acc = target.new_zeros(())
    n_mod = 0
    for m in range(0, len(aux_maps), kernels_per_module):
        group = aux_maps[m : m + kernels_per_module]
        if not group:
            continue
        scores, ups = [], []
        for aux in group:
            up = F.interpolate(aux, size=target.shape[-2:], mode="bilinear", align_corners=False)
            prob = torch.sigmoid(up)
            ups.append(prob)
            scores.append((1.0 - dice_loss_per_image(prob, target)).detach())
        stack = torch.stack(scores, dim=1)
        win = stack.argmax(dim=1)
        probs = torch.stack(ups, dim=1)
        b = torch.arange(probs.size(0), device=probs.device)
        chosen = probs[b, win]
        acc = acc + soft_iou_loss(chosen, target)
        n_mod += 1
    if n_mod == 0:
        return target.new_zeros(())
    return acc / n_mod


def fuse_winner_consistency_loss(
    prediction: torch.Tensor,
    aux_maps: Optional[Sequence[torch.Tensor]],
    target: torch.Tensor,
    kernels_per_module: int = 3,
) -> torch.Tensor:
    """B7: Dice between fused probs and stop-grad winner aux per AIM module.

    Aligns SK-fused σ(ŷ) with the competent 3×3/5×5/7×7 branch instead of
    fuse-superiority (which forces ŷ to beat weak kernels). Gradients flow
    only into the fused head; winner aux is stop-grad.
    """
    if not aux_maps:
        return prediction.new_zeros(())
    acc = prediction.new_zeros(())
    n_mod = 0
    for m in range(0, len(aux_maps), kernels_per_module):
        group = aux_maps[m : m + kernels_per_module]
        if not group:
            continue
        scores, ups = [], []
        for aux in group:
            up = F.interpolate(aux, size=target.shape[-2:], mode="bilinear", align_corners=False)
            prob = torch.sigmoid(up)
            ups.append(prob)
            scores.append((1.0 - dice_loss_per_image(prob, target)).detach())
        stack = torch.stack(scores, dim=1)  # [B, K]
        win = stack.argmax(dim=1)  # [B]
        probs = torch.stack(ups, dim=1)  # [B, K, 1, H, W]
        b = torch.arange(probs.size(0), device=probs.device)
        chosen = probs[b, win].detach()  # stop-grad winner probs
        acc = acc + dice_loss(prediction, chosen)
        n_mod += 1
    if n_mod == 0:
        return prediction.new_zeros(())
    return acc / n_mod


def boundary_disagreement_weight(
    aux_maps: Optional[Sequence[torch.Tensor]],
    target: torch.Tensor,
    alpha: float,
    band: int = 3,
) -> Optional[torch.Tensor]:
    """Disagree reweight only inside a GT boundary band (avoid FP on easy bg)."""
    base = disagreement_weight(aux_maps, target, alpha)
    if base is None:
        return None
    # morphological boundary via max-pool dilate/erode approx
    t = (target > 0.5).float()
    k = 2 * int(band) + 1
    pad = int(band)
    dil = F.max_pool2d(t, kernel_size=k, stride=1, padding=pad)
    erode = 1.0 - F.max_pool2d(1.0 - t, kernel_size=k, stride=1, padding=pad)
    boundary = (dil - erode).clamp(0, 1)
    return (1.0 + (base - 1.0) * boundary).detach()


def sk_entropy_hinge(
    gate_alphas: Optional[Sequence[torch.Tensor]],
    h_lo: float = 0.4,
    h_hi: float = 1.0,
) -> torch.Tensor:
    """Two-sided entropy hinge on SK α: avoid collapse and uniform 1/3."""
    if not gate_alphas:
        return torch.zeros((), device="cpu")
    acc = None
    n = 0
    for alpha in gate_alphas:
        if alpha is None:
            continue
        bar = alpha.mean(dim=-1).clamp_min(1e-8)
        bar = bar / bar.sum(dim=1, keepdim=True).clamp_min(1e-8)
        ent = -(bar * bar.log()).sum(dim=1)  # [B], max=log(K)
        term = F.relu(ent - float(h_hi)).mean() + F.relu(float(h_lo) - ent).mean()
        acc = term if acc is None else acc + term
        n += 1
    if n == 0:
        # Prefer device of first non-None alpha if any
        for alpha in gate_alphas:
            if alpha is not None:
                return alpha.new_zeros(())
        return torch.zeros(())
    return acc / n


def _alpha_stage_dists(
    gate_alphas: Optional[Sequence[torch.Tensor]],
    kernels_per_module: int = 3,
    per_channel: bool = False,
) -> list[torch.Tensor]:
    """Normalize each stage SK α to a simplex over {3×3,5×5,7×7}.

    SK is channel-wise [B,K,C] (GAP inside the gate — not spatial). Mean-field
    B6 averages C; per_channel keeps C as a coarse field (well-posed analog of
    spatial consistency given this architecture).
    """
    bars: list[torch.Tensor] = []
    if not gate_alphas:
        return bars
    for alpha in gate_alphas:
        if alpha is None or alpha.dim() != 3:
            continue
        if alpha.size(1) != kernels_per_module:
            continue
        a = alpha.clamp_min(1e-8)
        a = a / a.sum(dim=1, keepdim=True).clamp_min(1e-8)
        if per_channel:
            bars.append(a)  # [B, K, C]
        else:
            bar = a.mean(dim=-1)
            bar = bar / bar.sum(dim=1, keepdim=True).clamp_min(1e-8)
            bars.append(bar)  # [B, K]
    return bars


def _easy_lesion_weight(
    target: torch.Tensor, r0: float = 0.08, beta: float = 4.0
) -> torch.Tensor:
    """w(r) increasing in lesion area — disagreement is costliest on easy/large."""
    r = target.mean(dim=SPATIAL_DIMS).clamp_min(1e-6)
    return torch.sigmoid(float(beta) * (r.log() - float(np.log(max(float(r0), 1e-8)))))


def alpha_rank_consistency_loss(
    gate_alphas: Optional[Sequence[torch.Tensor]],
    kernels_per_module: int = 3,
    mode: str = "consensus",
    target: Optional[torch.Tensor] = None,
    easy_weight: bool = False,
    easy_r0: float = 0.08,
    easy_beta: float = 4.0,
    deep_beta: float = 0.25,
) -> torch.Tensor:
    """B6 / TD-SKC / DC-SKC family: cross-stage SK α scale-identity consistency.

    mode=consensus:       KL(ᾱ_s || sg(mean_s ᾱ))  (W4_B6 / CSC)
    mode=top_down:        Σ_{s<S-1} KL(ᾱ_s || sg(ᾱ_{S-1}))  (TD-SKC)
    mode=deep_consensus:  KL(ᾱ_s || sg((1-β)μ + β ᾱ_deep))  (DC-SKC merge)
                          β=0 → B6, β=1 → TD teacher (all-stage KL avg)
    mode=pairwise:        mean_{s<s'} 0.5 (KL(α_s||α_{s'})+KL(α_{s'}||α_s))
    mode=per_channel:     consensus KL without averaging C (coarse field)

    easy_weight: multiply per-image KL by w(r)↑ on large lesions (opposite of D1).
    Requires ≥2 stage alphas — meaningless without multi-stage AIM SK gates.
    """
    mode_s = str(mode or "consensus")
    per_ch = mode_s == "per_channel"
    bars = _alpha_stage_dists(gate_alphas, kernels_per_module, per_channel=per_ch)
    if len(bars) < 2:
        for alpha in gate_alphas or []:
            if alpha is not None:
                return alpha.new_zeros(())
        if target is not None:
            return target.new_zeros(())
        return torch.zeros(())
    stack = torch.stack(bars, dim=0)  # [S,B,K] or [S,B,K,C]
    k_dim = 2  # kernel axis
    if mode_s == "pairwise":
        s = stack.size(0)
        acc = stack.new_zeros(())
        n_pairs = 0
        # stack[i] is [B,K] or [B,K,C] — sum over kernel axis (=1)
        for i in range(s):
            for j in range(i + 1, s):
                a = stack[i].clamp_min(1e-8)
                b = stack[j].clamp_min(1e-8)
                kl_ab = (a * (a.log() - b.log())).sum(dim=1)
                kl_ba = (b * (b.log() - a.log())).sum(dim=1)
                pair = 0.5 * (kl_ab + kl_ba)
                if per_ch:
                    pair = pair.mean(dim=-1)  # [B]
                acc = acc + pair
                n_pairs += 1
        kl_b = acc / max(n_pairs, 1)  # [B]
    elif mode_s == "top_down":
        # TD-SKC: deepest stage is teacher; shallower stages match it.
        teacher = stack[-1].detach().clamp_min(1e-8)
        teacher = teacher / teacher.sum(dim=1, keepdim=True).clamp_min(1e-8)
        students = stack[:-1].clamp_min(1e-8)
        kl = (students * (students.log() - teacher.unsqueeze(0).log())).sum(dim=k_dim)
        if per_ch:
            kl = kl.mean(dim=-1)  # [S-1,B]
        kl_b = kl.mean(dim=0)  # [B]
    elif mode_s == "deep_consensus":
        # DC-SKC: π = sg( Normalize( (1-β)·μ + β·ᾱ_deep ) ); all stages track π.
        beta = float(max(0.0, min(1.0, deep_beta)))
        mu = stack.mean(dim=0)
        deep = stack[-1]
        pi = (1.0 - beta) * mu + beta * deep
        pi = pi.detach().clamp_min(1e-8)
        pi = pi / pi.sum(dim=1, keepdim=True).clamp_min(1e-8)
        kl = (stack * (stack.clamp_min(1e-8).log() - pi.unsqueeze(0).log())).sum(dim=k_dim)
        if per_ch:
            kl = kl.mean(dim=-1)  # [S,B]
        kl_b = kl.mean(dim=0)  # [B]
    else:
        pi = stack.mean(dim=0).detach()
        pi = pi.clamp_min(1e-8)
        pi = pi / pi.sum(dim=1, keepdim=True).clamp_min(1e-8)
        kl = (stack * (stack.clamp_min(1e-8).log() - pi.unsqueeze(0).log())).sum(dim=k_dim)
        if per_ch:
            kl = kl.mean(dim=-1)  # [S,B]
        kl_b = kl.mean(dim=0)  # [B]
    if easy_weight and target is not None:
        w = _easy_lesion_weight(target, r0=easy_r0, beta=easy_beta)
        return (kl_b * w).mean()
    return kl_b.mean()


def top2_aux_loss(
    aux_maps: Optional[Sequence[torch.Tensor]],
    target: torch.Tensor,
    kernels_per_module: int = 3,
) -> torch.Tensor:
    """Supervise top-2 Dice branches per AIM module (ignore worst)."""
    if not aux_maps:
        return target.new_zeros(())
    acc = target.new_zeros(())
    n_mod = 0
    for m in range(0, len(aux_maps), kernels_per_module):
        group = aux_maps[m : m + kernels_per_module]
        if len(group) < 2:
            continue
        dices = []
        for aux in group:
            up = F.interpolate(aux, size=target.shape[-2:], mode="bilinear", align_corners=False)
            dices.append(dice_loss(torch.sigmoid(up), target))
        stacked = torch.stack(dices)  # [K] mean losses — use per-branch mean dice loss
        # Lower loss = better; supervise two smallest losses
        vals, _ = torch.topk(stacked, k=min(2, stacked.numel()), largest=False)
        acc = acc + vals.mean()
        n_mod += 1
    if n_mod == 0:
        return target.new_zeros(())
    return acc / n_mod


def small_lesion_tversky(
    prediction: torch.Tensor,
    target: torch.Tensor,
    small_frac: float = 0.03,
    alpha: float = 0.3,
    beta: float = 0.7,
) -> torch.Tensor:
    """Tversky (recall-favoring) on small lesions; Dice otherwise — fused head only."""
    r = target.mean(dim=SPATIAL_DIMS)
    small = r < float(small_frac)
    if small.any():
        # per-image tversky then mask
        tp = (prediction * target).sum(dim=SPATIAL_DIMS)
        fp = (prediction * (1.0 - target)).sum(dim=SPATIAL_DIMS)
        fn = ((1.0 - prediction) * target).sum(dim=SPATIAL_DIMS)
        tv = 1 - ((tp + 1e-6) / (tp + float(alpha) * fp + float(beta) * fn + 1e-6))
        dc = dice_loss_per_image(prediction, target)
        return torch.where(small, tv, dc).mean()
    return dice_loss(prediction, target)


def tversky_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    alpha: float,
    beta: float,
    smooth: float = 1e-6,
) -> torch.Tensor:
    """1 − Tversky. α>β → fewer FP; β>α → fewer FN. Salehi et al."""
    tp = (prediction * target).sum(dim=SPATIAL_DIMS)
    fp = (prediction * (1.0 - target)).sum(dim=SPATIAL_DIMS)
    fn = ((1.0 - prediction) * target).sum(dim=SPATIAL_DIMS)
    return 1 - ((tp + smooth) / (tp + float(alpha) * fp + float(beta) * fn + smooth)).mean()


def specialist_aux_loss(aux_maps: Optional[Sequence[torch.Tensor]], target: torch.Tensor) -> torch.Tensor:
    """Per-kernel Tversky so 3×3 / 5×5 / 7×7 specialize (recall / Dice / precision)."""
    if not aux_maps:
        return target.new_zeros(())
    specs = ((0.3, 0.7), (0.5, 0.5), (0.7, 0.3))
    acc = target.new_zeros(())
    for i, aux in enumerate(aux_maps):
        alpha, beta = specs[i % 3]
        up = F.interpolate(aux, size=target.shape[-2:], mode="bilinear", align_corners=False)
        acc = acc + tversky_loss(torch.sigmoid(up), target, alpha, beta)
    return acc / len(aux_maps)


def disagreement_weight(
    aux_maps: Optional[Sequence[torch.Tensor]],
    target: torch.Tensor,
    alpha: float,
) -> Optional[torch.Tensor]:
    """Stop-grad pixel weight 1 + α * var(branch probs), scaled to batch max.

    High disagreement = uncertain / boundary pixels. Easy images stay ≈ 1.
    """
    if not aux_maps or len(aux_maps) < 2 or alpha <= 0:
        return None
    probs = []
    for aux in aux_maps:
        up = F.interpolate(aux, size=target.shape[-2:], mode="bilinear", align_corners=False)
        probs.append(torch.sigmoid(up))
    var = torch.stack(probs, dim=0).var(dim=0, unbiased=False)
    scale = var.amax().clamp_min(1e-6)
    return (1.0 + float(alpha) * (var / scale)).detach()


def unpack_aim_out(out):
    """Support (pred, branches[, aux_maps[, gate_alphas]])."""
    if not isinstance(out, tuple):
        return out, None, None, None
    if len(out) >= 4:
        return out[0], out[1], out[2], out[3]
    if len(out) >= 3:
        return out[0], out[1], out[2], None
    if len(out) == 2:
        return out[0], out[1], None, None
    return out[0], None, None, None


def crf_route_loss(
    aux_maps: Optional[Sequence[torch.Tensor]],
    gate_alphas: Optional[Sequence[torch.Tensor]],
    target: torch.Tensor,
    tau: float = 0.2,
    kernels_per_module: int = 3,
) -> torch.Tensor:
    """CRF L_route: CE between SK usage ᾱ and stop-grad aux Dice competence.

    Per AIM module (K=3): ᾱ_k = mean_c α_{k,c}; s_k = stopgrad(Dice(b_k, y));
    π = softmax(s / τ); L = -Σ_k π_k log ᾱ_k. Average over modules.
    """
    if not aux_maps or not gate_alphas:
        return target.new_zeros(())
    n_mod = len(gate_alphas)
    if len(aux_maps) < n_mod * kernels_per_module:
        return target.new_zeros(())
    acc = target.new_zeros(())
    count = 0
    for m, alpha in enumerate(gate_alphas):
        if alpha is None:
            continue
        bar = alpha.mean(dim=-1).clamp_min(1e-8)
        bar = bar / bar.sum(dim=1, keepdim=True).clamp_min(1e-8)
        scores = []
        for k in range(kernels_per_module):
            aux = aux_maps[m * kernels_per_module + k]
            up = F.interpolate(aux, size=target.shape[-2:], mode="bilinear", align_corners=False)
            dice = 1.0 - dice_loss_per_image(torch.sigmoid(up), target)
            scores.append(dice)
        competence = torch.stack(scores, dim=1).detach()
        teacher = torch.softmax(competence / float(tau), dim=1)
        acc = acc + (-(teacher * bar.log()).sum(dim=1)).mean()
        count += 1
    if count == 0:
        return target.new_zeros(())
    return acc / count


def diversity_loss(
    branch_feats: Sequence[torch.Tensor],
    eps: float = 1e-6,
    lambda_cos: float = 0.1,
    lambda_var: float = 0.05,
    nu: float = 0.5,
    cos_hinge_tau: Optional[float] = None,
) -> torch.Tensor:
    """
    L_div over one AIM module's M branch embeddings {f_i in R^d}.

    Correct (paper intent + this implementation):
        L_cos = 1 / (M (M-1)) * sum_{i != j} cos(f_i, f_j)
    Minimize L_cos → decrease cosine similarity → increase angular dispersion.

    Paper Eq. (10) prints a leading minus. That formula, if minimized, would
    maximize cosine similarity and collapse branches. Do not implement the minus.

    L_var: hinge on per-embedding std to avoid dimensional collapse.
    """
    if len(branch_feats) < 2:
        return branch_feats[0].new_zeros(()) if branch_feats else torch.zeros(())

    feats = list(branch_feats)
    m = len(feats)

    # Pairwise cosine with stabilized norms from Eq. (10)
    cos_sum = feats[0].new_zeros(())
    pair_count = 0
    for i in range(m):
        fi = feats[i]
        ni = fi.norm(dim=-1, keepdim=True) + eps
        for j in range(i + 1, m):
            fj = feats[j]
            nj = fj.norm(dim=-1, keepdim=True) + eps
            cos = (fi * fj).sum(dim=-1, keepdim=True) / (ni * nj)
            cos_sum = cos_sum + cos.mean()
            pair_count += 1
    l_cos = cos_sum / max(pair_count, 1)
    # Hinge: only penalize collapse (cos > τ). Default τ=None keeps the raw mean.
    # With τ=0, already-orthogonal AIM branches (cos≈-0.4) contribute 0 and do
    # not steal gradient from BCE+Dice — the failure mode of DESL-L3 on 5-fold.
    if cos_hinge_tau is not None:
        l_cos = F.relu(l_cos - float(cos_hinge_tau))

    l_var = feats[0].new_zeros(())
    for fi in feats:
        l_var = l_var + F.relu(nu - fi.std(dim=-1)).mean()
    l_var = l_var / m

    return lambda_cos * l_cos + lambda_var * l_var


def vicreg_vc_loss(z: torch.Tensor, eps: float = 1e-4, gamma: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """VICReg variance + covariance on one branch embedding batch [B, D].

    No invariance term: AIM kernels are not two views of the same encoder.
    Forcing z_3=z_5=z_7 would collapse the branches we want to use.
    Bardes et al., ICLR 2022.
    """
    if z.ndim != 2 or z.size(0) < 2:
        zero = z.new_zeros(())
        return zero, zero
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    var_term = F.relu(gamma - std).mean()
    zc = z - z.mean(dim=0)
    n, d = zc.shape
    cov = (zc.T @ zc) / max(n - 1, 1)
    cov_term = (cov.pow(2).sum() - cov.diag().pow(2).sum()) / d
    return var_term, cov_term


def aim_vicreg_loss(
    branch_stack: Optional[torch.Tensor],
    mu: float = 1.0,
    nu: float = 0.04,
) -> torch.Tensor:
    """Average VICReg V+C over each AIM module's 3 branch embeddings."""
    if branch_stack is None or branch_stack.numel() == 0:
        return torch.zeros(())
    feats = list(branch_stack)
    groups: List[List[torch.Tensor]] = []
    buf: List[torch.Tensor] = []
    for feat in feats:
        buf.append(feat)
        if len(buf) == 3:
            groups.append(buf)
            buf = []
    if buf:
        groups.append(buf)
    acc = feats[0].new_zeros(())
    for group in groups:
        v = feats[0].new_zeros(())
        c = feats[0].new_zeros(())
        for z in group:
            vi, ci = vicreg_vc_loss(z)
            v = v + vi
            c = c + ci
        acc = acc + (float(mu) * v + float(nu) * c) / max(len(group), 1)
    return acc / max(len(groups), 1)


def _group_aim_branches(branch_stack: Optional[torch.Tensor]) -> List[List[torch.Tensor]]:
    """Split concatenated AIM branch embeddings into groups of 3 (3x3/5x5/7x7)."""
    if branch_stack is None or branch_stack.numel() == 0:
        return []
    groups: List[List[torch.Tensor]] = []
    buf: List[torch.Tensor] = []
    for feat in branch_stack:
        buf.append(feat)
        if len(buf) == 3:
            groups.append(buf)
            buf = []
    if buf:
        groups.append(buf)
    return groups


def aim_ortho_loss(branch_stack: Optional[torch.Tensor], eps: float = 1e-6) -> torch.Tensor:
    """Soft orthogonality on L2-normalized AIM branch embeddings: ||F^T F - I||_F^2.

    For each AIM module, stack the 3 branch vectors (mean over batch) into F ∈ R^{3×d}
    after row-normalization, then penalize off-identity Gram matrix. Encourages
    complementary scales without forcing negative cosine via raw L_cos.
    """
    groups = _group_aim_branches(branch_stack)
    if not groups:
        return torch.zeros(())
    acc = groups[0][0].new_zeros(())
    for group in groups:
        # [B, 3, D]
        stacked = torch.stack(group, dim=1)
        # mean over batch → [3, D], then normalize rows
        f = stacked.mean(dim=0)
        f = f / (f.norm(dim=-1, keepdim=True) + eps)
        gram = f @ f.transpose(0, 1)
        eye = torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)
        acc = acc + (gram - eye).pow(2).mean()
    return acc / max(len(groups), 1)


def desl_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    branch_stack: Optional[torch.Tensor] = None,
    lambda_seg: float = 0.5,
    lambda_div: float = 0.1,
    eps: float = 1e-6,
    lambda_cos: float = 0.1,
    lambda_var: float = 0.05,
    nu: float = 0.5,
    cos_hinge_tau: Optional[float] = None,
    lambda_iou: float = 0.0,
    lambda_aux: float = 0.0,
    lambda_disagree: float = 0.0,
    lambda_vicreg: float = 0.0,
    vicreg_mu: float = 1.0,
    vicreg_nu: float = 0.04,
    lambda_ortho: float = 0.0,
    lambda_lovasz: float = 0.0,
    aux_specialist: bool = False,
    aux_rf: bool = False,
    aux_winner: bool = False,
    aux_top2: bool = False,
    lambda_fuse: float = 0.0,
    fuse_margin: float = 0.02,
    lambda_route: float = 0.0,
    route_tau: float = 0.2,
    lambda_scale: float = 0.0,
    scale_tau: float = 0.25,
    lambda_sk_mix: float = 0.0,
    lambda_win_iou: float = 0.0,
    lambda_fuse_consist: float = 0.0,
    lambda_alpha_consist: float = 0.0,
    alpha_consist_mode: str = "consensus",
    alpha_consist_beta: float = 0.25,
    alpha_consist_easy_weight: bool = False,
    alpha_consist_easy_r0: float = 0.08,
    alpha_consist_easy_beta: float = 4.0,
    boundary_disagree: bool = False,
    disagree_band: int = 3,
    lambda_entropy: float = 0.0,
    entropy_lo: float = 0.4,
    entropy_hi: float = 1.0,
    small_lesion_tversky_on: bool = False,
    aux_maps: Optional[Sequence[torch.Tensor]] = None,
    gate_alphas: Optional[Sequence[torch.Tensor]] = None,
) -> torch.Tensor:
    """
    DESL (branch-utilizing): BCE+Dice + AuxDice(branches) + optional AIM regularizers.

    Pixel overlap stays BCE+Dice. AIM 3×3/5×5/7×7 heads get deep supervision;
    embeddings may use VICReg / orthogonality / mild cosine hinge.
    """
    if boundary_disagree and lambda_disagree > 0:
        weight = boundary_disagreement_weight(
            aux_maps, target, lambda_disagree, band=int(disagree_band)
        )
    else:
        weight = disagreement_weight(aux_maps, target, lambda_disagree)
    bce = F.binary_cross_entropy(prediction, target, weight=weight)
    if small_lesion_tversky_on:
        overlap = small_lesion_tversky(prediction, target)
    else:
        overlap = dice_loss(prediction, target)
    loss = lambda_seg * bce + (1.0 - lambda_seg) * overlap
    if lambda_iou > 0:
        loss = loss + float(lambda_iou) * soft_iou_loss(prediction, target)
    if lambda_lovasz > 0:
        loss = loss + float(lambda_lovasz) * lovasz_hinge_loss(prediction, target)
    if lambda_aux > 0:
        if aux_top2:
            aux_term = top2_aux_loss(aux_maps, target)
        elif aux_winner:
            aux_term = winner_aux_loss(aux_maps, target)
        elif aux_rf:
            aux_term = rf_aux_loss(aux_maps, target)
        elif aux_specialist:
            aux_term = specialist_aux_loss(aux_maps, target)
        else:
            aux_term = aux_dice_loss(aux_maps, target)
        loss = loss + float(lambda_aux) * aux_term
    if lambda_fuse > 0:
        loss = loss + float(lambda_fuse) * fuse_superiority_loss(
            prediction, aux_maps, target, margin=fuse_margin
        )
    if lambda_route > 0:
        loss = loss + float(lambda_route) * crf_route_loss(
            aux_maps, gate_alphas, target, tau=route_tau
        )
    if lambda_scale > 0:
        loss = loss + float(lambda_scale) * scale_route_loss(
            gate_alphas, target, tau=scale_tau
        )
    if lambda_sk_mix > 0:
        loss = loss + float(lambda_sk_mix) * sk_mix_aux_loss(
            aux_maps, gate_alphas, target
        )
    if lambda_win_iou > 0:
        loss = loss + float(lambda_win_iou) * winner_soft_iou_loss(aux_maps, target)
    if lambda_fuse_consist > 0:
        loss = loss + float(lambda_fuse_consist) * fuse_winner_consistency_loss(
            prediction, aux_maps, target
        )
    if lambda_alpha_consist > 0:
        loss = loss + float(lambda_alpha_consist) * alpha_rank_consistency_loss(
            gate_alphas,
            mode=str(alpha_consist_mode or "consensus"),
            target=target,
            easy_weight=bool(alpha_consist_easy_weight),
            easy_r0=float(alpha_consist_easy_r0),
            easy_beta=float(alpha_consist_easy_beta),
            deep_beta=float(alpha_consist_beta),
        )
    if lambda_entropy > 0:
        loss = loss + float(lambda_entropy) * sk_entropy_hinge(
            gate_alphas, h_lo=entropy_lo, h_hi=entropy_hi
        )
    if lambda_vicreg > 0:
        loss = loss + float(lambda_vicreg) * aim_vicreg_loss(
            branch_stack, mu=vicreg_mu, nu=vicreg_nu
        )
    if lambda_ortho > 0:
        loss = loss + float(lambda_ortho) * aim_ortho_loss(branch_stack)
    if branch_stack is None or branch_stack.numel() == 0 or lambda_div <= 0:
        return loss

    groups = _group_aim_branches(branch_stack)
    div = prediction.new_zeros(())
    for group in groups:
        div = div + diversity_loss(
            group,
            eps=eps,
            lambda_cos=lambda_cos,
            lambda_var=lambda_var,
            nu=nu,
            cos_hinge_tau=cos_hinge_tau,
        )
    div = div / max(len(groups), 1)
    return loss + lambda_div * div


def per_image_scores(predicted, target):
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


def metrics_from_totals(totals):
    loss_sum, n_images, tp, fp, fn, dice_sum, iou_sum, precision_sum, recall_sum, f1_sum = totals
    n_images = max(n_images, 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    return {
        "loss": loss_sum / n_images,
        "dice": dice_sum / n_images,
        "dice_micro": 2 * tp / (2 * tp + fp + fn + 1e-8),
        "iou": iou_sum / n_images,
        "precision": precision_sum / n_images,
        "recall": recall_sum / n_images,
        "f1": f1_sum / n_images,
        "iou_micro": tp / (tp + fp + fn + 1e-8),
        "precision_micro": precision,
        "recall_micro": recall,
        "f1_micro": 2 * precision * recall / (precision + recall + 1e-8),
    }


def summarize_scores(values, alpha=0.05):
    """mean ± SD and t-based 95% CI over per-image (or per-fold) scores."""
    values = np.asarray(values, dtype=np.float64)
    n = int(values.size)
    if n == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 0 else 0.0
    try:
        from scipy import stats as scipy_stats

        tcrit = float(scipy_stats.t.ppf(1.0 - alpha / 2.0, max(n - 1, 1)))
    except Exception:
        tcrit = 1.96
    half = tcrit * se
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
    }


def predict_with_tta(model, images, tta=False):
    predictions, branch_stack, aux_maps, gate_alphas = unpack_aim_out(
        model(images, return_branches=True)
    )
    if not tta:
        return predictions, branch_stack, aux_maps, gate_alphas
    acc = predictions
    flipped = model(images.flip(-1), return_branches=True)[0].flip(-1)
    acc = acc + flipped
    flipped = model(images.flip(-2), return_branches=True)[0].flip(-2)
    acc = acc + flipped
    flipped = model(images.flip(-1).flip(-2), return_branches=True)[0].flip(-1).flip(-2)
    acc = acc + flipped
    return acc / 4.0, branch_stack, aux_maps, gate_alphas


def collect_predictions(model, loader, device, tta=False):
    model.eval()
    probs, targets = [], []
    with torch.no_grad():
        for images, masks in loader:
            pred, *_ = predict_with_tta(model, images.to(device), tta=tta)
            probs.append(pred.cpu())
            targets.append(masks)
    return torch.cat(probs, dim=0), torch.cat(targets, dim=0)


def tune_threshold(probs, targets, candidates=None):
    if candidates is None:
        candidates = [round(x, 2) for x in np.linspace(0.25, 0.75, 11)]
    best_thr, best_dice = 0.5, -1.0
    for thr in candidates:
        scores = per_image_scores(probs > thr, targets > 0.5)
        dice = float(scores["dice"].mean())
        if dice > best_dice:
            best_dice, best_thr = dice, float(thr)
    return best_thr, best_dice


def freeze_non_aim(model) -> int:
    """Freeze everything except AIM modules. Returns #trainable tensors."""
    core = unwrap_model(model)
    n = 0
    for name, param in core.named_parameters():
        if "aim_modules" in name:
            param.requires_grad = True
            n += 1
        else:
            param.requires_grad = False
    return n


def build_optimizer(model, learning_rate, weight_decay, aim_lr_mult):
    core = unwrap_model(model)
    aim_params, other_params = [], []
    for name, param in core.named_parameters():
        if not param.requires_grad:
            continue
        if "aim_modules" in name:
            aim_params.append(param)
        else:
            other_params.append(param)
    if not aim_params and not other_params:
        raise RuntimeError("No trainable parameters (check --freeze-backbone / requires_grad)")
    if not other_params:
        # AIM-only
        return torch.optim.AdamW(aim_params, lr=learning_rate * max(aim_lr_mult, 1.0), weight_decay=weight_decay)
    if not aim_params or aim_lr_mult == 1.0:
        return torch.optim.AdamW(
            list(p for p in model.parameters() if p.requires_grad),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
    return torch.optim.AdamW(
        [
            {"params": other_params, "lr": learning_rate},
            {"params": aim_params, "lr": learning_rate * aim_lr_mult},
        ],
        weight_decay=weight_decay,
    )


def evaluate(
    model,
    loader,
    device,
    distributed,
    loss_kwargs,
    collect_per_image=False,
    tta=False,
    threshold=0.5,
):
    model.eval()
    totals = torch.zeros(10, device=device)
    rows = []
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            predictions, branch_stack, aux_maps, gate_alphas = predict_with_tta(
                model, images, tta=tta
            )
            predicted = predictions > threshold
            target = masks > 0.5
            batch_size = images.size(0)
            scores = per_image_scores(predicted, target)
            totals[0] += desl_loss(
                predictions,
                masks,
                branch_stack,
                aux_maps=aux_maps,
                gate_alphas=gate_alphas,
                **loss_kwargs,
            ).detach() * batch_size
            totals[1] += batch_size
            totals[2] += (predicted & target).sum()
            totals[3] += (predicted & ~target).sum()
            totals[4] += (~predicted & target).sum()
            totals[5] += scores["dice"].sum()
            totals[6] += scores["iou"].sum()
            totals[7] += scores["precision"].sum()
            totals[8] += scores["recall"].sum()
            totals[9] += scores["f1"].sum()
            if collect_per_image:
                for i in range(batch_size):
                    rows.append({key: float(scores[key][i].item()) for key in SCORE_KEYS})
    if distributed:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    metrics = metrics_from_totals(totals.tolist())
    if collect_per_image:
        return metrics, rows
    return metrics


def format_metrics(metrics, prefix=""):
    return " ".join(f"{prefix}{key}={metrics[key]:.4f}" for key in METRIC_KEYS)


def append_metrics_csv(path, row):
    write_header = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def unwrap_model(model):
    core = model.module if isinstance(model, (DDP, nn.DataParallel)) else model
    # DataParallel may wrap _ReturnBranchesWrapper
    if hasattr(core, "model") and hasattr(core.model, "aim_unet"):
        return core.model
    return core


def configure_cudnn():
    if not torch.cuda.is_available():
        return
    version = torch.backends.cudnn.version()
    if version is not None and version >= 92000:
        print(
            f"Warning: cuDNN {version} is incompatible with this PyTorch/driver; "
            "disabling cuDNN. Reinstall nvidia-cudnn-cu12==9.1.0.70 to restore it."
        )
        torch.backends.cudnn.enabled = False


def setup_distributed():
    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="gloo")
        configure_cudnn()
        return True, local_rank, torch.device("cuda", local_rank)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_cudnn()
    return False, 0, device


def is_main_process():
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def load_checkpoint(model, checkpoint_path):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = payload.get("model", payload) if isinstance(payload, dict) else payload
    if isinstance(state, dict) and any(k.startswith("module.") for k in state):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}

    # Full AIM-UNet checkpoint
    if isinstance(state, dict) and any(k.startswith("aim_unet.") for k in state):
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Loaded AIM-UNet weights from {checkpoint_path}")
        if missing:
            print("Missing keys:", missing[:20], ("..." if len(missing) > 20 else ""))
        if unexpected:
            print("Unexpected keys:", unexpected[:20], ("..." if len(unexpected) > 20 else ""))
        return

    # Backbone / ViM pretrained → partial load via load_from
    model.load_ckpt_path = checkpoint_path
    model.load_from()


class _ReturnBranchesWrapper(nn.Module):
    """DataParallel-safe wrapper so return_branches reaches the underlying model."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, return_branches=False):
        return self.model(x, return_branches=return_branches)

    def load_from(self):
        return self.model.load_from()

    @property
    def load_ckpt_path(self):
        return self.model.load_ckpt_path

    @load_ckpt_path.setter
    def load_ckpt_path(self, value):
        self.model.load_ckpt_path = value


def main(args):
    distributed, local_rank, device = setup_distributed()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device and not distributed:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable. Check the NVIDIA driver "
                "and install a PyTorch build compatible with it."
            )

    test_loader = None
    if args.pretrain:
        train_loader, val_loader, train_records, val_records = make_pretrain_loaders(
            args.busbra_root,
            args.uclm_root,
            args.uclm_labels_root,
            args.image_size,
            args.batch_size,
            args.num_workers,
            args.seed,
            distributed,
            args.val_ratio,
        )
        if is_main_process():
            for name, records in (("train", train_records), ("val", val_records)):
                print(
                    f"{name}: {len(records)} images "
                    f"{records.groupby(['source', 'label']).size().to_dict()}"
                )
    else:
        train_loader, val_loader, test_loader = make_loaders(
            args.data_root,
            args.image_size,
            args.batch_size,
            args.num_workers,
            args.seed,
            distributed,
            n_folds=args.n_folds,
            fold=args.fold,
            strong_aug=args.strong_aug,
            stratify_size=args.stratify_size,
        )
        if is_main_process():
            fold_msg = f" fold={args.fold}/{args.n_folds}" if args.n_folds > 1 else ""
            for name, loader in (("train", train_loader), ("val", val_loader), ("test", test_loader)):
                records = loader.dataset.records
                counts = records["label"].value_counts().to_dict()
                extra = ""
                if "size_bin" in records:
                    extra = f" size={records['size_bin'].value_counts().to_dict()}"
                print(f"{name}{fold_msg}: {len(loader.dataset)} images {counts}{extra}")

    aim_stages = tuple(int(x) for x in args.aim_stages.split(",") if x.strip() != "")
    model = AimUNetBUSI(
        load_ckpt_path=args.checkpoint,
        drop_path_rate=args.drop_path_rate,
        aim_stages=aim_stages,
        inception_type=args.inception_type,
        use_response_loop=args.response_loop,
    ).to(device)
    if is_main_process():
        print(
            f"AIM-UNet: stages={aim_stages} "
            f"inception={args.inception_type} "
            f"response_loop={args.response_loop} "
            f"lambda_div={args.lambda_div} "
            f"lambda_disagree={args.lambda_disagree} "
            f"lambda_vicreg={getattr(args, 'lambda_vicreg', 0.0)} "
            f"lambda_ortho={getattr(args, 'lambda_ortho', 0.0)} "
            f"lambda_route={getattr(args, 'lambda_route', 0.0)} "
            f"pretrain={args.pretrain}"
        )
    if args.checkpoint:
        load_checkpoint(model, args.checkpoint)

    loss_kwargs = dict(
        lambda_seg=args.lambda_seg,
        lambda_div=args.lambda_div,
        eps=args.div_eps,
        lambda_cos=args.lambda_cos,
        lambda_var=args.lambda_var,
        nu=args.nu,
        cos_hinge_tau=getattr(args, "cos_hinge_tau", None),
        lambda_iou=float(getattr(args, "lambda_iou", 0.0) or 0.0),
        lambda_aux=float(getattr(args, "lambda_aux", 0.0) or 0.0),
        lambda_disagree=float(getattr(args, "lambda_disagree", 0.0) or 0.0),
        lambda_vicreg=float(getattr(args, "lambda_vicreg", 0.0) or 0.0),
        vicreg_mu=float(getattr(args, "vicreg_mu", 1.0) or 1.0),
        vicreg_nu=float(getattr(args, "vicreg_nu", 0.04) or 0.04),
        lambda_ortho=float(getattr(args, "lambda_ortho", 0.0) or 0.0),
        lambda_lovasz=float(getattr(args, "lambda_lovasz", 0.0) or 0.0),
        aux_specialist=bool(getattr(args, "aux_specialist", False)),
        aux_rf=bool(getattr(args, "aux_rf", False)),
        aux_winner=bool(getattr(args, "aux_winner", False)),
        aux_top2=bool(getattr(args, "aux_top2", False)),
        lambda_fuse=float(getattr(args, "lambda_fuse", 0.0) or 0.0),
        fuse_margin=float(getattr(args, "fuse_margin", 0.02) or 0.02),
        lambda_route=float(getattr(args, "lambda_route", 0.0) or 0.0),
        route_tau=float(getattr(args, "route_tau", 0.2) or 0.2),
        lambda_scale=float(getattr(args, "lambda_scale", 0.0) or 0.0),
        scale_tau=float(getattr(args, "scale_tau", 0.25) or 0.25),
        lambda_sk_mix=float(getattr(args, "lambda_sk_mix", 0.0) or 0.0),
        lambda_win_iou=float(getattr(args, "lambda_win_iou", 0.0) or 0.0),
        lambda_fuse_consist=float(getattr(args, "lambda_fuse_consist", 0.0) or 0.0),
        lambda_alpha_consist=float(getattr(args, "lambda_alpha_consist", 0.0) or 0.0),
        alpha_consist_mode=str(getattr(args, "alpha_consist_mode", "consensus") or "consensus"),
        alpha_consist_beta=float(getattr(args, "alpha_consist_beta", 0.25) or 0.25),
        alpha_consist_easy_weight=bool(getattr(args, "alpha_consist_easy_weight", False)),
        alpha_consist_easy_r0=float(getattr(args, "alpha_consist_easy_r0", 0.08) or 0.08),
        alpha_consist_easy_beta=float(getattr(args, "alpha_consist_easy_beta", 4.0) or 4.0),
        boundary_disagree=bool(getattr(args, "boundary_disagree", False)),
        disagree_band=int(getattr(args, "disagree_band", 3) or 3),
        lambda_entropy=float(getattr(args, "lambda_entropy", 0.0) or 0.0),
        entropy_lo=float(getattr(args, "entropy_lo", 0.4) or 0.4),
        entropy_hi=float(getattr(args, "entropy_hi", 1.0) or 1.0),
        small_lesion_tversky_on=bool(getattr(args, "small_lesion_tversky", False)),
    )
    # Snapshot target DESL extras for warmup scaling (excl. BCE+Dice)
    _desl_keys = (
        "lambda_aux",
        "lambda_iou",
        "lambda_fuse",
        "lambda_fuse_consist",
        "lambda_alpha_consist",
        "lambda_route",
        "lambda_ortho",
        "lambda_disagree",
        "lambda_lovasz",
        "lambda_vicreg",
        "lambda_div",
        "lambda_scale",
        "lambda_sk_mix",
        "lambda_win_iou",
        "lambda_entropy",
    )
    _desl_targets = {k: float(loss_kwargs.get(k, 0.0) or 0.0) for k in _desl_keys}
    desl_warmup_ep = int(getattr(args, "desl_warmup_epochs", 0) or 0)

    lambda_div_target = float(args.lambda_div)
    warmup_ep = int(getattr(args, "lambda_div_warmup_epochs", 0) or 0)
    anneal_ep = int(getattr(args, "lambda_div_anneal_epochs", 0) or 0)
    stop_ep = int(getattr(args, "lambda_div_stop_epoch", 0) or 0)

    def current_lambda_div(epoch: int) -> float:
        """Warmup 0→target, hold, optional hard stop, then optional anneal→0."""
        if lambda_div_target <= 0:
            return 0.0
        if stop_ep > 0 and epoch > stop_ep:
            return 0.0
        if warmup_ep > 0 and epoch <= warmup_ep:
            ld = lambda_div_target * epoch / warmup_ep
        else:
            ld = lambda_div_target
        if anneal_ep > 0 and epoch > args.epochs - anneal_ep:
            k = epoch - (args.epochs - anneal_ep)  # 1..anneal_ep
            ld = ld * max(0.0, 1.0 - k / anneal_ep)
        return float(ld)

    def apply_desl_warmup(epoch: int) -> float:
        """Scale all AIM-DESL extras 0→1 over desl_warmup_epochs (BCE+Dice unchanged)."""
        if desl_warmup_ep <= 0:
            scale = 1.0
        else:
            scale = min(1.0, float(epoch) / float(desl_warmup_ep))
        for k, tgt in _desl_targets.items():
            if k == "lambda_div":
                # keep dedicated div schedule; still scale by desl warmup if both set
                loss_kwargs[k] = current_lambda_div(epoch) * (scale if desl_warmup_ep > 0 else 1.0)
            else:
                loss_kwargs[k] = tgt * scale
        return scale

    beta_max = float(getattr(args, "alpha_consist_beta", 0.25) or 0.25)
    beta_t0 = float(getattr(args, "alpha_consist_beta_t0", 0.0) or 0.0)
    beta_ramp = float(getattr(args, "alpha_consist_beta_ramp", 0.0) or 0.0)

    def current_alpha_consist_beta(epoch: int) -> float:
        """DC-SKC β schedule: fixed, or 0 until t0 then linear ramp to beta_max."""
        if beta_ramp <= 0:
            return beta_max
        # β(t)=β_max * clamp((t-t0)/ramp, 0, 1) — early epochs ≈ B6
        frac = (float(epoch) - beta_t0) / beta_ramp
        return float(beta_max * max(0.0, min(1.0, frac)))
    if args.eval_only:
        if test_loader is None:
            raise RuntimeError("--eval-only requires BUSI loaders, not --pretrain")
        threshold = 0.5
        if args.tune_threshold:
            val_probs, val_targets = collect_predictions(model, val_loader, device, tta=args.tta)
            threshold, val_tuned = tune_threshold(val_probs, val_targets)
            if is_main_process():
                print(f"Tuned threshold={threshold:.2f} (val_dice={val_tuned:.4f}, tta={args.tta})")
        test_metrics, test_rows = evaluate(
            model,
            test_loader,
            device,
            distributed,
            loss_kwargs,
            collect_per_image=True,
            tta=args.tta,
            threshold=threshold,
        )
        if is_main_process():
            print(f"Eval-only test: {format_metrics(test_metrics)}")
            stats = {key: summarize_scores([row[key] for row in test_rows]) for key in SCORE_KEYS}
            print(
                "Test per-image stats: "
                + " ".join(
                    f"{key}={stats[key]['mean']:.4f}±{stats[key]['sd']:.4f} "
                    f"CI95=[{stats[key]['ci95_low']:.4f},{stats[key]['ci95_high']:.4f}]"
                    for key in SCORE_KEYS
                )
            )
        if distributed:
            dist.destroy_process_group()
        return

    if getattr(args, "freeze_backbone", False):
        n_aim = freeze_non_aim(model)
        if is_main_process():
            print(f"Frozen non-AIM weights; trainable AIM tensors={n_aim}")

    if distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    elif device.type == "cuda" and torch.cuda.device_count() > 1 and not args.no_data_parallel:
        gpu_ids = list(range(torch.cuda.device_count()))
        model = nn.DataParallel(_ReturnBranchesWrapper(model), device_ids=gpu_ids)
        if is_main_process():
            print(f"Using DataParallel on GPUs {gpu_ids}")

    optimizer = build_optimizer(model, args.learning_rate, args.weight_decay, args.aim_lr_mult)
    if is_main_process() and args.aim_lr_mult != 1.0:
        print(f"Differential LR: backbone={args.learning_rate:.2e} AIM={args.learning_rate * args.aim_lr_mult:.2e}")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.min_learning_rate
    )
    output_dir = Path(args.output_dir)
    if is_main_process():
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "config.json").open("w") as handle:
            json.dump(vars(args), handle, indent=2)
    if distributed:
        dist.barrier()

    best_dice = -1.0
    best_score = -1.0
    best_epoch = 0
    best_val_metrics = None
    checkpoint_path = output_dir / "best.pth"
    last_path = output_dir / "last.pth"
    val_csv_path = output_dir / "val_metrics.csv"
    ckpt_metric = getattr(args, "checkpoint_metric", "dice")

    def save_weights(path, epoch, metrics):
        torch.save(
            {
                "epoch": epoch,
                "model": unwrap_model(model).state_dict(),
                "metrics": metrics,
            },
            path,
        )

    def selection_score(metrics: dict) -> float:
        if ckpt_metric == "dice_iou":
            return 0.5 * float(metrics["dice"]) + 0.5 * float(metrics["iou"])
        return float(metrics["dice"])

    for epoch in range(1, args.epochs + 1):
        if distributed:
            train_loader.sampler.set_epoch(epoch)
        # DESL: ramp AIM extras (and/or λ_div) so early epochs stay BCE+Dice-like
        desl_scale = apply_desl_warmup(epoch)
        cur_beta = current_alpha_consist_beta(epoch)
        loss_kwargs["alpha_consist_beta"] = cur_beta
        model.train()
        running_loss = 0.0
        for images, masks in train_loader:
            optimizer.zero_grad(set_to_none=True)
            images = images.to(device)
            masks = masks.to(device)
            predictions, branch_stack, aux_maps, gate_alphas = unpack_aim_out(
                model(images, return_branches=True)
            )
            loss = desl_loss(
                predictions,
                masks,
                branch_stack,
                aux_maps=aux_maps,
                gate_alphas=gate_alphas,
                **loss_kwargs,
            )
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            running_loss += loss.item()

        val_metrics = evaluate(
            model, val_loader, device, distributed, loss_kwargs, tta=False, threshold=0.5
        )
        scheduler.step()
        train_loss = running_loss / max(len(train_loader), 1)
        if is_main_process():
            print(
                f"Epoch {epoch:03d}/{args.epochs}: "
                f"train_loss={train_loss:.4f} {format_metrics(val_metrics, 'val_')} "
                f"lr={scheduler.get_last_lr()[0]:.2e} "
                f"lambda_div={loss_kwargs['lambda_div']:.4f} desl_scale={desl_scale:.3f} "
                f"dc_beta={cur_beta:.3f}"
            )
            append_metrics_csv(
                val_csv_path,
                {
                    "epoch": epoch,
                    "split": "val",
                    "train_loss": train_loss,
                    "lambda_div": loss_kwargs["lambda_div"],
                    **val_metrics,
                },
            )
            save_weights(last_path, epoch, val_metrics)
        score = selection_score(val_metrics)
        if is_main_process() and score > best_score:
            best_score = score
            best_dice = val_metrics["dice"]
            best_epoch = epoch
            best_val_metrics = dict(val_metrics)
            save_weights(checkpoint_path, epoch, best_val_metrics)
            print(
                f"Saved best checkpoint to {checkpoint_path} "
                f"(metric={ckpt_metric} score={best_score:.4f} dice={best_dice:.4f})"
            )
        if distributed:
            dist.barrier()

    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = payload.get("model", payload) if isinstance(payload, dict) else payload
    unwrap_model(model).load_state_dict(state)

    test_metrics = None
    test_stats = None
    if test_loader is not None:
        threshold = 0.5
        if args.tune_threshold:
            val_probs, val_targets = collect_predictions(model, val_loader, device, tta=args.tta)
            threshold, val_tuned = tune_threshold(val_probs, val_targets)
            if is_main_process():
                print(f"Tuned threshold={threshold:.2f} (val_dice={val_tuned:.4f}, tta={args.tta})")
        test_metrics, test_rows = evaluate(
            model,
            test_loader,
            device,
            distributed,
            loss_kwargs,
            collect_per_image=True,
            tta=args.tta,
            threshold=threshold,
        )
        if is_main_process():
            print(f"Test (best epoch {best_epoch:03d}): {format_metrics(test_metrics)}")
            test_stats = {key: summarize_scores([row[key] for row in test_rows]) for key in SCORE_KEYS}
            print(
                "Test per-image stats: "
                + " ".join(
                    f"{key}={test_stats[key]['mean']:.4f}±{test_stats[key]['sd']:.4f} "
                    f"CI95=[{test_stats[key]['ci95_low']:.4f},{test_stats[key]['ci95_high']:.4f}]"
                    for key in SCORE_KEYS
                )
            )
            append_metrics_csv(
                output_dir / "test_metrics.csv",
                {"epoch": best_epoch, "split": "test", "fold": args.fold, **test_metrics},
            )
            for row in test_rows:
                append_metrics_csv(
                    output_dir / "test_per_image.csv",
                    {"epoch": best_epoch, "split": "test", "fold": args.fold, **row},
                )
    elif is_main_process():
        print(
            f"Pretrain done. Best epoch {best_epoch:03d} val_dice={best_dice:.4f}. "
            f"Fine-tune BUSI with: python train_aim.py --checkpoint {checkpoint_path} "
            f"--learning-rate 1e-5 --output-dir runs/aim_busi"
        )

    if is_main_process():
        with (output_dir / "metrics.json").open("w") as handle:
            json.dump(
                {
                    "best_epoch": best_epoch,
                    "best_path": str(checkpoint_path),
                    "last_path": str(last_path),
                    "val": best_val_metrics,
                    "test": test_metrics,
                    "test_per_image_stats": test_stats,
                    "fold": args.fold,
                    "n_folds": args.n_folds,
                },
                handle,
                indent=2,
            )
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AIM-UNet (AIM + SKC) on BUSI")
    parser.add_argument(
        "--data-root",
        required=True,
        help="Path to Dataset_BUSI_with_GT (folders benign/ and malignant/)",
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_BACKBONE,
        help="ImageNet VMamba-Small backbone or AIM-UNet checkpoint",
    )
    parser.add_argument("--output-dir", default="runs/aim_busi")
    parser.add_argument("--device", default=None, type=str)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--drop-path-rate", type=float, default=0.2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-data-parallel", action="store_true")
    parser.add_argument("--pretrain", action="store_true", help="Pretrain AIM-UNet on BUSBRA + BUS-UCLM")
    parser.add_argument("--busbra-root", default=DEFAULT_BUSBRA)
    parser.add_argument("--uclm-root", default=DEFAULT_UCLM)
    parser.add_argument("--uclm-labels-root", default=DEFAULT_UCLM_LABELS)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--n-folds", type=int, default=0, help="Stratified k-fold on BUSI; 0 = 70/15/15")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--aim-stages", default="0,1,2")
    parser.add_argument(
        "--inception-type",
        default="adaptive",
        choices=("adaptive", "static"),
        help="adaptive=SK (Inception 2); static=Maxout (Inception 1)",
    )
    parser.add_argument("--response-loop", action="store_true", help="Optional SRL, not in the original paper")
    parser.add_argument("--no-response-loop", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--lambda-seg", type=float, default=0.5)
    parser.add_argument("--lambda-div", type=float, default=0.1)
    parser.add_argument(
        "--lambda-div-warmup-epochs",
        type=int,
        default=0,
        help="Linearly ramp lambda_div from 0→target over this many epochs (0=off)",
    )
    parser.add_argument(
        "--lambda-div-anneal-epochs",
        type=int,
        default=0,
        help="Linearly anneal lambda_div→0 over the last N epochs (0=off)",
    )
    parser.add_argument(
        "--lambda-div-stop-epoch",
        type=int,
        default=0,
        help="Hard-set lambda_div=0 after this epoch (0=off). Use for a short diversity pulse.",
    )
    parser.add_argument(
        "--cos-hinge-tau",
        type=float,
        default=None,
        help="If set, L_cos = relu(mean_cos - tau). tau=0 only penalizes collapsed (positively aligned) branches.",
    )
    parser.add_argument(
        "--lambda-iou",
        type=float,
        default=0.0,
        help="Weight of soft-IoU loss added to BCE+Dice (0=off)",
    )
    parser.add_argument(
        "--lambda-aux",
        type=float,
        default=0.0,
        help="Weight of AIM-branch auxiliary Dice / deep supervision (0=off)",
    )
    parser.add_argument(
        "--lambda-disagree",
        type=float,
        default=0.0,
        help="DESL-v4: reweight BCE by AIM-branch disagreement (0=off)",
    )
    parser.add_argument(
        "--lambda-vicreg",
        type=float,
        default=0.0,
        help="Weight of VICReg V+C on AIM branch embeddings (0=off)",
    )
    parser.add_argument("--vicreg-mu", type=float, default=1.0, help="VICReg variance coefficient")
    parser.add_argument("--vicreg-nu", type=float, default=0.04, help="VICReg covariance coefficient")
    parser.add_argument(
        "--lambda-ortho",
        type=float,
        default=0.0,
        help="Weight of ||F^T F - I||_F^2 on AIM branch embeddings (0=off)",
    )
    parser.add_argument(
        "--lambda-lovasz",
        type=float,
        default=0.0,
        help="Weight of binary Lovász-hinge (Berman CVPR 2018), 0=off",
    )
    parser.add_argument(
        "--aux-specialist",
        action="store_true",
        help="AIM 3x3/5x5/7x7 get Tversky (recall/Dice/precision) instead of shared Aux Dice",
    )
    parser.add_argument(
        "--aux-rf",
        action="store_true",
        help="Weight Aux Dice by lesion scale vs AIM kernel RF (3x3 small / 7x7 large)",
    )
    parser.add_argument(
        "--aux-winner",
        action="store_true",
        help="Deep-supervise only the stop-grad best AIM branch per module (reduces branch fight)",
    )
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Train AIM modules only (freeze encoder/decoder non-AIM weights)",
    )
    parser.add_argument(
        "--desl-warmup-epochs",
        type=int,
        default=0,
        help="Linearly ramp AIM-DESL extras (aux/iou/fuse/route/...) from 0→full over N epochs",
    )
    parser.add_argument(
        "--lambda-fuse",
        type=float,
        default=0.0,
        help="AIM-only: SK fuse must beat each branch Dice (0=off)",
    )
    parser.add_argument(
        "--lambda-fuse-consist",
        type=float,
        default=0.0,
        help="B7: Dice consistency fused probs ↔ stop-grad winner aux (0=off)",
    )
    parser.add_argument(
        "--lambda-alpha-consist",
        type=float,
        default=0.0,
        help="B6 family: cross-stage SK α scale-identity consistency (0=off)",
    )
    parser.add_argument(
        "--alpha-consist-mode",
        default="consensus",
        choices=("consensus", "pairwise", "per_channel", "top_down", "deep_consensus"),
        help="SK consistency: consensus(B6) / top_down(TD) / deep_consensus(DC-SKC) / pairwise / per_channel",
    )
    parser.add_argument(
        "--alpha-consist-beta",
        type=float,
        default=0.25,
        help="DC-SKC only: deep bias β in π=(1-β)μ+β·α_deep (0=B6, 1=TD teacher)",
    )
    parser.add_argument(
        "--alpha-consist-beta-t0",
        type=float,
        default=0.0,
        help="DC-SKC curriculum: keep β=0 until epoch t0, then ramp (0=fixed β)",
    )
    parser.add_argument(
        "--alpha-consist-beta-ramp",
        type=float,
        default=0.0,
        help="DC-SKC curriculum: epochs to ramp β 0→beta after t0 (0=fixed β)",
    )
    parser.add_argument(
        "--alpha-consist-easy-weight",
        action="store_true",
        help="Weight B6 KL up on large/easy lesions (w(r)↑); opposite of D1",
    )
    parser.add_argument("--alpha-consist-easy-r0", type=float, default=0.08)
    parser.add_argument("--alpha-consist-easy-beta", type=float, default=4.0)
    parser.add_argument(
        "--fuse-margin",
        type=float,
        default=0.02,
        help="Margin m in ReLU(L_fuse - L_branch + m)",
    )
    parser.add_argument(
        "--lambda-route",
        type=float,
        default=0.0,
        help="CRF: CE weight aligning SK gate α to stop-grad aux Dice (0=off)",
    )
    parser.add_argument(
        "--route-tau",
        type=float,
        default=0.2,
        help="CRF softmax temperature on branch competence",
    )
    parser.add_argument(
        "--lambda-scale",
        type=float,
        default=0.0,
        help="B1: CE aligning SK α to lesion-area teacher (0=off)",
    )
    parser.add_argument(
        "--scale-tau",
        type=float,
        default=0.25,
        help="Softmax temperature for lesion-scale SK teacher",
    )
    parser.add_argument(
        "--lambda-sk-mix",
        type=float,
        default=0.0,
        help="B2: Dice on SK-weighted aux mixture (0=off)",
    )
    parser.add_argument(
        "--lambda-win-iou",
        type=float,
        default=0.0,
        help="B4: soft-IoU on stop-grad winner aux branch (0=off)",
    )
    parser.add_argument(
        "--boundary-disagree",
        action="store_true",
        help="B3: restrict disagree reweight to GT boundary band",
    )
    parser.add_argument(
        "--disagree-band",
        type=int,
        default=3,
        help="Boundary band half-width (pixels) for --boundary-disagree",
    )
    parser.add_argument(
        "--lambda-entropy",
        type=float,
        default=0.0,
        help="B5: two-sided SK entropy hinge weight (0=off)",
    )
    parser.add_argument("--entropy-lo", type=float, default=0.4)
    parser.add_argument("--entropy-hi", type=float, default=1.0)
    parser.add_argument(
        "--aux-top2",
        action="store_true",
        help="B8: deep-supervise top-2 Dice branches per AIM module",
    )
    parser.add_argument(
        "--small-lesion-tversky",
        action="store_true",
        help="B9: fused-head Tversky on small lesions else Dice",
    )
    parser.add_argument("--lambda-cos", type=float, default=0.1)
    parser.add_argument("--lambda-var", type=float, default=0.05)
    parser.add_argument("--nu", type=float, default=0.5)
    parser.add_argument("--div-eps", type=float, default=1e-6)
    parser.add_argument("--aim-lr-mult", type=float, default=1.0, help="LR multiplier for AIM modules")
    parser.add_argument("--strong-aug", action="store_true", help="Speckle/gamma/CLAHE on BUSI train")
    parser.add_argument("--tta", action="store_true", help="Flip TTA at test time")
    parser.add_argument("--tune-threshold", action="store_true", help="Pick threshold on val, apply on test")
    parser.add_argument(
        "--checkpoint-metric",
        default="dice",
        choices=("dice", "dice_iou"),
        help="Val metric for best.pth: dice or 0.5*(dice+iou)",
    )
    parser.add_argument("--eval-only", action="store_true", help="Evaluate a checkpoint without training")
    parser.add_argument(
        "--stratify-size",
        action="store_true",
        help="Stratify BUSI splits by label + tumor size (S/M/L from mask area ratio)",
    )
    parsed = parser.parse_args()
    if parsed.no_response_loop:
        parsed.response_loop = False
    main(parsed)
