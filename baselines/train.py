#!/usr/bin/env python3
"""Train one SOTA baseline on a custom image/mask dataset (k-fold)."""

from __future__ import annotations

import argparse
import os

from sota.models import AVAILABLE_MODELS
from sota.trainer import run_model


def parse_args():
    p = argparse.ArgumentParser(description="Train a SOTA segmentation baseline")
    p.add_argument("--model", required=True, choices=AVAILABLE_MODELS)
    p.add_argument(
        "--data-root",
        required=True,
        help="Dataset root: images/+masks/ OR BUSI benign/malignant layout",
    )
    p.add_argument("--output-dir", default="runs/sota")
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--min-learning-rate", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--device", default=None)
    p.add_argument("--gpu", default=None, help="Sets CUDA_VISIBLE_DEVICES")
    p.add_argument("--strong-aug", action="store_true", default=True)
    p.add_argument("--no-strong-aug", action="store_false", dest="strong_aug")
    p.add_argument("--tta", action="store_true", default=True)
    p.add_argument("--no-tta", action="store_false", dest="tta")
    p.add_argument("--tune-threshold", action="store_true", default=True)
    p.add_argument("--no-tune-threshold", action="store_false", dest="tune_threshold")
    p.add_argument("--force", action="store_true", help="Retrain even if metrics.json exists")
    p.add_argument(
        "--vim-backbone",
        default=None,
        help="ImageNet init .pth for vimunet (or env VIM_BACKBONE)",
    )
    p.add_argument(
        "--msvm-root",
        default=None,
        help="Path to cloned MSVM-UNet repo (or env MSVM_UNET_ROOT)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    run_model(args)


if __name__ == "__main__":
    main()
