"""Shared CLI args for per-model train scripts."""

from __future__ import annotations

import argparse
import os

from .trainer import run_model


def add_train_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    p.add_argument("--data-root", required=True)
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
    p.add_argument("--gpu", default=None)
    p.add_argument("--strong-aug", action="store_true", default=True)
    p.add_argument("--no-strong-aug", action="store_false", dest="strong_aug")
    p.add_argument("--tta", action="store_true", default=True)
    p.add_argument("--no-tta", action="store_false", dest="tta")
    p.add_argument("--tune-threshold", action="store_true", default=True)
    p.add_argument("--no-tune-threshold", action="store_false", dest="tune_threshold")
    p.add_argument("--force", action="store_true")
    return p


def run(model_name: str, args: argparse.Namespace, build_model):
    if getattr(args, "gpu", None) is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    args.model = model_name
    args.build_model = build_model
    return run_model(args)
