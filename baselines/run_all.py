#!/usr/bin/env python3
"""Train SOTA baselines sequentially on the same dataset.

Example:
  python run_all.py --data-root /path/to/data \\
      --models unet,transunet,swinunet \\
      --output-dir runs/sota_mydata
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from sota.models import AVAILABLE_MODELS
from sota.trainer import run_model


def parse_args():
    p = argparse.ArgumentParser(description="Run multiple SOTA baselines in sequence")
    p.add_argument("--data-root", required=True)
    p.add_argument(
        "--models",
        default="unet,transunet,swinunet",
        help=f"Comma-separated subset of {AVAILABLE_MODELS}",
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
    p.add_argument("--gpu", default=None)
    p.add_argument("--strong-aug", action="store_true", default=True)
    p.add_argument("--no-strong-aug", action="store_false", dest="strong_aug")
    p.add_argument("--tta", action="store_true", default=True)
    p.add_argument("--no-tta", action="store_false", dest="tta")
    p.add_argument("--tune-threshold", action="store_true", default=True)
    p.add_argument("--no-tune-threshold", action="store_false", dest="tune_threshold")
    p.add_argument("--force", action="store_true")
    p.add_argument("--vim-backbone", default=None)
    p.add_argument("--msvm-root", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in AVAILABLE_MODELS:
            raise SystemExit(f"Unknown model {m!r}. Choose from {AVAILABLE_MODELS}")

    leaderboard = {}
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    for model in models:
        print(f"\n########## START {model} ##########", flush=True)
        args.model = model
        try:
            summary = run_model(args)
            leaderboard[model] = summary["mean_sd"]
        except Exception as exc:  # keep sequence going
            print(f"[ERROR] {model} failed: {exc}", flush=True)
            leaderboard[model] = {"error": str(exc)}

        with (out_root / "leaderboard.json").open("w") as f:
            json.dump(leaderboard, f, indent=2)

    print("\n========== LEADERBOARD ==========", flush=True)
    for model, stats in leaderboard.items():
        if "error" in stats:
            print(f"{model}: FAILED — {stats['error']}", flush=True)
            continue
        d, i = stats["dice"], stats["iou"]
        print(
            f"{model}: Dice {d['mean']:.4f}±{d['sd']:.4f} | IoU {i['mean']:.4f}±{i['sd']:.4f}",
            flush=True,
        )
    print(f"Wrote {out_root / 'leaderboard.json'}", flush=True)


if __name__ == "__main__":
    main()
