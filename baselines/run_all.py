#!/usr/bin/env python3
"""Run each SOTA model train script sequentially (separate code paths).

Example:
  python run_all.py --data-root /path/to/data --models unet,transunet,swinunet
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

AVAILABLE = ("unet", "transunet", "swinunet", "vimunet", "msvmunet")
ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--models", default="unet,transunet,swinunet")
    p.add_argument("--output-dir", default="runs/sota")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--gpu", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--vim-backbone", default=None)
    p.add_argument("--msvm-root", default=None)
    args, unknown = p.parse_known_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    leaderboard = {}

    for model in models:
        if model not in AVAILABLE:
            raise SystemExit(f"Unknown model {model}. Choose from {AVAILABLE}")
        script = ROOT / "models" / model / "train.py"
        cmd = [
            sys.executable,
            str(script),
            "--data-root",
            args.data_root,
            "--output-dir",
            str(out_root),
            "--epochs",
            str(args.epochs),
            "--n-folds",
            str(args.n_folds),
            "--batch-size",
            str(args.batch_size),
            "--image-size",
            str(args.image_size),
        ]
        if args.gpu is not None:
            cmd += ["--gpu", str(args.gpu)]
        if args.force:
            cmd.append("--force")
        if model == "vimunet" and args.vim_backbone:
            cmd += ["--vim-backbone", args.vim_backbone]
        if model == "msvmunet" and args.msvm_root:
            cmd += ["--msvm-root", args.msvm_root]
        cmd += unknown

        print(f"\n########## {model} ##########\n$ {' '.join(cmd)}", flush=True)
        try:
            subprocess.check_call(cmd, cwd=str(ROOT))
            summary_path = out_root / model / "summary.json"
            if summary_path.exists():
                summary = json.loads(summary_path.read_text())
                leaderboard[model] = summary.get("mean_sd", summary)
            else:
                leaderboard[model] = {"error": "no summary.json"}
        except subprocess.CalledProcessError as exc:
            leaderboard[model] = {"error": f"exit {exc.returncode}"}

        (out_root / "leaderboard.json").write_text(json.dumps(leaderboard, indent=2))

    print("\n========== LEADERBOARD ==========", flush=True)
    for model, stats in leaderboard.items():
        if "error" in stats:
            print(f"{model}: FAILED — {stats['error']}", flush=True)
        else:
            d, i = stats["dice"], stats["iou"]
            print(
                f"{model}: Dice {d['mean']:.4f}±{d['sd']:.4f} | IoU {i['mean']:.4f}±{i['sd']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
