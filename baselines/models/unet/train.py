#!/usr/bin/env python3
"""Train U-Net baseline only."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# allow `python models/unet/train.py` from baselines/
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.cli import add_train_args, run
from models.unet.model import build_unet


def main():
    p = argparse.ArgumentParser(description="Train U-Net (ResNet-34) baseline")
    add_train_args(p)
    args = p.parse_args()
    run("unet", args, build_unet)


if __name__ == "__main__":
    main()
