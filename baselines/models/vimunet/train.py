#!/usr/bin/env python3
"""Train ViM-UNet baseline only."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.cli import add_train_args, run
from models.vimunet.model import build_vimunet


def main():
    p = argparse.ArgumentParser(description="Train ViM-UNet baseline")
    add_train_args(p)
    p.add_argument(
        "--vim-backbone",
        default=None,
        help="ImageNet backbone .pth (or env VIM_BACKBONE). "
        "Can use ../weights/aimunet_imagenet_backbone.pth from Releases.",
    )
    args = p.parse_args()
    run("vimunet", args, build_vimunet)


if __name__ == "__main__":
    main()
