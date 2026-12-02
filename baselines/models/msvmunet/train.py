#!/usr/bin/env python3
"""Train MSVM-UNet baseline only."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.cli import add_train_args, run
from models.msvmunet.model import build_msvmunet


def main():
    p = argparse.ArgumentParser(description="Train MSVM-UNet baseline")
    add_train_args(p)
    p.add_argument("--msvm-root", default=None, help="Path to cloned MSVM-UNet (or env MSVM_UNET_ROOT)")
    args = p.parse_args()
    run("msvmunet", args, build_msvmunet)


if __name__ == "__main__":
    main()
