#!/usr/bin/env python3
"""Train TransUNet baseline only."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.cli import add_train_args, run
from models.transunet.model import build_transunet


def main():
    p = argparse.ArgumentParser(description="Train TransUNet baseline")
    add_train_args(p)
    args = p.parse_args()
    run("transunet", args, build_transunet)


if __name__ == "__main__":
    main()
