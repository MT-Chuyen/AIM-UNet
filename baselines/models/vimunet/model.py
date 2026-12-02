"""Vision-Mamba U-Net baseline (separate from AIMUNet)."""

from __future__ import annotations

import os

from .vim_backbone import VMUNetBUSI


def build_vimunet(args=None):
    ckpt = None
    if args is not None:
        ckpt = getattr(args, "vim_backbone", None)
    ckpt = ckpt or os.environ.get("VIM_BACKBONE") or None
    model = VMUNetBUSI(input_channels=3, num_classes=1, load_ckpt_path=ckpt)
    if ckpt:
        model.load_from()
    return model
