#!/usr/bin/env python3
"""Inference for a chosen baseline model (imports that model's package only)."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2

from common.dataset import IMAGENET_MEAN, IMAGENET_STD
from common.metrics import to_prob

BUILDERS = {
    "unet": "models.unet.model:build_unet",
    "transunet": "models.transunet.model:build_transunet",
    "swinunet": "models.swinunet.model:build_swinunet",
    "vimunet": "models.vimunet.model:build_vimunet",
    "msvmunet": "models.msvmunet.model:build_msvmunet",
}


def load_builder(name: str):
    path = BUILDERS[name]
    mod_name, fn_name = path.split(":")
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(BUILDERS))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("outputs/pred_mask.png"))
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", default=None)
    p.add_argument("--vim-backbone", default=None)
    p.add_argument("--msvm-root", default=None)
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    build = load_builder(args.model)
    model = build(args)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state, strict=False)
    model.to(device).eval()

    bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(args.image)
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tfm = A.Compose(
        [A.Resize(args.image_size, args.image_size), A.Normalize(IMAGENET_MEAN, IMAGENET_STD), ToTensorV2()]
    )
    x = tfm(image=rgb)["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        prob = to_prob(model(x)).squeeze().cpu().numpy()
    mask = (prob >= args.threshold).astype(np.uint8) * 255
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), mask)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
