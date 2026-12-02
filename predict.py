#!/usr/bin/env python3
"""Inference for AIM-UNet (breast ultrasound lesion segmentation).

Example:
  python predict.py --checkpoint weights/aim_unet_busi_skc_fold0.pth \\
      --image examples/busi_sample.png --out outputs/pred_mask.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2

from aimunet.aim_unet import AimUNetBUSI
from aimunet.dataloader import IMAGENET_MEAN, IMAGENET_STD
from train import load_checkpoint


def build_model(checkpoint: Path, device: torch.device) -> AimUNetBUSI:
    model = AimUNetBUSI(
        aim_stages=(0, 1, 2),
        inception_type="adaptive",
        use_response_loop=False,
        use_skip_attention=False,
    )
    load_checkpoint(model, str(checkpoint))
    model.to(device)
    model.eval()
    return model


def preprocess(image_bgr: np.ndarray, image_size: int) -> torch.Tensor:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    transform = A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
    tensor = transform(image=image_rgb)["image"].unsqueeze(0)
    return tensor


@torch.no_grad()
def predict_mask(
    model: AimUNetBUSI,
    image_bgr: np.ndarray,
    device: torch.device,
    image_size: int = 256,
    threshold: float = 0.5,
    tta: bool = True,
) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    x = preprocess(image_bgr, image_size).to(device)
    prob = model(x)
    if tta:
        # horizontal flip TTA (matches training eval protocol)
        x_flip = torch.flip(x, dims=[-1])
        prob = 0.5 * (prob + torch.flip(model(x_flip), dims=[-1]))
    prob = prob.squeeze().float().cpu().numpy()
    mask = (prob >= float(threshold)).astype(np.uint8) * 255
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask


def main():
    parser = argparse.ArgumentParser(description="AIM-UNet lesion segmentation inference")
    parser.add_argument("--checkpoint", type=Path, required=True, help="BUSI SKC fold checkpoint (.pth)")
    parser.add_argument("--image", type=Path, required=True, help="Input ultrasound image")
    parser.add_argument("--out", type=Path, default=Path("outputs/pred_mask.png"))
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")

    model = build_model(args.checkpoint, device)
    mask = predict_mask(
        model,
        image,
        device,
        image_size=args.image_size,
        threshold=args.threshold,
        tta=not args.no_tta,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), mask)
    print(f"Wrote mask → {args.out}  (device={device}, tta={not args.no_tta})")


if __name__ == "__main__":
    main()
