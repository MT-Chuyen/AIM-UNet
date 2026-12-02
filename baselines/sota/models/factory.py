"""Model registry for paper SOTA baselines.

Easy (pip-only):
  - unet       : SMP U-Net ResNet-34 (ImageNet)
  - transunet  : compact R50+Transformer (timm ImageNet)
  - swinunet   : MONAI SwinUNETR-2D

Optional / heavier:
  - vimunet    : Vision-Mamba U-Net (needs mamba-ssm + ImageNet backbone .pth)
  - msvmunet   : MSVM-UNet (needs cloned MSVM-UNet repo + env MSVM_UNET_ROOT)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

AVAILABLE_MODELS = ("unet", "transunet", "swinunet", "vimunet", "msvmunet")


def build_model(
    name: str,
    image_size: int = 256,
    vim_backbone: Optional[str] = None,
    msvm_root: Optional[str] = None,
):
    name = name.lower().strip()
    if name == "unet":
        import segmentation_models_pytorch as smp

        return smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=3,
            classes=1,
        )

    if name == "transunet":
        from .transunet import TransUNetR50

        return TransUNetR50(img_size=image_size, num_classes=1)

    if name == "swinunet":
        from monai.networks.nets import SwinUNETR

        return SwinUNETR(
            img_size=(image_size, image_size),
            in_channels=3,
            out_channels=1,
            feature_size=24,
            spatial_dims=2,
        )

    if name == "vimunet":
        from .vim_backbone import VMUNetBUSI

        ckpt = vim_backbone or os.environ.get("VIM_BACKBONE", "")
        model = VMUNetBUSI(input_channels=3, num_classes=1, load_ckpt_path=ckpt or None)
        if ckpt:
            model.load_from()
        return model

    if name == "msvmunet":
        root = Path(msvm_root or os.environ.get("MSVM_UNET_ROOT", "")).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(
                "msvmunet requires the official MSVM-UNet codebase.\n"
                "  1) git clone https://github.com/nifwlbb123/MSVM-UNet  (or your fork)\n"
                "  2) export MSVM_UNET_ROOT=/path/to/MSVM-UNet\n"
                "  3) place ImageNet VMamba-Tiny weights as expected by that repo\n"
                f"Got MSVM_UNET_ROOT={root!s}"
            )
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        # Avoid colliding with local packages named `model`
        for key in list(sys.modules):
            if key == "model" or key.startswith("model."):
                sys.modules.pop(key, None)
        cwd = os.getcwd()
        os.chdir(root)
        try:
            from model.msvm_unet.vmamba import csms6s as cs
            from model.msvm_unet.vmamba import csm_triton as ct
            import model.msvm_unet.vmamba.vmamba as vm

            for n in ("CrossScanTriton", "CrossScanTritonF", "CrossScanTriton1b1", "CrossScanTriton1b1F"):
                cls = getattr(ct, n)
                cls.forward = staticmethod(cs.CrossScan.forward)
                cls.backward = staticmethod(cs.CrossScan.backward)
            for n in ("CrossMergeTriton", "CrossMergeTritonF"):
                cls = getattr(ct, n)
                cls.forward = staticmethod(cs.CrossMerge.forward)
                cls.backward = staticmethod(cs.CrossMerge.backward)
            vm.SelectiveScanOflex = cs.SelectiveScanMamba
            vm.SelectiveScanCore = cs.SelectiveScanMamba
            from model import build_model as msvm_build

            return msvm_build(
                "msvm_unet",
                in_channels=3,
                num_classes=1,
                encoder=("tiny", {"pretrained": True}),
            )
        finally:
            os.chdir(cwd)

    raise ValueError(f"Unknown model {name!r}. Choose from {AVAILABLE_MODELS}")
