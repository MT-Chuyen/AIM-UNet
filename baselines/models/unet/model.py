"""U-Net (ResNet-34 ImageNet) via segmentation_models_pytorch."""

from __future__ import annotations


def build_unet(args=None):
    import segmentation_models_pytorch as smp

    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    )
