"""SwinUNETR-2D (MONAI)."""

from __future__ import annotations


def build_swinunet(args=None):
    from monai.networks.nets import SwinUNETR

    image_size = int(getattr(args, "image_size", 256) if args is not None else 256)
    return SwinUNETR(
        img_size=(image_size, image_size),
        in_channels=3,
        out_channels=1,
        feature_size=24,
        spatial_dims=2,
    )
