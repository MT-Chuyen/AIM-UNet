"""Compact TransUNet (R50 + Transformer bottleneck + CUP), ImageNet ResNet50."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
import timm


class TransUNetR50(nn.Module):
    def __init__(
        self,
        img_size: int = 256,
        embed_dim: int = 768,
        depth: int = 8,
        num_heads: int = 12,
        num_classes: int = 1,
    ):
        super().__init__()
        try:
            self.backbone = timm.create_model(
                "resnet50",
                pretrained=True,
                features_only=True,
                out_indices=(1, 2, 3, 4),
            )
        except Exception as exc:
            print(f"[transunet] ImageNet preload failed ({exc}); using random init")
            self.backbone = timm.create_model(
                "resnet50",
                pretrained=False,
                features_only=True,
                out_indices=(1, 2, 3, 4),
            )
        chs = self.backbone.feature_info.channels()  # 256, 512, 1024, 2048
        self.proj = nn.Conv2d(chs[-1], embed_dim, 1)
        enc = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=depth)
        ntok = (img_size // 32) ** 2
        self.pos = nn.Parameter(torch.zeros(1, ntok, embed_dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

        def up(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.up4 = up(embed_dim + chs[2], 512)
        self.up3 = up(512 + chs[1], 256)
        self.up2 = up(256 + chs[0], 128)
        self.up1 = up(128, 64)
        self.head = nn.Conv2d(64, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1, f2, f3, f4 = self.backbone(x)
        b, _, h, w = f4.shape
        tok = self.proj(f4).flatten(2).transpose(1, 2)
        tok = self.transformer(tok + self.pos[:, : tok.size(1)])
        z = tok.transpose(1, 2).reshape(b, -1, h, w)
        z = F.interpolate(z, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        z = self.up4(torch.cat([z, f3], 1))
        z = F.interpolate(z, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        z = self.up3(torch.cat([z, f2], 1))
        z = F.interpolate(z, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        z = self.up2(torch.cat([z, f1], 1))
        z = F.interpolate(z, size=x.shape[-2:], mode="bilinear", align_corners=False)
        z = self.up1(z)
        return self.head(z)


def build_transunet(args=None):
    image_size = int(getattr(args, "image_size", 256) if args is not None else 256)
    return TransUNetR50(img_size=image_size, num_classes=1)
