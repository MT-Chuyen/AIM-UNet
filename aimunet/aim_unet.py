"""
AIM-UNet: Adaptive Inception Vision Mamba U-Net with Selective Kernel gating.

Same encoder-decoder as VM-UNet in model.py. The only change is an AIM block
inserted after the VSS blocks and before PatchMerging at each downsample:

    skip = x                      # identical to VM-UNet
    x    = VSS_blocks(x)          # pretrained VSS path
    x    = x + AIM(x)             # multi-scale, zero-init residual
    x    = PatchMerging(x)        # pretrained downsample

Skip fusion stays plain addition by default.
Optional SAB/CAB on skip connections when use_skip_attention=True.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from timm.models.layers import trunc_normal_

from .model import (
    Final_PatchExpand2D,
    PatchEmbed2D,
    PatchExpand2D,
    PatchMerging2D,
    VSSLayer,
    VSSLayer_up,
)


class ChannelAttentionBlock(nn.Module):
    """CAB: SE-style channel recalibration on skip features (B, H, W, C)."""

    def __init__(self, dim: int, reduction: int = 16):
        super().__init__()
        hidden = max(dim // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(dim, hidden, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, dim, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=(1, 2)))
        return x * w[:, None, None, :]


class SpatialAttentionBlock(nn.Module):
    """SAB: CBAM-style spatial gate on skip features (B, H, W, C)."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_bchw = x.permute(0, 3, 1, 2).contiguous()
        avg = x_bchw.mean(dim=1, keepdim=True)
        mx = x_bchw.max(dim=1, keepdim=True).values
        att = self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return (x_bchw * att).permute(0, 2, 3, 1).contiguous()


class SkipAttention(nn.Module):
    """CAB → SAB refine skip before decoder fusion."""

    def __init__(self, dim: int, reduction: int = 16):
        super().__init__()
        self.cab = ChannelAttentionBlock(dim, reduction=reduction)
        self.sab = SpatialAttentionBlock()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sab(self.cab(x))


class AsymmetricConv(nn.Module):
    """Factorized (1 x n) + (n x 1) branch used by AIM."""

    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(1, kernel_size), padding=(0, pad), bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=(kernel_size, 1), padding=(pad, 0), bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class SelectiveKernelGate(nn.Module):
    """
    Per-channel Selective Kernel fusion (Table 4 in the paper).

    Descriptor is GAP over the sum of branches, then a bottleneck produces
    M channel-wise weights and softmax is taken over the branch axis.
    """

    def __init__(self, channels: int, num_branches: int = 3, reduction: int = 16):
        super().__init__()
        self.num_branches = num_branches
        hidden = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, channels * num_branches, bias=False),
        )

    def forward(self, branches: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        stacked = torch.stack(branches, dim=1)
        descriptor = stacked.sum(dim=1).mean(dim=(-2, -1))
        logits = self.fc(descriptor).view(descriptor.size(0), self.num_branches, stacked.size(2))
        alpha = torch.softmax(logits, dim=1)
        fused = (stacked * alpha.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
        return fused, alpha


class StaticInceptionModule(nn.Module):
    """
    Inception 1 (paper Table 3): multi-scale asymmetric branches, static fusion
    via channel-wise Maxout over branches (no SK gate).
    """

    def __init__(
        self,
        dim: int,
        kernels: Sequence[int] = (3, 5, 7),
        div_embed_dim: int = 64,
    ):
        super().__init__()
        self.branches = nn.ModuleList([AsymmetricConv(dim, k) for k in kernels])
        self.proj = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )
        nn.init.zeros_(self.proj[1].weight)
        nn.init.zeros_(self.proj[1].bias)
        self.act = nn.SiLU(inplace=True)
        self.div_proj = nn.Linear(dim, div_embed_dim, bias=False)
        self.aux_head = nn.Conv2d(dim, 1, kernel_size=1)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor], Optional[torch.Tensor]]:
        residual = x
        x_bchw = x.permute(0, 3, 1, 2).contiguous()
        branch_maps = [branch(x_bchw) for branch in self.branches]
        # Maxout over branch axis after implicit concat along a virtual branch dim.
        fused = torch.stack(branch_maps, dim=1).max(dim=1).values
        out = self.act(self.proj(fused)).permute(0, 2, 3, 1).contiguous() + residual
        branch_feats = [self.div_proj(feat.mean(dim=(-2, -1))) for feat in branch_maps]
        aux_maps = [self.aux_head(feat) for feat in branch_maps]
        return out, branch_feats, aux_maps, None


class AdaptiveInceptionModule(nn.Module):
    """
    Inception 2 / AIM (paper Table 3–4): Adaptive Inception with SK gating.

    Input/output stay in VM-UNet token layout (B, H, W, C). The 1x1 projection
    BatchNorm is zero-initialized so AIM is an identity at step 0 and the
    pretrained VSS + PatchMerging path is unchanged until the gate learns.
    """

    def __init__(
        self,
        dim: int,
        kernels: Sequence[int] = (3, 5, 7),
        reduction: int = 16,
        div_embed_dim: int = 64,
    ):
        super().__init__()
        self.branches = nn.ModuleList([AsymmetricConv(dim, k) for k in kernels])
        self.sk = SelectiveKernelGate(dim, num_branches=len(kernels), reduction=reduction)
        self.proj = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )
        nn.init.zeros_(self.proj[1].weight)
        nn.init.zeros_(self.proj[1].bias)
        self.act = nn.SiLU(inplace=True)
        self.div_proj = nn.Linear(dim, div_embed_dim, bias=False)
        self.aux_head = nn.Conv2d(dim, 1, kernel_size=1)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor], torch.Tensor]:
        residual = x
        x_bchw = x.permute(0, 3, 1, 2).contiguous()
        branch_maps = [branch(x_bchw) for branch in self.branches]
        fused, alpha = self.sk(branch_maps)
        out = self.act(self.proj(fused)).permute(0, 2, 3, 1).contiguous() + residual
        branch_feats = [self.div_proj(feat.mean(dim=(-2, -1))) for feat in branch_maps]
        aux_maps = [self.aux_head(feat) for feat in branch_maps]
        return out, branch_feats, aux_maps, alpha


class AimVSSM(nn.Module):
    """VM-UNet VSSM with AIM attached at downsample stages."""

    def __init__(
        self,
        patch_size: int = 4,
        in_chans: int = 3,
        num_classes: int = 1,
        depths: Sequence[int] = (2, 2, 9, 2),
        depths_decoder: Sequence[int] = (2, 9, 2, 2),
        dims: Sequence[int] = (96, 192, 384, 768),
        dims_decoder: Optional[Sequence[int]] = None,
        d_state: int = 16,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        aim_stages: Sequence[int] = (0, 1, 2),
        aim_kernels: Sequence[int] = (3, 5, 7),
        div_embed_dim: int = 64,
        inception_type: str = "adaptive",  # "adaptive" (SK) | "static" (Maxout)
        use_response_loop: bool = False,
        use_skip_attention: bool = False,
        norm_layer=nn.LayerNorm,
        patch_norm: bool = True,
        use_checkpoint: bool = False,
        **kwargs,
    ):
        super().__init__()
        if dims_decoder is None:
            dims_decoder = list(reversed(dims))
        if inception_type not in ("adaptive", "static"):
            raise ValueError(f"inception_type must be adaptive|static, got {inception_type}")
        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.dims = list(dims)
        self.dims_decoder = list(dims_decoder)
        self.aim_stages = set(aim_stages)
        self.inception_type = inception_type
        self.use_response_loop = use_response_loop
        self.use_skip_attention = use_skip_attention

        self.patch_embed = PatchEmbed2D(
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=self.dims[0],
            norm_layer=norm_layer if patch_norm else None,
        )
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        dpr_decoder = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths_decoder))][::-1]

        # AIM only on stages that actually downsample (0, 1, 2 in VMamba-S).
        self.aim_modules = nn.ModuleDict()
        for i_layer in range(self.num_layers - 1):
            if i_layer in self.aim_stages:
                if inception_type == "static":
                    self.aim_modules[str(i_layer)] = StaticInceptionModule(
                        dim=self.dims[i_layer],
                        kernels=aim_kernels,
                        div_embed_dim=div_embed_dim,
                    )
                else:
                    self.aim_modules[str(i_layer)] = AdaptiveInceptionModule(
                        dim=self.dims[i_layer],
                        kernels=aim_kernels,
                        div_embed_dim=div_embed_dim,
                    )

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = VSSLayer(
                dim=self.dims[i_layer],
                depth=depths[i_layer],
                d_state=math.ceil(self.dims[0] / 6) if d_state is None else d_state,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging2D if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,
            )
            self.layers.append(layer)

        self.layers_up = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = VSSLayer_up(
                dim=dims_decoder[i_layer],
                depth=depths_decoder[i_layer],
                d_state=math.ceil(self.dims[0] / 6) if d_state is None else d_state,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr_decoder[sum(depths_decoder[:i_layer]) : sum(depths_decoder[: i_layer + 1])],
                norm_layer=norm_layer,
                upsample=PatchExpand2D if (i_layer != 0) else None,
                use_checkpoint=use_checkpoint,
            )
            self.layers_up.append(layer)

        # Skip attentions align with decoder fuse indices 1..N-1 → skip_list[-inx]
        # skip_list[i] has channels dims[i]; fuse at inx uses skip_list[-inx] = dims[num_layers-inx]
        self.skip_attns = nn.ModuleDict()
        if use_skip_attention:
            for inx in range(1, self.num_layers):
                skip_dim = self.dims[self.num_layers - inx]
                self.skip_attns[str(inx)] = SkipAttention(skip_dim)

        self.final_up = Final_PatchExpand2D(dim=dims_decoder[-1], dim_scale=4, norm_layer=norm_layer)
        self.final_conv = nn.Conv2d(dims_decoder[-1] // 4, num_classes, 1)
        self.apply(self._init_weights)
        self._zero_init_aim_residuals()

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _zero_init_aim_residuals(self):
        for module in self.aim_modules.values():
            nn.init.zeros_(module.proj[1].weight)
            nn.init.zeros_(module.proj[1].bias)

    def _run_encoder_stage(self, layer: VSSLayer, x: torch.Tensor):
        """Same VSS blocks as VM-UNet; downsample is applied by the caller after AIM."""
        for blk in layer.blocks:
            if layer.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        return x

    def forward_features(self, x: torch.Tensor):
        skip_list = []
        branch_feats: List[torch.Tensor] = []
        aux_maps: List[torch.Tensor] = []
        gate_alphas: List[torch.Tensor] = []
        x = self.patch_embed(x)
        x = self.pos_drop(x)

        for i_layer, layer in enumerate(self.layers):
            skip_list.append(x)
            x = self._run_encoder_stage(layer, x)
            key = str(i_layer)
            if key in self.aim_modules:
                x, feats, aux, alpha = self.aim_modules[key](x)
                branch_feats.extend(feats)
                aux_maps.extend(aux)
                if alpha is not None:
                    gate_alphas.append(alpha)
            if layer.downsample is not None:
                x = layer.downsample(x)
        return x, skip_list, branch_feats, aux_maps, gate_alphas

    def forward_features_up(self, x: torch.Tensor, skip_list: Sequence[torch.Tensor]):
        for inx, layer_up in enumerate(self.layers_up):
            if inx == 0:
                x = layer_up(x)
            else:
                skip = skip_list[-inx]
                key = str(inx)
                if key in self.skip_attns:
                    skip = self.skip_attns[key](skip)
                x = layer_up(x + skip)
        return x

    def forward_final(self, x: torch.Tensor):
        x = self.final_up(x)
        x = x.permute(0, 3, 1, 2)
        return self.final_conv(x)

    def forward(self, x: torch.Tensor, return_branches: bool = False):
        x, skip_list, branch_feats, aux_maps, gate_alphas = self.forward_features(x)
        x = self.forward_features_up(x, skip_list)
        logits = self.forward_final(x)
        if return_branches:
            if branch_feats:
                branch_stack = torch.stack(branch_feats, dim=0)
            else:
                branch_stack = logits.new_zeros((0, logits.size(0), 1))
            return logits, branch_stack, aux_maps, gate_alphas
        return logits


class AimUNetBUSI(nn.Module):
    """BUSI wrapper around AimVSSM, same depths as VMUNetBUSI (VMamba-Small)."""

    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 1,
        depths: Sequence[int] = (2, 2, 27, 2),
        depths_decoder: Sequence[int] = (2, 27, 2, 2),
        dims: Sequence[int] = (96, 192, 384, 768),
        drop_path_rate: float = 0.2,
        aim_stages: Sequence[int] = (0, 1, 2),
        inception_type: str = "adaptive",
        use_response_loop: bool = False,
        use_skip_attention: bool = False,
        load_ckpt_path: Optional[str] = None,
    ):
        super().__init__()
        self.load_ckpt_path = load_ckpt_path
        self.num_classes = num_classes
        self.aim_unet = AimVSSM(
            in_chans=input_channels,
            num_classes=num_classes,
            depths=depths,
            depths_decoder=depths_decoder,
            dims=dims,
            drop_path_rate=drop_path_rate,
            aim_stages=aim_stages,
            inception_type=inception_type,
            use_response_loop=use_response_loop,
            use_skip_attention=use_skip_attention,
        )

    def forward(self, x: torch.Tensor, return_branches: bool = False):
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        if return_branches:
            logits, branch_stack, aux_maps, gate_alphas = self.aim_unet(x, return_branches=True)
            if self.num_classes == 1:
                return torch.sigmoid(logits), branch_stack, aux_maps, gate_alphas
            return logits, branch_stack, aux_maps, gate_alphas
        logits = self.aim_unet(x, return_branches=False)
        if self.num_classes == 1:
            return torch.sigmoid(logits)
        return logits

    def load_from(self):
        """Load VMamba / VM-UNet encoder weights and mirror them into the decoder."""
        if self.load_ckpt_path is None:
            return

        model_dict = self.aim_unet.state_dict()
        checkpoint = torch.load(
            self.load_ckpt_path,
            map_location=torch.device("cpu"),
            weights_only=False,
        )
        if isinstance(checkpoint, dict):
            pretrained = checkpoint.get(
                "model_ema",
                checkpoint.get("model", checkpoint),
            )
        else:
            pretrained = checkpoint

        cleaned = {}
        for key, value in pretrained.items():
            new_key = key
            for prefix in ("module.", "vmunet.", "aim_unet."):
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix) :]
            cleaned[new_key] = value

        matched = {
            k: v
            for k, v in cleaned.items()
            if k in model_dict and model_dict[k].shape == v.shape
        }
        model_dict.update(matched)
        self.aim_unet.load_state_dict(model_dict)
        print(
            f"AIM-UNet encoder load: matched {len(matched)}/{len(cleaned)} "
            f"keys from {self.load_ckpt_path}"
        )

        model_dict = self.aim_unet.state_dict()
        mirrored = {}
        for k, v in cleaned.items():
            if "layers.0" in k:
                mirrored[k.replace("layers.0", "layers_up.3")] = v
            elif "layers.1" in k:
                mirrored[k.replace("layers.1", "layers_up.2")] = v
            elif "layers.2" in k:
                mirrored[k.replace("layers.2", "layers_up.1")] = v
            elif "layers.3" in k:
                mirrored[k.replace("layers.3", "layers_up.0")] = v
        matched_dec = {
            k: v
            for k, v in mirrored.items()
            if k in model_dict and model_dict[k].shape == v.shape
        }
        model_dict.update(matched_dec)
        self.aim_unet.load_state_dict(model_dict)
        print(f"AIM-UNet decoder mirror load: matched {len(matched_dec)} keys")


AimUNet = AimUNetBUSI
