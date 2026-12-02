# Pretrained weights

Large checkpoints are **not** stored in git. Download them into this folder before training or inference.

## Files

| File | Size (approx.) | Description |
|------|----------------|-------------|
| `aimunet_imagenet_backbone.pth` | ~680 MB | ImageNet encoder initialization for AIMUNet |
| `aimunet_busi_skc_fold{0-4}.pth` | ~357 MB each | AIMUNet + SKC, BUSI 5-fold best checkpoints |

## Download

```bash
bash scripts/download_weights.sh
```

Or download from the [Releases](https://github.com/MT-Chuyen/AIM-UNet/releases) page and place/rename files as above.
