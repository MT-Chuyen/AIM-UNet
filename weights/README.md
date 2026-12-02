# Pretrained weights

Large checkpoints are **not** stored in git. Download them into this folder before training or inference.

## Files

| File | Size (approx.) | Description |
|------|----------------|-------------|
| `vmamba_small_e238_ema.pth` | ~680 MB | ImageNet-pretrained VMamba-Small backbone (encoder init) |
| `aim_unet_busi_skc_fold{0-4}.pth` | ~357 MB each | AIM-UNet + SKC, BUSI 5-fold best checkpoints (paper Table 1) |

## Download

After the GitHub Release `v1.0.0` is published:

```bash
# from repo root
bash scripts/download_weights.sh
```

Or manually from the [Releases](https://github.com/MT-Chuyen/AIM-UNet/releases) page and place files here.

## Quick check

```bash
ls -lh weights/*.pth
python -c "import torch; print(torch.load('weights/aim_unet_busi_skc_fold0.pth', map_location='cpu', weights_only=False).keys())"
```
