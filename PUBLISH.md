# Maintainer publish checklist

Local package path: `release/AIM-UNet` (this folder).

## 1. Create public repo under MT-Chuyen

```bash
cd /path/to/release/AIM-UNet
gh auth login -h github.com   # if needed
gh repo create MT-Chuyen/AIM-UNet --public --source=. --remote=origin --push \
  --description "AIM-UNet: Adaptive Inception Vision Mamba U-Net with SK Consistency for breast ultrasound segmentation"
```

## 2. Upload weight release (large files)

```bash
ROOT=/mnt/data1/home/admin/synth_ghst/CAD/ViMUnet-BUSI
B6=$ROOT/runs/desl_contrib_v3/W4_B6_alpha_rank_consist

gh release create v1.0.0 \
  --title "AIM-UNet BUSI SKC weights (v1.0.0)" \
  --notes "Pretrained VMamba-Small backbone + 5-fold AIM-UNet SKC checkpoints (BUSI Dice 0.8314±0.0125)." \
  "$ROOT/vmamba_small_e238_ema.pth#vmamba_small_e238_ema.pth" \
  "$B6/fold0/best.pth#aim_unet_busi_skc_fold0.pth" \
  "$B6/fold1/best.pth#aim_unet_busi_skc_fold1.pth" \
  "$B6/fold2/best.pth#aim_unet_busi_skc_fold2.pth" \
  "$B6/fold3/best.pth#aim_unet_busi_skc_fold3.pth" \
  "$B6/fold4/best.pth#aim_unet_busi_skc_fold4.pth"
```

Users then run `bash scripts/download_weights.sh`.

## 3. Do **not** upload

- `runs/`, agent loops, ablation leaderboards, SOTA baseline code
- Dataset images (BUSI / BrEaST / UCLM)
