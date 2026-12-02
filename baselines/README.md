# SOTA baselines (inside AIM-UNet)

Code for the paper comparison models. **No heavy checkpoints in git** — ImageNet / AIMUNet weights stay on [Releases](https://github.com/MT-Chuyen/AIM-UNet/releases).

| Model id | Architecture | Setup |
|----------|--------------|--------|
| `unet` | U-Net (ResNet-34) | `pip install -r requirements.txt` |
| `transunet` | R50 + Transformer | pip |
| `swinunet` | SwinUNETR-2D (MONAI) | pip |
| `vimunet` | Vision-Mamba U-Net | + `mamba-ssm`, backbone `.pth` |
| `msvmunet` | MSVM-UNet-Tiny | + clone MSVM-UNet, `MSVM_UNET_ROOT` |

## Data layout

```text
my_data/
  images/*.png
  masks/*.png          # same stems
```

Also supports BUSI `benign/` + `malignant/` with `*_mask.png`. See [`examples/DATASET_LAYOUT.md`](examples/DATASET_LAYOUT.md).

## Quick start

From repo root:

```bash
# AIMUNet weights (optional for vimunet backbone)
bash scripts/download_weights.sh

pip install -r baselines/requirements.txt
cd baselines

python run_all.py \
  --data-root /path/to/my_data \
  --models unet,transunet,swinunet \
  --output-dir ../runs/sota_mydata \
  --epochs 80 --n-folds 5 --gpu 0
```

Single model:

```bash
python train.py --model unet --data-root /path/to/my_data --output-dir ../runs/sota_mydata
```

ViM-UNet (uses Release backbone):

```bash
python train.py --model vimunet \
  --data-root /path/to/my_data \
  --vim-backbone ../weights/aimunet_imagenet_backbone.pth \
  --output-dir ../runs/sota_mydata
```

## Outputs

```text
runs/sota_mydata/
  leaderboard.json
  unet/fold*/best.pth  summary.json
  transunet/...
  swinunet/...
```
