---
license: mit
library_name: pytorch
tags:
  - medical-imaging
  - segmentation
  - ultrasound
  - breast-cancer
  - aim-unet
datasets:
  - BUSI
metrics:
  - dice
  - iou
pipeline_tag: image-segmentation
---

# AIM-UNet (BUSI SKC)

Adaptive Inception U-Net with Selective Kernel Consistency for breast ultrasound lesion segmentation.

## Model details

- Architecture: AIMUNet (AIM stages 0–2, adaptive SK)
- Training: BCE + Dice + SKC (`λ_α=0.10`), ImageNet backbone init
- Checkpoints: 5-fold BUSI (`aimunet_busi_skc_fold{0-4}.pth`)

## Results (BUSI, 5-fold)

| Metric | Mean ± Std |
|--------|------------|
| Dice | **0.8314 ± 0.0125** |
| IoU | **0.7495 ± 0.0106** |
| Precision | 0.8378 ± 0.0182 |
| Recall | 0.8576 ± 0.0221 |

## How to use

```python
from aimunet import AIMUNet
from train import load_checkpoint
import torch

model = AIMUNet(aim_stages=(0, 1, 2), inception_type="adaptive")
load_checkpoint(model, "aimunet_busi_skc_fold0.pth")
model.eval()
```

Weights: [GitHub Release v1.0.0](https://github.com/MT-Chuyen/AIM-UNet/releases/tag/v1.0.0)

## Citation

```bibtex
@article{aimunet2025,
  title={AIM-UNet: Adaptive Inception U-Net with Selective Kernel Consistency},
  author={MT-Chuyen and collaborators},
  year={2025},
  note={Code: https://github.com/MT-Chuyen/AIM-UNet}
}
```

## Intended use & limitations

Research prototype for binary lesion segmentation on breast ultrasound. Not a medical device. Validate on your local data before any clinical use.
