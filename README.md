# AIM-UNet

**Adaptive Inception + Selective Kernel Consistency for breast ultrasound lesion segmentation**

[![GitHub release](https://img.shields.io/github/v/release/MT-Chuyen/AIM-UNet)](https://github.com/MT-Chuyen/AIM-UNet/releases/tag/v1.0.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-Zenodo-blue)](docs/ZENODO_PWC.md)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-chuyen01%2FAIM--UNet-yellow)](https://huggingface.co/chuyen01/AIM-UNet)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MT-Chuyen/AIM-UNet/blob/main/notebooks/AIMUNet_demo.ipynb)

<p align="center">
  <img src="assets/teaser.png" alt="AIM-UNet qualitative results" width="95%"/>
</p>

<p align="center">
  <b>BUSI 5-fold:</b> Dice <b>0.8314 ± 0.0125</b> · IoU <b>0.7495 ± 0.0106</b><br/>
  <a href="https://github.com/MT-Chuyen/AIM-UNet/releases/tag/v1.0.0">Weights</a> ·
  <a href="notebooks/AIMUNet_demo.ipynb">Colab demo</a> ·
  <a href="baselines/">SOTA baselines</a> ·
  <a href="#cite">Cite</a>
</p>

Official code for **AIMUNet** on [BUSI](https://scholar.cu.edu.eg/?q=afahmy/pages/dataset), with pretrained 5-fold SKC checkpoints.  
Large `.pth` files live on [Releases](https://github.com/MT-Chuyen/AIM-UNet/releases) (not in git). Comparison trainers are under [`baselines/`](baselines/) (one folder per model).

---

## Cite

If you use the code or weights, please cite:

```bibtex
@article{aimunet2025,
  title   = {AIM-UNet: Adaptive Inception U-Net with Selective Kernel Consistency},
  author  = {MT-Chuyen and collaborators},
  year    = {2025},
  note    = {Code: https://github.com/MT-Chuyen/AIM-UNet}
}
```

Software DOI (Zenodo): see [`docs/ZENODO_PWC.md`](docs/ZENODO_PWC.md) after linking the `v1.0.0` release.

---

## 1. Method (short)

Breast lesions vary widely in scale. AIM-UNet augments a Vision-Mamba U-Net encoder with an **Adaptive Inception Module (AIM)** at stages 0–2:

- Parallel **3×3 / 5×5 / 7×7** factorized branches capture multi-scale context.
- A **Selective Kernel (SK)** gate produces per-channel mixing weights \(\alpha\) over branches.
- **SK Consistency (SKC)** regularizes the stage-wise SK distributions toward a stop-gradient consensus, encouraging a coherent scale preference across depths:

\[
\mathcal{L}_{\mathrm{SKC}}
= \frac{1}{S}\sum_{s=1}^{S}
\mathrm{KL}\!\left(\bar\alpha_s \,\middle\|\,
\mathrm{sg}\!\left(\tfrac{1}{S}\sum_{s'}\bar\alpha_{s'}\right)\right)
\]

The released training objective is:

\[
\mathcal{L}
= \mathcal{L}_{\mathrm{BCE}} + \mathcal{L}_{\mathrm{Dice}}
+ \lambda_{\alpha}\,\mathcal{L}_{\mathrm{SKC}}
+ \text{(lightweight aux / overlap terms; see config)}
\]

with \(\lambda_{\alpha}=0.10\). Full hyper-parameters: [`configs/busi_skc.yaml`](configs/busi_skc.yaml).

---

## 2. Reported BUSI result (5-fold)

Protocol: ImageNet backbone init, 100 epochs, TTA, threshold tuning, `checkpoint_metric = 0.5·(Dice+IoU)`.

| Metric | Mean ± Std |
|--------|------------|
| **Dice** | **0.8314 ± 0.0125** |
| **IoU** | **0.7495 ± 0.0106** |
| Precision | 0.8378 ± 0.0182 |
| Recall | 0.8576 ± 0.0221 |

Per-fold numbers: [`assets/busi_skc_metrics.json`](assets/busi_skc_metrics.json).

---

## 3. Repository layout

```text
AIM-UNet/
├── aimunet/                      # AIMUNet package
├── train.py / predict.py
├── notebooks/AIMUNet_demo.ipynb  # Colab: fold0 + upload→mask
├── baselines/
│   ├── common/                   # shared data/trainer only
│   └── models/{unet,transunet,swinunet,vimunet,msvmunet}/
├── assets/teaser.png
├── model_card.md                 # Hugging Face card
├── weights/                      # download .pth from Releases
└── scripts/download_weights.sh
```

---

## 4. Installation

```bash
git clone https://github.com/MT-Chuyen/AIM-UNet.git
cd AIM-UNet
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Recommended (CUDA):
# pip install mamba-ssm causal-conv1d
```

**Hardware:** one NVIDIA GPU with ≥10 GB VRAM is enough for `batch_size=2`, `image_size=256`.

---

## 5. Download pretrained weights

```bash
bash scripts/download_weights.sh
# → weights/aimunet_imagenet_backbone.pth
# → weights/aimunet_busi_skc_fold{0..4}.pth
```

If the release assets are not online yet, place the `.pth` files manually under `weights/` (see [`weights/README.md`](weights/README.md)).

---

## 6. Quick inference (no training)

```bash
python predict.py \
  --checkpoint weights/aimunet_busi_skc_fold0.pth \
  --image examples/busi_sample.png \
  --out outputs/pred_mask.png
```

- Input: any B-mode ultrasound image (grayscale or RGB).  
- Output: binary lesion mask (same spatial size as the input).  
- Default: ImageNet normalization, 256×256 resize internally, horizontal-flip TTA, threshold `0.5`.

For a new dataset, prefer reporting the **mean over the five fold checkpoints** (or pick the fold with best validation Dice on a small held-out set).

---

## 7. Train on BUSI (reproduce paper)

1. Download [Dataset_BUSI_with_GT](https://scholar.cu.edu.eg/?q=afahmy/pages/dataset) and point `--data-root` to the folder that contains `benign/` and `malignant/`.
2. Ensure the ImageNet backbone init is in `weights/aimunet_imagenet_backbone.pth`.
3. Run one fold (repeat `--fold 0..4`):

```bash
python train.py --no-data-parallel \
  --data-root /path/to/Dataset_BUSI_with_GT \
  --checkpoint weights/aimunet_imagenet_backbone.pth \
  --output-dir runs/busi_skc/fold0 \
  --learning-rate 3e-5 --epochs 100 --batch-size 2 --seed 42 \
  --n-folds 5 --fold 0 \
  --aim-stages 0,1,2 --inception-type adaptive \
  --checkpoint-metric dice_iou --lambda-seg 0.5 \
  --aim-lr-mult 5 --desl-warmup-epochs 30 \
  --lambda-aux 0.15 --aux-winner \
  --lambda-lovasz 0.15 --lambda-iou 0.15 --lambda-fuse 0.1 \
  --lambda-div 0.0 --strong-aug --tta --tune-threshold \
  --lambda-alpha-consist 0.10
```

Artifacts per fold: `best.pth`, `metrics.json`, `test_metrics.csv`.

---

## 8. Using AIM-UNet as a library

```python
import torch
from aimunet import AIMUNet
from train import load_checkpoint

model = AIMUNet(aim_stages=(0, 1, 2), inception_type="adaptive")
load_checkpoint(model, "weights/aimunet_busi_skc_fold0.pth")
model.eval()

# x: [B,1or3,H,W] float tensor, ImageNet-normalized
prob = model(x)          # sigmoid probability map
# or: logits, branches, aux, alphas = model(x, return_branches=True)
```

---

## 9. Data & evaluation notes

| Item | Detail |
|------|--------|
| Train domain | BUSI (benign + malignant; normal images unused for lesion masks) |
| Split | Stratified 5-fold; within each fold, remaining data → train/val |
| Metrics | Image-wise Dice / IoU / Precision / Recall, then mean±std over folds |
| External use | BrEaST / BUS-UCLM: load BUSI fold ckpts, no fine-tuning (zero-shot) |

Please cite the original BUSI / BrEaST / BUS-UCLM dataset papers when publishing results that use those data.

---

## 10. SOTA baselines (other datasets)

Each baseline is a **separate package** under `baselines/models/<name>/` (own `model.py` + `train.py`):

```bash
pip install -r baselines/requirements.txt
cd baselines
python models/unet/train.py --data-root /path/to/my_data --output-dir ../runs/sota --gpu 0
# or sequentially:
python run_all.py --data-root /path/to/my_data --models unet,transunet,swinunet --gpu 0
```

Details: [`baselines/README.md`](baselines/README.md).

---

## 11. Acknowledgements

- Built on selective-scan state-space encoder blocks with Adaptive Inception (AIM) and SK Consistency (SKC).
- SK gating follows the Selective Kernel literature; SKC is the consistency regularizer used in our training recipe.
- Thanks to the maintainers of BUSI and related ultrasound segmentation benchmarks.

---

## 13. License

MIT — see [`LICENSE`](LICENSE). Pretrained weights are released for **research use**; check dataset licenses separately before redistribution of derived clinical data.
