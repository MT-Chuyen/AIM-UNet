# AIM-UNet

**Adaptive Inception Module + Selective Kernel Consistency for breast ultrasound lesion segmentation**

Official inference & training code for **AIM-UNet** on the [BUSI](https://scholar.cu.edu.eg/?q=afahmy/pages/dataset) dataset, with pretrained 5-fold checkpoints so you can reproduce the reported BUSI numbers or run zero-shot inference immediately.

> **AIMUNet** (main model) + **`baselines/`** (U-Net / TransUNet / Swin / ViM / MSVM trainers for custom `images/`+`masks/` data).  
> Large `.pth` files are hosted on [GitHub Releases](https://github.com/MT-Chuyen/AIM-UNet/releases), not in git.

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
├── aimunet/                 # AIMUNet package
├── train.py / predict.py    # AIMUNet train / infer
├── baselines/               # SOTA comparison models (code only)
│   ├── train.py / run_all.py / predict.py
│   └── sota/                # dataset + trainer + model zoo
├── configs/busi_skc.yaml
├── weights/                 # download heavy .pth here (from Releases)
├── examples/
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

Train the paper comparison models on **your** `images/` + `masks/` folders:

```bash
pip install -r baselines/requirements.txt
cd baselines
python run_all.py \
  --data-root /path/to/my_data \
  --models unet,transunet,swinunet \
  --output-dir ../runs/sota_mydata --gpu 0
```

Details: [`baselines/README.md`](baselines/README.md).  
ViM ImageNet init can reuse `../weights/aimunet_imagenet_backbone.pth` from the Release download.

---

## 11. Citation

If this code or the pretrained weights help your research, please cite:

```bibtex
@article{aimunet2025,
  title   = {AIM-UNet: Adaptive Inception Vision Mamba U-Net with Selective Kernel Consistency},
  author  = {MT-Chuyen and collaborators},
  year    = {2025},
  note    = {Code: https://github.com/MT-Chuyen/AIM-UNet}
}
```

Update the bib entry with the camera-ready venue once available. See also [`CITATION.cff`](CITATION.cff).

---

## 12. Acknowledgements

- Built on selective-scan state-space encoder blocks with Adaptive Inception (AIM) and SK Consistency (SKC).
- SK gating follows the Selective Kernel literature; SKC is the consistency regularizer used in our training recipe.
- Thanks to the maintainers of BUSI and related ultrasound segmentation benchmarks.

---

## 13. License

MIT — see [`LICENSE`](LICENSE). Pretrained weights are released for **research use**; check dataset licenses separately before redistribution of derived clinical data.
