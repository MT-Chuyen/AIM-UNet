# SOTA baselines (separate model packages)

Each baseline lives in its **own folder** under `models/` — not merged into one factory file.

```text
baselines/
  common/                 # shared dataset + trainer only
  models/
    unet/                 # model.py + train.py
    transunet/
    swinunet/
    vimunet/
    msvmunet/
  run_all.py              # calls each train.py via subprocess
  predict.py
```

## Data

```text
my_data/images/*.png
my_data/masks/*.png
```

## Train one model

```bash
cd baselines
pip install -r requirements.txt

python models/unet/train.py --data-root /path/to/my_data --output-dir ../runs/sota --gpu 0
python models/transunet/train.py --data-root /path/to/my_data --output-dir ../runs/sota
python models/swinunet/train.py --data-root /path/to/my_data --output-dir ../runs/sota
```

## Train several in sequence

```bash
python run_all.py --data-root /path/to/my_data --models unet,transunet,swinunet --gpu 0
```

## ViM / MSVM

```bash
python models/vimunet/train.py --data-root ... \
  --vim-backbone ../weights/aimunet_imagenet_backbone.pth

export MSVM_UNET_ROOT=/path/to/MSVM-UNet
python models/msvmunet/train.py --data-root ... --msvm-root "$MSVM_UNET_ROOT"
```

Heavy weights: [AIM-UNet Releases](https://github.com/MT-Chuyen/AIM-UNet/releases) (not stored in git).
