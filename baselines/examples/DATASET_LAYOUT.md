# Prepare your dataset

## Option A — flat folders (any dataset)

```text
my_data/
  images/
    case001.png
    case002.png
  masks/
    case001.png      # same stem as image
    case002.png
```

Masks: binary or grayscale (any nonzero pixel = foreground).

## Option B — BUSI layout

```text
Dataset_BUSI_with_GT/
  benign/
    benign (1).png
    benign (1)_mask.png
  malignant/
    ...
```

Then:

```bash
python run_all.py --data-root /path/to/my_data --models unet,transunet,swinunet
```
