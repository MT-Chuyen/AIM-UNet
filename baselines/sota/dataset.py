"""Generic image/mask dataset + optional BUSI layout.

Supported layouts
-----------------
1) Flat paired folders (recommended for custom data)::

    data_root/
      images/  aaa.png
      masks/   aaa.png   # same filename stem

2) BUSI-style (benign/malignant with ``*_mask.png``)::

    data_root/
      benign/    xxx.png, xxx_mask.png
      malignant/ ...
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple

import albumentations as A
import cv2
import numpy as np
import pandas as pd
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def _is_image(path: Path) -> bool:
    return path.suffix.lower() in IMG_EXTS


def collect_paired_records(data_root: str | Path) -> pd.DataFrame:
    """Collect (image_path, mask_path, label) from flat or BUSI layouts."""
    root = Path(data_root)
    if not root.is_dir():
        raise FileNotFoundError(f"data_root not found: {root}")

    images_dir = root / "images"
    masks_dir = root / "masks"
    if images_dir.is_dir() and masks_dir.is_dir():
        rows = []
        for img in sorted(p for p in images_dir.iterdir() if p.is_file() and _is_image(p)):
            # exact stem match, then common patterns
            candidates = [
                masks_dir / img.name,
                masks_dir / f"{img.stem}_mask{img.suffix}",
                masks_dir / f"{img.stem}.png",
            ]
            mask = next((c for c in candidates if c.exists()), None)
            if mask is None:
                # fuzzy: any mask starting with stem
                hits = sorted(masks_dir.glob(f"{img.stem}*"))
                hits = [h for h in hits if _is_image(h)]
                mask = hits[0] if hits else None
            if mask is None:
                raise FileNotFoundError(f"No mask for image {img} under {masks_dir}")
            rows.append({"image_path": img, "mask_path": [mask], "label": "lesion"})
        if not rows:
            raise FileNotFoundError(f"No images found in {images_dir}")
        return pd.DataFrame(rows)

    # BUSI-like
    lesion_classes = ("benign", "malignant")
    masks = sorted(
        m
        for m in root.glob("*/*_mask*.png")
        if m.parent.name in lesion_classes
    )
    if not masks:
        raise FileNotFoundError(
            f"Expected either {root}/images + {root}/masks, "
            f"or BUSI folders benign/malignant with *_mask.png"
        )
    records = pd.DataFrame(
        {
            "image_path": [
                m.with_name(re.sub(r"_mask(?:_\d+)?$", "", m.stem) + m.suffix) for m in masks
            ],
            "mask_path": masks,
        }
    )
    missing = records[~records["image_path"].map(Path.exists)]
    if not missing.empty:
        raise FileNotFoundError(f"Missing image for mask, e.g. {missing.iloc[0]['mask_path']}")
    records = records.groupby("image_path", as_index=False)["mask_path"].agg(list)
    records["label"] = records["image_path"].map(lambda p: Path(p).parent.name)
    return records.reset_index(drop=True)


def make_transforms(image_size: int = 256, training: bool = False, strong_aug: bool = True):
    if training and strong_aug:
        return A.Compose(
            [
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=20, p=0.5),
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02, p=0.3),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ]
        )
    if training:
        return A.Compose(
            [
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=0.5),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ]
        )
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


class SegDataset(Dataset):
    def __init__(self, records: pd.DataFrame, transform):
        self.records = records.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records.iloc[index]
        image = cv2.imread(str(row.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(row.image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask_paths = row.mask_path if isinstance(row.mask_path, (list, tuple)) else [row.mask_path]
        masks = []
        for mp in mask_paths:
            m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise FileNotFoundError(mp)
            masks.append((m > 0).astype(np.uint8))
        mask = np.maximum.reduce(masks)
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        out = self.transform(image=image, mask=mask)
        return out["image"].float(), out["mask"].unsqueeze(0).float()


def build_kfold_splits(
    records: pd.DataFrame,
    n_folds: int = 5,
    fold: int = 0,
    seed: int = 42,
    val_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold must be in [0, {n_folds})")
    labels = records["label"].astype(str)
    # Stratify if possible; fall back if a class is too rare
    try:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = list(skf.split(records, labels))
    except ValueError:
        idx = np.arange(len(records))
        rng = np.random.RandomState(seed)
        rng.shuffle(idx)
        folds = np.array_split(idx, n_folds)
        splits = []
        for i in range(n_folds):
            test_idx = folds[i]
            train_idx = np.concatenate([folds[j] for j in range(n_folds) if j != i])
            splits.append((train_idx, test_idx))

    trainval_idx, test_idx = splits[fold]
    trainval = records.iloc[trainval_idx].reset_index(drop=True)
    test = records.iloc[test_idx].reset_index(drop=True)
    try:
        train, val = train_test_split(
            trainval,
            test_size=val_ratio,
            random_state=seed,
            stratify=trainval["label"].astype(str),
        )
    except ValueError:
        train, val = train_test_split(trainval, test_size=val_ratio, random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def make_loaders(
    data_root: str | Path,
    image_size: int = 256,
    batch_size: int = 8,
    num_workers: int = 4,
    seed: int = 42,
    n_folds: int = 5,
    fold: int = 0,
    strong_aug: bool = True,
    val_ratio: float = 0.15,
):
    records = collect_paired_records(data_root)
    train_df, val_df, test_df = build_kfold_splits(
        records, n_folds=n_folds, fold=fold, seed=seed, val_ratio=val_ratio
    )
    train_ds = SegDataset(train_df, make_transforms(image_size, training=True, strong_aug=strong_aug))
    val_ds = SegDataset(val_df, make_transforms(image_size, training=False))
    test_ds = SegDataset(test_df, make_transforms(image_size, training=False))
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return train_loader, val_loader, test_loader, train_df, val_df, test_df
