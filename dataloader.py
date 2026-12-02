from pathlib import Path
import re

import albumentations as A
import cv2
import numpy as np
import pandas as pd
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset, DistributedSampler

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LESION_CLASSES = ("benign", "malignant")


def collect_busi_records(data_root):
    data_root = Path(data_root)
    masks = sorted(
        mask
        for mask in data_root.glob("*/*_mask*.png")
        if mask.parent.name in LESION_CLASSES
    )
    if not masks:
        raise FileNotFoundError(f"No BUSI lesion masks found under {data_root}")

    records = pd.DataFrame({
        "image_path": [
            mask.with_name(re.sub(r"_mask(?:_\d+)?$", "", mask.stem) + mask.suffix)
            for mask in masks
        ],
        "mask_path": masks,
    })
    missing = records[~records["image_path"].map(Path.exists)]
    if not missing.empty:
        raise FileNotFoundError(f"Missing BUSI images, for example: {missing.iloc[0]['image_path']}")
    records = (
        records.groupby("image_path", as_index=False)["mask_path"]
        .agg(list)
    )
    records["label"] = records["image_path"].map(lambda path: Path(path).parent.name)
    return records.reset_index(drop=True)


def tumor_area_ratio(image_path, mask_paths):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    masks = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in mask_paths]
    if image is None or any(mask is None for mask in masks):
        return 0.0
    mask = np.maximum.reduce([(item > 0).astype(np.uint8) for item in masks])
    if mask.shape != image.shape:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    return float(mask.sum()) / float(max(image.shape[0] * image.shape[1], 1))


def size_bin_from_ratio(ratio):
    if ratio < 0.02:
        return "S"
    if ratio < 0.08:
        return "M"
    return "L"


def annotate_tumor_size(records):
    records = records.copy()
    records["tumor_ratio"] = [
        tumor_area_ratio(row.image_path, row.mask_path) for row in records.itertuples()
    ]
    records["size_bin"] = records["tumor_ratio"].map(size_bin_from_ratio)
    records["strata"] = records["label"].astype(str) + "_" + records["size_bin"]
    # Malignant+S is too rare on BUSI (~7 images) to fill train/val/test.
    rare = records["strata"].value_counts()
    rare = set(rare[rare < 9].index)
    records.loc[records["strata"].isin(rare), "strata"] = (
        records.loc[records["strata"].isin(rare), "label"].astype(str) + "_MS"
    )
    return records


def _split_frame(records, seed, stratify_size=False):
    if stratify_size:
        records = annotate_tumor_size(records)
        stratify = records["strata"]
    else:
        stratify = records["label"]
    train, test_val = train_test_split(
        records, test_size=0.30, random_state=seed, stratify=stratify
    )
    val_strata = test_val["strata"] if stratify_size else test_val["label"]
    val, test = train_test_split(
        test_val, test_size=0.50, random_state=seed, stratify=val_strata
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def build_busi_kfold_splits(data_root, n_folds=5, fold=0, seed=42, val_ratio=0.15, stratify_size=False):
    """Stratified k-fold: fold is the held-out test set; remaining split into train/val."""
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold must be in [0, {n_folds})")

    records = collect_busi_records(data_root)
    if stratify_size:
        records = annotate_tumor_size(records)
        stratify = records["strata"]
    else:
        stratify = records["label"]
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = list(splitter.split(records, stratify))
    trainval_idx, test_idx = splits[fold]
    trainval = records.iloc[trainval_idx].reset_index(drop=True)
    test = records.iloc[test_idx].reset_index(drop=True)
    val_key = "strata" if stratify_size and "strata" in trainval else "label"
    train, val = train_test_split(
        trainval,
        test_size=val_ratio,
        random_state=seed,
        stratify=trainval[val_key] if trainval[val_key].nunique() > 1 else None,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def build_busi_splits(data_root, seed=42, stratify_size=False):
    records = collect_busi_records(data_root)
    return _split_frame(records, seed, stratify_size=stratify_size)


class BUSIDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records.iloc[index]
        image = cv2.imread(str(row.image_path), cv2.IMREAD_GRAYSCALE)
        masks = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in row.mask_path]
        if image is None or any(mask is None for mask in masks):
            raise RuntimeError(f"Could not read BUSI pair: {row.image_path}, {row.mask_path}")
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        mask = np.maximum.reduce(masks)
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(
                mask,
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        sample = self.transform(image=image, mask=mask)
        image = sample["image"].float()
        mask = (sample["mask"] > 0).float()
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        return image, mask


def make_transforms(image_size=256, training=False, strong_aug=False):
    geometric_and_intensity = []
    if training:
        geometric_and_intensity = [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.Affine(
                scale=(0.85, 1.15),
                translate_percent=(-0.0625, 0.0625),
                rotate=(-30, 30),
                shear=0,
                border_mode=cv2.BORDER_CONSTANT,
                p=0.5,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        ]
        if strong_aug:
            geometric_and_intensity.extend(
                [
                    A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
                    A.RandomGamma(gamma_limit=(80, 120), p=0.3),
                    A.CLAHE(clip_limit=2.0, p=0.2),
                ]
            )
    return A.Compose([
        *geometric_and_intensity,
        A.Resize(image_size, image_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
        ToTensorV2(),
    ])


def _split_records(records, seed, val_ratio=0.15):
    stratify = records["label"] if records["label"].nunique() > 1 else None
    train, val = train_test_split(
        records, test_size=val_ratio, random_state=seed, stratify=stratify
    )
    return train.reset_index(drop=True), val.reset_index(drop=True)


def collect_busbra_records(busbra_root):
    busbra_root = Path(busbra_root)
    images_dir = busbra_root / "Images"
    masks_dir = busbra_root / "Masks"
    meta_path = busbra_root / "bus_data.csv"
    if not images_dir.is_dir() or not masks_dir.is_dir():
        raise FileNotFoundError(f"BUSBRA Images/Masks not found under {busbra_root}")

    records = []
    meta = pd.read_csv(meta_path) if meta_path.exists() else None
    labels = {}
    patients = {}
    if meta is not None:
        labels = dict(zip(meta["ID"].astype(str), meta["Pathology"].astype(str).str.lower()))
        patients = dict(zip(meta["ID"].astype(str), meta["Case"].astype(str)))

    for image_path in sorted(images_dir.glob("bus_*.png")):
        code = image_path.stem.replace("bus_", "", 1)
        mask_path = masks_dir / f"mask_{code}.png"
        if not mask_path.exists():
            continue
        label = labels.get(image_path.stem, "unknown")
        if label not in LESION_CLASSES:
            continue
        records.append({
            "image_path": image_path,
            "mask_path": [mask_path],
            "label": label,
            "source": "busbra",
            "patient_id": f"busbra_{patients.get(image_path.stem, code.split('-')[0])}",
        })
    if not records:
        raise FileNotFoundError(f"No BUSBRA image-mask pairs found under {busbra_root}")
    return pd.DataFrame(records)


def collect_uclm_records(uclm_root, labels_root=None):
    uclm_root = Path(uclm_root)
    images_dir = uclm_root / "images"
    masks_dir = uclm_root / "masks"
    if not images_dir.is_dir() or not masks_dir.is_dir():
        raise FileNotFoundError(f"BUS-UCLM images/masks not found under {uclm_root}")

    label_map = {}
    if labels_root:
        labels_root = Path(labels_root)
        class_names = {"benign": "benign", "malignant": "malignant", "malign": "malignant"}
        for folder, label in class_names.items():
            class_dir = labels_root / folder
            if not class_dir.is_dir():
                continue
            for path in class_dir.glob("*.png"):
                label_map[path.name] = label

    records = []
    for image_path in sorted(images_dir.glob("*.png")):
        mask_path = masks_dir / image_path.name
        if not mask_path.exists():
            continue
        label = label_map.get(image_path.name)
        if label_map and label not in LESION_CLASSES:
            continue
        if label is None:
            label = "lesion"
        records.append({
            "image_path": image_path,
            "mask_path": [mask_path],
            "label": label,
            "source": "uclm",
            "patient_id": f"uclm_{image_path.stem.rsplit('_', 1)[0]}",
        })
    if not records:
        raise FileNotFoundError(f"No BUS-UCLM lesion pairs found under {uclm_root}")
    return pd.DataFrame(records)


def build_pretrain_splits(busbra_root, uclm_root, uclm_labels_root=None, seed=42, val_ratio=0.15):
    frames = []
    if busbra_root:
        frames.append(collect_busbra_records(busbra_root))
    if uclm_root:
        frames.append(collect_uclm_records(uclm_root, uclm_labels_root))
    if not frames:
        raise ValueError("Provide at least one of BUSBRA or BUS-UCLM roots")
    records = pd.concat(frames, ignore_index=True)
    records["strata"] = records["source"] + "_" + records["label"]
    try:
        train, val = train_test_split(
            records, test_size=val_ratio, random_state=seed, stratify=records["strata"]
        )
    except ValueError:
        train, val = _split_records(records, seed, val_ratio)
        return train, val
    return train.reset_index(drop=True), val.reset_index(drop=True)


def make_pretrain_loaders(
    busbra_root,
    uclm_root,
    uclm_labels_root=None,
    image_size=256,
    batch_size=4,
    num_workers=0,
    seed=42,
    distributed=False,
    val_ratio=0.15,
):
    train, val = build_pretrain_splits(
        busbra_root, uclm_root, uclm_labels_root, seed, val_ratio
    )
    train_dataset = BUSIDataset(train, make_transforms(image_size, True))
    val_dataset = BUSIDataset(val, make_transforms(image_size))
    train_sampler = DistributedSampler(train_dataset, shuffle=True) if distributed else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if distributed else None
    return (
        DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True,
        ),
        DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            sampler=val_sampler,
            num_workers=num_workers,
            pin_memory=True,
        ),
        train,
        val,
    )


def make_loaders(
    data_root,
    image_size=256,
    batch_size=4,
    num_workers=0,
    seed=42,
    distributed=False,
    n_folds=0,
    fold=0,
    strong_aug=False,
    stratify_size=False,
):
    if n_folds and n_folds > 1:
        train, val, test = build_busi_kfold_splits(
            data_root, n_folds, fold, seed, stratify_size=stratify_size
        )
    else:
        train, val, test = build_busi_splits(data_root, seed, stratify_size=stratify_size)
    train_dataset = BUSIDataset(train, make_transforms(image_size, True, strong_aug=strong_aug))
    val_dataset = BUSIDataset(val, make_transforms(image_size))
    test_dataset = BUSIDataset(test, make_transforms(image_size))
    train_sampler = DistributedSampler(train_dataset, shuffle=True) if distributed else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if distributed else None
    test_sampler = DistributedSampler(test_dataset, shuffle=False) if distributed else None
    return (
        DataLoader(train_dataset, batch_size=batch_size, shuffle=train_sampler is None, sampler=train_sampler, num_workers=num_workers, pin_memory=True),
        DataLoader(val_dataset, batch_size=batch_size, shuffle=False, sampler=val_sampler, num_workers=num_workers, pin_memory=True),
        DataLoader(test_dataset, batch_size=batch_size, shuffle=False, sampler=test_sampler, num_workers=num_workers, pin_memory=True),
    )
