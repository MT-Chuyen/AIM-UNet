from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn

from .dataset import make_loaders
from .metrics import METRIC_KEYS, bce_dice_loss, metrics_from_totals, per_image_scores, to_prob
from .models import build_model


def predict_tta(model, images, tta: bool = False):
    p = to_prob(model(images))
    if not tta:
        return p
    acc = p
    acc = acc + to_prob(model(images.flip(-1))).flip(-1)
    acc = acc + to_prob(model(images.flip(-2))).flip(-2)
    acc = acc + to_prob(model(images.flip(-1).flip(-2))).flip(-1).flip(-2)
    return acc / 4.0


@torch.no_grad()
def evaluate(model, loader, device, tta=False, threshold=0.5, collect_per_image=False):
    model.eval()
    totals = torch.zeros(10, device=device)
    rows = []
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        predictions = predict_tta(model, images, tta=tta)
        predicted = predictions > threshold
        target = masks > 0.5
        batch_size = images.size(0)
        scores = per_image_scores(predicted, target)
        totals[0] += bce_dice_loss(predictions, masks).detach() * batch_size
        totals[1] += batch_size
        totals[2] += (predicted & target).sum()
        totals[3] += (predicted & ~target).sum()
        totals[4] += (~predicted & target).sum()
        totals[5] += scores["dice"].sum()
        totals[6] += scores["iou"].sum()
        totals[7] += scores["precision"].sum()
        totals[8] += scores["recall"].sum()
        totals[9] += scores["f1"].sum()
        if collect_per_image:
            for i in range(batch_size):
                rows.append({k: float(scores[k][i].item()) for k in ("dice", "iou", "precision", "recall", "f1")})
    metrics = metrics_from_totals(totals.tolist())
    return (metrics, rows) if collect_per_image else metrics


def append_csv(path: Path, row: dict):
    write_header = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def tune_threshold(model, loader, device):
    best_t, best_d = 0.5, -1.0
    for t in [i / 20 for i in range(4, 17)]:
        m = evaluate(model, loader, device, tta=True, threshold=t)
        if m["dice"] > best_d:
            best_d, best_t = m["dice"], t
    return best_t, best_d


def run_fold(args, fold: int) -> dict:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    out = Path(args.output_dir) / args.model / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.json"
    if metrics_path.exists() and not args.force:
        print(f"[{args.model} fold {fold}] skip (exists)", flush=True)
        return json.loads(metrics_path.read_text())["test"]

    train_loader, val_loader, test_loader, train_df, val_df, test_df = make_loaders(
        args.data_root,
        args.image_size,
        args.batch_size,
        args.num_workers,
        args.seed,
        n_folds=args.n_folds,
        fold=fold,
        strong_aug=args.strong_aug,
    )
    print(
        f"[{args.model} fold {fold}] train={len(train_df)} val={len(val_df)} test={len(test_df)}",
        flush=True,
    )

    model = build_model(
        args.model,
        image_size=args.image_size,
        vim_backbone=getattr(args, "vim_backbone", None),
        msvm_root=getattr(args, "msvm_root", None),
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=args.min_learning_rate
    )
    best_dice, best_epoch, best_val = -1.0, 0, None
    best_path, last_path = out / "best.pth", out / "last.pth"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for images, masks in train_loader:
            opt.zero_grad(set_to_none=True)
            images, masks = images.to(device), masks.to(device)
            pred = to_prob(model(images))
            loss = bce_dice_loss(pred, masks)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item()
        val_m = evaluate(model, val_loader, device, tta=False, threshold=0.5)
        sched.step()
        train_loss = running / max(len(train_loader), 1)
        print(
            f"[{args.model} fold {fold}] Epoch {epoch:03d}/{args.epochs}: "
            f"train_loss={train_loss:.4f} val_dice={val_m['dice']:.4f} "
            f"lr={sched.get_last_lr()[0]:.2e}",
            flush=True,
        )
        append_csv(out / "val_metrics.csv", {"epoch": epoch, "fold": fold, "train_loss": train_loss, **val_m})
        torch.save({"epoch": epoch, "model": model.state_dict(), "metrics": val_m}, last_path)
        if val_m["dice"] > best_dice:
            best_dice, best_epoch, best_val = val_m["dice"], epoch, dict(val_m)
            torch.save({"epoch": epoch, "model": model.state_dict(), "metrics": val_m}, best_path)
            print(f"[{args.model} fold {fold}] Saved best dice={best_dice:.4f}", flush=True)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model"])
    threshold = 0.5
    if args.tune_threshold:
        threshold, _ = tune_threshold(model, val_loader, device)
        print(f"[{args.model} fold {fold}] tuned threshold={threshold:.2f}", flush=True)
    test_m, rows = evaluate(
        model, test_loader, device, tta=args.tta, threshold=threshold, collect_per_image=True
    )
    print(
        f"[{args.model} fold {fold}] Test best_ep={best_epoch}: "
        + " ".join(f"{k}={test_m[k]:.4f}" for k in METRIC_KEYS),
        flush=True,
    )
    append_csv(out / "test_metrics.csv", {"epoch": best_epoch, "fold": fold, "threshold": threshold, **test_m})
    for row in rows:
        append_csv(out / "test_per_image.csv", {"epoch": best_epoch, "fold": fold, **row})
    with metrics_path.open("w") as f:
        json.dump(
            {
                "fold": fold,
                "n_folds": args.n_folds,
                "best_epoch": best_epoch,
                "threshold": threshold,
                "val": best_val,
                "test": test_m,
            },
            f,
            indent=2,
        )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return test_m


def run_model(args) -> dict:
    root = Path(args.output_dir) / args.model
    root.mkdir(parents=True, exist_ok=True)
    with (root / "config.json").open("w") as f:
        json.dump(vars(args), f, indent=2)

    fold_rows = []
    for fold in range(args.n_folds):
        print(f"\n===== {args.model} fold {fold}/{args.n_folds} =====", flush=True)
        test_m = run_fold(args, fold)
        fold_rows.append(
            {"fold": fold, **{k: test_m[k] for k in ("dice", "iou", "precision", "recall", "f1")}}
        )
        append_csv(root / "folds_summary.csv", fold_rows[-1])

    summary = {}
    for key in ("dice", "iou", "precision", "recall", "f1"):
        vals = np.array([r[key] for r in fold_rows], dtype=np.float64)
        summary[key] = {
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "values": vals.tolist(),
        }
    payload = {"n_folds": args.n_folds, "model": args.model, "folds": fold_rows, "mean_sd": summary}
    with (root / "summary.json").open("w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n===== {args.model} {args.n_folds}-fold =====", flush=True)
    for k, s in summary.items():
        print(f"{k}: {s['mean']:.4f} ± {s['sd']:.4f}", flush=True)
    return payload
