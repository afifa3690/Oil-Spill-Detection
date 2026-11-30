"""
Stage 4 - training loop (CPU or GPU).

Examples
--------
Smoke test (24 train / 10 val tiles, 2 epochs) - run this first:
    python src/train.py --smoke

Shorter real run (5 epochs, full split):
    python src/train.py --epochs 5

Resume where you left off:
    python src/train.py --epochs 5 --resume

Outputs
-------
outputs/models/best_model.pt   best validation foreground IoU
outputs/models/last_model.pt   last epoch (used by --resume)
outputs/results/train_log.csv  one row per epoch
outputs/figures/training_curves.png
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import class_pixel_counts, make_dataset, make_loader  # noqa: E402
from model import build_criterion, build_model, count_parameters  # noqa: E402
from utils import (  # noqa: E402
    FIGURES_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    class_names_for,
    confusion_to_metrics,
    ensure_dirs,
    get_dataset_root,
    num_classes_for,
    update_confusion,
)

LOG_COLUMNS = [
    "epoch", "train_loss", "train_iou_fg", "train_pixel_accuracy",
    "val_loss", "val_iou_fg", "val_pixel_accuracy", "seconds",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, num_classes, optimizer=None):
    """One pass. Trains when `optimizer` is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    conf = np.zeros((num_classes, num_classes), dtype=np.int64)
    total_loss = 0.0
    seen = 0

    for images, masks, _ in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)

        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        total_loss += float(loss.item()) * images.size(0)
        seen += images.size(0)
        pred = logits.argmax(dim=1).detach().cpu().numpy().ravel()
        target = masks.detach().cpu().numpy().ravel()
        update_confusion(conf, pred, target, num_classes)

    metrics = confusion_to_metrics(conf, class_names_for(
        "binary" if num_classes == 2 else "three"))
    metrics["loss"] = total_loss / max(seen, 1)
    return metrics, conf


def save_checkpoint(path: Path, model, optimizer, epoch, config, val_metrics,
                    include_optimizer: bool = True):
    """Save a checkpoint.

    `last_model.pt` keeps the optimizer state so `--resume` works (about 170 MB).
    `best_model.pt` stores weights only (about 57 MB), which is all the app and
    evaluate.py need, and keeps the file small enough to share.
    """
    payload = {
        "model_state": model.state_dict(),
        "epoch": epoch,
        "config": config,
        "val_metrics": val_metrics,
    }
    if include_optimizer:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)


def plot_curves(rows: list[dict], out_path: Path) -> None:
    if not rows:
        return
    epochs = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(epochs, [r["train_loss"] for r in rows], marker="o", label="train")
    axes[0].plot(epochs, [r["val_loss"] for r in rows], marker="o", label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[1].plot(epochs, [r["train_iou_fg"] for r in rows], marker="o", label="train")
    axes[1].plot(epochs, [r["val_iou_fg"] for r in rows], marker="o", label="val")
    axes[1].set_title("Foreground IoU")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train U-Net (ResNet18) on the SAR tiles")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny subset + 2 epochs to prove the pipeline works")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--classes", choices=["binary", "three"], default="binary",
                        help="binary: SEA/SLICK (dataset benchmark); three: SEA/OIL SPILL/SEEPAGE")
    parser.add_argument("--encoder", default="resnet18")
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ensure_dirs()
    set_seed(args.seed)

    root = get_dataset_root()
    mode = args.classes
    n_classes = num_classes_for(mode)
    epochs = args.epochs if args.epochs is not None else (2 if args.smoke else 5)
    limit_train = args.limit_train if args.limit_train is not None else (
        24 if args.smoke else None)
    limit_val = args.limit_val if args.limit_val is not None else (
        10 if args.smoke else None)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"dataset : {root}")
    print(f"device  : {device}")
    print(f"mode    : {mode} ({n_classes} classes: {class_names_for(mode)})")
    print(f"subset  : train={limit_train or 'all'} val={limit_val or 'all'}")

    train_ds = make_dataset(root, "train", args.image_size, mode, train=True,
                            limit=limit_train)
    val_ds = make_dataset(root, "val", args.image_size, mode, train=False,
                          limit=limit_val)
    print(f"tiles   : {len(train_ds)} train / {len(val_ds)} val")

    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers)
    val_loader = make_loader(val_ds, args.batch_size, False, args.num_workers)

    model = build_model(n_classes, args.encoder, "imagenet", device)
    print(f"params  : {count_parameters(model):,}")

    counts = class_pixel_counts(root, mode, limit=limit_train)
    criterion = build_criterion(counts, n_classes, device,
                                use_class_weights=not args.no_class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    config = {
        "encoder_name": args.encoder,
        "num_classes": n_classes,
        "mode": mode,
        "image_size": args.image_size,
        "class_names": {int(k): v for k, v in class_names_for(mode).items()},
        "batch_size": args.batch_size,
        "encoder_weights": "imagenet",
        "dataset_root": str(root),
    }

    log_path = RESULTS_DIR / "train_log.csv"
    rows: list[dict] = []
    start_epoch = 1
    best_iou = -1.0

    last_path = MODELS_DIR / "last_model.pt"
    if args.resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_iou = float(ckpt.get("val_metrics", {}).get("mean_iou_foreground", -1.0))
        if log_path.exists():
            old = pd.read_csv(log_path)
            rows = old[old["epoch"] < start_epoch].to_dict("records")
        print(f"resumed from epoch {start_epoch - 1}; best val IoU so far {best_iou:.4f}")

    for epoch in range(start_epoch, epochs + 1):
        started = time.time()
        train_metrics, _ = run_epoch(model, train_loader, criterion, device,
                                     n_classes, optimizer)
        val_metrics, _ = run_epoch(model, val_loader, criterion, device, n_classes)
        seconds = time.time() - started

        row = {
            "epoch": epoch,
            "train_loss": round(train_metrics["loss"], 5),
            "train_iou_fg": round(train_metrics["mean_iou_foreground"], 5),
            "train_pixel_accuracy": round(train_metrics["pixel_accuracy"], 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_iou_fg": round(val_metrics["mean_iou_foreground"], 5),
            "val_pixel_accuracy": round(val_metrics["pixel_accuracy"], 5),
            "seconds": round(seconds, 1),
        }
        rows.append(row)
        pd.DataFrame(rows, columns=LOG_COLUMNS).to_csv(log_path, index=False)

        print(f"epoch {epoch}/{epochs} | train loss {row['train_loss']:.4f} "
              f"iou {row['train_iou_fg']:.4f} | val loss {row['val_loss']:.4f} "
              f"iou {row['val_iou_fg']:.4f} | {row['seconds']}s")

        save_checkpoint(MODELS_DIR / "last_model.pt", model, optimizer, epoch,
                        config, val_metrics)
        if val_metrics["mean_iou_foreground"] > best_iou:
            best_iou = val_metrics["mean_iou_foreground"]
            save_checkpoint(MODELS_DIR / "best_model.pt", model, optimizer, epoch,
                            config, val_metrics, include_optimizer=False)
            print(f"  saved new best checkpoint (val foreground IoU {best_iou:.4f})")

    plot_curves(rows, FIGURES_DIR / "training_curves.png")
    print(f"\nlog     : {log_path}")
    print(f"best    : {MODELS_DIR / 'best_model.pt'} (val foreground IoU {best_iou:.4f})")
    print(f"curves  : {FIGURES_DIR / 'training_curves.png'}")
    print("Next   : python src/evaluate.py")


if __name__ == "__main__":
    main()
