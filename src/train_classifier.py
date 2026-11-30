"""
Stage 1 training - the scene-level CNN (OIL SPILL vs SEEPAGE look-alike).

Uses only the existing dataset: 159 of the 173 tiles have a single slick type in
their masks and become the training data (58 oil / 43 seepage in train, 23 / 16
in val, 16 / 3 in test). The 14 tiles whose masks mix both types are held out of
training and reported, never relabelled.

Examples
--------
    python src/train_classifier.py --epochs 25
    python src/train_classifier.py --smoke      # 3 epochs, quick sanity check

Outputs
-------
outputs/models/scene_cnn.pt                  best CNN by validation macro F1
outputs/results/classifier_metrics.csv       accuracy / F1 for val and test
outputs/results/classifier_per_class.csv     precision, recall, F1 per class
outputs/results/classifier_confusion.csv     test confusion matrix
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classifier import (  # noqa: E402
    SCENE_CLASSES,
    build_scene_cnn,
    count_parameters,
    scene_labels,
)
from dataset import build_train_transforms, read_rgb  # noqa: E402
from classifier import prepare_tile  # noqa: E402
from utils import MODELS_DIR, RESULTS_DIR, ensure_dirs, get_dataset_root  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SceneDataset(Dataset):
    """One sample = one tile, resized to `image_size`, with its scene class."""

    def __init__(self, frame: pd.DataFrame, image_size: int = 256,
                 train: bool = False) -> None:
        self.frame = frame.reset_index(drop=True)
        self.image_size = int(image_size)
        self.transform = build_train_transforms() if train else None
        self.rng = np.random.default_rng(0)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image = read_rgb(row["image_path"])
        # Resize first: augmenting the full 800x600 tile is several times slower
        # and gives the same 256x256 input to the network.
        image = cv2.resize(image, (self.image_size, self.image_size),
                           interpolation=cv2.INTER_LINEAR)
        if self.transform is not None:
            image = self.transform(image=image)["image"]
            if self.rng.random() < 0.2:
                noise = self.rng.normal(0.0, 6.0, image.shape)
                image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        tensor = prepare_tile(image, self.image_size)[0]
        return tensor, int(row["class_id"]), str(row["sample_id"])


def class_weights(frame: pd.DataFrame, num_classes: int, device) -> torch.Tensor:
    counts = np.bincount(frame["class_id"].to_numpy(), minlength=num_classes).astype(float)
    counts = np.clip(counts, 1.0, None)
    weights = counts.sum() / (num_classes * counts)
    print("class weights:", [round(float(w), 3) for w in weights])
    return torch.tensor(weights, dtype=torch.float32, device=device)


def run_epoch(model, loader, criterion, device, optimizer=None) -> dict:
    training = optimizer is not None
    model.train(training)
    loss_sum, seen, correct = 0.0, 0, 0
    confusion = np.zeros((len(SCENE_CLASSES), len(SCENE_CLASSES)), dtype=np.int64)

    for images, targets, _ in loader:
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        loss_sum += float(loss.item()) * images.size(0)
        seen += images.size(0)
        predicted = logits.argmax(dim=1)
        correct += int((predicted == targets).sum())
        for t, p in zip(targets.cpu().numpy(), predicted.cpu().numpy()):
            confusion[t, p] += 1

    per_class = []
    for cls in range(len(SCENE_CLASSES)):
        tp = confusion[cls, cls]
        fp = confusion[:, cls].sum() - tp
        fn = confusion[cls, :].sum() - tp
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        per_class.append({"class_id": cls, "class": SCENE_CLASSES[cls],
                          "precision": float(precision), "recall": float(recall),
                          "f1": float(f1), "support": int(confusion[cls, :].sum())})
    macro_f1 = float(np.mean([r["f1"] for r in per_class]))
    return {
        "loss": loss_sum / max(seen, 1),
        "accuracy": correct / max(seen, 1),
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion": confusion,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the scene-level CNN")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--smoke", action="store_true", help="3 epochs, tiny subset")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    ensure_dirs()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = get_dataset_root()
    labels = scene_labels(root)
    print(f"dataset : {root}")
    print(f"device  : {device}")
    print("label counts (all tiles):")
    print(labels.groupby("label").size().to_string())

    usable = labels[labels["class_id"] >= 0].copy()
    print(f"trainable tiles: {len(usable)} of {len(labels)} "
          f"(mixed-signature tiles are held out, not relabelled)")

    train_frame = usable[usable["split"] == "train"]
    val_frame = usable[usable["split"] == "val"]
    test_frame = usable[usable["split"] == "test"]
    epochs = 3 if args.smoke else args.epochs
    if args.smoke:
        train_frame = train_frame.head(24)
        val_frame = val_frame.head(12)

    print(f"tiles   : {len(train_frame)} train / {len(val_frame)} val / "
          f"{len(test_frame)} test")
    print(f"epochs  : {epochs}")

    train_loader = DataLoader(
        SceneDataset(train_frame, args.image_size, train=True),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(
        SceneDataset(val_frame, args.image_size),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_scene_cnn(arch="resnet18", pretrained=True).to(device)
    print(f"arch    : ResNet18 (ImageNet-initialised), {count_parameters(model):,} params")
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(train_frame, len(SCENE_CLASSES), device), label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    config = {
        "arch": "resnet18",
        "num_classes": len(SCENE_CLASSES),
        "class_names": {int(k): v for k, v in SCENE_CLASSES.items()},
        "image_size": args.image_size,
        "in_channels": 3,
        "dropout": 0.5,
        "architecture": "ResNet18 (ImageNet weights) / dropout0.5 / linear 2 / softmax",
        "dataset_root": str(root),
        "label_rule": "share of oil-spill mask pixels: >=0.90 OIL SPILL, <=0.10 SEEPAGE; "
                      "in between = MIXED (excluded from training)",
        "train_tiles": int(len(train_frame)),
        "val_tiles": int(len(val_frame)),
        "epochs": epochs,
    }

    checkpoint_path = MODELS_DIR / "scene_cnn.pt"
    log_rows: list[dict] = []
    best_f1 = -1.0

    for epoch in range(1, epochs + 1):
        started = time.time()
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        seconds = time.time() - started
        log_rows.append({
            "epoch": epoch,
            "train_loss": round(train_metrics["loss"], 4),
            "train_accuracy": round(train_metrics["accuracy"], 4),
            "val_loss": round(val_metrics["loss"], 4),
            "val_accuracy": round(val_metrics["accuracy"], 4),
            "val_macro_f1": round(val_metrics["macro_f1"], 4),
            "seconds": round(seconds, 1),
        })
        pd.DataFrame(log_rows).to_csv(RESULTS_DIR / "classifier_train_log.csv", index=False)
        print(f"epoch {epoch}/{epochs} | train loss {train_metrics['loss']:.4f} "
              f"acc {train_metrics['accuracy']:.3f} | val loss {val_metrics['loss']:.4f} "
              f"acc {val_metrics['accuracy']:.3f} f1 {val_metrics['macro_f1']:.3f} | "
              f"{seconds:.0f}s")

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "config": config,
                    "val_metrics": {k: v for k, v in val_metrics.items()
                                    if k not in {"per_class", "confusion"}},
                    "val_per_class": val_metrics["per_class"],
                },
                checkpoint_path,
            )
            print(f"  saved new best CNN (val macro F1 {best_f1:.3f})")

    # ------------------------------------------------------------------ #
    # Final evaluation with the best checkpoint
    # ------------------------------------------------------------------ #
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state"])
    model.eval()

    summary_rows = [
        {"scope": "model", "metric": "train_tiles", "value": len(train_frame)},
        {"scope": "model", "metric": "val_tiles", "value": len(val_frame)},
        {"scope": "model", "metric": "test_tiles", "value": len(test_frame)},
        {"scope": "model", "metric": "parameters", "value": count_parameters(model)},
        {"scope": "model", "metric": "epochs", "value": epochs},
        {"scope": "model", "metric": "mixed_tiles_excluded",
         "value": int((labels["class_id"] < 0).sum())},
    ]
    per_class_rows: list[dict] = []

    for split, frame in (("val", val_frame), ("test", test_frame)):
        if not len(frame):
            continue
        loader = DataLoader(SceneDataset(frame, args.image_size),
                            batch_size=args.batch_size, shuffle=False)
        metrics = run_epoch(model, loader, criterion, device)
        summary_rows += [
            {"scope": split, "metric": "accuracy", "value": round(metrics["accuracy"], 4)},
            {"scope": split, "metric": "macro_f1", "value": round(metrics["macro_f1"], 4)},
            {"scope": split, "metric": "loss", "value": round(metrics["loss"], 4)},
        ]
        for row in metrics["per_class"]:
            per_class_rows.append({"split": split, **row})
        pd.DataFrame(metrics["confusion"],
                     index=[f"true_{SCENE_CLASSES[i]}" for i in range(len(SCENE_CLASSES))],
                     columns=[f"pred_{SCENE_CLASSES[i]}" for i in range(len(SCENE_CLASSES))]
                     ).to_csv(RESULTS_DIR / f"classifier_confusion_{split}.csv")
        print(f"\n{split} on {len(frame)} tiles: accuracy {metrics['accuracy']:.3f}  "
              f"macro F1 {metrics['macro_f1']:.3f}")
        for row in metrics["per_class"]:
            print(f"  {row['class']:<12} precision {row['precision']:.3f}  "
                  f"recall {row['recall']:.3f}  f1 {row['f1']:.3f}  "
                  f"support {row['support']}")

    pd.DataFrame(summary_rows).to_csv(RESULTS_DIR / "classifier_metrics.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(RESULTS_DIR / "classifier_per_class.csv", index=False)

    print(f"\ncheckpoint : {checkpoint_path}")
    print(f"metrics    : {RESULTS_DIR / 'classifier_metrics.csv'}")
    print(f"per class  : {RESULTS_DIR / 'classifier_per_class.csv'}")
    print("Next       : python src/train.py   (the U-Net stage, if not trained yet)")


if __name__ == "__main__":
    main()
