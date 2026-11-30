"""
Stage 5 - evaluation on the held-out test split.

Writes REAL numbers computed from the checkpoint. Nothing is hard-coded.

Outputs
-------
outputs/results/metrics_summary.csv     accuracy, mean IoU, foreground IoU, loss
outputs/results/per_class_metrics.csv   IoU / precision / recall / F1 per class
outputs/results/confusion_matrix.csv    global pixel confusion matrix
outputs/figures/confusion_matrix.png
outputs/figures/test_predictions.png

Usage
-----
    python src/evaluate.py
    python src/evaluate.py --split val --checkpoint outputs/models/best_model.pt
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    make_dataset,
    make_loader,
)
from model import build_criterion  # noqa: E402
from predict import colorize_mask, load_model  # noqa: E402
from train import run_epoch  # noqa: E402
from utils import (  # noqa: E402
    FIGURES_DIR,
    RESULTS_DIR,
    class_names_for,
    ensure_dirs,
    get_dataset_root,
)


def plot_confusion(conf: np.ndarray, names: dict[int, str], out_path: Path) -> None:
    labels = [names[i] for i in sorted(names)]
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(conf, cmap="Purples")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("ground truth")
    ax.set_title("Pixel confusion matrix (test split)")
    for i in range(conf.shape[0]):
        for j in range(conf.shape[1]):
            ax.text(j, i, f"{conf[i, j]:,}", ha="center", va="center",
                    fontsize=8, color="black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


@torch.no_grad()
def prediction_grid(model, dataset, device, mode: str, out_path: Path,
                    n: int = 3) -> None:
    n = min(n, len(dataset))
    fig, axes = plt.subplots(n, 3, figsize=(9, 2.9 * n))
    if n == 1:
        axes = np.expand_dims(axes, 0)

    for row_axes, index in zip(axes, range(n)):
        image_t, mask_t, sample_id = dataset[index]
        logits = model(image_t.unsqueeze(0).to(device))
        pred = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        truth = mask_t.numpy().astype(np.uint8)
        image = (image_t.permute(1, 2, 0).numpy() * IMAGENET_STD + IMAGENET_MEAN)
        image = np.clip(image, 0, 1)

        row_axes[0].imshow(image)
        row_axes[0].set_title(f"{sample_id}", fontsize=8)
        row_axes[1].imshow(colorize_mask(truth, mode))
        row_axes[1].set_title("ground truth", fontsize=8)
        row_axes[2].imshow(colorize_mask(pred, mode))
        row_axes[2].set_title("prediction", fontsize=8)
        for ax in row_axes:
            ax.axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained checkpoint")
    parser.add_argument("--checkpoint", default=str(
        RESULTS_DIR.parent / "models" / "best_model.pt"))
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model, config, payload = load_model(args.checkpoint, device)
    mode = config["mode"]
    image_size = config["image_size"]
    n_classes = int(config["num_classes"])
    names = class_names_for(mode)
    root = get_dataset_root()

    dataset = make_dataset(root, args.split, image_size, mode, train=False,
                           limit=args.limit)
    loader = make_loader(dataset, args.batch_size, False, args.num_workers)
    criterion = build_criterion(None, n_classes, device, use_class_weights=False)

    print(f"checkpoint : {args.checkpoint} (trained epoch {payload.get('epoch')})")
    print(f"split      : {args.split} ({len(dataset)} tiles)")
    metrics, conf = run_epoch(model, loader, criterion, device, n_classes)

    summary_rows = [
        {"metric": "pixel_accuracy", "value": metrics["pixel_accuracy"]},
        {"metric": "mean_iou", "value": metrics["mean_iou"]},
        {"metric": "foreground_iou", "value": metrics["mean_iou_foreground"]},
        {"metric": "loss_uniform_weights", "value": metrics["loss"]},
        {"metric": "tiles", "value": len(dataset)},
    ]
    summary = pd.DataFrame(summary_rows)
    summary["checkpoint"] = str(args.checkpoint)
    summary["split"] = args.split
    summary["evaluated_at"] = dt.datetime.now().isoformat(timespec="seconds")
    summary.to_csv(RESULTS_DIR / "metrics_summary.csv", index=False)

    per_class = pd.DataFrame(metrics["per_class"])
    per_class["class_id"] = list(names.keys())
    per_class = per_class[["class_id", "class", "pixels", "iou", "precision",
                           "recall", "f1"]]
    per_class.to_csv(RESULTS_DIR / "per_class_metrics.csv", index=False)

    conf_df = pd.DataFrame(
        conf,
        index=[f"true_{names[i]}" for i in sorted(names)],
        columns=[f"pred_{names[i]}" for i in sorted(names)],
    )
    conf_df.to_csv(RESULTS_DIR / "confusion_matrix.csv")

    plot_confusion(conf, names, FIGURES_DIR / "confusion_matrix.png")
    prediction_grid(model, dataset, device, mode,
                    FIGURES_DIR / "test_predictions.png")

    print("\nper-class:")
    print(f"  {'class':<12}{'pixels':>12}{'IoU':>8}{'precision':>11}"
          f"{'recall':>9}{'F1':>8}")
    for row in metrics["per_class"]:
        print(f"  {row['class']:<12}{row['pixels']:>12,d}{row['iou']:>8.4f}"
              f"{row['precision']:>11.4f}{row['recall']:>9.4f}{row['f1']:>8.4f}")
    print("\nsummary:")
    print(f"  pixel accuracy  : {metrics['pixel_accuracy']:.4f}")
    print(f"  mean IoU        : {metrics['mean_iou']:.4f}")
    print(f"  foreground IoU  : {metrics['mean_iou_foreground']:.4f}")
    print(f"  loss (uniform)  : {metrics['loss']:.4f}")
    print(f"\nsaved: {RESULTS_DIR / 'metrics_summary.csv'}")
    print(f"saved: {RESULTS_DIR / 'per_class_metrics.csv'}")
    print(f"saved: {RESULTS_DIR / 'confusion_matrix.csv'}")
    print(f"saved: {FIGURES_DIR / 'confusion_matrix.png'}")
    print(f"saved: {FIGURES_DIR / 'test_predictions.png'}")
    print("\nNext: streamlit run app/app.py")


if __name__ == "__main__":
    main()
