"""
Stage 2 - dataset inspection and visualisation.

Does NOT copy or rewrite the dataset. It reads the split CSVs, prints the real
class inventory, and saves a figure of image / mask / overlay triplets so you
can confirm the pairing and labels by eye.

Examples
--------
    python src/preprocess.py --help
    python src/preprocess.py --split train --n 6
    python src/preprocess.py --split test --n 8 --classes three
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import describe_splits, make_dataset, read_mask, read_rgb  # noqa: E402
from utils import (  # noqa: E402
    FIGURES_DIR,
    SLICK_VALUES,
    class_names_for,
    ensure_dirs,
    get_dataset_root,
    load_split,
)


def colorize(mask: np.ndarray, mode: str, sea=(235, 235, 240)) -> np.ndarray:
    """Small local colour map (kept here so preprocess has no extra deps)."""
    palette = {1: (0, 170, 170)} if mode == "binary" else {1: (0, 170, 170), 2: (220, 40, 40)}
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    out[...] = sea
    for cls, color in palette.items():
        out[mask == cls] = color
    return out


def display_name(value: int, mode: str) -> str:
    """Label a raw mask value for printing.

    In binary mode both raw values 1 (oil spill) and 2 (seepage) are a slick,
    so raw 2 is shown as SLICK instead of a meaningless '?'.
    """
    if mode == "binary":
        return "SEA" if value == 0 else "SLICK"
    return class_names_for(mode).get(value, "?")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect the SAR tiles and save an image/mask preview grid")
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--n", type=int, default=6, help="number of triplets to draw")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--classes", choices=["binary", "three"], default="binary")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    ensure_dirs()
    root = get_dataset_root()
    names = class_names_for(args.classes)
    print(f"dataset root : {root}")
    print(f"classes      : {names}")

    print("\nSplit summary (read from the dataset's own masks):")
    for row in describe_splits(root):
        print(f"  {row['split']:5s} {row['tiles']:4d} tiles | "
              f"{row['tiles_with_slick']:4d} contain slick | "
              f"slick pixels {row['slick_pixel_fraction']:.3%}")

    df = load_split(root, args.split)
    picked = df.head(args.n)
    print(f"\nDrawing {len(picked)} pair(s) from '{args.split}':")

    fig, axes = plt.subplots(len(picked), 3, figsize=(9, 2.6 * len(picked)))
    if len(picked) == 1:
        axes = np.expand_dims(axes, 0)

    for axis_row, (_, row) in zip(axes, picked.iterrows()):
        image = read_rgb(row["image_path"])
        mask = read_mask(row["mask_path"])
        slick = np.isin(mask, SLICK_VALUES)

        axis_row[0].imshow(image)
        axis_row[0].set_title(f"{row['sample_id']}  image", fontsize=8)
        axis_row[1].imshow(colorize(mask, args.classes))
        axis_row[1].set_title(f"mask  slick={slick.mean():.2%}", fontsize=8)
        overlay = image.copy()
        overlay[slick] = (0.5 * overlay[slick] + 0.5 * np.array([255, 40, 40])).astype(np.uint8)
        axis_row[2].imshow(overlay)
        axis_row[2].set_title("slick overlay", fontsize=8)
        for ax in axis_row:
            ax.axis("off")

        values, counts = np.unique(mask, return_counts=True)
        detail = ", ".join(
            f"{int(v)}={display_name(int(v), args.classes)}:{c / mask.size:.3%}"
            for v, c in zip(values, counts)
        )
        print(f"  {row['sample_id']:<18} {detail}")

    fig.tight_layout()
    out_path = Path(args.out) if args.out else FIGURES_DIR / f"preview_{args.split}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"\nsaved: {out_path}")
    print("Masks are read in place from the dataset; nothing was copied.")


if __name__ == "__main__":
    main()
