"""
STAGE 1 sanity check.

Run this before anything else. It verifies that:
  * the virtual environment is the one we expect (Python >= 3.10),
  * PyTorch, OpenCV, NumPy and the other libraries import,
  * the existing dataset is found and readable,
  * image/mask pairs really exist and have the shape/values we assume,
  * the train/val/test split files are consistent (no leftover overlap).

Usage:
    python src/check_env.py
    python src/check_env.py --samples 10   # inspect more pairs

It does not train, download or copy anything.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from utils import CLASS_NAMES, SLICK_VALUES, ensure_dirs, get_dataset_root, load_split


def section(title: str) -> None:
    print(f"\n{'=' * 62}\n{title}\n{'=' * 62}")


def check_python() -> None:
    section("Python environment")
    print(f"executable : {sys.executable}")
    print(f"version    : {sys.version.split()[0]}")
    if sys.version_info < (3, 10):
        raise SystemExit("ERROR: Python 3.10+ is required.")
    if ".venv" not in sys.executable and "venv" not in sys.executable:
        print("WARNING: this does not look like a virtual-environment "
              "interpreter. Did you activate .venv?")
    print("OK")


def check_libraries() -> None:
    section("Libraries")
    import albumentations as A
    import cv2
    import matplotlib
    import pandas
    import sklearn
    import torch
    import torchvision
    from PIL import Image  # noqa: F401

    print(f"torch      : {torch.__version__}  (cuda available: {torch.cuda.is_available()})")
    print(f"torchvision: {torchvision.__version__}")
    print(f"opencv     : {cv2.__version__}")
    print(f"numpy      : {np.__version__}")
    print(f"pandas     : {pandas.__version__}")
    print(f"sklearn    : {sklearn.__version__}")
    print(f"albumentations: {A.__version__}")
    print(f"matplotlib : {matplotlib.__version__}")

    try:
        import segmentation_models_pytorch as smp

        print(f"smp        : {smp.__version__}")
    except Exception as exc:  # pragma: no cover - diagnostic only
        raise SystemExit(f"ERROR: segmentation-models-pytorch failed to import: {exc}")

    try:
        import rasterio

        print(f"rasterio   : {rasterio.__version__}")
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"WARNING: rasterio not available ({exc}). GeoTIFF support will be off.")

    try:
        import streamlit

        print(f"streamlit  : {streamlit.__version__}")
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"WARNING: streamlit not available ({exc}). The web app will not start.")

    print("OK")


def check_dataset(split_sizes_expected: dict[str, int], n_samples: int) -> None:
    from PIL import Image

    section("Dataset discovery")
    root = get_dataset_root()
    print(f"dataset root: {root}")
    print(f"classes     : {CLASS_NAMES}")
    print("OK")

    section("Split files")
    sizes = {}
    frames = {}
    for split in ("train", "val", "test"):
        df = load_split(root, split)
        frames[split] = df
        sizes[split] = len(df)
        print(f"{split:5s}: {len(df):3d} samples  "
              f"(expected {split_sizes_expected[split]})")

    for split, expected in split_sizes_expected.items():
        if sizes[split] != expected:
            print(f"WARNING: {split} has {sizes[split]} rows, expected {expected}.")

    # Leakage check: no shared sample_id or shared source image across splits.
    ids = {s: set(frames[s]["sample_id"]) for s in frames}
    groups = {
        s: {str(sid).rsplit("_TILE_", 1)[0] for sid in ids[s]} for s in frames
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = ids[a] & ids[b]
        group_overlap = groups[a] & groups[b]
        print(f"{a}/{b}: {len(overlap)} shared sample ids, "
              f"{len(group_overlap)} shared source images")
        if overlap or group_overlap:
            print("WARNING: possible data leakage between these splits.")
    print("OK")

    section(f"Inspecting {n_samples} image/mask pair(s)")
    pooled = Counter()
    for split, df in frames.items():
        subset = df.head(max(1, n_samples // 3))
        print(f"\n-- {split} --")
        for _, row in subset.iterrows():
            img = np.asarray(Image.open(row["image_path"]))
            mask = np.asarray(Image.open(row["mask_path"]))
            values = sorted(np.unique(mask).tolist())
            slick_frac = float(np.isin(mask, SLICK_VALUES).mean())
            for value, count in zip(*np.unique(mask, return_counts=True)):
                pooled[int(value)] += int(count)
            print(
                f"{row['sample_id']:<18} image{img.shape} dtype={img.dtype} "
                f"| mask{mask.shape} values={values} slick={slick_frac:.2%}"
            )
            if img.shape[:2] != mask.shape[:2]:
                raise SystemExit(
                    f"ERROR: image and mask resolution differ for {row['sample_id']}"
                )
            unexpected = set(values) - set(CLASS_NAMES)
            if unexpected:
                print(f"WARNING: unexpected mask values {sorted(unexpected)}")

    section("Label summary (all inspected pixels)")
    total = sum(pooled.values()) or 1
    print(f"{'value':>5}  {'class':<12}{'pixels':>12}  {'share':>9}")
    for value in sorted(pooled):
        print(f"{value:>5}  {CLASS_NAMES.get(value, 'UNKNOWN'):<12}"
              f"{pooled[value]:>12,d}  {pooled[value] / total:9.3%}")
    print("\nSLICK = values 1 (OIL SPILL) and 2 (SEEPAGE). The dataset card says")
    print("'binary 0/1' but the masks are really 3-valued; value 2 is a real class,")
    print("confirmed by pipeline_classical/scripts/compare_to_ground_truth.py.")
    print("OK")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 environment sanity check")
    parser.add_argument("--samples", type=int, default=6,
                        help="number of image/mask pairs to inspect (default 6)")
    args = parser.parse_args()

    ensure_dirs()
    check_python()
    check_libraries()
    # Expected row counts from the dataset's own splits.
    check_dataset({"train": 108, "val": 43, "test": 22}, args.samples)

    section("STAGE 1 CHECK PASSED")
    print("Environment, libraries and dataset access all look correct.")
    print("Next (Stage 2): python src/preprocess.py --help")


if __name__ == "__main__":
    main()


# Keep pathlib import used even when typing helpers change.
_ = Path
