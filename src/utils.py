"""
Shared configuration and small helpers for the oil-spill project.

Everything path-related lives here so the rest of the code never hard-codes
a dataset location. The dataset is used IN PLACE (it is never copied).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

import pandas as pd

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
# src/utils.py -> parents[1] is the project root (OIL_SPILL_PROJECT)
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]

DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
PROCESSED_DIR: Final[Path] = DATA_DIR / "processed"
SAMPLES_DIR: Final[Path] = DATA_DIR / "samples"

OUTPUTS_DIR: Final[Path] = PROJECT_ROOT / "outputs"
MODELS_DIR: Final[Path] = OUTPUTS_DIR / "models"
FIGURES_DIR: Final[Path] = OUTPUTS_DIR / "figures"
RESULTS_DIR: Final[Path] = OUTPUTS_DIR / "results"

# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
# The dataset this project was built against:
#   Oil Spill Segmentation Dataset (800x600), Sentinel-1 SAR, Gulf of Mexico.
# Layout:
#   IMAGES/IMG-RGB/IMG_01_TILE_001.png          (800x600 RGB)
#   IMAGES/LABELS-1D/IMG_01_TILE_001_1D.png     (800x600, 0=SEA 1=SLICK)
#   RASTER/IMG-TIFF/16-BIT/IMG_01_TILE_001.tiff (GeoTIFF, 66 of 173 tiles)
#   splits/{train,val,test}.csv                 (108 / 43 / 22 rows)
DATASET_CANDIDATES: Final[tuple[Path, ...]] = (
    DATA_DIR / "raw" / "oilspill-detection-dataset",
    PROJECT_ROOT / ".freebuff" / "oilspill-detection-dataset",
)


def get_dataset_root() -> Path:
    """Return the folder holding the existing dataset (never copies it).

    Resolution order:
      1. OILSPILL_DATASET_ROOT environment variable
      2. data/raw/oilspill-detection-dataset
      3. .freebuff/oilspill-detection-dataset (where it currently lives)
    """
    env = os.environ.get("OILSPILL_DATASET_ROOT")
    candidates = ([Path(env).expanduser()] if env else []) + list(DATASET_CANDIDATES)
    for candidate in candidates:
        if (candidate / "splits" / "train.csv").is_file():
            return candidate.resolve()
    tried = "\n  ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "Could not find the dataset. Looked for splits/train.csv in:\n  "
        f"{tried}\n"
        "Set OILSPILL_DATASET_ROOT to the dataset folder if it lives elsewhere."
    )


def load_split(dataset_root: Path, split: str) -> pd.DataFrame:
    """Load splits/{train,val,test}.csv and resolve every path to absolute.

    The CSV stores repository-relative paths, so we join them onto the
    dataset root rather than assuming any naming convention ourselves.
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"split must be train/val/test, got {split!r}")

    csv_path = dataset_root / "splits" / f"{split}.csv"
    df = pd.read_csv(csv_path)
    required = {"sample_id", "image_path", "mask_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")

    df["image_path"] = df["image_path"].map(lambda p: str(dataset_root / p))
    df["mask_path"] = df["mask_path"].map(lambda p: str(dataset_root / p))

    bad = df.loc[
        ~df["image_path"].map(lambda p: Path(p).is_file())
        | ~df["mask_path"].map(lambda p: Path(p).is_file())
    ]
    if len(bad):
        raise FileNotFoundError(
            f"{len(bad)} sample(s) in {split} point to missing files, e.g.\n"
            f"{bad.head(3).to_string()}"
        )
    return df


# --------------------------------------------------------------------------- #
# Classes
# --------------------------------------------------------------------------- #
# VERIFIED against the actual masks and the dataset's own code
# (pipeline_classical/scripts/compare_to_ground_truth.py), which states:
#     "LABELS-1D pixel values are 0 (SEA) / 1 (OIL SPILL) / 2 (SEEPAGE);
#      both 1 and 2 count as SLICK"
# The DATASET_CARD's "0/1 binary" description is therefore incomplete: the
# masks are genuinely 3-valued, and value 2 is NOT noise. This project never
# invents a class: there is no "look-alike" label in this dataset.
CLASS_NAMES: Final[dict[int, str]] = {
    0: "SEA",
    1: "OIL SPILL",
    2: "SEEPAGE",
}
NUM_CLASSES: Final[int] = len(CLASS_NAMES)

# Both slick types collapse to one foreground class in binary mode.
SLICK_VALUES: Final[tuple[int, ...]] = (1, 2)

# Colour convention used by the dataset's own LABELS-RGB files.
CLASS_COLORS: Final[dict[int, tuple[int, int, int]]] = {
    0: (0, 0, 0),
    1: (0, 255, 255),
    2: (255, 0, 0),
}


def to_binary_mask(mask: "np.ndarray") -> "np.ndarray":
    """Collapse 0/1/2 masks to 0=SEA, 1=SLICK (binary segmentation mode)."""
    import numpy as np

    return (np.asarray(mask) > 0).astype(np.uint8)


# Binary mode merges OIL SPILL + SEEPAGE, matching the dataset's own benchmark
# protocol ("positive class = mask > 0").
CLASS_NAMES_BINARY: Final[dict[int, str]] = {0: "SEA", 1: "SLICK"}


def class_names_for(mode: str) -> dict[int, str]:
    """Class-name lookup for a label mode ('binary' or 'three')."""
    if mode == "binary":
        return dict(CLASS_NAMES_BINARY)
    if mode == "three":
        return dict(CLASS_NAMES)
    raise ValueError(f"unknown label mode {mode!r} (use 'binary' or 'three')")


def num_classes_for(mode: str) -> int:
    return len(class_names_for(mode))


def update_confusion(conf: "np.ndarray", pred: "np.ndarray",
                     target: "np.ndarray", num_classes: int) -> None:
    """Accumulate a global pixel confusion matrix in place."""
    import numpy as np

    valid = (target >= 0) & (target < num_classes)
    merged = num_classes * target[valid].astype(np.int64) + pred[valid].astype(np.int64)
    counts = np.bincount(merged, minlength=num_classes * num_classes)
    conf += counts.reshape(num_classes, num_classes)


def confusion_to_metrics(conf: "np.ndarray", class_names: dict[int, str]) -> dict:
    """IoU / precision / recall / F1 per class plus summary numbers."""
    import numpy as np

    conf = np.asarray(conf, dtype=np.float64)
    eps = 1e-9
    total = conf.sum()
    rows: list[dict] = []
    for cls, name in class_names.items():
        tp = conf[cls, cls]
        fp = conf[:, cls].sum() - tp
        fn = conf[cls, :].sum() - tp
        iou = tp / (tp + fp + fn + eps)
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        rows.append(
            {
                "class": name,
                "iou": float(iou),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "pixels": int(conf[cls, :].sum()),
            }
        )
    foreground = [rows[i]["iou"] for i in class_names if i != 0]
    return {
        "per_class": rows,
        "pixel_accuracy": float(np.trace(conf) / total) if total else 0.0,
        "mean_iou": float(np.mean([r["iou"] for r in rows])),
        "mean_iou_foreground": float(np.mean(foreground)) if foreground else 0.0,
    }


def ensure_dirs() -> None:
    for path in (DATA_DIR, PROCESSED_DIR, SAMPLES_DIR, OUTPUTS_DIR, MODELS_DIR,
                 FIGURES_DIR, RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
