"""
PyTorch dataset for the existing oil-spill SAR tiles.

Reads the dataset's own split CSVs (see utils.load_split), so we never guess
filenames. Images are resized to 256x256 by default; masks use nearest-neighbour
so class values are never blended.

Two label modes are supported, both taken from the real masks:
  * binary : 0 = SEA, 1 = SLICK   (values 1 and 2 merged; matches the dataset's
             published benchmark protocol, which scores `mask > 0`)
  * three  : 0 = SEA, 1 = OIL SPILL, 2 = SEEPAGE  (the dataset's real classes)

Nothing is duplicated on disk: images are read in place on every access.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import SLICK_VALUES, class_names_for, load_split, num_classes_for  # noqa: E402

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


# --------------------------------------------------------------------------- #
# Low-level readers (shared with predict.py and the Streamlit app)
# --------------------------------------------------------------------------- #
def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image as HxWx3 uint8 RGB."""
    path = Path(path)
    if path.suffix.lower() in {".tif", ".tiff"}:
        return read_rgb_from_geotiff(path)
    data = np.asarray(cv2.imread(str(path), cv2.IMREAD_COLOR))
    if data is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGB)


def _stretch_to_uint8(band: np.ndarray) -> np.ndarray:
    """Percentile stretch a SAR band to 0-255 (GeoTIFFs are not 8-bit photos)."""
    band = band.astype(np.float32)
    lo, hi = np.percentile(band, [2, 98])
    if hi <= lo:
        lo, hi = float(band.min()), float(band.max())
    if hi <= lo:
        return np.zeros_like(band, dtype=np.uint8)
    return (np.clip((band - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def raster_to_rgb(ds) -> np.ndarray:
    """Convert an open rasterio dataset to HxWx3 uint8 RGB.

    1 band is replicated to 3; more than 3 bands use the first 3. SAR bands are
    not 8-bit photos, so each is percentile-stretched.
    """
    if ds.count == 1:
        band = _stretch_to_uint8(ds.read(1))
        return np.stack([band] * 3, axis=-1)
    bands = [_stretch_to_uint8(ds.read(i + 1)) for i in range(min(3, ds.count))]
    if len(bands) == 2:
        bands.append(bands[-1])
    return np.stack(bands, axis=-1)


def read_rgb_from_geotiff(path: str | Path) -> np.ndarray:
    """Read a GeoTIFF as RGB: 1 band is replicated, >3 bands use the first 3."""
    import rasterio

    with rasterio.open(path) as ds:
        return raster_to_rgb(ds)


def read_mask(path: str | Path) -> np.ndarray:
    """Read a mask as HxW int64 with values 0/1/2 preserved."""
    data = np.asarray(cv2.imread(str(path), cv2.IMREAD_UNCHANGED))
    if data is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    if data.ndim == 3:  # an RGB mask slipped in: keep only the red channel
        data = data[:, :, 0]
    return data.astype(np.int64)


# --------------------------------------------------------------------------- #
# Augmentation
# --------------------------------------------------------------------------- #
def build_train_transforms():
    """Flips, 90-degree rotations, small rotation, mild brightness and noise."""
    import albumentations as A

    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Rotate(limit=15, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=0.1, contrast_limit=0.1, p=0.3
            ),
        ]
    )


def add_gaussian_noise(image: np.ndarray, rng: np.random.Generator,
                       sigma: float = 6.0) -> np.ndarray:
    """Light noise on the 0-255 image (kept in NumPy so it is version-proof)."""
    noise = rng.normal(0.0, sigma, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class OilSpillDataset(Dataset):
    """One sample = one 800x600 tile + its mask, resized to `image_size`."""

    def __init__(
        self,
        dataframe,
        image_size: int = 256,
        mode: str = "binary",
        train: bool = False,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        noise_p: float = 0.2,
    ) -> None:
        if mode not in {"binary", "three"}:
            raise ValueError("mode must be 'binary' or 'three'")
        self.df = dataframe.reset_index(drop=True)
        self.image_size = int(image_size)
        self.mode = mode
        self.train = train
        self.mean = IMAGENET_MEAN if mean is None else np.asarray(mean, np.float32)
        self.std = IMAGENET_STD if std is None else np.asarray(std, np.float32)
        self.noise_p = noise_p
        self.transform = build_train_transforms() if train else None
        self.rng = np.random.default_rng(0)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        image = read_rgb(row["image_path"])
        mask = read_mask(row["mask_path"])

        image = cv2.resize(
            image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR
        )
        mask = cv2.resize(
            mask, (self.image_size, self.image_size),
            interpolation=cv2.INTER_NEAREST,
        )

        if self.transform is not None:
            out = self.transform(image=image, mask=mask)
            image, mask = out["image"], out["mask"]
            if self.noise_p and self.rng.random() < self.noise_p:
                image = add_gaussian_noise(image, self.rng)

        if self.mode == "binary":
            target = np.isin(mask, SLICK_VALUES).astype(np.int64)
        else:
            target = np.clip(mask, 0, num_classes_for("three") - 1).astype(np.int64)

        image = image.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        image = np.transpose(image, (2, 0, 1))  # HWC -> CHW

        return (
            torch.from_numpy(np.ascontiguousarray(image)),
            torch.from_numpy(target),
            str(row["sample_id"]),
        )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_dataset(dataset_root: Path, split: str, image_size: int = 256,
                 mode: str = "binary", train: bool = False, limit: int | None = None):
    df = load_split(dataset_root, split)
    if limit:
        df = df.head(limit)
    return OilSpillDataset(df, image_size=image_size, mode=mode, train=train)


def make_loader(dataset: OilSpillDataset, batch_size: int, shuffle: bool,
                num_workers: int = 0) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def class_pixel_counts(dataset_root: Path, mode: str = "binary",
                       limit: int | None = None) -> np.ndarray:
    """Count pixels per class on the train split, for CE class weights."""
    df = load_split(dataset_root, "train")
    if limit:
        df = df.head(limit)
    n_classes = num_classes_for(mode)
    counts = np.zeros(n_classes, dtype=np.float64)
    for path in df["mask_path"]:
        mask = read_mask(path)
        values = np.isin(mask, SLICK_VALUES).astype(np.int64) if mode == "binary" \
            else np.clip(mask, 0, n_classes - 1)
        counts += np.bincount(values.ravel(), minlength=n_classes)[:n_classes]
    return counts


def dataset_class_names(mode: str) -> dict[int, str]:
    return class_names_for(mode)


def describe_splits(dataset_root: Path) -> list[dict]:
    """Small summary used by preprocess.py / the sanity output."""
    rows: list[dict] = []
    for split in ("train", "val", "test"):
        df = load_split(dataset_root, split)
        slick = 0
        pixels = 0
        slick_pixels = 0
        for path in df["mask_path"]:
            mask = read_mask(path)
            slick += int(np.isin(mask, SLICK_VALUES).any())
            pixels += mask.size
            slick_pixels += int(np.isin(mask, SLICK_VALUES).sum())
        rows.append(
            {
                "split": split,
                "tiles": len(df),
                "tiles_with_slick": slick,
                "slick_pixel_fraction": slick_pixels / max(pixels, 1),
            }
        )
    return rows


__all__: Iterable[str] = [
    "OilSpillDataset",
    "add_gaussian_noise",
    "build_train_transforms",
    "class_pixel_counts",
    "dataset_class_names",
    "describe_splits",
    "make_dataset",
    "make_loader",
    "read_mask",
    "read_rgb",
    "read_rgb_from_geotiff",
]
