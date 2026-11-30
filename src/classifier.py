"""
Stage 1 - scene-level CNN classifier (what kind of slick is this?).

The U-Net answers *where* slick pixels are. This CNN answers a different
question: is the slick in this scene a genuine **OIL SPILL** or a natural
**SEEPAGE** film? Natural seepage is the classic Sentinel-1 look-alike, and the
report's decision step needs exactly that distinction before anyone is told to
act.

Nothing here is invented:

* Labels come from the dataset's own three-valued masks
  (0 = SEA, 1 = OIL SPILL, 2 = SEEPAGE). For every tile the share of slick
  pixels that carry value 1 is measured. Tiles at or above
  ``OIL_SHARE_OIL`` are OIL SPILL, tiles at or below ``OIL_SHARE_SEEPAGE`` are
  SEEPAGE, and the few tiles that genuinely mix both keep their own MIXED
  label and are *excluded* from training (too few of them to learn from).
* There is no "no oil" class, because every tile in this dataset contains
  slick. Absence is decided by the U-Net stage, not by this CNN - see
  ``fuse_with_segmentation``.

The architecture is a ResNet18 initialised from ImageNet weights, with its
final layer replaced by a two-way softmax head. Training from scratch on ~100
tiles is what capped the first version at 0.74 validation macro F1; the
pretrained backbone converges to a much better decision boundary on the same
data. It still runs on CPU in about a quarter of a second per tile.

Every input - dataset PNG, uploaded JPG/PNG - goes through ``normalize_tile``
(per-channel 2nd-98th percentile stretch) before it reaches the network, so the
same scene always looks the same to the model regardless of how it was saved.

Exports used by ``train_classifier.py`` and the Streamlit app:
    SCENE_CLASSES, scene_labels, SceneCNN, build_scene_cnn,
    load_scene_cnn, predict_scene, fuse_with_segmentation
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import IMAGENET_MEAN, IMAGENET_STD, read_mask, read_rgb  # noqa: E402
from utils import get_dataset_root, load_split  # noqa: E402

# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
# Class order is fixed: index 0 = OIL SPILL (mask value 1), 1 = SEEPAGE (2).
SCENE_CLASSES: dict[int, str] = {0: "OIL SPILL", 1: "SEEPAGE"}

# Share of a tile's slick pixels that must be one type before the tile counts
# as that type. 10 % / 90 % was chosen after inspecting the actual distribution:
# it is bimodal at 0.0 (62 tiles) and 1.0 (95 tiles), with only 14 tiles in
# between - so these cut-offs separate real groups instead of slicing a
# continuum at an arbitrary point.
OIL_SHARE_OIL = 0.90
OIL_SHARE_SEEPAGE = 0.10

MIXED_LABEL = -1  # not trained on; kept so the app can say "mixed signature"


def tile_label(oil_px: int, seep_px: int) -> tuple[int, str]:
    """Map slick-pixel composition of one tile to (class id, label name)."""
    slick = oil_px + seep_px
    if slick <= 0:
        return MIXED_LABEL, "NO SLICK"
    share = oil_px / slick
    if share >= OIL_SHARE_OIL:
        return 0, SCENE_CLASSES[0]
    if share <= OIL_SHARE_SEEPAGE:
        return 1, SCENE_CLASSES[1]
    return MIXED_LABEL, "MIXED"


def scene_labels(dataset_root: Path | None = None) -> pd.DataFrame:
    """One row per dataset tile with its mask-derived scene class.

    Columns: split, sample_id, image_path, mask_path, oil_px, seep_px,
    oil_share, class_id, label.
    """
    root = Path(dataset_root) if dataset_root is not None else get_dataset_root()
    rows: list[dict] = []
    for split in ("train", "val", "test"):
        frame = load_split(root, split)
        for row in frame.itertuples():
            mask = read_mask(row.mask_path)
            oil = int((mask == 1).sum())
            seep = int((mask == 2).sum())
            slick = oil + seep
            class_id, label = tile_label(oil, seep)
            rows.append(
                {
                    "split": split,
                    "sample_id": str(row.sample_id),
                    "image_path": str(row.image_path),
                    "mask_path": str(row.mask_path),
                    "oil_px": oil,
                    "seep_px": seep,
                    "oil_share": (oil / slick) if slick else 0.0,
                    "class_id": class_id,
                    "label": label,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class SceneCNN(nn.Module):
    """Small VGG-style CNN: 4 conv blocks, GAP and a softmax head."""

    def __init__(self, num_classes: int = 2, in_channels: int = 3,
                 dropout: float = 0.5) -> None:
        super().__init__()
        widths = (32, 64, 128, 256)
        blocks: list[nn.Module] = []
        channels = in_channels
        for width in widths:
            blocks += [
                nn.Conv2d(channels, width, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
                nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            channels = width
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(widths[-1], 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


class SceneResNet(nn.Module):
    """ResNet18 (ImageNet weights) with a small dropout + linear head."""

    def __init__(self, num_classes: int = 2, dropout: float = 0.5,
                 pretrained: bool = True) -> None:
        super().__init__()
        import torchvision.models as tvm

        net = tvm.resnet18(weights="DEFAULT" if pretrained else None)
        net.fc = nn.Sequential(nn.Dropout(dropout),
                               nn.Linear(net.fc.in_features, num_classes))
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


SCENE_ARCH = "resnet18"


def build_scene_cnn(num_classes: int = len(SCENE_CLASSES),
                    in_channels: int = 3, dropout: float = 0.5,
                    arch: str = SCENE_ARCH, pretrained: bool = True):
    """Build the scene classifier; ``arch='small'`` keeps the old baseline."""
    if arch == "resnet18":
        return SceneResNet(num_classes=num_classes, dropout=dropout,
                           pretrained=pretrained)
    return SceneCNN(num_classes=num_classes, in_channels=in_channels, dropout=dropout)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_scene_cnn(checkpoint: str | Path, device: str | torch.device = "cpu"):
    """Rebuild the CNN from a checkpoint and load its weights."""
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"CNN checkpoint not found: {checkpoint}\n"
            "Train one first:  python src/train_classifier.py"
        )
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    config = dict(payload.get("config", {}))
    arch = str(config.get("arch", "small"))
    model = build_scene_cnn(
        num_classes=int(config.get("num_classes", len(SCENE_CLASSES))),
        in_channels=int(config.get("in_channels", 3)),
        dropout=float(config.get("dropout", 0.5)),
        arch=arch,
        pretrained=False,
    ).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    config.setdefault("image_size", 256)
    return model, config, payload


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def normalize_tile(rgb: np.ndarray) -> np.ndarray:
    """Per-channel 2nd-98th percentile stretch to 0-255.

    SAR tiles arrive as 8-bit PNGs, 16-bit GeoTIFFs and plain photos, each with
    its own gain. Stretching every image to the same fixed range is what makes
    the classifier see the same scene the same way whatever file it came from.
    """
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, axis=-1)
    if rgb.shape[2] == 1:
        rgb = np.repeat(rgb, 3, axis=2)
    out = np.empty((rgb.shape[0], rgb.shape[1], 3), dtype=np.uint8)
    for channel in range(3):
        band = rgb[..., channel].astype(np.float32)
        lo, hi = np.percentile(band, [2, 98])
        if hi <= lo:
            lo, hi = float(band.min()), float(band.max())
        if hi <= lo:
            out[..., channel] = 0
        else:
            out[..., channel] = (np.clip((band - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    return out


def prepare_tile(rgb: np.ndarray, image_size: int = 256) -> torch.Tensor:
    """Resize, stretch to a fixed range, /255, ImageNet normalisation."""
    image = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    image = normalize_tile(image)
    image = image.astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    tensor = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(tensor)).unsqueeze(0)


@torch.no_grad()
def predict_scene(model: SceneCNN, rgb: np.ndarray, image_size: int = 256,
                  device: str | torch.device = "cpu") -> dict:
    """Return per-class probabilities and the winning scene class."""
    tensor = prepare_tile(rgb, image_size).to(device)
    probs = torch.softmax(model(tensor), dim=1)[0].float().cpu().numpy()
    class_id = int(probs.argmax())
    names = scene_class_names(int(probs.size))
    return {
        "class_id": class_id,
        "label": names[class_id],
        "confidence": float(probs[class_id]),
        "probabilities": {names[i]: float(probs[i]) for i in range(probs.size)},
        "classes": names,
    }


def scene_class_names(num_classes: int | None = None) -> dict[int, str]:
    if num_classes is None or num_classes == len(SCENE_CLASSES):
        return dict(SCENE_CLASSES)
    return {i: f"CLASS {i}" for i in range(num_classes)}


# --------------------------------------------------------------------------- #
# Two-stage decision
# --------------------------------------------------------------------------- #
# The CNN was trained on tiles that all contain slick, so it cannot decide
# "nothing here" - that stays the U-Net's job. The CNN only re-labels a slick
# the U-Net has already found, and only when it is reasonably sure.
SCENE_MIN_CONFIDENCE = 0.60


def fuse_with_segmentation(scene: dict | None, seg_verdict: dict) -> dict:
    """Combine the CNN scene call with the U-Net pixel verdict.

    Returns a plain dict with ``level`` (CSS key), ``label``, ``detail`` and
    ``stages`` so the app and the PDF report show the same words.
    """
    coverage = float(seg_verdict.get("coverage", 0.0))
    level = seg_verdict.get("level", "likely")

    if level == "none":
        return {
            "level": "none",
            "label": "NO OIL SLICK DETECTED",
            "detail": (
                "the U-Net found no patch above speckle level, so the scene "
                "classifier was not needed"
            ),
            "stages": "U-Net only (no slick to type)",
        }

    if scene is None:
        return {
            "level": level,
            "label": seg_verdict.get("label", "SLICK DETECTED"),
            "detail": seg_verdict.get("detail", ""),
            "stages": "U-Net only (CNN checkpoint unavailable)",
        }

    probs = scene["probabilities"]
    p_oil = float(probs.get(SCENE_CLASSES[0], 0.0))
    p_seep = float(probs.get(SCENE_CLASSES[1], 0.0))
    confidence = max(p_oil, p_seep)

    if confidence < SCENE_MIN_CONFIDENCE:
        return {
            "level": "uncertain",
            "label": "SPILL TYPE UNCERTAIN - REVIEW",
            "detail": (
                f"a slick covering {coverage:.2%} of the tile is present, but the "
                f"scene classifier is only {confidence:.0%} sure whether it is an "
                "oil spill or natural seepage"
            ),
            "stages": "CNN inconclusive; U-Net confirms slick",
        }

    if p_seep > p_oil:
        return {
            "level": "lookalike",
            "label": "LOOKS LIKE NATURAL SEEPAGE - NOT A SPILL",
            "detail": (
                f"the scene classifier rates this slick {p_seep:.0%} seepage and "
                f"{p_oil:.0%} oil spill; the U-Net still finds slick on "
                f"{coverage:.2%} of the tile. Seepage is a natural look-alike, so "
                "treat this as a consultation, not a report"
            ),
            "stages": "CNN: seepage (look-alike); U-Net: slick present",
        }

    return {
        "level": "detected" if level == "detected" else "likely",
        "label": "OIL SPILL INDICATED" if level == "detected" else "OIL SPILL - REVIEW",
        "detail": (
            f"the scene classifier rates this slick {p_oil:.0%} oil spill and "
            f"{p_seep:.0%} seepage; the U-Net labels {coverage:.2%} of the tile as "
            "slick"
        ),
        "stages": "CNN: oil spill; U-Net: slick present",
    }


__all__ = [
    "MIXED_LABEL",
    "OIL_SHARE_OIL",
    "OIL_SHARE_SEEPAGE",
    "SCENE_CLASSES",
    "SCENE_MIN_CONFIDENCE",
    "SceneCNN",
    "build_scene_cnn",
    "count_parameters",
    "fuse_with_segmentation",
    "load_scene_cnn",
    "predict_scene",
    "prepare_tile",
    "scene_class_names",
    "scene_labels",
    "tile_label",
]
