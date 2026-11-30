"""
Stage 6 - single-image prediction.

Loads the checkpoint, predicts a mask, builds a coloured overlay, measures the
affected area and (when georeferencing exists) the centroid coordinates.

Also exposes the helpers the Streamlit app imports:
    load_model, segment_array, class_table, area_report

Usage
-----
    python src/predict.py --image data/samples/some_tile.png
    python src/predict.py --image <tile>.png --checkpoint outputs/models/best_model.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import IMAGENET_MEAN, IMAGENET_STD, read_rgb  # noqa: E402
from geo import resolve_georef  # noqa: E402
from model import build_model  # noqa: E402
from utils import (  # noqa: E402
    FIGURES_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    class_names_for,
    ensure_dirs,
    get_dataset_root,
)

# Colours follow the dataset's own LABELS-RGB convention where possible.
PALETTE_THREE = {1: (0, 255, 255), 2: (255, 0, 0)}   # cyan = oil spill, red = seepage
PALETTE_BINARY = {1: (255, 40, 40)}                   # red = slick


def palette_for(mode: str) -> dict[int, tuple[int, int, int]]:
    return dict(PALETTE_THREE if mode == "three" else PALETTE_BINARY)


def load_model(checkpoint: str | Path, device: str | torch.device = "cpu"):
    """Rebuild the architecture from the checkpoint and load its weights."""
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}\n"
            "Train one first:  python src/train.py --smoke"
        )
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    config = payload.get("config", {})
    num_classes = int(config.get("num_classes", 2))
    model = build_model(
        num_classes=num_classes,
        encoder_name=config.get("encoder_name", "resnet18"),
        encoder_weights=None,          # weights come from the checkpoint
        device=device,
    )
    model.load_state_dict(payload["model_state"])
    model.eval()
    config["mode"] = config.get("mode", "binary")
    config["image_size"] = int(config.get("image_size", 256))
    return model, config, payload


def _prepare(rgb: np.ndarray, image_size: int) -> torch.Tensor:
    image = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    image = image.astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    tensor = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(tensor)).unsqueeze(0)


@torch.no_grad()
def segment_array(model, rgb: np.ndarray, image_size: int = 256,
                  device: str | torch.device = "cpu") -> dict:
    """Predict at `image_size`, then upsample probabilities to the input size."""
    height, width = rgb.shape[:2]
    tensor = _prepare(rgb, image_size).to(device)
    probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()

    probs_full = np.stack(
        [cv2.resize(channel, (width, height), interpolation=cv2.INTER_LINEAR)
         for channel in probs],
        axis=-1,
    )
    prediction = probs_full.argmax(axis=-1).astype(np.uint8)
    confidence = probs_full.max(axis=-1)
    return {"probabilities": probs_full, "prediction": prediction,
            "confidence": confidence}


def build_overlay(rgb: np.ndarray, prediction: np.ndarray, mode: str,
                  alpha: float = 0.45) -> np.ndarray:
    overlay = rgb.copy()
    for cls, color in palette_for(mode).items():
        selected = prediction == cls
        if selected.any():
            overlay[selected] = (
                (1 - alpha) * overlay[selected] + alpha * np.array(color)
            ).astype(np.uint8)
    return overlay


def colorize_mask(prediction: np.ndarray, mode: str,
                  sea: tuple[int, int, int] = (240, 240, 245)) -> np.ndarray:
    out = np.empty((*prediction.shape, 3), dtype=np.uint8)
    out[...] = sea
    for cls, color in palette_for(mode).items():
        out[prediction == cls] = color
    return out


def class_table(prediction: np.ndarray, confidence: np.ndarray, mode: str) -> list[dict]:
    """Per-class pixel counts, share and mean confidence of the prediction."""
    names = class_names_for(mode)
    total = prediction.size
    rows = []
    for cls, name in names.items():
        selected = prediction == cls
        count = int(selected.sum())
        rows.append(
            {
                "class_id": cls,
                "class": name,
                "pixels": count,
                "share": count / total,
                "mean_confidence": float(confidence[selected].mean()) if count else None,
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Image-level verdict (derived from the pixel prediction)
# --------------------------------------------------------------------------- #
# The network is a SEGMENTATION model: its only output is one class per pixel.
# "Is this an oil spill?" is therefore not predicted directly - it is derived
# from the predicted mask by the rule below. The app shows this rule and the
# numbers behind it, so the answer can be audited instead of trusted.
#
# Thresholds were calibrated on the held-out test split (22 tiles; every tile
# does contain some slick, so the "none" branch itself is NOT validated on real
# negatives - see README):
#   predicted coverage 0.000-0.223 %  -> specks only (largest patch <= 765 px)
#   predicted coverage 0.408-0.959 %  -> partial recovery of small slicks
#   predicted coverage 6.521-10.149 % -> the three large slicks
# So a 2 % cut sits in the empty band between "small slick" and "clear slick",
# and a patch floor rejects single-pixel speckle from the argmax.
VERDICT_STRONG_COVERAGE = 0.02      # >= 2 % of the tile labelled slick
VERDICT_STRONG_CONFIDENCE = 0.75    # and the model is confident about them
VERDICT_MIN_PATCH_SHARE = 4e-4      # below ~0.04 % the mask is only speckle


def verdict_from_prediction(prediction: np.ndarray, confidence: np.ndarray,
                            mode: str = "binary") -> dict:
    """Turn a pixel mask into an image-level oil / likely / no-oil answer.

    Returns a plain dict so the Streamlit app and the CLI print the same thing.
    """
    names = class_names_for(mode)
    slick_ids = [c for c in names if c != 0]
    slick = np.isin(prediction, slick_ids)
    total = int(slick.size) or 1
    slick_px = int(slick.sum())
    coverage = slick_px / total

    largest_px = 0
    patch_count = 0
    if slick_px:
        count, _, stats, _ = cv2.connectedComponentsWithStats(
            slick.astype(np.uint8), connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA]
        if areas.size:
            largest_px = int(areas.max())
            patch_count = int(areas.size)

    mean_conf = float(confidence[slick].mean()) if slick_px else 0.0
    min_patch_px = max(64, int(round(VERDICT_MIN_PATCH_SHARE * total)))

    if largest_px < min_patch_px:
        level = "none"
    elif coverage >= VERDICT_STRONG_COVERAGE and mean_conf >= VERDICT_STRONG_CONFIDENCE:
        level = "detected"
    else:
        level = "likely"

    dominant = None
    if slick_px:
        values, counts = np.unique(prediction[slick], return_counts=True)
        dominant = int(values[counts.argmax()])

    if mode == "three" and dominant is not None:
        subject = "SEEPAGE" if dominant == 2 else "OIL SPILL"
    else:
        subject = "OIL SLICK" if mode == "binary" else "SLICK"

    if level == "none":
        label = "NO OIL SLICK DETECTED"
        detail = ("the largest predicted patch is smaller than the model can "
                  "resolve reliably")
    elif level == "detected":
        label = f"{subject} DETECTED"
        detail = (f"{coverage:.1%} of the image is labelled slick with "
                  f"{mean_conf:.0%} mean pixel confidence")
    else:
        label = f"LIKELY {subject} - REVIEW"
        if coverage < VERDICT_STRONG_COVERAGE:
            detail = (f"only {coverage:.2%} of the image is labelled slick: real "
                      "but small or fragmented")
        else:
            detail = (f"{coverage:.1%} of the image is labelled slick, but pixel "
                      f"confidence is only {mean_conf:.0%}")

    return {
        "level": level,
        "label": label,
        "detail": detail,
        "subject": subject,
        "coverage": coverage,
        "slick_pixels": slick_px,
        "total_pixels": total,
        "largest_patch_px": largest_px,
        "patch_share": largest_px / total,
        "patch_count": patch_count,
        "mean_confidence": mean_conf,
        "min_patch_px": min_patch_px,
        "thresholds": {
            "strong_coverage": VERDICT_STRONG_COVERAGE,
            "strong_confidence": VERDICT_STRONG_CONFIDENCE,
            "min_patch_share": VERDICT_MIN_PATCH_SHARE,
        },
    }


def area_report(image_path: str | Path, prediction: np.ndarray, mode: str) -> dict:
    """Physical area + centroid when georeferencing exists, else pixel counts."""
    from geo import mask_area_and_centroid, pixel_area_only

    slick_classes = [c for c in class_names_for(mode) if c != 0]
    slick_mask = np.isin(prediction, slick_classes)
    root = None
    try:
        root = get_dataset_root()
    except FileNotFoundError:
        root = None

    georef, source = resolve_georef(image_path, root)
    if georef is None:
        report = pixel_area_only(int(slick_mask.sum()), prediction.shape)
        report["georef_source"] = source
        return report

    report = mask_area_and_centroid(georef, slick_mask)
    report["georef_source"] = source
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment one SAR image")
    parser.add_argument("--image", required=True, help="path to a PNG/JPG/GeoTIFF tile")
    parser.add_argument("--checkpoint", default=str(MODELS_DIR / "best_model.pt"))
    parser.add_argument("--out-dir", default=str(RESULTS_DIR))
    parser.add_argument("--figures-dir", default=str(FIGURES_DIR))
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--cpu", action="store_true", help="force CPU")
    args = parser.parse_args()

    ensure_dirs()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model, config, _ = load_model(args.checkpoint, device)
    mode = config["mode"]
    image_path = Path(args.image)
    rgb = read_rgb(image_path)

    result = segment_array(model, rgb, config["image_size"], device)
    overlay = build_overlay(rgb, result["prediction"], mode, args.alpha)
    mask_rgb = colorize_mask(result["prediction"], mode)
    report = area_report(image_path, result["prediction"], mode)
    rows = class_table(result["prediction"], result["confidence"], mode)
    verdict = verdict_from_prediction(
        result["prediction"], result["confidence"], mode)

    out_dir = Path(args.out_dir)
    fig_dir = Path(args.figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem

    cv2.imwrite(str(fig_dir / f"pred_overlay_{stem}.png"),
                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(fig_dir / f"pred_mask_{stem}.png"),
                cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2BGR))

    payload = {
        "image": str(image_path),
        "checkpoint": str(args.checkpoint),
        "mode": mode,
        "image_size": config["image_size"],
        "classes": rows,
        "area": report,
        "verdict": verdict,
    }
    with open(out_dir / f"prediction_{stem}.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print(f"image      : {image_path}")
    print(f"checkpoint : {args.checkpoint} (mode={mode})")
    print(f"\nverdict    : {verdict['label']}")
    print(f"             {verdict['detail']}")
    print("\nclasses:")
    for row in rows:
        conf = "n/a" if row["mean_confidence"] is None else f"{row['mean_confidence']:.3f}"
        print(f"  {row['class']:<12} {row['pixels']:>9,d} px  "
              f"{row['share']:>8.3%}  mean confidence {conf}")
    print("\narea:")
    print(f"  pixels        : {report['pixels']:,}")
    print(f"  pixel area    : " + (
        "n/a" if report["pixel_area_m2"] is None else f"{report['pixel_area_m2']:.2f} m^2"))
    print(f"  area (km^2)   : " + (
        "n/a (no georeferencing)" if report["area_km2"] is None else f"{report['area_km2']:.5f}"))
    print(f"  centroid      : " + (
        "n/a" if report["centroid_lon"] is None
        else f"{report['centroid_lat']:.6f}, {report['centroid_lon']:.6f}"))
    print(f"  source        : {report['georef_source']}")
    print(f"  note          : {report['note']}")
    print(f"\nsaved overlay: {fig_dir / f'pred_overlay_{stem}.png'}")
    print(f"saved json   : {out_dir / f'prediction_{stem}.json'}")


if __name__ == "__main__":
    main()
