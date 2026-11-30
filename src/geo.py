"""
Geospatial helpers.

Everything here is conditional: if an image carries no CRS/affine transform we
report pixel counts only and return no coordinates or physical area. Nothing is
ever invented.

The dataset's own GeoTIFFs (RASTER/IMG-TIFF/16-BIT) are EPSG:4326 with a
~0.00018 deg pixel, so "geographic" inputs need a latitude-aware approximation:

    metres per degree latitude  ~ 110 574
    metres per degree longitude ~ 111 320 * cos(latitude)

That is why results from geographic rasters are flagged `approximate=True`.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

DATASET_TIFF_DIRS = ("RASTER/IMG-TIFF/16-BIT", "RASTER/IMG-TIFF/8-BIT")


# --------------------------------------------------------------------------- #
# Reading georeferencing
# --------------------------------------------------------------------------- #
def georef_from_dataset(ds) -> dict | None:
    """Build a plain dict from an open rasterio dataset."""
    if ds.crs is None or ds.transform is None:
        return None
    return {
        "crs": ds.crs,
        "transform": ds.transform,
        "bounds": ds.bounds,
        "shape": ds.shape,
        "is_geographic": bool(ds.crs.is_geographic),
        "driver": ds.driver,
    }


def read_georef(path: str | Path) -> dict | None:
    """Return georeferencing for a GeoTIFF, or None for plain images."""
    try:
        import rasterio
    except Exception:
        return None

    path = Path(path)
    if path.suffix.lower() not in {".tif", ".tiff"}:
        return None
    try:
        with rasterio.open(path) as ds:
            return georef_from_dataset(ds)
    except Exception:
        return None


def find_dataset_geotiff(dataset_root: Path, sample_stem: str) -> Path | None:
    """Match a PNG tile name to its GeoTIFF twin, if the dataset has one."""
    for rel in DATASET_TIFF_DIRS:
        for suffix in (".tiff", ".tif"):
            candidate = dataset_root / rel / f"{sample_stem}{suffix}"
            if candidate.is_file():
                return candidate
    return None


def resolve_georef(image_path: str | Path, dataset_root: Path | None = None):
    """Georef for the given image, falling back to the dataset's GeoTIFF twin.

    Returns (georef, source) where source explains where it came from, so the UI
    can be honest about whether the coordinates belong to the uploaded file.
    """
    georef = read_georef(image_path)
    if georef is not None:
        return georef, "embedded GeoTIFF metadata"

    if dataset_root is not None:
        stem = Path(image_path).stem
        twin = find_dataset_geotiff(dataset_root, stem)
        if twin is not None:
            georef = read_georef(twin)
            if georef is not None:
                return georef, f"dataset GeoTIFF twin ({twin.name})"
    return None, "no georeferencing available"


# --------------------------------------------------------------------------- #
# Area and centroid
# --------------------------------------------------------------------------- #
def _pixel_to_crs(georef: dict, col: float, row: float) -> tuple[float, float]:
    t = georef["transform"]
    # affine: x = a*col + b*row + c ; y = d*col + e*row + f
    x = t.a * (col + 0.5) + t.b * (row + 0.5) + t.c
    y = t.d * (col + 0.5) + t.e * (row + 0.5) + t.f
    return x, y


def _to_wgs84(georef: dict, x: float, y: float) -> tuple[float, float]:
    from rasterio.warp import transform as warp_transform

    if str(georef["crs"]).upper() in {"EPSG:4326", "OGC:CRS84"}:
        return x, y
    xs, ys = warp_transform(georef["crs"], "EPSG:4326", [x], [y])
    return xs[0], ys[0]


def mask_area_and_centroid(georef: dict | None, mask: np.ndarray) -> dict:
    """Physical area in km^2 plus centroid lon/lat for a boolean mask.

    `mask` is at the resolution of the image the user gave us; the raster's
    bounds are mapped onto that grid, so a prediction made at 256x256 can be
    upsampled to the original size and still be measured correctly.
    """
    mask = np.asarray(mask)
    if mask.dtype != bool:
        mask = mask.astype(bool)
    height, width = mask.shape

    result = {
        "available": False,
        "pixels": int(mask.sum()),
        "crs": None,
        "pixel_size_m": None,
        "pixel_area_m2": None,
        "area_km2": None,
        "centroid_lon": None,
        "centroid_lat": None,
        "approximate": False,
        "note": "no CRS/transform available - pixel area only",
    }
    if georef is None:
        return result

    bounds = georef["bounds"]
    span_x = abs(bounds.right - bounds.left)
    span_y = abs(bounds.top - bounds.bottom)
    if span_x <= 0 or span_y <= 0:
        return result

    # centroid pixel (fall back to the tile centre if the mask is empty)
    ys, xs = np.nonzero(mask)
    col = float(xs.mean()) if len(xs) else (width - 1) / 2
    row = float(ys.mean()) if len(ys) else (height - 1) / 2
    gx, gy = _pixel_to_crs(georef, col * (georef["shape"][1] / width),
                          row * (georef["shape"][0] / height))
    lon, lat = _to_wgs84(georef, gx, gy)

    unit_x = span_x / width
    unit_y = span_y / height

    if georef["is_geographic"]:
        m_per_deg_lat = 110_574.0
        m_per_deg_lon = 111_320.0 * math.cos(math.radians(lat))
        px_w = unit_x * m_per_deg_lon
        px_h = unit_y * m_per_deg_lat
        approximate = True
        note = ("geographic CRS (degrees); metres approximated from latitude "
                f"{lat:.4f} - use for indication only")
    else:
        to_metres = 1.0
        try:
            linear = str(georef["crs"].linear_units or "metre").lower()
            if "foot" in linear or "feet" in linear:
                to_metres = 0.3048
        except Exception:
            pass
        px_w = unit_x * to_metres
        px_h = unit_y * to_metres
        approximate = False
        note = f"projected CRS ({georef['crs']})"

    pixel_area = abs(px_w * px_h)
    result.update(
        {
            "available": True,
            "crs": str(georef["crs"]),
            "pixel_size_m": (abs(px_w), abs(px_h)),
            "pixel_area_m2": pixel_area,
            "area_km2": float(mask.sum()) * pixel_area / 1_000_000.0,
            "centroid_lon": float(lon),
            "centroid_lat": float(lat),
            "approximate": approximate,
            "note": note,
        }
    )
    return result


def pixel_area_only(pixels: int, image_shape: tuple[int, int]) -> dict:
    """Fallback descriptor when no georeferencing exists."""
    return {
        "available": False,
        "pixels": int(pixels),
        "crs": None,
        "pixel_size_m": None,
        "pixel_area_m2": None,
        "area_km2": None,
        "centroid_lon": None,
        "centroid_lat": None,
        "approximate": False,
        "note": (f"image is {image_shape[1]}x{image_shape[0]} px with no CRS; "
                 "only pixel counts can be reported"),
    }


def read_image_size(path: str | Path) -> tuple[int, int]:
    with Image.open(path) as im:
        w, h = im.size
    return h, w
