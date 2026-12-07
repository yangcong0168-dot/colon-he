"""Standalone image reader for a *single* mouse colon H&E cross-section.

The returned RGB and masks share a grid close to 0.5 micrometres per pixel.
Pass your image and its pixel size to load_section; no model is imported here.
"""

from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageOps

MODEL_MPP = 0.5
MAX_MODEL_PIXELS = 48_000_000
MAX_RASTER_PIXELS = 120_000_000
FORMATS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".svs", ".ndpi"}


@dataclass
class Section:
    """A calibrated, oriented RGB array and its image-to-model scale."""

    rgb: np.ndarray
    mpp_x: float
    mpp_y: float
    source_mpp_x: float
    source_mpp_y: float
    scale_source: str
    source_size: tuple[int, int]


def _valid_pair(values):
    """Check each axis against the supported microscope pixel-size range."""
    return all(math.isfinite(v) and 0.02 <= v <= 8 for v in values)


def _scale(detected, explicit, fallback):
    """Resolve measured, embedded, or assumed calibration and its
    provenance.
    """
    if explicit is not None:
        supplied = (
            (float(explicit),) * 2
            if np.isscalar(explicit)
            else tuple(map(float, explicit))
        )
        if len(supplied) != 2 or not _valid_pair(supplied):
            raise ValueError(
                "Enter a microscope pixel size between 0.02 and 8 µm/px."
            )
        if detected and any(
            abs(a - b) / b > 0.05 for a, b in zip(supplied, detected[:2])
        ):
            raise ValueError(
                "Supplied scale disagrees with the embedded microscope "
                "calibration."
            )
        return *supplied, "provided"
    if detected:
        return detected
    if fallback is None:
        raise ValueError(
            "No microscope pixel scale found. Supply µm/px or select the "
            "0.5 µm/px profile."
        )
    fallback = float(fallback)
    if not _valid_pair((fallback,)):
        raise ValueError("Invalid fallback microscope scale.")
    return fallback, fallback, "assumed_profile"


def _target(width, height, mx, my):
    """Compute the model grid size and reject unsupported physical fields."""
    size = (round(width * mx / MODEL_MPP), round(height * my / MODEL_MPP))
    if min(size) < 512:
        raise ValueError(
            "The field is smaller than 256 µm on its shorter side. Supply a "
            "complete ring."
        )
    if math.prod(size) > MAX_MODEL_PIXELS:
        raise ValueError(
            "Field exceeds 48 megapixels at model resolution. Export one "
            "ring with its native calibration."
        )
    return size


def _raster_calibration(image):
    """Prefer physical OME units, then calibrated TIFF/PNG/JPEG resolution."""
    tags = getattr(image, "tag_v2", {})
    description = str(tags.get(270, ""))
    if "<OME" in description:
        try:
            # TIFF ASCII tags may contain UTF-8 bytes mapped to Latin-1 by
            # Pillow.
            if "Âµ" in description or "Î¼" in description:
                description = description.encode("latin-1").decode("utf-8")
            xml = ET.fromstring(description)
            pixels = next(
                node
                for node in xml.iter()
                if node.tag.rsplit("}", 1)[-1] == "Pixels"
            )
            units = {
                "µm": 1.0,
                "um": 1.0,
                "μm": 1.0,
                "nm": 0.001,
                "mm": 1000.0,
            }
            vals = tuple(
                float(pixels.attrib["PhysicalSize" + k])
                * units[pixels.attrib.get("PhysicalSize" + k + "Unit", "µm")]
                for k in ("X", "Y")
            )
            if _valid_pair(vals):
                return *vals, "OME"
        except (
            ET.ParseError,
            KeyError,
            StopIteration,
            ValueError,
            UnicodeError,
        ):
            pass
    if tags.get(296) in (2, 3) and tags.get(282) and tags.get(283):
        unit = 25400.0 if tags[296] == 2 else 10000.0
        vals = unit / float(tags[282]), unit / float(tags[283])
        if _valid_pair(vals):
            return *vals, "TIFF"
    dpi = image.info.get("dpi")
    if dpi and len(dpi) == 2 and all(float(v) > 0 for v in dpi):
        vals = tuple(25400.0 / float(v) for v in dpi)
        if _valid_pair(vals):
            return *vals, "embedded_density"
    return None


def _resize(rgb, size):
    """Resample the RGB image using interpolation suited to the scale
    change.
    """
    if (rgb.shape[1], rgb.shape[0]) == size:
        return np.ascontiguousarray(rgb)
    method = cv2.INTER_AREA if rgb.shape[0] > size[1] else cv2.INTER_LINEAR
    return cv2.resize(rgb, size, interpolation=method)


def _slide(path, explicit, fallback):
    """Read a pyramidal slide in stripes onto the calibrated analysis grid."""
    import openslide

    with openslide.OpenSlide(str(path)) as slide:
        width, height = slide.dimensions
        props = slide.properties
        detected = None
        if (
            openslide.PROPERTY_NAME_MPP_X in props
            and openslide.PROPERTY_NAME_MPP_Y in props
        ):
            vals = tuple(
                float(props[k])
                for k in (
                    openslide.PROPERTY_NAME_MPP_X,
                    openslide.PROPERTY_NAME_MPP_Y,
                )
            )
            if _valid_pair(vals):
                detected = (*vals, "OpenSlide")
        mx, my, source = _scale(detected, explicit, fallback)
        size = _target(width, height, mx, my)
        level = slide.get_best_level_for_downsample(
            max(1.0, min(MODEL_MPP / mx, MODEL_MPP / my))
        )
        # Read into the target grid in horizontal stripes, so a native 40x WSI
        # need not be materialized. Map stripe edges to the same physical
        # origin.
        from PIL import ImageColor

        bg = ImageColor.getrgb(
            "#" + props.get(openslide.PROPERTY_NAME_BACKGROUND_COLOR, "ffffff")
        )
        result = np.empty((size[1], size[0], 3), dtype=np.uint8)
        lw, lh = slide.level_dimensions[level]
        ds = slide.level_downsamples[level]
        for top in range(0, size[1], 256):
            bottom = min(size[1], top + 256)
            y0 = round(top * lh / size[1])
            y1 = max(y0 + 1, round(bottom * lh / size[1]))
            rgba = slide.read_region((0, round(y0 * ds)), level, (lw, y1 - y0))
            stripe = Image.new("RGB", rgba.size, bg)
            stripe.paste(rgba, mask=rgba.getchannel("A"))
            result[top:bottom] = _resize(
                np.asarray(stripe), (size[0], bottom - top)
            )
    return Section(
        result,
        width * mx / size[0],
        height * my / size[1],
        mx,
        my,
        source,
        (width, height),
    )


def load_section(path, mpp=None, *, fallback_mpp=None):
    """Load RGB H&E from PNG/JPEG/TIFF or a single-ring SVS/NDPI.

    mpp can be one number or (x,y). Without calibration the library
    requires an explicit fallback; the web UI displays its optional 0.5
    µm/px assumption. Returns Section with RGB array, physical scale
    and recorded scale provenance.
    """
    path = Path(path)
    if path.suffix.lower() not in FORMATS:
        raise ValueError("Supported formats: PNG, JPEG, TIFF, SVS and NDPI.")
    if path.suffix.lower() in {".svs", ".ndpi"}:
        return _slide(path, mpp, fallback_mpp)
    with Image.open(path) as im:
        if getattr(im, "n_frames", 1) != 1:
            if path.suffix.lower() in {".tif", ".tiff"}:
                import tifffile

                with tifffile.TiffFile(path) as tf:
                    pyramidal = (
                        len(tf.series) == 1 and len(tf.series[0].levels) > 1
                    )
                if pyramidal:
                    return _slide(path, mpp, fallback_mpp)
            raise ValueError(
                "Expected one RGB tissue section. Export a single plane "
                "from this stack."
            )
        if im.mode not in {"RGB", "RGBA"}:
            raise ValueError("Input must be a color brightfield H&E image.")
        if im.width * im.height > MAX_RASTER_PIXELS:
            raise ValueError(
                "Flat image is too large. Export a calibrated single-ring "
                "crop or pyramidal slide."
            )
        detected = _raster_calibration(im)
        mx, my, source = _scale(detected, mpp, fallback_mpp)
        orientation = im.getexif().get(274, 1)
        image = ImageOps.exif_transpose(im) if orientation != 1 else im
        if orientation in (5, 6, 7, 8):
            mx, my = my, mx
        w, h = image.size
        size = _target(w, h, mx, my)
        if image.mode == "RGBA":
            base = Image.new("RGB", image.size, "white")
            base.paste(image, mask=image.getchannel("A"))
            image = base
        rgb = _resize(np.asarray(image), size)
    return Section(
        rgb, w * mx / size[0], h * my / size[1], mx, my, source, (w, h)
    )
