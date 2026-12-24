"""Camera raw files, developed the plain way, so a focus series can be measured straight from a
camera's raw files instead of TIFFs exported from a raw developer.

LibRaw (through rawpy) develops each frame with its usual settings: its
default demosaic (AHD), the camera's white balance, sRGB primaries, 16 bits, and no tone curve
or brightening, so the result is linear light, ready to measure. Measuring the developed image
rather than the raw mosaic is deliberate: the stacking software sees developed images too, so
the results describe the whole system as it is used. A developer's own extra processing
(sharpening, noise reduction, lens corrections) isn't applied here; to measure it, export
TIFFs from that developer instead.

Frames are developed as the sensor stores them, not turned by the orientation the camera
recorded: a camera pointing straight down, as on a stacking rig, can't tell which way is up, so
that tag is noise there (and other formats aren't turned either).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lenstuner.io import ImageError

SUFFIXES = {".dng", ".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".raf",
            ".orf", ".rw2", ".rwl", ".pef", ".srw", ".3fr", ".fff", ".iiq", ".erf", ".mef",
            ".mos", ".mrw", ".kdc", ".dcr", ".x3f"}


class RawError(ImageError):
    """The raw file can't be read; the message is meant for the user."""


def is_raw(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUFFIXES


def _rawpy():
    try:
        import rawpy
    except ImportError as e:
        raise RawError("reading camera raw files needs rawpy, which isn't installed (it has no "
                       "ready-made build for Intel Macs); export TIFFs from a raw developer "
                       "instead") from e
    return rawpy


def _open(path: Path):
    rawpy = _rawpy()
    try:
        return rawpy.imread(str(path))
    except Exception as e:                       # LibRaw's own errors: not raw, damaged, unknown
        raise RawError(f"{path}: can't read this raw file ({e})") from e


def size(path: str | Path) -> tuple[int, int]:
    """The developed image's (width, height) in px."""
    with _open(Path(path)) as r:
        return int(r.sizes.width), int(r.sizes.height)


def read(path: str | Path) -> np.ndarray:
    """The frame developed to linear 16-bit RGB, (height, width, 3) uint16, as the sensor
    stores it."""
    path = Path(path)
    with _open(path) as r:
        if r.num_colors != 3:
            raise RawError(f"{path}: a {r.num_colors}-color sensor; only RGB ones are read")
        try:
            rgb = r.postprocess(gamma=(1, 1), no_auto_bright=True, output_bps=16,
                                use_camera_wb=True, user_flip=0)
        except Exception as e:
            raise RawError(f"{path}: can't develop this raw file ({e})") from e
    return np.ascontiguousarray(rgb)


def near_top(path: str | Path, share: float) -> float:
    """The share of the sensor's pixels (the raw data, before developing) at or above `share` of
    the way from their color's black level to the sensor's white level: how close the frame comes
    to saturating. Read from the raw data because developing rescales it (LibRaw stretches an
    image whose brightest value is near the white level up to the top). 0 for a raw file with no
    mosaic to read (a linear DNG, already demosaiced), which isn't checked."""
    path = Path(path)
    with _open(path) as r:
        if r.raw_type != _rawpy().RawType.Flat:
            return 0.0
        data = r.raw_image_visible.astype(np.float32)
        colors = r.raw_colors_visible
        black = np.asarray(r.black_level_per_channel, np.float32)[colors]
        white = float(r.white_level)
    top = black + share * (white - black)
    return float(np.mean(data >= top))


def describe(path: str | Path) -> str:
    """One line on how raw frames are developed, for the user."""
    return (f"camera raw ({Path(path).suffix.upper().lstrip('.')}), developed by LibRaw: its "
            "default demosaic, the camera's white balance, sRGB primaries, linear; as the "
            "sensor stores it (the camera's orientation tag is ignored)")
