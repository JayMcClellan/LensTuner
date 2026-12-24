"""A minimal DNG writer for tests: one uncompressed Bayer (CFA) image, or a linear (already
demosaiced) RGB one, with the tags LibRaw needs, so raw reading can be tested on images whose
content and orientation are known."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

# XYZ (D65) -> linear sRGB: as a DNG ColorMatrix1 (XYZ -> camera), a "camera" whose own RGB is
# linear sRGB, so LibRaw's sRGB output gives back what was stored
XYZ_TO_SRGB = [3.2406, -1.5372, -0.4986, -0.9689, 1.8758, 0.0415, 0.0557, -0.2040, 1.0570]
_COLORS = {"R": 0, "G": 1, "B": 2}
BYTE, ASCII, SHORT, LONG, RATIONAL, SRATIONAL = 1, 2, 3, 4, 5, 10
_FORMAT = {BYTE: "B", ASCII: "B", SHORT: "H", LONG: "I", RATIONAL: "I", SRATIONAL: "i"}


def mosaic(rgb: np.ndarray, pattern: str = "RGGB") -> np.ndarray:
    """(h, w) CFA values from (h, w, 3) RGB: each photosite keeps its own color's value."""
    out = np.empty(rgb.shape[:2], rgb.dtype)
    for k, c in enumerate(pattern):
        dy, dx = divmod(k, 2)
        out[dy::2, dx::2] = rgb[dy::2, dx::2, _COLORS[c]]
    return out


def _rational(values, signed=False):
    out = []
    for v in values:
        out += [int(round(v * 10000)), 10000]
    return out


def write(path: str | Path, cfa: np.ndarray, pattern: str = "RGGB", black: int = 0,
          white: int = 65535, orientation: int = 1, color_matrix=XYZ_TO_SRGB,
          neutral=(1.0, 1.0, 1.0)) -> None:
    """Write `cfa` ((h, w) uint16) as a DNG, or (h, w, 3) as a linear DNG with no mosaic.
    `orientation` is the TIFF/EXIF tag (1 level, 3 upside down, 6 and 8 on its side)."""
    h, w = cfa.shape[:2]
    linear = cfa.ndim == 3
    data = np.ascontiguousarray(cfa.astype("<u2")).tobytes()
    model = b"LensTuner test\0"
    entries = [
        (254, LONG, [0]), (256, LONG, [w]), (257, LONG, [h]),
        (258, SHORT, [16] * (3 if linear else 1)),
        (259, SHORT, [1]), (262, SHORT, [34892 if linear else 32803]),
        (271, ASCII, list(b"LensTuner\0")),
        (272, ASCII, list(model)), (273, LONG, [0]), (274, SHORT, [orientation]),
        (277, SHORT, [3 if linear else 1]), (278, LONG, [h]), (279, LONG, [len(data)]),
        (284, SHORT, [1]),
        *([] if linear else [(33421, SHORT, [2, 2]),
                             (33422, BYTE, [_COLORS[c] for c in pattern])]),
        (50706, BYTE, [1, 4, 0, 0]), (50708, ASCII, list(model)), (50714, LONG, [black]),
        (50717, LONG, [white]), (50721, SRATIONAL, _rational(color_matrix)),
        (50728, RATIONAL, _rational(neutral)), (50778, SHORT, [21]),
    ]
    out = bytearray(b"II*\0\0\0\0\0")
    image_at = len(out)
    out += data
    blobs = {}
    for tag, typ, values in entries:
        packed = struct.pack(f"<{len(values)}{_FORMAT[typ]}", *values)
        if len(packed) > 4:
            if len(out) % 2:
                out += b"\0"
            blobs[tag] = len(out)
            out += packed
    if len(out) % 2:
        out += b"\0"
    ifd = len(out)
    out += struct.pack("<H", len(entries))
    for tag, typ, values in entries:
        if tag == 273:
            values = [image_at]
        count = len(values) // 2 if typ in (RATIONAL, SRATIONAL) else len(values)
        packed = struct.pack(f"<{len(values)}{_FORMAT[typ]}", *values)
        field = struct.pack("<I", blobs[tag]) if tag in blobs else packed.ljust(4, b"\0")
        out += struct.pack("<HHI", tag, typ, count) + field
    out += struct.pack("<I", 0)
    struct.pack_into("<I", out, 4, ifd)
    Path(path).write_bytes(bytes(out))
