"""How an image file's values map to light, read from its metadata, so frames from any camera are
measured in linear light.

Cameras store JPEG and HEIC (and raw converters often TIFF) through a tone curve: sRGB's, a pure
power (Adobe RGB 2.2, ProPhoto 1.8), BT.709's, or for 10-bit HDR stills HLG or PQ. Measuring blur
or light falloff on those values directly reads them wrong, so each file's curve is found and
undone as it is read (`io.read_rgb`). In order of trust:

1. HEIC's color tags (nclx) when they say linear, HLG or PQ, which no ICC profile describes;
2. an embedded ICC profile's tone curves (rTRC, gTRC, bTRC), or failing those its name;
3. HEIC's color tags otherwise;
4. PNG's sRGB or gAMA chunk;
5. for JPEG and HEIC only, the EXIF color space (sRGB, or Adobe RGB through its interop index).
   A TIFF from a raw converter carries the camera's EXIF, which describes the camera's own JPEGs,
   not that file, so it is ignored there;
6. the format's default: sRGB for JPEG and HEIC (cameras store nothing else untagged), linear for
   TIFF and PNG (a raw converter's linear output, as dcraw -4 writes, carries no profile).

Only the tone curve is undone; the primaries (the color space) are left as stored.
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

Curve = Callable[[np.ndarray], np.ndarray]     # stored value 0-1 -> linear light

HEIF = {".heic", ".heif"}
CAMERA_FORMATS = {".jpg", ".jpeg"} | HEIF       # stored through a curve even when untagged
ADOBE_RGB_GAMMA = 563 / 256                     # Adobe RGB (1998): 2.19921875
PQ_REFERENCE_WHITE = 203 / 10000                # PQ's 1.0 is 10000 cd/m2; graphics white is 203
_HLG = (0.17883277, 0.28466892, 0.55991073)     # a, b, c of BT.2100 HLG


# --- the curves -------------------------------------------------------------------------------

def srgb(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float64)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def power(gamma: float) -> Curve:
    return lambda v: np.asarray(v, np.float64) ** gamma


def bt709(v: np.ndarray) -> np.ndarray:
    """The inverse of BT.709's (and BT.601's, BT.2020's) camera curve."""
    v = np.asarray(v, np.float64)
    return np.where(v < 0.081, v / 4.5, ((v + 0.099) / 1.099) ** (1 / 0.45))


def pq(v: np.ndarray) -> np.ndarray:
    """SMPTE ST 2084, scaled so graphics white (203 cd/m2) is 1."""
    m1, m2, c1, c2, c3 = 2610 / 16384, 2523 / 4096 * 128, 3424 / 4096, 2413 / 4096 * 32, \
        2392 / 4096 * 32
    p = np.asarray(v, np.float64) ** (1 / m2)
    return (np.maximum(p - c1, 0) / (c2 - c3 * p)) ** (1 / m1) / PQ_REFERENCE_WHITE


def hlg(v: np.ndarray) -> np.ndarray:
    """The inverse of BT.2100 HLG's camera curve: scene light, 1 at the top code."""
    a, b, c = _HLG
    v = np.asarray(v, np.float64)
    return np.where(v <= 0.5, v * v / 3, (np.exp((np.maximum(v, 0.5) - c) / a) + b) / 12)


def _table(values: np.ndarray) -> Curve:
    x = np.linspace(0, 1, len(values))
    return lambda v: np.interp(np.asarray(v, np.float64), x, values)


def _parametric(kind: int, p: list[float]) -> Curve:
    """ICC parametricCurveType, functions 0-4."""
    g, a, b, c, d, e, f = (p + [0.0] * 7)[:7]
    if kind == 0:
        a, b, c, d, e, f = 1.0, 0.0, 0.0, 0.0, 0.0, 0.0
    elif kind == 1:
        d = -b / a
    elif kind == 2:
        d, e, f = -b / a, c, c
        c = 0.0
    elif kind == 3:
        e, f = 0.0, 0.0
    elif kind != 4:
        raise ValueError(f"parametric curve type {kind}")

    def curve(v):
        v = np.asarray(v, np.float64)
        return np.where(v >= d, np.maximum(a * v + b, 0) ** g + e, c * v + f)
    return curve


# --- the result -------------------------------------------------------------------------------

@dataclass(frozen=True)
class Encoding:
    """A file's tone curve: `name` for messages, `source` where it was read from, and a curve
    per channel (R, G, B) from stored value (0-1) to linear light; none if the file is linear.
    `icc` is the file's own ICC profile, carried over when a corrected image is written."""

    name: str
    source: str
    curves: tuple[Curve, Curve, Curve] | None = None
    icc: bytes | None = field(default=None, repr=False, compare=False)

    @property
    def linear(self) -> bool:
        return self.curves is None

    def describe(self) -> str:
        return f"{self.name} ({self.source})"

    def lut(self, levels: int) -> list[np.ndarray]:
        """Linear light for each stored integer 0..levels-1, per channel, as float32."""
        v = np.arange(levels, dtype=np.float64) / (levels - 1)
        if self.curves is None:
            return [v.astype(np.float32)] * 3
        return [np.asarray(c(v), np.float32) for c in self.curves]

    def decode(self, planes: list[np.ndarray], levels: int | None) -> list[np.ndarray]:
        """Linear light from stored planes: integers 0..levels-1, or floats 0-1 (levels None)."""
        if self.curves is None:
            if levels is None:
                return planes
            return [p.astype(np.float32) / np.float32(levels - 1) for p in planes]
        if levels is None:
            return [np.asarray(c(p), np.float32) for c, p in zip(self.curves, planes, strict=True)]
        return [t[p] for t, p in zip(self.lut(levels), planes, strict=True)]

    def encode(self, planes: list[np.ndarray], levels: int) -> list[np.ndarray]:
        """Stored integers 0..levels-1 for linear planes: the nearest code, the inverse of
        `decode` (out-of-range light clips to the end codes)."""
        out = []
        for t, p in zip(self.lut(levels), planes, strict=True):
            if self.curves is None:
                code = np.rint(np.clip(p, 0, 1) * (levels - 1))
            else:
                mid = (t[1:] + t[:-1]) / 2                     # code k covers mid[k-1]..mid[k]
                code = np.searchsorted(mid, p)
            out.append(code.astype(np.uint8 if levels <= 256 else np.uint16))
        return out


LINEAR = Encoding("linear", "")


def _same(name: str, source: str, curve: Curve, icc: bytes | None = None) -> Encoding:
    return Encoding(name, source, (curve, curve, curve), icc)


# --- ICC profiles -----------------------------------------------------------------------------

def _icc_curve(data: bytes, offset: int) -> tuple[str, Curve] | None:
    kind = data[offset:offset + 4]
    if kind == b"curv":
        (n,) = struct.unpack_from(">I", data, offset + 8)
        if n == 0:
            return "linear", None
        if n == 1:
            (g,) = struct.unpack_from(">H", data, offset + 12)
            g /= 256
            return (("linear", None) if abs(g - 1) < 1e-3 else (f"gamma {g:.4g}", power(g)))
        table = np.frombuffer(data, ">u2", n, offset + 12).astype(np.float64) / 65535
        return "tone curve table", _table(table)
    if kind == b"para":
        (t,) = struct.unpack_from(">H", data, offset + 8)
        count = {0: 1, 1: 3, 2: 4, 3: 5, 4: 7}.get(t)
        if count is None:
            return None
        p = [x / 65536 for x in struct.unpack_from(f">{count}i", data, offset + 12)]
        if t == 0:
            if abs(p[0] - 1) < 1e-3:
                return "linear", None
            return f"gamma {p[0]:.4g}", power(p[0])
        if t == 3 and abs(p[0] - 2.4) < 1e-3 and abs(p[4] - 0.04045) < 2e-3:
            return "sRGB curve", srgb
        return f"parametric curve (gamma {p[0]:.4g})", _parametric(t, p)
    return None


def _icc_tags(data: bytes) -> dict[bytes, int]:
    (count,) = struct.unpack_from(">I", data, 128)
    tags = {}
    for i in range(min(count, 200)):
        sig, off, _size = struct.unpack_from(">4sII", data, 132 + 12 * i)
        tags[sig] = off
    return tags


def icc_name(data: bytes) -> str:
    """The profile's description, or '' if it has none that can be read."""
    try:
        off = _icc_tags(data).get(b"desc")
        if off is None:
            return ""
        kind = data[off:off + 4]
        if kind == b"desc":                                    # ICC v2: counted ASCII
            (n,) = struct.unpack_from(">I", data, off + 8)
            return data[off + 12:off + 12 + n].split(b"\0")[0].decode("latin-1").strip()
        if kind == b"mluc":                                    # ICC v4: the first record, UTF-16
            length, start = struct.unpack_from(">II", data, off + 20)
            return data[off + start:off + start + length].decode("utf-16-be").strip("\0 ")
    except (struct.error, UnicodeDecodeError):
        pass
    return ""


# profiles whose curves sit in lookup tables rather than TRC tags, known by name
_NAMED = (("linear", "linear", None), ("srgb", "sRGB curve", srgb),
          ("display p3", "sRGB curve", srgb), ("adobe rgb", "gamma 2.2", power(ADOBE_RGB_GAMMA)),
          ("adobergb", "gamma 2.2", power(ADOBE_RGB_GAMMA)), ("prophoto", "gamma 1.8", power(1.8)),
          ("romm", "gamma 1.8", power(1.8)), ("2020", "BT.709 curve", bt709),
          ("709", "BT.709 curve", bt709))


def from_icc(data: bytes) -> Encoding | None:
    """The encoding an ICC profile describes, or None if its curves can't be read."""
    if len(data) < 132 or data[36:40] != b"acsp":
        return None
    name = icc_name(data)
    source = f"ICC profile '{name}'" if name else "ICC profile"
    try:
        tags = _icc_tags(data)
        found = [_icc_curve(data, tags[t]) if t in tags else None
                 for t in (b"rTRC", b"gTRC", b"bTRC")]
    except (struct.error, ValueError):
        found = [None]
    if all(found):
        if all(c is None for _, c in found):
            return Encoding("linear", source, None, data)
        curves = tuple(c if c is not None else (lambda v: np.asarray(v, np.float64))
                       for _, c in found)
        return Encoding(found[1][0], source, curves, data)
    low = name.lower()
    for key, label, curve in _NAMED:
        if key in low:
            return Encoding(label, source, None if curve is None else (curve,) * 3, data)
    return None


# --- HEIC color tags (ITU-T H.273 transfer characteristics) -------------------------------

_NCLX = {1: ("BT.709 curve", bt709), 6: ("BT.709 curve", bt709), 14: ("BT.709 curve", bt709),
         15: ("BT.709 curve", bt709), 4: ("gamma 2.2", power(2.2)), 5: ("gamma 2.8", power(2.8)),
         8: ("linear", None), 13: ("sRGB curve", srgb), 16: ("PQ", pq), 18: ("HLG", hlg)}
_NCLX_FIRST = {8, 16, 18}          # no ICC profile can say these, so a tag saying them wins


def _from_nclx(tc: int | None) -> Encoding | None:
    if tc not in _NCLX:
        return None
    name, curve = _NCLX[tc]
    source = f"HEIC color tags, transfer {tc}"
    return Encoding(name, source, None if curve is None else (curve,) * 3)


# --- reading a file's metadata ----------------------------------------------------------------

def _exif_color_space(im) -> Encoding | None:
    try:
        exif = im.getexif()
        ifd = exif.get_ifd(0x8769)
        space = ifd.get(0xA001)
        if space == 1:
            return _same("sRGB curve", "EXIF color space sRGB", srgb)
        if space == 0xFFFF and exif.get_ifd(0xA005).get(1, "").strip("\0") == "R03":
            return _same("gamma 2.2", "EXIF color space Adobe RGB", power(ADOBE_RGB_GAMMA))
    except Exception:                          # damaged or foreign EXIF: say nothing from it
        pass
    return None


def _default(suffix: str) -> Encoding:
    if suffix in CAMERA_FORMATS:
        return _same("sRGB curve", "untagged; assumed, as cameras store JPEG and HEIC", srgb)
    return Encoding("linear", "untagged; assumed for TIFF and PNG")


def of(path: str | Path) -> Encoding:
    """The tone curve of the image file at `path` (see the module's notes for the order)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".exr":
        return Encoding("linear", "EXR")
    from lenstuner import raw

    if raw.is_raw(path):
        return Encoding("linear", "camera raw, developed linear")
    icc = nclx = None
    exif = png = None
    if suffix in HEIF:
        from lenstuner.io import _heif

        f = _heif().open_heif(str(path), convert_hdr_to_8bit=False)
        icc = f.info.get("icc_profile")
        tc = (f.info.get("nclx_profile") or {}).get("transfer_characteristics")
        nclx = _from_nclx(tc)
        if nclx is not None and tc in _NCLX_FIRST:
            return nclx
        if not icc and nclx is None and f.info.get("exif"):
            from PIL import Image

            with Image.open(path) as im:            # pillow-heif registers itself on import
                exif = _exif_color_space(im)
    else:
        from PIL import Image

        try:
            with Image.open(path) as im:
                icc = im.info.get("icc_profile")
                if suffix == ".png":
                    if "srgb" in im.info:
                        png = _same("sRGB curve", "PNG sRGB chunk", srgb)
                    elif im.info.get("gamma"):
                        g = 1 / float(im.info["gamma"])
                        png = (Encoding("linear", "PNG gAMA chunk") if abs(g - 1) < 1e-3
                               else _same(f"gamma {g:.4g}", "PNG gAMA chunk", power(g)))
                if suffix in CAMERA_FORMATS:
                    exif = _exif_color_space(im)
        except OSError:                              # PIL can't open it; OpenCV may still read it
            pass
    if icc:
        e = from_icc(bytes(icc))
        if e is not None:
            return e
    e = next((e for e in (nclx, png, exif) if e is not None), None) or _default(suffix)
    return replace(e, icc=bytes(icc)) if icc else e         # an unread profile is still carried
