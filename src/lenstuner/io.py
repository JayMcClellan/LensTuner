"""Reading and writing RGB images: 8/16-bit TIFF and PNG through OpenCV, and EXR through OpenEXR.
JPEG (OpenCV), HEIC/HEIF (pillow-heif, 8 or 10 bit) and camera raw files (rawpy, `raw.py`) are
read too, for cameras that write no TIFF; they aren't written.

A monochrome file (one channel) is read as three equal planes.

Planes are float32 in RGB order, in linear light: each file's tone curve (sRGB, a gamma, HLG, ...)
is found from its metadata and undone as it is read (`encoding.py`), and integer files span 0-1.
The color space (primaries) is whatever was stored and isn't touched. A corrected image is
written back through its source's curve, with its source's ICC profile.
"""

from __future__ import annotations

import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from lenstuner import encoding

EXR = "exr"
_INT_FORMATS = {"uint8": (np.uint8, 255.0), "uint16": (np.uint16, 65535.0)}
_EXTENSIONS = {".tif", ".tiff", ".png", ".exr"}
_HEIF = {".heic", ".heif"}
_READ_EXTENSIONS = _EXTENSIONS | {".jpg", ".jpeg"} | _HEIF


class ImageError(ValueError):
    """The image can't be read or written; the message is meant for the user."""


def _check_extension(path: Path, reading: bool = False) -> None:
    from lenstuner import raw

    if reading and raw.is_raw(path):
        return
    if path.suffix.lower() not in (_READ_EXTENSIONS if reading else _EXTENSIONS):
        raise ImageError(f"{path}: unsupported image type (use .tif, .png or .exr"
                         + (", or .jpg, .heic or a camera raw file to read)" if reading else ")"))


def readable(path: str | Path) -> bool:
    """Whether `read_rgb` takes this file: by its type, which is not checked further."""
    from lenstuner import raw

    path = Path(path)
    return path.is_file() and (raw.is_raw(path) or path.suffix.lower() in _READ_EXTENSIONS)


def writable(path: str | Path) -> bool:
    """Whether `write_rgb` can write this file type (JPEG, HEIC and raw are only read)."""
    return Path(path).suffix.lower() in _EXTENSIONS


def _heif():
    try:
        import pillow_heif
    except ImportError as e:
        raise ImageError("reading HEIC needs pillow-heif (pip install pillow-heif)") from e
    return pillow_heif


def _heif_turns(f) -> tuple:
    """The rotation and mirroring (irot, imir) a HEIF's container asks for, in the order libheif
    applies them as it decodes."""
    try:
        return tuple(f[f.primary_index]._c_image.transformations)
    except (AttributeError, IndexError, TypeError):         # an older pillow-heif: none known
        return ()


def _as_stored(px: np.ndarray, turns: tuple) -> np.ndarray:
    """Undo the rotation and mirroring libheif applied, so a HEIC frame is as the sensor stores
    it, like every other format: a camera pointing straight down can't tell which way is up, so
    the orientation it records is noise there."""
    for name, value in reversed(turns):
        if name == "irot":                                  # degrees anticlockwise
            px = np.rot90(px, -(int(value) // 90))
        elif name == "imir":                                # 1: left-right, 0: top-bottom
            px = px[:, ::-1] if int(value) == 1 else px[::-1]
    return px


def _read_heif(path: Path) -> tuple[np.ndarray, str]:
    """(height, width, 3) RGB as stored, and its kind: a 10- or 12-bit HEIC comes as 16 bit."""
    f = _heif().open_heif(str(path), convert_hdr_to_8bit=False)
    px = _as_stored(np.asarray(f), _heif_turns(f))
    if px.ndim == 2:                           # monochrome: its one plane as R, G and B
        px = np.stack([px] * 3, axis=-1)
    if px.ndim != 3 or px.shape[2] < 3:
        raise ImageError(f"{path}: expected a color image with 3 channels (R, G, B)")
    return np.ascontiguousarray(px[..., :3]), "uint16" if px.dtype == np.uint16 else "uint8"


def read_rgb(path: str | Path) -> tuple[list[np.ndarray], str]:
    """Return the R, G, B planes as float32 and the file's kind: 'uint8', 'uint16', 'float32'
    or 'exr'. Pass the kind to write_rgb to write the same format back."""
    path = Path(path)
    _check_extension(path, reading=True)
    if not path.is_file():
        raise ImageError(f"{path}: file not found")
    if path.suffix.lower() == ".exr":
        return _read_exr(path), EXR
    from lenstuner import raw

    if raw.is_raw(path):
        rgb, kind = raw.read(path), "uint16"
    elif path.suffix.lower() in _HEIF:
        rgb, kind = _read_heif(path)
    else:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ImageError(f"{path}: can't read this image")
        if img.ndim == 2:                      # monochrome: its one plane as R, G and B
            img = np.stack([img] * 3, axis=-1)
        if img.ndim != 3 or img.shape[2] != 3:
            raise ImageError(f"{path}: expected a color image with 3 channels (R, G, B)")
        kind = {np.dtype(np.uint8): "uint8", np.dtype(np.uint16): "uint16",
                np.dtype(np.float32): "float32"}.get(img.dtype)
        if kind is None:
            raise ImageError(f"{path}: unsupported pixel type {img.dtype}")
        rgb = img[..., ::-1]
    levels = int(_INT_FORMATS[kind][1]) + 1 if kind in _INT_FORMATS else None
    planes = encoding.of(path).decode([rgb[..., i] for i in range(3)], levels)
    return [np.ascontiguousarray(p, dtype=np.float32) for p in planes], kind


def read_pixels(path: str | Path) -> np.ndarray:
    """The image as (height, width, 3) R, G, B, in the type it's stored in where that's float
    (an EXR's half floats stay half: a quarter of what three float32 planes take), else
    float32 as `read_rgb` scales it."""
    path = Path(path)
    _check_extension(path, reading=True)
    if path.suffix.lower() == ".exr" and path.is_file():
        import OpenEXR

        with OpenEXR.File(str(path)) as f:
            ch = f.channels()
            if "RGB" in ch:
                px = ch["RGB"].pixels
                return px if px.dtype in (np.float16, np.float32) else px.astype(np.float32)
    return np.stack(read_rgb(path)[0], axis=-1)


def size(path: str | Path) -> tuple[int, int]:
    """The image's (width, height) in px, from its header."""
    path = Path(path)
    _check_extension(path, reading=True)
    if not path.is_file():
        raise ImageError(f"{path}: file not found")
    from lenstuner import raw

    if raw.is_raw(path):
        return raw.size(path)
    try:
        if path.suffix.lower() in _HEIF:
            f = _heif().open_heif(str(path), convert_hdr_to_8bit=False)
            quarter = sum(int(v) // 90 for n, v in _heif_turns(f) if n == "irot") % 2
            return f.size[::-1] if quarter else f.size
        if path.suffix.lower() == ".exr":
            import OpenEXR

            with OpenEXR.File(str(path), header_only=True) as f:
                (x0, y0), (x1, y1) = f.header()["dataWindow"]
            return int(x1 - x0 + 1), int(y1 - y0 + 1)
        from PIL import Image

        with Image.open(path) as im:
            return im.size
    except Exception as e:                     # a damaged or foreign file
        raise ImageError(f"{path}: can't read this image ({e})") from e


def write_rgb(path: str | Path, planes: list[np.ndarray], kind: str,
              source: str | Path | None = None) -> str | None:
    """Write R, G, B planes (linear light). The extension picks the container; `kind` (from
    read_rgb) picks the bit depth of TIFF and PNG. EXR is written as half float, and when
    `source` is an EXR its color-space tags (chromaticities, adopted neutral, ACES flag, ...)
    are copied across so other software reads the colors the same way. A TIFF or PNG is written
    through `source`'s tone curve (linear without one), with its ICC profile (an sRGB one for an
    untagged sRGB source). Returns a note for the user if the curve can't be tagged, else None."""
    path = Path(path)
    _check_extension(path)
    if path.suffix.lower() == ".exr":
        _write_exr(path, planes, source)
        return None
    if kind not in _INT_FORMATS and kind != "float32":
        kind = "uint16"
    enc = encoding.LINEAR
    if source is not None and Path(source).suffix.lower() != ".exr":
        enc = encoding.of(source)
    note = None
    if kind in _INT_FORMATS:
        levels = int(_INT_FORMATS[kind][1]) + 1
        rgb = np.stack(enc.encode(planes, levels), axis=-1)
        icc = enc.icc
        if icc is None and enc.name == "sRGB curve":
            icc = _srgb_icc()
        if icc is None and not enc.linear:
            note = (f"{path.name} is stored through its source's {enc.name}, which no profile "
                    "in it records; other software may take it for sRGB")
    else:                                      # float TIFF: linear light, untagged
        rgb, icc = np.stack(planes, axis=-1).astype(np.float32), None
    if icc is not None and path.suffix.lower() in (".tif", ".tiff"):
        _write_tiff(path, rgb, icc)
        return note
    ok, data = cv2.imencode(path.suffix, np.ascontiguousarray(rgb[..., ::-1]))
    if not ok:
        raise ImageError(f"{path}: can't write this image")
    data = data.tobytes()
    if icc is not None and path.suffix.lower() == ".png":
        data = _png_with_icc(data, icc)
    path.write_bytes(data)
    return note


def _srgb_icc() -> bytes | None:
    try:
        from PIL import ImageCms

        return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    except Exception:                          # Pillow built without LittleCMS
        return None


def _png_with_icc(data: bytes, icc: bytes) -> bytes:
    """The PNG `data` with an iCCP chunk after its header (IHDR) chunk."""
    body = b"ICC profile\0\0" + zlib.compress(icc)
    chunk = struct.pack(">I", len(body)) + b"iCCP" + body + struct.pack(
        ">I", zlib.crc32(b"iCCP" + body))
    at = 8 + 8 + 13 + 4                        # signature, IHDR's length + type, data, CRC
    return data[:at] + chunk + data[at:]


_TIFF_ROWS = 32                                # rows per strip


def _write_tiff(path: Path, rgb: np.ndarray, icc: bytes) -> None:
    """An RGB TIFF of 8- or 16-bit integers with an ICC profile: Deflate in strips, with the
    horizontal predictor. (OpenCV's TIFF writer can't carry a profile.)"""
    h, w, _ = rgb.shape
    bits = rgb.dtype.itemsize * 8
    px = np.ascontiguousarray(rgb.astype(rgb.dtype.newbyteorder("<"), copy=False))
    diff = px.copy()
    diff[:, 1:] -= px[:, :-1]                  # wraps, as the predictor expects
    rows = [diff[y:y + _TIFF_ROWS].tobytes() for y in range(0, h, _TIFF_ROWS)]
    with ThreadPoolExecutor() as ex:
        strips = list(ex.map(lambda b: zlib.compress(b, 6), rows))
    out = bytearray(b"II*\0\0\0\0\0")
    offsets = []
    for s in strips:
        offsets.append(len(out))
        out += s
        if len(out) % 2:
            out += b"\0"

    def array(fmt: str, values) -> int:
        at = len(out)
        out.extend(struct.pack(f"<{len(values)}{fmt}", *values))
        if len(out) % 2:
            out.extend(b"\0")
        return at

    bits_at = array("H", [bits] * 3)
    offsets_at = array("I", offsets)
    counts_at = array("I", [len(s) for s in strips])
    icc_at = len(out)
    out += icc
    if len(out) % 2:
        out += b"\0"
    short, long_, undefined = 3, 4, 7
    entries = [(256, long_, 1, w), (257, long_, 1, h), (258, short, 3, bits_at),
               (259, short, 1, 8), (262, short, 1, 2), (273, long_, len(strips), offsets_at),
               (277, short, 1, 3), (278, long_, 1, _TIFF_ROWS),
               (279, long_, len(strips), counts_at), (284, short, 1, 1), (317, short, 1, 2),
               (34675, undefined, len(icc), icc_at)]
    ifd = len(out)
    out += struct.pack("<H", len(entries))
    for tag, typ, count, value in entries:
        if count == 1 and typ == short:        # a single SHORT sits in the field's first half
            packed = struct.pack("<HH", value, 0)
        else:
            packed = struct.pack("<I", value)
        out += struct.pack("<HHI", tag, typ, count) + packed
    out += struct.pack("<I", 0)
    struct.pack_into("<I", out, 4, ifd)
    path.write_bytes(bytes(out))


def _read_exr(path: Path) -> list[np.ndarray]:
    import OpenEXR

    with OpenEXR.File(str(path)) as f:
        ch = f.channels()
        if "RGB" in ch:
            rgb = np.asarray(ch["RGB"].pixels, np.float32)
            return [np.ascontiguousarray(rgb[..., i]) for i in range(3)]
        if all(k in ch for k in "RGB"):
            return [np.asarray(ch[k].pixels, np.float32) for k in "RGB"]
        if "Y" in ch:                          # monochrome: its one plane as R, G and B
            y = np.asarray(ch["Y"].pixels, np.float32)
            return [y, y.copy(), y.copy()]
    raise ImageError(f"{path}: the EXR needs R, G and B channels (or Y alone)")


# Attributes that describe the file's layout; everything else in the source header is metadata
# (color space, camera, timecode, ...) and is carried over.
_LAYOUT_ATTRIBUTES = {"channels", "compression", "dataWindow", "displayWindow", "lineOrder",
                      "pixelAspectRatio", "screenWindowCenter", "screenWindowWidth", "type",
                      "tiles", "chunkCount", "name", "version"}


def _exr_metadata(source: str | Path | None) -> dict:
    import OpenEXR

    if source is None or Path(source).suffix.lower() != ".exr":
        return {}
    with OpenEXR.File(str(source)) as f:
        return {k: v for k, v in f.header().items() if k not in _LAYOUT_ATTRIBUTES}


def _write_exr(path: Path, planes: list[np.ndarray], source=None) -> None:
    import OpenEXR

    rgb = np.ascontiguousarray(np.stack(planes, axis=-1).astype(np.float16))
    header = {**_exr_metadata(source), "compression": OpenEXR.ZIP_COMPRESSION,
              "type": OpenEXR.scanlineimage}
    OpenEXR.File(header, {"RGB": rgb}).write(str(path))
