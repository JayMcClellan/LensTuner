import numpy as np
import pytest

from lenstuner import encoding, io


def _planes(h=24, w=32):
    rng = np.random.default_rng(0)
    return [rng.random((h, w)).astype(np.float32) for _ in range(3)]


@pytest.mark.parametrize("name,kind,tol", [
    ("a.tif", "uint16", 1 / 65535),
    ("a.png", "uint16", 1 / 65535),
    ("a.tif", "uint8", 1 / 255),
])
def test_integer_round_trip(tmp_path, name, kind, tol):
    planes = _planes()
    io.write_rgb(tmp_path / name, planes, kind)
    back, got_kind = io.read_rgb(tmp_path / name)
    assert got_kind == kind
    for a, b in zip(planes, back, strict=True):
        assert b.dtype == np.float32
        assert np.abs(a - b).max() <= tol / 2 + 1e-6


def test_tiff_channel_order(tmp_path):
    planes = [np.full((4, 4), v, np.float32) for v in (0.2, 0.5, 0.8)]
    io.write_rgb(tmp_path / "a.tif", planes, "uint16")
    back, _ = io.read_rgb(tmp_path / "a.tif")
    assert [round(float(p[0, 0]), 3) for p in back] == [0.2, 0.5, 0.8]


def test_exr_round_trip_keeps_values_above_one(tmp_path):
    planes = [p * 3 for p in _planes()]
    io.write_rgb(tmp_path / "a.exr", planes, "exr")
    back, kind = io.read_rgb(tmp_path / "a.exr")
    assert kind == "exr"
    for a, b in zip(planes, back, strict=True):
        assert np.abs(a - b).max() < 3 * 2**-10 * 1.01


def test_exr_to_tiff_is_16_bit(tmp_path):
    io.write_rgb(tmp_path / "a.tif", _planes(), "exr")
    assert io.read_rgb(tmp_path / "a.tif")[1] == "uint16"


def test_errors(tmp_path):
    with pytest.raises(io.ImageError, match="not found"):
        io.read_rgb(tmp_path / "nope.tif")
    with pytest.raises(io.ImageError, match="unsupported image type"):
        io.read_rgb(tmp_path / "a.bmp")
    with pytest.raises(io.ImageError, match="unsupported image type"):    # read, not written
        io.write_rgb(tmp_path / "a.jpg", _planes(), "uint8")
    (tmp_path / "bad.tif").write_bytes(b"not an image")
    with pytest.raises(io.ImageError, match="can't read"):
        io.read_rgb(tmp_path / "bad.tif")


def test_exr_color_space_tags_are_carried_over(tmp_path):
    import OpenEXR

    ap0 = (0.7347, 0.2653, 0.0, 1.0, 0.0001, -0.077, 0.32168, 0.33767)
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage,
              "chromaticities": ap0, "acesImageContainerFlag": 1}
    rgb = np.ascontiguousarray(np.stack(_planes(), axis=-1).astype(np.float16))
    OpenEXR.File(header, {"RGB": rgb}).write(str(tmp_path / "in.exr"))
    planes, kind = io.read_rgb(tmp_path / "in.exr")
    io.write_rgb(tmp_path / "out.exr", planes, kind, source=tmp_path / "in.exr")
    with OpenEXR.File(str(tmp_path / "out.exr")) as f:
        h = f.header()
        assert h["chromaticities"] == pytest.approx(ap0, abs=1e-6)
        assert h["acesImageContainerFlag"] == 1
    io.write_rgb(tmp_path / "plain.exr", planes, kind)        # no source: nothing invented
    with OpenEXR.File(str(tmp_path / "plain.exr")) as f:
        assert "chromaticities" not in f.header()


def _smooth(h=64, w=96):
    """Gentle gradients, one per channel, that lossy coding keeps close."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return [0.2 + 0.6 * x / w, 0.2 + 0.6 * y / h, 0.5 + 0.2 * np.sin(x / 9) * np.cos(y / 7)]


def test_jpeg_is_read(tmp_path):
    from PIL import Image

    planes = _smooth()
    Image.fromarray(np.rint(np.stack(planes, -1) * 255).astype(np.uint8)).save(
        tmp_path / "a.jpg", quality=95, subsampling=0)
    got, kind = io.read_rgb(tmp_path / "a.jpg")
    assert kind == "uint8"
    assert io.size(tmp_path / "a.jpg") == (96, 64)
    for g, p in zip(got, planes, strict=True):           # R, G, B in order, in linear light:
        assert np.abs(g - encoding.srgb(p)).mean() < 0.01   # an untagged JPEG is sRGB


def test_heic_10_bit_is_read(tmp_path):
    pillow_heif = pytest.importorskip("pillow_heif")
    planes = _smooth()
    px = np.ascontiguousarray(np.rint(np.stack(planes, -1) * 65535).astype(np.uint16))
    pillow_heif.from_bytes(mode="RGB;16", size=(96, 64), data=px.tobytes()).save(
        str(tmp_path / "a.heic"), quality=95, chroma=444)          # tagged sRGB (nclx 13)
    got, kind = io.read_rgb(tmp_path / "a.heic")
    assert kind == "uint16"
    assert io.size(tmp_path / "a.heic") == (96, 64)
    for g, p in zip(got, planes, strict=True):
        assert np.abs(g - encoding.srgb(p)).mean() < 0.01
    assert np.allclose(io.read_pixels(tmp_path / "a.heic"), np.stack(got, -1))


# --- tone curves ---------------------------------------------------------------------------

def _icc(trc: bytes | None, name: str = "Test profile") -> bytes:
    """A minimal RGB display profile: a description and, unless `trc` is None, that one curve
    element for R, G and B."""
    import struct

    desc = b"desc" + bytes(4) + struct.pack(">I", len(name) + 1) + name.encode() + b"\0"
    desc += bytes(-len(desc) % 4)
    tags = [(b"desc", desc)] + ([(t, trc + bytes(-len(trc) % 4)) for t in
                                 (b"rTRC", b"gTRC", b"bTRC")] if trc is not None else [])
    table = 132 + 12 * len(tags)
    body, entries = b"", b""
    for sig, data in tags:
        entries += sig + struct.pack(">II", table + len(body), len(data))
        body += data
    size = table + len(body)
    header = struct.pack(">I", size) + bytes(4) + struct.pack(">I", 0x02100000) + b"mntrRGB XYZ "
    header += bytes(12) + b"acsp"
    header += bytes(128 - len(header))
    return header + struct.pack(">I", len(tags)) + entries + body


def _curv_gamma(g):
    import struct

    return b"curv" + bytes(4) + struct.pack(">IH", 1, round(g * 256))


def _para_srgb():
    import struct

    p = [2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045]
    return b"para" + bytes(4) + struct.pack(">H", 3) + bytes(2) + struct.pack(
        ">5i", *[round(v * 65536) for v in p])


def _curv_table(n=1024):
    import struct

    v = encoding.srgb(np.linspace(0, 1, n))
    return b"curv" + bytes(4) + struct.pack(f">I{n}H", n, *np.rint(v * 65535).astype(int))


def test_curves():
    v = np.array([0.0, 0.04045, 0.5, 1.0])
    assert np.allclose(encoding.srgb(v), [0, 0.04045 / 12.92, 0.21404, 1], atol=1e-5)
    assert np.allclose(encoding.hlg(np.array([0.5, 1.0])), [1 / 12, 1], atol=1e-6)
    assert np.isclose(encoding.pq(np.array([1.0]))[0], 1 / encoding.PQ_REFERENCE_WHITE)
    assert np.allclose(encoding.bt709(np.array([0.081, 1.0])), [0.018, 1], atol=1e-4)


@pytest.mark.parametrize("trc,name,at_half", [
    (_curv_gamma(2.2), "gamma 2.199", 0.5 ** (563 / 256)),
    (_curv_gamma(1.0), "linear", 0.5),
    (_para_srgb(), "sRGB curve", 0.21404),
    (_curv_table(), "tone curve table", 0.21404),
])
def test_icc_tone_curves(trc, name, at_half):
    e = encoding.from_icc(_icc(trc))
    assert e.name == name and e.source == "ICC profile 'Test profile'"
    got = 0.5 if e.linear else e.curves[1](np.array([0.5]))[0]
    assert abs(got - at_half) < 2e-4


def test_icc_known_by_name_when_its_curves_are_tables():
    assert encoding.from_icc(_icc(None, "Adobe RGB (1998)")).name == "gamma 2.2"
    assert encoding.from_icc(_icc(None, "Something else")) is None
    assert encoding.from_icc(b"not a profile") is None


def test_encode_inverts_decode():
    e = encoding.of("x.jpg")                       # untagged camera format: sRGB
    assert e.name == "sRGB curve"
    for levels in (256, 1024, 65536):
        codes = np.arange(levels).astype(np.uint16 if levels > 256 else np.uint8)
        lin = e.decode([codes] * 3, levels)
        assert all(np.array_equal(c, codes) for c in e.encode(lin, levels))


def _jpeg(path, planes, **kw):
    from PIL import Image

    Image.fromarray(np.rint(np.stack(planes, -1) * 255).astype(np.uint8)).save(
        path, quality=98, subsampling=0, **kw)


def test_what_each_file_says(tmp_path):
    from PIL import Image

    planes = _smooth()
    _jpeg(tmp_path / "plain.jpg", planes)
    _jpeg(tmp_path / "adobe.jpg", planes, icc_profile=_icc(_curv_gamma(563 / 256), "Adobe RGB"))
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0xA001] = 1                 # EXIF color space: sRGB
    _jpeg(tmp_path / "exif.jpg", planes, exif=exif)
    io.write_rgb(tmp_path / "plain.tif", planes, "uint16")
    assert encoding.of(tmp_path / "plain.jpg").source.startswith("untagged")
    assert encoding.of(tmp_path / "adobe.jpg").name == "gamma 2.199"
    assert encoding.of(tmp_path / "exif.jpg").source == "EXIF color space sRGB"
    assert encoding.of(tmp_path / "plain.tif").linear       # untagged TIFF: linear, as before
    got = io.read_rgb(tmp_path / "adobe.jpg")[0]
    assert np.abs(got[1] - planes[1] ** (563 / 256)).mean() < 0.005


def test_png_gamma_chunk(tmp_path):
    import struct
    import zlib

    io.write_rgb(tmp_path / "g.png", _smooth(), "uint8")
    data = (tmp_path / "g.png").read_bytes()
    body = struct.pack(">I", 45455)                       # gAMA: 1/2.2, times 100000
    chunk = struct.pack(">I", 4) + b"gAMA" + body + struct.pack(">I", zlib.crc32(b"gAMA" + body))
    (tmp_path / "g.png").write_bytes(data[:33] + chunk + data[33:])
    e = encoding.of(tmp_path / "g.png")
    assert e.name == "gamma 2.2" and e.source == "PNG gAMA chunk"


@pytest.mark.parametrize("tc,name", [(18, "HLG"), (16, "PQ"), (8, "linear"), (1, "BT.709 curve")])
def test_heic_color_tags(tmp_path, tc, name):
    pillow_heif = pytest.importorskip("pillow_heif")
    px = np.full((64, 64, 3), 30000, np.uint16)
    pillow_heif.from_bytes(mode="RGB;16", size=(64, 64), data=px.tobytes()).save(
        str(tmp_path / "a.heic"), quality=90, transfer_characteristics=tc,
        color_primaries=9, matrix_coefficients=9, full_range_flag=1)
    assert encoding.of(tmp_path / "a.heic").name == name


@pytest.mark.parametrize("suffix,kind", [(".tif", "uint16"), (".tif", "uint8"),
                                         (".png", "uint16")])
def test_written_through_the_source_curve_with_its_profile(tmp_path, suffix, kind):
    from PIL import Image

    planes = _smooth()
    profile = _icc(_curv_gamma(1.8), "ProPhoto-like")
    _jpeg(tmp_path / "src.jpg", planes, icc_profile=profile)
    lin = io.read_rgb(tmp_path / "src.jpg")[0]
    out = tmp_path / f"out{suffix}"
    assert io.write_rgb(out, lin, kind, source=tmp_path / "src.jpg") is None
    with Image.open(out) as im:
        assert im.info.get("icc_profile") == profile       # carried, so other software agrees
    back, got_kind = io.read_rgb(out)
    assert got_kind == kind
    for b, a in zip(back, lin, strict=True):
        assert np.abs(b - a).max() < (2e-3 if kind == "uint8" else 1e-4)


def test_untagged_srgb_source_gets_an_srgb_profile(tmp_path):
    planes = _smooth()
    _jpeg(tmp_path / "src.jpg", planes)
    lin = io.read_rgb(tmp_path / "src.jpg")[0]
    io.write_rgb(tmp_path / "out.tif", lin, "uint16", source=tmp_path / "src.jpg")
    assert encoding.of(tmp_path / "out.tif").name == "sRGB curve"
    back = io.read_rgb(tmp_path / "out.tif")[0]
    assert np.abs(back[0] - lin[0]).max() < 1e-4


@pytest.mark.parametrize("orientation", range(1, 9))
def test_heic_is_read_as_stored_whatever_orientation_it_records(tmp_path, orientation):
    from PIL import Image

    pillow_heif = pytest.importorskip("pillow_heif")
    h, w = 64, 96
    y, x = np.mgrid[0:h, 0:w]
    px = np.stack([x * 600, y * 900, (x + y) * 300], -1).astype(np.uint16)
    exif = Image.Exif()
    exif[0x0112] = orientation                  # written as the container's irot / imir
    im = pillow_heif.from_bytes(mode="RGB;16", size=(w, h), data=px.tobytes())
    im.info["exif"] = exif.tobytes()
    im.save(str(tmp_path / "a.heic"), quality=-1, chroma=444, transfer_characteristics=8)
    got = np.stack(io.read_rgb(tmp_path / "a.heic")[0], -1)
    assert io.size(tmp_path / "a.heic") == (w, h)
    assert got.shape == (h, w, 3)
    assert np.abs(got - px / 65535).max() < 0.003    # as the sensor stored it, not turned


def test_jpeg_is_read_as_stored_whatever_orientation_it_records(tmp_path):
    from PIL import Image

    px = np.zeros((64, 96, 3), np.uint8)
    px[:10, :20] = 255
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.fromarray(px).save(tmp_path / "a.jpg", exif=exif, quality=100)
    got = io.read_rgb(tmp_path / "a.jpg")[0][0]
    assert got.shape == (64, 96) and io.size(tmp_path / "a.jpg") == (96, 64)
    assert got[2, 2] > 0.9 and got[-3, -3] < 0.1
