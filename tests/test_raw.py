import numpy as np
import pytest

pytest.importorskip("rawpy")

import dng  # noqa: E402  (tests/dng.py, after the skip)

from lenstuner import encoding, io, raw  # noqa: E402
from lenstuner.measure import frames_of  # noqa: E402


def _scene(h=64, w=96):
    """Gentle gradients, one per channel, in linear light (0-0.7 of the sensor's white)."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    return np.stack([0.15 + 0.5 * x / w, 0.15 + 0.5 * y / h,
                     0.4 + 0.2 * np.sin(x / 9) * np.cos(y / 7)], -1)


def _dng(path, scene, **kw):
    dng.write(path, dng.mosaic(np.rint(scene * 65535).astype(np.uint16)), **kw)


def test_developed_to_linear_light(tmp_path):
    scene = _scene()
    _dng(tmp_path / "a.dng", scene)
    _dng(tmp_path / "half.dng", scene / 2)
    planes, kind = io.read_rgb(tmp_path / "a.dng")
    half = io.read_rgb(tmp_path / "half.dng")[0]
    assert kind == "uint16" and planes[0].shape == (64, 96)
    inner = (slice(4, -4), slice(4, -4))
    scale = planes[1][inner].mean() / scene[inner][..., 1].mean()   # LibRaw's own overall scale
    for c in range(3):
        got = planes[c][inner] / scale
        assert np.abs(got - scene[inner][..., c]).max() < 0.01      # each channel, in place
        # linear: half the light reads half (AHD picks its interpolation directions a little
        # differently, so pixels differ by a few thousandths)
        assert abs((half[c][inner] * 2).mean() / planes[c][inner].mean() - 1) < 1e-3
        assert np.abs(half[c][inner] * 2 - planes[c][inner]).max() < 5e-3
    assert encoding.of(tmp_path / "a.dng").describe() == "linear (camera raw, developed linear)"


def test_the_cameras_orientation_tag_is_ignored(tmp_path):
    scene = _scene()
    _dng(tmp_path / "level.dng", scene, orientation=1)
    _dng(tmp_path / "side.dng", scene, orientation=6)       # a camera pointing down can't tell
    level = np.stack(io.read_rgb(tmp_path / "level.dng")[0], -1)
    side = np.stack(io.read_rgb(tmp_path / "side.dng")[0], -1)
    assert io.size(tmp_path / "side.dng") == (96, 64)
    assert np.array_equal(side, level)                   # as the sensor stores it
    assert "orientation tag is ignored" in raw.describe(tmp_path / "side.dng")


def test_raw_files_are_the_frames_beside_the_cameras_jpegs(tmp_path):
    from PIL import Image

    scene = _scene()
    for i in range(3):
        _dng(tmp_path / f"IMG_{i}.dng", scene)
        Image.fromarray(np.zeros((64, 96, 3), np.uint8)).save(tmp_path / f"IMG_{i}.jpg")
    assert [f.name for f in frames_of(tmp_path)] == ["IMG_0.dng", "IMG_1.dng", "IMG_2.dng"]


def test_not_a_raw_file(tmp_path):
    (tmp_path / "bad.cr2").write_bytes(b"not a raw file")
    with pytest.raises(io.ImageError, match="can't read this raw file"):
        io.read_rgb(tmp_path / "bad.cr2")


def test_a_raw_file_is_corrected_into_a_tiff(tmp_path):
    from lenstuner import profile as pf
    from lenstuner.cli import main

    blur = pf.BlurField((2.0, 0.0, 0.0), (2.0, 0.0, 0.0), 0.95, (0.0, 0.0), 0.3)
    prof = pf.Profile("p", 96, 64, pf.Optics(10, 35.64, 35.64e3 / 96, 0.28),
                      {"R": pf.CaModel(-0.8), "B": pf.CaModel(0.8)}, blur, blur, [])
    pf.save(prof, tmp_path / "p.profile.json")
    _dng(tmp_path / "a.dng", _scene())
    assert main(["-correct=ca", f"-profile={tmp_path / 'p.profile.json'}",
                 str(tmp_path / "a.dng")]) == 0
    planes, kind = io.read_rgb(tmp_path / "a.ca.tif")       # 16-bit linear, as developed
    assert kind == "uint16" and planes[0].shape == (64, 96)


def test_near_top_is_read_against_the_sensors_own_levels(tmp_path):
    """The share of photosites at or above 90 % of the way from black to white: none for the
    gentle scene (at most 0.7 of white), a known share when a patch reaches 0.95, counted with a
    black level above zero too."""
    scene = _scene()
    _dng(tmp_path / "low.dng", scene)
    assert raw.near_top(tmp_path / "low.dng", 0.9) == 0.0
    hot = scene.copy()
    hot[:16, :24] = 0.95                                     # a sixteenth of the frame
    _dng(tmp_path / "hot.dng", hot)
    assert raw.near_top(tmp_path / "hot.dng", 0.9) == pytest.approx(1 / 16, abs=0.005)
    cfa = dng.mosaic(np.rint(1000 + hot * 15000).astype(np.uint16))
    dng.write(tmp_path / "black.dng", cfa, black=1000, white=16000)
    assert raw.near_top(tmp_path / "black.dng", 0.9) == pytest.approx(1 / 16, abs=0.005)


def test_a_linear_dng_with_no_mosaic_is_not_checked_for_near_top(tmp_path):
    """A DNG already demosaiced has no mosaic to read the sensor's levels from: it reads as 0
    rather than failing."""
    rgb = np.full((32, 48, 3), 20000, np.uint16)
    rgb[:4] = 65000
    dng.write(tmp_path / "linear.dng", rgb)
    assert raw.near_top(tmp_path / "linear.dng", 0.9) == 0.0
