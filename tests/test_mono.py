"""Monochrome images (one channel, or R, G and B alike, as from a UV or other one-color light):
read and measured as usual, but with no chromatic aberration reported."""

import cv2
import numpy as np
import pytest
from pypdf import PdfReader
from synth import make_focus_series

from lenstuner import chart, io, measure, profile
from lenstuner.cli import main


def _gray(h=64, w=96):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return 0.2 + 0.6 * x / w * (0.8 + 0.2 * np.sin(y / 7))


@pytest.mark.parametrize("name", ["a.tif", "a.png", "a.jpg"])
def test_one_channel_files_read_as_three_equal_planes(tmp_path, name):
    g = _gray()
    depth = np.uint8 if name.endswith(".jpg") else np.uint16
    scale = 255 if depth is np.uint8 else 65535
    cv2.imwrite(str(tmp_path / name), np.rint(g * scale).astype(depth))   # one channel
    planes, kind = io.read_rgb(tmp_path / name)
    assert kind == ("uint8" if depth is np.uint8 else "uint16")
    assert np.array_equal(planes[0], planes[1]) and np.array_equal(planes[2], planes[1])
    assert io.read_pixels(tmp_path / name).shape == (64, 96, 3)
    assert measure.monochrome(tmp_path / name)


def test_one_channel_exr(tmp_path):
    import OpenEXR

    g = _gray()
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    OpenEXR.File(header, {"Y": g.astype(np.float16)}).write(str(tmp_path / "y.exr"))
    planes, _ = io.read_rgb(tmp_path / "y.exr")
    assert all(np.allclose(p, g, atol=1e-3) for p in planes)
    assert io.read_pixels(tmp_path / "y.exr").shape == (64, 96, 3)


def test_alike_colors_are_monochrome_and_others_are_not(tmp_path):
    from PIL import Image

    g = _gray()
    io.write_rgb(tmp_path / "gray.tif", [g, g, g], "uint16")
    io.write_rgb(tmp_path / "color.tif", [0.8 * g, g, 0.7 * g], "uint16")
    # gray stored as a color JPEG: its coding leaves R, G and B a code or so apart
    Image.fromarray(np.rint(np.stack([g] * 3, -1) * 255).astype(np.uint8)).save(
        tmp_path / "gray.jpg", quality=85)
    assert measure.monochrome(tmp_path / "gray.tif")
    assert measure.monochrome(tmp_path / "gray.jpg")
    assert not measure.monochrome(tmp_path / "color.tif")


@pytest.fixture(scope="module")
def mono_series(tmp_path_factory):
    """Two focus series of a checkerboard as one-channel 16-bit TIFFs (the synthetic series'
    green), with the settings to measure them."""
    top = tmp_path_factory.mktemp("mono")
    (top / "lenstuner.cfg").write_text(
        "pixel_pitch_um = 44.55\nmagnification = 10\nna = 0.28\nstep_um = 1.5\n",
        encoding="utf-8")
    for k in (1, 2):
        folder = top / f"target{k}"
        folder.mkdir(parents=True)
        frames, _ = make_focus_series(w=800, h=500, n=21, seed=k)
        for i, f in enumerate(frames):
            cv2.imwrite(str(folder / f"{i:03d}.tif"),
                        np.rint(np.clip(f[1], 0, 1) * 65535).astype(np.uint16))
    return top


def test_monochrome_series_report_no_chromatic_aberration(mono_series, capsys):
    assert main([str(mono_series)]) == 0
    out = capsys.readouterr().out
    assert "monochrome" in out and "edge points from 2 series" in out
    assert "axial color" not in out and "R: centering" not in out and "field curvature" in out
    base = mono_series.resolve() / mono_series.name
    prof = profile.load(f"{base}.profile.json")
    assert prof.monochrome and prof.mtf50.fit_ok
    assert all(m.k1 == m.k3 == m.tx == m.ty == 0 for m in prof.lateral_ca.values())
    assert prof.ca_bins == [] and "red_um" not in prof.focus and "blue_um" not in prof.focus
    kinds = chart.graphs([prof])
    assert "lateral_ca" not in kinds and "axial_ca" not in kinds
    assert "blur" in kinds and "field_curvature" in kinds
    # the summary and blur, astigmatism / field curvature, the edge map
    assert len(PdfReader(f"{base}.chart.pdf").pages) == 3


def test_a_monochrome_profile_corrects_no_color_fringes(mono_series, capsys):
    base = mono_series.resolve() / mono_series.name
    if not (base.parent / f"{base.name}.profile.json").is_file():
        assert main([str(mono_series)]) == 0
    frame = mono_series / "target1" / "010.tif"
    out = mono_series / "corrected.tif"
    assert main(["-correct=ca", f"-profile={base}.profile.json", f"-output={out}",
                 str(frame)]) == 0
    assert "no color fringes to correct" in capsys.readouterr().out
    assert np.allclose(io.read_rgb(out)[0][1], io.read_rgb(frame)[0][1], atol=2e-5)
