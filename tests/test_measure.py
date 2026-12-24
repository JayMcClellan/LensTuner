"""Measurement over several series or images: the edges of all of them pooled into one fit."""

import cv2
import numpy as np
import pytest
from pypdf import PdfReader
from synth import apply_ca as synth_ca
from synth import corner_difference, make_focus_series

from lenstuner import blur, brightness, chart, io, measure, settings
from lenstuner.cli import main
from lenstuner.profile import CaModel

W, H, SIGMA = 1600, 1000, 1.8
PITCH = 35.64e3 / W            # um: the frames span 35.64 mm of the sensor
R_TRUE = CaModel(-1.37, -0.343, -0.095, -0.055)
B_TRUE = CaModel(0.361, 0.946, 0.149, 0.320)


def board(region, seed=0):
    """A checkerboard (5 degrees off the grid) where `region` (H x W bool) is True and the bright
    level elsewhere, then the same lens blur, lateral CA and noise everywhere: the target placed
    so that it covers only part of the frame."""
    ss = 3
    yy, xx = np.mgrid[0:H * ss, 0:W * ss].astype(np.float32) / ss
    a = np.radians(5)
    u = (xx - W / 2) * np.cos(a) + (yy - H / 2) * np.sin(a)
    v = (yy - H / 2) * np.cos(a) - (xx - W / 2) * np.sin(a)
    b = ((np.floor(u / 200) + np.floor(v / 200)) % 2).astype(np.float32)
    b = cv2.resize(b, (W, H), interpolation=cv2.INTER_AREA)
    img = np.where(region, 0.05 + 0.9 * b, 0.95).astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), SIGMA)
    half = float(np.hypot((W - 1) / 2, (H - 1) / 2))
    planes = [g * img for g in (0.8, 1.0, 0.7)]
    planes[0], planes[2] = synth_ca(planes[0], R_TRUE, half), synth_ca(planes[2], B_TRUE, half)
    rng = np.random.default_rng(seed)
    return [np.maximum(p + rng.normal(0, 0.0005, p.shape), 0).astype(np.float32)
            for p in planes]


@pytest.fixture(scope="module")
def halves(tmp_path_factory):
    """The board in the left half of one image and the right half of another, as 16-bit TIFFs,
    each a single image in a target folder of its own (target1/left.tif, target2/right.tif),
    with a LensTuner chart and corrected image beside the left one."""
    folder = tmp_path_factory.mktemp("halves")
    xx = np.arange(W)[None, :].repeat(H, 0)
    for k, name, region, seed in ((1, "left", xx < W / 2, 1), (2, "right", xx >= W / 2, 2)):
        frames = folder / f"target{k}"
        frames.mkdir(parents=True)
        io.write_rgb(frames / f"{name}.tif", board(region, seed), "uint16")
    (_left(folder) / "left.chart.png").write_bytes(b"x")
    (_left(folder) / "left.corrected.tif").write_bytes(b"x")
    return folder


def _left(halves):
    return halves / "target1"


def _right(halves):
    return halves / "target2"


def _check(prof, ca_tol):
    for name, true in (("R", R_TRUE), ("B", B_TRUE)):
        assert corner_difference(prof.lateral_ca[name], true, W, H) < ca_tol
    assert prof.mtf50.fit_ok and prof.blur.fit_ok
    for rho in (0.0, 0.5, 0.85):
        for s in prof.mtf50.sigmas_unclamped(rho):
            assert s == pytest.approx(SIGMA, rel=0.1)


def test_two_halves_measure_like_the_whole_board(halves):
    """Each half leaves half the frame bare; pooled, they cover it, and the result is as good as
    one image of the whole board."""
    paths = settings.find_series(halves)
    assert paths == [_left(halves), _right(halves)]
    res = measure.measure(paths, 10, PITCH, 0.28, "halves", say=lambda *_: None, workers=2)
    _check(res.profile, 0.05)
    assert res.coverage is None                             # the two halves cover the frame
    assert not any("corner" in n for n in res.notes)
    assert [r.name for r in res.reports] == ["target1", "target2"]
    assert all(r.edges > 0 and r.profiles > 0 and r.frames == 1 for r in res.reports)
    assert res.sources == "2 images" and res.profile.focus is None


def test_one_half_alone_warns_of_its_blank_half_and_bare_corners(halves):
    """The board in the left half only: the warning gives the blank share and the right-hand
    corners, on the first page (the profile's warnings) and on the edge map page."""
    res = measure.measure([_left(halves)], 10, PITCH, 0.28, "left", say=lambda *_: None)
    assert res.profile.optics.sensor_mm == pytest.approx(35.64)
    (w,) = [s for s in res.profile.warnings if s.startswith("edges are missing")]
    share = int(w.split("from ")[1].split("%")[0])
    assert 35 <= share <= 65
    assert "top right" in w and "bottom right" in w and "top left" not in w
    assert res.coverage == w
    fig = measure.edge_figure(res)
    assert any("Edges are missing" in t.get_text() for t in fig.texts)


def test_images_of_different_sizes_are_refused(tmp_path, halves):
    rng = np.random.default_rng(0)
    io.write_rgb(tmp_path / "small.tif",
                 [rng.uniform(0.2, 0.8, (100, 160)).astype(np.float32) for _ in range(3)],
                 "uint16")
    with pytest.raises(measure.MeasureError, match="must be the same size"):
        measure.measure([_left(halves), tmp_path], 10, PITCH, 0.3, "x", say=lambda *_: None,
                        workers=1)


def test_frames_and_names(halves, tmp_path):
    # skips left.corrected.tif and left.chart.png
    assert measure.frames_of(_left(halves)) == [_left(halves) / "left.tif"]
    with pytest.raises(measure.MeasureError, match="no images found"):
        measure.frames_of(halves)
    a, b = tmp_path / "set" / "target1", tmp_path / "set" / "target2"
    assert measure.names([a, b]) == ["target1", "target2"]
    assert measure.names([a]) == ["target1"]
    assert measure.names([a / "frames", b / "frames"]) == ["target1", "target2"]
    assert measure.names([a / "frames"]) == ["target1"]


def test_measure_images_end_to_end(halves, capsys):
    (halves / "lenstuner.cfg").write_text(
        f'name = "halves"\npixel_pitch_um = {PITCH}\nmagnification = 10\nna = 0.28\n',
        encoding="utf-8")
    assert main([str(halves)]) == 0
    out = capsys.readouterr().out
    base = halves.resolve() / halves.name
    assert (base.parent / f"{base.name}.profile.json").is_file()
    charts = base.parent / "charts"
    for kind in ("blur", "lateral_ca", "edges"):
        assert (charts / f"{base.name}.{kind}.png").is_file()
        assert (charts / f"{base.name}.{kind}.jpg").is_file()
    for kind in ("axial_ca", "relative_illumination"):     # no focus data, no flat field
        assert not (charts / f"{base.name}.{kind}.png").exists()
    # the summary and blur, then lateral CA, then the edge map
    assert len(PdfReader(base.parent / f"{base.name}.chart.pdf").pages) == 3
    assert "the light falloff isn't measured" in out
    assert "edge points from 2 images" in out and f"wrote {base}.profile.json" in out


@pytest.fixture(scope="module")
def two_series(tmp_path_factory):
    """Two focus series of a checkerboard, each in a folder of 16-bit TIFF frames, with axial
    color (red focused 1.5 frames later than green, blue 1 frame earlier), and the settings to
    measure them."""
    top = tmp_path_factory.mktemp("set")
    (top / "lenstuner.cfg").write_text(
        "pixel_pitch_um = 44.55\nmagnification = 10\nna = 0.28\nstep_um = 1.5\n",
        encoding="utf-8")
    for k in (1, 2):
        folder = top / f"target{k}"
        folder.mkdir(parents=True)
        frames, _ = make_focus_series(w=800, h=500, n=21, seed=k, channel_shift=(1.5, 0.0, -1.0))
        for i, f in enumerate(frames):
            io.write_rgb(folder / f"{i:03d}.tif", f, "uint16")
    return top


def test_measure_series_end_to_end(two_series, capsys):
    assert main([str(two_series)]) == 0
    out = capsys.readouterr().out
    base = two_series.resolve() / two_series.name
    assert "edge points from 2 series" in out and "axial color at the center" in out
    assert "target1: pass 2" in out and "target1/frames" not in out
    from lenstuner import profile
    prof = profile.load(f"{base}.profile.json")
    assert prof.settings["step_um"] == 1.5 and prof.optics.pixel_um == pytest.approx(44.55)
    focus = prof.focus
    assert focus["series"] == 2 and "tangential_um" in focus
    rings = np.array(focus["rings"])
    assert np.median(rings[:, 1] - rings[:, 2]) == pytest.approx(1.5 * 1.5, abs=0.3)   # um
    assert np.median(rings[:, 3] - rings[:, 2]) == pytest.approx(-1.0 * 1.5, abs=0.3)
    # the summary and blur, lateral CA / axial CA, astigmatism / field curvature, the edge map
    assert len(PdfReader(f"{base}.chart.pdf").pages) == 4


def _series(two_series):
    return [two_series / "target1", two_series / "target2"]


@pytest.fixture
def measured_na(monkeypatch):
    """Every series reads a working NA of 0.25 from its edges (the synthetic frames are blurred
    by a model, not by defocus, so they don't give one of their own)."""
    from lenstuner import aperture

    run = measure._run

    def with_na(*args, **kwargs):
        results = run(*args, **kwargs)
        for r in results:
            r.na_curvature = 1.0
        return results

    monkeypatch.setattr(measure, "_run", with_na)
    monkeypatch.setattr(aperture, "na", lambda *a, **k: 0.25)


@pytest.mark.parametrize("given", [0.28, None])
def test_every_result_is_at_the_working_na(two_series, measured_na, given):
    """The NA measured is the working NA: the depth of field, the diffraction limit the blur is
    held to and the focus fit all use it. The one given only labels the lens."""
    from lenstuner import mtf

    r = measure.measure(_series(two_series), 10, 44.55, given, "x", step_um=1.5,
                        say=lambda *_: None)
    p, o = r.profile, r.profile.optics
    assert (o.na, o.given_na, o.nominal_na) == (0.25, given, given or 0.25)
    assert p.measured["na_from"] == "edges" and p.measured.get("na_given") == given
    assert p.measured["depth_of_field_um"] == pytest.approx(0.55 / 0.25 ** 2)
    assert p.focus["depth_of_field_um"] == pytest.approx(0.55 / 0.25 ** 2)
    assert p.mtf50.diffraction_sigma_px == pytest.approx(mtf.diffraction_sigma_px(o))
    assert chart.legend_text(p) == f"x: 10x / {given or 0.25:g}"


def test_without_a_measured_na_the_one_given_is_used(two_series):
    """The synthetic series don't give an NA: the one given is the working NA, with a warning;
    with none given the measurement stops and says why."""
    r = measure.measure(_series(two_series), 10, 44.55, 0.28, "x", step_um=1.5,
                        say=lambda *_: None)
    assert (r.profile.optics.na, r.profile.measured["na_from"]) == (0.28, "given")
    assert any("NA couldn't be measured" in n and "the one given" not in n
               for n in r.warnings)
    assert r.profile.warnings == r.warnings                 # kept for the chart's first page
    with pytest.raises(measure.MeasureError, match="NA couldn't be measured.*give na"):
        measure.measure(_series(two_series), 10, 44.55, None, "x", step_um=1.5,
                        say=lambda *_: None)


@pytest.mark.parametrize("given", [10.0, None])
def test_every_result_is_at_the_working_magnification(two_series, monkeypatch, given):
    """The magnification measured from the checkerboard (here 9.5x; the synthetic board is too
    small for its lines to be fitted) is the working one, which every conversion to the subject
    uses; the one given only labels the lens."""
    from lenstuner import grid

    monkeypatch.setattr(grid, "scale", lambda *a: grid.Scale(9.5, 50.0, None, 40, 0.1))
    r = measure.measure(_series(two_series), given, 44.55, 0.28, "x", step_um=1.5,
                        say=lambda *_: None, grid_square_mm=0.25)
    o = r.profile.optics
    assert o.magnification == 9.5 and r.profile.measured["magnification_from"] == "checkerboard"
    assert o.given_magnification == given
    assert o.subject_um_per_px == pytest.approx(44.55 / o.magnification)
    assert chart.legend_text(r.profile) == f"x: {given or o.magnification:g}x / 0.28"


def test_a_negative_step_turns_only_the_focus_heights_over(two_series):
    """The same frames with the step negative are a series with camera and target moving
    closer: the focus graphs' heights change sign; nothing else changes."""
    def run(step):
        return measure.measure(_series(two_series), 10, 44.55, 0.28, "x", step_um=step,
                               say=lambda *_: None).profile

    a, b = run(1.5), run(-1.5)
    assert a.focus and b.focus and b.focus["step_um"] == 1.5
    for key in ("red_um", "green_um", "blue_um"):
        assert b.focus[key] == pytest.approx([-v for v in a.focus[key]], abs=2e-4)
    assert b.measured["na"] == a.measured["na"]
    assert b.measured["center_blur_um"] == a.measured["center_blur_um"]


def test_an_f_number_without_a_magnification_is_at_the_one_measured(two_series, monkeypatch):
    """An f-number given without the magnification (`settings.Settings.nominal_na`, a function of
    it) gets the one the checkerboard measures: its NA there is the nominal one."""
    from lenstuner import grid

    monkeypatch.setattr(grid, "scale", lambda *a: grid.Scale(9.5, 50.0, None, 40, 0.1))
    asked = []
    r = measure.measure(_series(two_series), None, 44.55,
                        lambda mag: asked.append(mag) or mag / 40, "x", step_um=1.5,
                        say=lambda *_: None, grid_square_mm=0.25)
    assert asked == [9.5]
    assert r.profile.optics.given_na == pytest.approx(9.5 / 40)


def test_a_first_magnification_comes_from_the_checkerboard(tmp_path):
    """With only the checkerboard's square size given, a frame's squares give the magnification
    to start from: 50 px squares of 44.55 um pixels, 0.25 mm on the target, are 8.91x."""
    frames, _ = make_focus_series(w=800, h=500, n=21, checker=50)
    io.write_rgb(tmp_path / "f.tif", frames[10], "uint16")
    assert measure._magnification_from(tmp_path / "f.tif", 44.55, 0.25) == pytest.approx(
        50 * 44.55 / 250, rel=0.02)


def test_a_series_without_a_step_is_measured_at_each_edges_sharpest_frame(two_series):
    """No step_um: the blur, CA and magnification as usual, the aperture as given, a note for
    the command line, and nothing focus-related (no NA from the blur growth, no focus graphs)."""
    said = []
    r = measure.measure(_series(two_series), 10, 44.55, 0.28, "x", say=said.append)
    p = r.profile
    assert any("no step given" in s for s in said)
    assert p.mtf50 is not None and p.focus is None
    assert (p.optics.na, p.measured["na_from"]) == (0.28, "given")
    assert not any("step" in w or "NA couldn't" in w for w in p.warnings)     # not in the report
    with pytest.raises(measure.MeasureError, match="give na"):
        measure.measure(_series(two_series), 10, 44.55, None, "x", say=lambda *_: None)


def test_strips_are_kept_and_reused(two_series, capsys):
    """A series' strips are kept beside its folder; measuring again reads them, not the frames,
    and gives the same profile."""
    from lenstuner import profile, strips

    folders = [two_series / "target1", two_series / "target2"]
    args = [str(two_series)]
    assert main(args) == 0
    capsys.readouterr()
    assert all((strips.folder_for(f) / "strips.json").is_file() for f in folders)
    base = two_series.resolve() / two_series.name
    first = profile.load(f"{base}.profile.json").to_dict()
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "pass 1: reading" not in out and "pass 2" not in out
    assert profile.load(f"{base}.profile.json").to_dict() == first


def _blur_grid(f):
    xs, ys = np.linspace(-17.5, 17.5, 72), np.linspace(10.0, -10.0, 41)     # up positive, as drawn
    gx, gy = np.meshgrid(xs, ys)
    return xs, ys, f(gx, gy)


def test_the_sweet_spot_is_where_the_blur_is_centered():
    xs, ys, z = _blur_grid(lambda x, y: 2 + 0.01 * ((x + 3.4) ** 2 + (y - 0.6) ** 2))
    z[:5, :8] = np.nan                                       # a blank corner changes nothing
    (cx, cy), r = measure.sweet_spot(xs, ys, z)
    assert (cx, cy) == (pytest.approx(-3.4, abs=0.3), pytest.approx(0.6, abs=0.3))
    assert 0 < r < 15


def test_the_sweet_spot_is_a_sharp_spot_off_a_centered_field():
    """A sharp spot off the center of a field otherwise centered (as the generic 2x): the spot."""
    xs, ys, z = _blur_grid(lambda x, y: 2 + 0.01 * np.maximum(np.hypot(x, y) - 10, 0) ** 2
                           - 0.6 * np.exp(-((x - 4.3) ** 2 + (y + 2.5) ** 2) / 24))
    (cx, cy), r = measure.sweet_spot(xs, ys, z)
    assert (cx, cy) == (pytest.approx(4.3, abs=0.5), pytest.approx(-2.5, abs=0.5))
    assert r < 8


def test_the_sweet_spot_is_found_where_it_runs_off_the_frame():
    """Sharpest beyond the left edge: no contour is round there, and the center is still to the
    left, its circle against the edge."""
    xs, ys, z = _blur_grid(lambda x, y: 2 + 0.01 * ((x + 20) ** 2 + y ** 2))
    (cx, cy), r = measure.sweet_spot(xs, ys, z)
    assert cx < -10 and abs(cy) < 0.5


def test_a_stray_low_cell_is_not_the_sweet_spot():
    xs, ys, z = _blur_grid(lambda x, y: 2 + 0.01 * ((x - 5) ** 2 + y ** 2))
    z[0, 0] = 1.0                                             # one noisy cell in a corner
    (cx, cy), _ = measure.sweet_spot(xs, ys, z)
    assert cx == pytest.approx(5, abs=0.5)


def test_a_map_with_no_spread_has_no_sweet_spot():
    xs, ys, z = _blur_grid(lambda x, y: 2 + 0 * x)
    assert measure.sweet_spot(xs, ys, z) is None
    assert measure.sweet_spot(xs, ys, np.full_like(z, np.nan)) is None


def test_the_sweet_spot_sees_through_a_gap_in_the_edges():
    """Blank cells inside the edges (a stretch that didn't measure) are filled from a wider
    smoothing before the sweet spot is found; cells outside the edges stay blank."""
    xs, ys, z = _blur_grid(lambda x, y: 2 + 0.01 * ((x + 3.4) ** 2 + (y - 0.6) ** 2))
    weight = np.ones_like(z)
    outside = np.zeros_like(z, bool)
    outside[:, :3] = True
    s2 = z ** 2
    shown = z.copy()
    shown[:, 3:] = np.where((np.abs(xs[3:] + 8)[None, :] < 3), np.nan, z[:, 3:])   # a gap
    shown[outside] = np.nan
    filled = measure._gaps_filled(shown, np.where(np.isfinite(shown), s2, np.nan), weight,
                                  outside, 2.0, 1.0)
    assert np.isfinite(filled[:, 3:]).all() and np.isnan(filled[outside]).all()
    (fx, fy), _ = measure.sweet_spot(xs, ys, filled)
    (gx, gy), _ = measure.sweet_spot(xs, ys, shown)          # the gap left blank
    assert abs(fx + 3.4) < 0.5 * abs(gx + 3.4) and abs(fy - 0.6) < 0.5


def test_a_flat_field_measures_the_light(halves, tmp_path):
    import matplotlib.pyplot as plt

    yy, xx = np.mgrid[0:H, 0:W]
    half = np.hypot((W - 1) / 2, (H - 1) / 2)
    rho = np.hypot(xx - (W - 1) / 2 - 64, yy - (H - 1) / 2) / half     # centered 64 px right
    light = (0.8 * np.cos(np.radians(30) * rho) ** 4).astype(np.float32)
    io.write_rgb(tmp_path / "flat.tif", [light] * 3, "uint16")
    said = []
    res = measure.measure([_left(halves), _right(halves)], 10, PITCH, 0.28,
                          "halves", say=said.append, light=[tmp_path / "flat.tif"])
    b = res.profile.brightness
    assert b["from"] == "flat field" and b["frames"] == 1
    assert res.flat.center_mm[0] == pytest.approx(64 * PITCH / 1000, abs=0.1)
    assert abs(res.flat.center_mm[1]) < 0.1
    assert any("from 1 flat-field frame" in s for s in said)
    assert any(s.startswith("light at the corner") for s in said)
    assert len(b["map"]) == round(brightness.MAP_COLUMNS * H / W)
    assert ("relative_illumination",) in chart.page_graphs([res.profile])
    fig = chart._figure([res.profile], kinds=("relative_illumination",))
    assert chart.LIGHT_TITLE in [t.get_text() for t in fig.texts]
    plt.close(fig)
    io.write_rgb(tmp_path / "small.tif", [light[:500, :800]] * 3, "uint16")
    with pytest.raises(measure.MeasureError, match="the flat field is 800 x 500"):
        measure.measure([_left(halves)], 10, PITCH, 0.28, "x", say=lambda *_: None,
                        light=[tmp_path / "small.tif"])


def test_a_clipped_white_is_found_by_its_pile_at_the_top(tmp_path):
    rng = np.random.default_rng(0)
    smooth = np.clip(rng.normal(0.5, 0.15, (200, 300)), 0, 0.99).astype(np.float32)
    cut = np.minimum(smooth * 1.6, 1.0).astype(np.float32)       # a brighter picture, cut at 1
    io.write_rgb(tmp_path / "fine.tif", [smooth] * 3, "uint16")
    io.write_rgb(tmp_path / "cut.tif", [cut, smooth, smooth], "uint16")
    assert measure.clipped(tmp_path / "fine.tif") == []
    assert measure.clipped(tmp_path / "cut.tif") == ["R"]


def test_a_short_focus_range_says_how_many_steps_to_add_at_which_end():
    """A range reaching under 1 depth of field past the edges' focus at an end warns, as does one
    under 2 when it cost the NA or edges at an end frame. The ends are named by distance, with a
    positive step the first frames being the nearest, and the steps to reach 2 depths of field
    rounded up."""
    from types import SimpleNamespace

    def series(first, last, at_ends=0.0, dof_frames=4.0):
        return SimpleNamespace(name="target1", frames=30, spare_dof=(first, last),
                               at_ends=at_ends, dof_frames=dof_frames)
    short = measure._short_range
    assert short(series(2.0, 2.5), 1.5) is None                              # enough at both
    assert short(series(1.5, 3.0), 1.5) is None                     # short of 2, but cost nothing
    w = short(series(1.5, 3.0), 1.5, na_lost=True)
    assert w.startswith("target1: the focus range is too short") and w.endswith(
        "Capture at least 2 more steps at the nearest end")
    assert short(series(0.3, 3.0), 1.5).endswith("at least 7 more steps at the nearest end")
    assert short(series(0.3, 3.0), -1.5).endswith("at the farthest end")
    both = short(series(0.25, 1.5, at_ends=0.1), 1.5)
    assert both.endswith("at least 7 more steps at the nearest end and 2 more at the farthest")
    assert "10% of the strong edges are sharpest at an end frame" in both
    assert short(series(1.5, 3.0, at_ends=0.1), 1.5) is not None          # edges lost at an end
    assert short(series(0.95, 3.0, dof_frames=0.9), 1.5).endswith(
        "at least 1 more step at the nearest end")
    assert short(series(0.0, 0.0), None) is None                            # no step given


def test_the_end_frame_note_is_given_when_the_range_warning_is_not():
    """Edges sharpest at an end frame are said in the range warning when it is given, and
    otherwise (no step given, or range enough) in a note of their own."""
    from types import SimpleNamespace

    r = SimpleNamespace(name="target1", frames=30, spare_dof=(3.0, 3.0), at_ends=0.3,
                        dof_frames=4.0)
    assert measure._short_range(r, None) is None                    # no step: no range warning
    assert measure._at_ends(r).startswith("target1: 30% of the strong edges are sharpest")
    assert measure._at_ends(SimpleNamespace(name="t", frames=30, at_ends=0.01)) is None
    assert measure._at_ends(SimpleNamespace(name="t", frames=1, at_ends=0.5)) is None


def test_a_dark_rim_past_the_lit_circle_is_not_counted_as_missing_edges():
    """Past the lit circle no capture can give edges: the blank share is of the lit part only,
    and a corner is the outer part of the lit circle, not of the frame."""
    w, h, cell = 400, 300, 10
    gy, gx = np.meshgrid((np.arange(30) + 0.5) * cell, (np.arange(40) + 0.5) * cell,
                         indexing="ij")
    rho = np.hypot(gx - (w - 1) / 2, gy - (h - 1) / 2) / np.hypot((w - 1) / 2, (h - 1) / 2)
    s2 = np.where(rho <= 0.7, 1.0, np.nan)                  # edges everywhere the light reaches
    edge_map = (s2, None, cell, np.zeros_like(s2, bool))
    assert measure._blank_share(edge_map, w, h, None) > 0.2              # the rim, if all lit
    assert measure._blank_share(edge_map, w, h, 0.7) == pytest.approx(0.0, abs=0.01)
    # edges out to rho 0.68 in every quadrant: the corners of a circle lit to 0.7 are covered
    ang = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    rr = np.tile([0.62, 0.68], 2000)
    half = np.hypot((w - 1) / 2, (h - 1) / 2)
    x, y = (w - 1) / 2 + rr * half * np.cos(ang), (h - 1) / 2 + rr * half * np.sin(ang)
    edges = blur.Edges(x, y, np.ones_like(x), np.zeros_like(x), np.ones_like(x))
    _, bare = measure._notes(edges, [], w, h, object(), 0.7)
    assert bare == []
    _, bare = measure._notes(edges, [], w, h, object(), None)            # the frame's corners
    assert len(bare) == 4
    words = measure._coverage(0.2, [], vignetted=True)
    assert "20% of the lit part of the frame" in words


def test_whites_near_the_top_warn_and_clipped_ones_warn_only_of_clipping(tmp_path):
    """A 16-bit image whose whites reach 95 % of its top is near clipping; one at 70 % isn't;
    a float image has no top to come near, so only clipping can be told there."""
    rng = np.random.default_rng(0)
    base = rng.uniform(0.1, 0.6, (200, 300)).astype(np.float32)
    for white, kind, near in ((0.95, "uint16", True), (0.7, "uint16", False),
                              (0.95, "float32", False)):
        img = base.copy()
        img[:40, :60] = white + rng.uniform(-0.01, 0.01, (40, 60))
        path = tmp_path / f"{kind}_{white}.tif"
        io.write_rgb(path, [img] * 3, kind)
        assert measure.near_top(path) is near
        assert measure.clipped(path) == []
