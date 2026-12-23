"""Strips: a focus series measured from raw pixel strips across its edges (`strips.py`)."""

import math
import shutil

import cv2
import numpy as np
import pytest
from synth import apply_ca as synth_ca
from synth import checkerboard, corner_difference, make_astig_series, make_focus_series

from lenstuner import ca, curvature, io, kernels, strips
from lenstuner.profile import CaModel

W, H, N, SIGMA0 = 800, 500, 21, 1.2
R_TRUE = CaModel(-1.37, -0.343, -0.095, -0.055)
B_TRUE = CaModel(0.361, 0.946, 0.149, 0.320)


@pytest.mark.parametrize("sigma", [0.4, 1.5, 4.0])
def test_an_edge_fit_recovers_the_width_and_center(sigma):
    """Samples at every fraction of a pixel from the edge, as a strip's pixels are."""
    rng = np.random.default_rng(1)
    d = np.sort(rng.uniform(-40, 40, 300))
    erf = np.vectorize(math.erf)
    v = 0.1 + 0.35 * (1 + erf((d - 0.3) / (sigma * 2 ** 0.5))) + rng.normal(0, 0.003, len(d))
    c, s, lo, hi, rms, used = kernels._fit_edge(d, v, len(d), 2.0, 40)
    assert s == pytest.approx(sigma, rel=0.03) and c == pytest.approx(0.3, abs=0.03)
    assert (lo, hi) == pytest.approx((0.1, 0.8), abs=0.01) and rms < 0.01


def test_a_strip_is_the_pixels_nearest_its_normal_line():
    img = np.random.default_rng(0).random((60, 80, 3)).astype(np.float32)
    pos = np.array([[40.3, 30.6]])
    a = math.radians(25)
    nrm = np.array([[math.cos(a), math.sin(a)]])
    out = kernels.band_sample(img, pos, nrm, 10)
    for i in (0, 7, 20):
        for r in (-1, 0, 1):
            col, row = kernels.band_pixel(40.3, 30.6, nrm[0, 0], nrm[0, 1], i, r, 10)
            assert np.array_equal(out[0, i, r + 1], img[row, col])
    # the middle row is the nearest pixel to the line in each column
    col, row = kernels.band_pixel(40.3, 30.6, nrm[0, 0], nrm[0, 1], 15, 0, 10)
    assert abs(30.6 + (col - 40.3) * math.tan(a) - row) <= 0.5


def _write(folder, frames):
    folder.mkdir(parents=True)
    paths = []
    for k, f in enumerate(frames):
        p = folder / f"{k:03d}.tif"
        io.write_rgb(p, f, "uint16")
        paths.append(p)
    return paths


def _measure(top, frames, limit=None, say=lambda *_: None):
    paths = _write(top / "target1", frames)
    (r,) = strips.measure_all([top / "target1"], [paths], ["target1"], say, 1.5, 10.0,
                              W * 44.55 / 1000, 0.55, limit)
    return r


@pytest.fixture(scope="module")
def color(tmp_path_factory):
    """Red focused 1.5 frames later than green and blue 1 frame earlier, with lateral CA."""
    frames, z = make_focus_series(W, H, N, SIGMA0, channel_shift=(1.5, 0.0, -1.0))
    half = float(np.hypot((W - 1) / 2, (H - 1) / 2))
    for f in frames:
        f[0], f[2] = synth_ca(f[0], R_TRUE, half), synth_ca(f[2], B_TRUE, half)
    top = tmp_path_factory.mktemp("color")
    return frames, z, _measure(top, frames), top


def test_each_colors_focus_blur_and_lateral_ca(color):
    frames, z, r, _ = color
    f = r.focus
    assert len(r) > 3000 and r.at_ends < 0.02 and r.profile_ok.mean() > 0.8
    for c, shift in ((0, 1.5), (2, -1.0)):
        assert np.median(f["z"][c] - f["z"][1]) == pytest.approx(shift, abs=0.1)
    zt = z[f["y"].astype(int), f["x"].astype(int)]
    assert np.median(f["z"][1] - zt) == pytest.approx(0.0, abs=0.35)       # gray's own focus
    ok = np.isfinite(r.shift_r) & np.isfinite(r.shift_b)
    got = ca.fit_edge_shifts(r.x[ok], r.y[ok], r.nx[ok], r.ny[ok],
                             {"R": r.shift_r[ok], "B": r.shift_b[ok]}, W, H)
    for name, true in (("R", R_TRUE), ("B", B_TRUE)):
        assert corner_difference(got[name], true, W, H) < 0.1


def test_a_dozen_frames_give_the_focus_fit(tmp_path):
    """Twelve frames over a tilted, curved target, with axial color: every sample whose focus
    was found is used, and the color comes back. Leaving out samples within 5 frames of either
    end, as LensTuner once did, would leave none."""
    frames, _ = make_focus_series(W, H, 12, SIGMA0, channel_shift=(1.5, 0.0, -1.0))
    f = _measure(tmp_path, frames).focus
    fc = curvature.fit([dict(f, step_um=1.5)], W, H, 0.28)
    assert fc is not None and fc.samples == f["z"].shape[1] > 3000
    assert not np.all((f["z"] >= 5) & (f["z"] <= 6), 0).any()   # 5 frames from the ends: none
    assert fc.color == pytest.approx((1.5 * 1.5, -1.0 * 1.5), abs=0.15)   # um


def test_the_blur_is_taken_at_focus(tmp_path):
    frames, _ = make_focus_series(W, H, N, SIGMA0)
    r = _measure(tmp_path, frames)
    assert np.median(r.s2) == pytest.approx(SIGMA0 ** 2, rel=0.15)
    assert r.blur_per_frame2 == pytest.approx(0.9 ** 2, rel=0.3)


def test_the_result_doesnt_depend_on_how_much_runs_at_once(color, tmp_path):
    """One process at a time, or several: every number the same."""
    frames, _, r, top = color
    shutil.copytree(top / "target1", tmp_path / "target1", ignore=shutil.ignore_patterns("strips"))
    paths = sorted((tmp_path / "target1").iterdir())
    (one,) = strips.measure_all([tmp_path / "target1"], [paths], ["target1"],
                                lambda *_: None, 1.5, 10.0, W * 44.55 / 1000, 0.55, limit=1)
    for key in ("x", "y", "s2", "shift_r", "shift_b", "profiles", "defocus2"):
        assert np.array_equal(getattr(one, key), getattr(r, key), equal_nan=True), key
    assert np.array_equal(one.focus["z"], r.focus["z"])


def test_the_strips_file_is_made_away_from_the_series_folder_and_then_copied(tmp_path,
                                                                            monkeypatch):
    """Its rows are written scattered through a memory map, which a network drive does slowly (and
    can fail at): so the series' folder, which may be on one, only gets the finished file."""
    made = []
    real = np.lib.format.open_memmap

    def spy(path, *args, **kwargs):
        if kwargs.get("mode") == "w+":                    # (np.load maps existing files too)
            made.append(path)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(np.lib.format, "open_memmap", spy)
    frames, _ = make_focus_series(W, H, 12, SIGMA0)
    _measure(tmp_path, frames)
    assert len(made) == 1
    assert tmp_path not in made[0].parents and not made[0].exists()   # made elsewhere, then gone
    assert (tmp_path / "target1" / "strips" / "strips.npy").is_file()


def test_frames_without_edges_at_a_cell_dont_give_its_sharpest_width(tmp_path):
    """Far from focus a frame has no edge in a cell, only noise, whose ridges are narrow and faint:
    a series that runs on far past focus has many such frames, and their widths must not be taken
    for the sharpest edge (a blur scale of 0.2 px, a focus width of whole series, no sites)."""
    n, cells = 40, 4
    for k in range(n):
        out = {}
        for f in strips.LEVELS:
            cs = np.full(cells, np.nan, np.float16)
            cp = np.zeros(cells, np.float32)
            cs[0], cp[0] = 0.06, 0.012                    # noise: a narrow ridge, and faint
            if 17 <= k <= 23:                             # the cell's own edge, in and near focus
                width2 = 2.0 + 0.8 * (k - 20) ** 2
                cs[0], cp[0] = width2, 0.1 / np.sqrt(width2 / 2.0)
            out.update({f"cs{f}": cs, f"cp{f}": cp, f"g{f}": np.array([cells, 1], np.int32)})
        np.savez(tmp_path / f"{k:06d}.npz", **out)
    s2, pa, grid, per = strips._columns(tmp_path, n)
    focus, smin, half, seen = strips._focus_per_cell(s2[1], per)
    assert smin[0] == pytest.approx(2.0, rel=0.01)
    assert focus[0] == pytest.approx(20.0, abs=0.5)
    assert seen[0] == 7                                   # the noise frames are not counted


def test_frames_no_site_needs_are_not_read_again(tmp_path):
    """A series that runs on far past focus: pass 2 reads only the frames within a site's window
    (3 focus widths, about 1.5 frames here) of the edges' focus, not the 12 far ones added."""
    frames, _ = make_focus_series(W, H, N, SIGMA0)
    far = [[cv2.GaussianBlur(p, (0, 0), 8.0) for p in frames[-1]]] * 12
    said = []
    _measure(tmp_path, frames + far, say=said.append)
    line = next(s for s in said if "pass 2 reads" in s)
    read = int(line.split("reads ")[1].split(" of")[0])
    assert read <= N + 5 and f"of {N + 12} frames" in line


def test_a_series_sites_dont_depend_on_the_others(color, tmp_path):
    """Measured with another series and a budget too small for both, a series uses the first of
    its own sites: its strips are those it was cut with alone, and aren't cut again."""
    frames, _, _, top = color
    shutil.copytree(top / "target1", tmp_path / "target1", ignore=shutil.ignore_patterns("strips"))
    other, _ = make_focus_series(W, H, N, SIGMA0, seed=5)
    paths = {1: sorted((tmp_path / "target1").iterdir()),
             2: _write(tmp_path / "target2", other)}
    inputs = [tmp_path / f"target{k}" for k in (1, 2)]
    said = []
    strips.measure_all(inputs[:1], [paths[1]], ["target1"], said.append, 1.5, 10.0,
                       W * 44.55 / 1000, 0.55)
    said.clear()
    a, b = strips.measure_all(inputs, [paths[1], paths[2]], ["target1", "target2"],
                              said.append, 1.5, 10.0, W * 44.55 / 1000, 0.55, budget=4000)
    cut = [s for s in said if "pass 2 reads" in s]
    assert len(cut) == 1 and "target2" in cut[0]          # only the new series is cut
    assert len(a) + len(b) < 4000


def test_the_first_sites_are_spread_evenly(color):
    """Any number of sites from the start of a series' order: each cell's strongest first."""
    _, _, _, top = color
    sv = strips.survey(top / "target1", N)
    c = strips.candidates(sv)
    cells = np.unique(c["cell"])
    first = c["cell"][:len(cells)]
    assert len(np.unique(first)) == len(cells)            # one from every cell first
    k = len(c["x"]) // 3
    per = np.bincount(np.searchsorted(cells, c["cell"][:k]), minlength=len(cells))
    full = np.bincount(np.searchsorted(cells, c["cell"]), minlength=len(cells))
    assert np.all(per >= np.minimum(full, per.max() - 1))  # water-filled: no cell short


def test_astigmatism_from_sites_clear_of_corners(tmp_path):
    """A checkerboard with known astigmatism (sagittal focus 4 rho^2 frames after tangential):
    no focus sample sits near an edge running another way (a corner), and the astigmatism comes
    back."""
    w, h = 800, 520
    frames, _, _ = make_astig_series(w, h, 17, image=checkerboard(w, h, 100, 12.0, (20, -10)))
    paths = _write(tmp_path / "target1", frames)
    (r,) = strips.measure_all([tmp_path / "target1"], [paths], ["t"],
                              lambda *_: None, 1.0, 10.0, w * 44.55 / 1000, 0.55)
    f = r.focus
    from scipy.spatial import cKDTree

    pairs = cKDTree(np.c_[f["x"], f["y"]]).query_pairs(6.0, output_type="ndarray")
    dot = np.abs(f["nx"][pairs[:, 0]] * f["nx"][pairs[:, 1]]
                 + f["ny"][pairs[:, 0]] * f["ny"][pairs[:, 1]])
    assert (dot > strips.CORNER_COS).all()
    fc = curvature.fit([dict(f, step_um=1.0)], w, h, 0.28)
    i = np.argmin(np.abs(fc.rho - 0.7))
    assert fc.astigmatism[1, i] - fc.astigmatism[0, i] == pytest.approx(4 * fc.rho[i] ** 2,
                                                                         rel=0.15)


def test_the_focus_parabola_weighs_each_width_by_its_share():
    """Near focus width^2 is a parabola; a few frames out a thin stroke's fitted width balloons,
    faster than any parabola (as on printed text: 1.4 times it 3 frames out, 2.8 times 4 out).
    Weighted by relative error the focus is the edge's own and the blur there about right (on
    text about 15 % low in sigma^2: the ballooning still leans on it); with equal weights the
    focus moves and the blur at focus falls far below zero."""
    z = np.arange(11)
    for v0 in (5.0, 5.3):
        d = z - v0
        y = 2.4 + 2.4 * d * d
        y = np.where(np.abs(d) > 2.5, y * 2.0 ** (np.abs(d) - 2.5), y)
        v, y0, _, _, flag = kernels.focus_fits(np.array([0]), np.array([11]),
                                               z.astype(np.int64), y[:, None].astype(np.float64),
                                               4.0, 11)
        assert flag[0, 0] == 0 and v[0, 0] == pytest.approx(v0, abs=0.03)
        assert y0[0, 0] == pytest.approx(2.4, rel=0.2)
        near = np.abs(z - 5) <= 4
        c = np.polyfit(z[near] - 5, y[near], 2)
        assert c[2] - c[1] ** 2 / (4 * c[0]) < 0             # what equal weights would give


def test_a_blown_up_profile_is_not_clean():
    """A profile whose levels nearly met reads far beyond its rise once scaled between them."""
    good = np.tile(np.linspace(0, 0.7, 10), (3, 1))
    spike = good.copy()
    spike[1, 4] = 40.0
    empty = np.full((3, 10), np.nan)
    assert list(strips.blown_up(np.stack([good, spike, empty]))) == [False, True, False]
    assert strips.blown_up(np.zeros((0, 3, 5))).shape == (0,)          # no profiles at all


def test_the_clean_limits_grow_only_for_series_whose_best_edges_fit_poorly():
    rng = np.random.default_rng(1)
    sharp = rng.uniform(0.012, 0.04, 500)
    assert strips.fit_relax(sharp) == 1.0                     # sharp edges: the limits as set
    soft = rng.uniform(0.06, 0.12, 500)
    assert strips.fit_relax(soft) == pytest.approx(np.percentile(soft, 10) / strips.SHARP_RMS)
    assert strips.fit_relax(np.full(5, 0.5)) == 1.0           # too few to judge
    assert strips.fit_relax(np.full(100, np.nan)) == 1.0


def test_the_focus_surface_is_a_stiff_fit_that_outliers_dont_move():
    """A tilted, curved focus (plane + rho^2 + rho^4) with noise and a few far edges (dust, a
    stray edge): the surface follows the shape and leaves the far ones out."""
    rng = np.random.default_rng(3)
    w, h, n = 800, 500, 4000
    xs, ys = rng.uniform(0, w, n), rng.uniform(0, h, n)
    r = math.hypot(w / 2, h / 2)
    u, t = (xs - (w - 1) / 2) / r, (ys - (h - 1) / 2) / r
    q = u * u + t * t
    truth = 20 + 3 * u - 2 * t + 4 * q - 1.5 * q * q
    z = truth + rng.normal(0, 0.3, n)
    z[:80] += 25                                         # far from the surface
    surface, rms = strips._focus_surface(xs, ys, z, np.ones(n, bool), w, h)
    assert np.abs(surface(xs, ys) - truth).max() < 0.1
    assert rms == pytest.approx(0.3, rel=0.15)
    assert strips._focus_surface(xs[:10], ys[:10], z[:10], np.ones(10, bool), w, h) is None


def test_a_site_takes_its_strip_nearest_the_surface_or_none_beyond_its_strips():
    sites = strips.Sites(np.zeros(2), np.zeros(2), np.ones(2, np.float32), np.zeros(2, np.float32),
                         np.zeros(2, np.float32), np.ones(2, np.float32), np.array([0, 4]),
                         np.array([4, 4]), np.array([0, 0, 0, 0, 1, 1, 1, 1]),
                         np.array([10, 11, 12, 13, 10, 11, 12, 13], np.int32),
                         np.zeros((8, 2)), 8, 1)
    at, gap = strips._slots_at(sites, np.array([11.3, 20.0]))
    assert at[0] == 1 and gap[0] == pytest.approx(0.3)
    assert np.isnan(gap[1])                              # the surface misses its strips


def test_a_series_moved_toward_its_end_has_less_to_spare_there(tmp_path):
    """Moved 4 frames toward the end, a series reaches about 4 frames less past its edges' focus
    there, and about 4 more at its start."""
    spare = {}
    for shift, sub in ((0.0, "middle"), (4.0, "late")):
        frames, _ = make_focus_series(W, H, N, SIGMA0, depth=np.full((H, W), shift))
        res = _measure(tmp_path / sub, frames)
        spare[sub] = np.array(res.spare_dof) * res.dof_frames
    assert spare["middle"][1] - spare["late"][1] == pytest.approx(4.0, abs=1.5)
    assert spare["late"][0] - spare["middle"][0] == pytest.approx(4.0, abs=1.5)


def test_the_spare_range_is_past_the_nearest_and_farthest_edges_in_depths_of_field():
    """What a series reaches past its edges' focus at each end is taken from their 2nd and 98th
    percentiles, so a few stray edges don't decide it."""
    z = np.r_[np.full(3, 0.0), np.full(100, 6.0), np.full(97, 12.0)]   # 1.5% strays at frame 0
    valid = np.ones(200, bool)
    lo, hi = strips._spare_range(z, valid, 21, 4.0)
    assert lo == pytest.approx(6.0 / 4) and hi == pytest.approx((20 - 12.0) / 4)
    assert strips._spare_range(z, np.zeros(200, bool), 21, 4.0) is None
