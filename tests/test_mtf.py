import math

import cv2
import numpy as np
import pytest
from scipy.special import erf
from synth import measure_strips

from lenstuner import blur, mtf
from lenstuner.profile import BlurField, Optics

W, H = 1600, 1000
OPTICS = Optics(10, 35.64, 35.64e3 / W, 0.28)


def _mtf50(img, top):
    """The MTF50 field and the chart's dots from a gray image's clean edge profiles (measured
    from its strips), as a measurement pools them (`measure.py`)."""
    r, _ = measure_strips(top, [[img] * 3])
    ok = r.profile_ok
    rho, c2 = blur._geometry(blur.Edges(r.x[ok], r.y[ok], r.nx[ok], r.ny[ok], r.s2[ok]), W, H)
    return mtf.fit_profiles([mtf.EdgeProfiles(rho, c2, r.profiles[ok], step=r.profile_step)],
                             OPTICS)


@pytest.mark.parametrize("sigma", [1.2, 2.0, 3.5])
def test_f50_of_a_gaussian_edge_gives_back_its_sigma(sigma):
    x = np.arange(-24, 24.01, mtf.STEP)
    esf = 0.5 * (1 + erf(x / (sigma * math.sqrt(2))))
    assert mtf.SIGMA_PER_F50 / mtf.f50(esf) == pytest.approx(sigma, rel=0.02)


def test_an_ideal_lens_has_its_mtf50_where_the_airy_curve_says():
    x = mtf._AIRY_X50
    assert 2 / math.pi * (math.acos(x) - x * math.sqrt(1 - x * x)) == pytest.approx(0.5)
    o = Optics(10, 35.64, 4.35, 0.28)
    # 0.28 NA, 0.55 um: cutoff 1018 cycles/mm at the subject; 10x and 4.35 um make that 0.443
    # cycles/px on the sensor
    cutoff = 2 * 0.28 / 0.55 * 4.35 / 10
    assert mtf.diffraction_sigma_px(o) == pytest.approx(
        mtf.SIGMA_PER_F50 / (x * cutoff), rel=1e-9)


@pytest.mark.parametrize("sigma", [1.2, 2.0, 3.5])
def test_a_grid_of_dots_reads_its_gaussian_blur(sigma, tmp_path):
    ss, pitch = 3, 260.0
    yy, xx = np.mgrid[0:H * ss, 0:W * ss].astype(np.float32) / ss
    u, v = xx / pitch, yy / pitch
    row = np.round(v) % 2
    cx = (np.floor(u - 0.5 * row + 0.5) + 0.5 * row) * pitch
    dots = (np.hypot(xx - cx, yy - np.round(v) * pitch) < 80).astype(np.float32)
    img = cv2.resize(0.9 - 0.8 * dots, (W, H), interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (0, 0), sigma)
    img += np.random.default_rng(1).normal(0, 0.0005, img.shape).astype(np.float32)
    field, bins, center = _mtf50(img, tmp_path)
    assert field.fit_ok and bins
    assert center is not None and center[0] == pytest.approx(sigma, rel=0.06)
    for rho in (0.0, 0.5, 0.85):
        for s in field.sigmas_unclamped(rho):
            assert s == pytest.approx(sigma, rel=0.06)


@pytest.mark.parametrize("tilt", [0.5, 5, 45])
def test_a_checkerboard_reads_its_blur_with_no_split_between_radial_and_tangential(tilt,
                                                                                    tmp_path):
    """Only edges at 45 degrees to the radius over much of the frame: nothing tells radial blur
    from tangential, and the answer must not run away. Every ring still gets its dot, the true
    blur, at any angle of the board."""
    ss, sigma, side = 3, 1.8, 330
    yy, xx = np.mgrid[0:H * ss, 0:W * ss].astype(np.float32) / ss
    a = np.radians(tilt)
    u = (xx - W / 2) * np.cos(a) + (yy - H / 2) * np.sin(a)
    v = (yy - H / 2) * np.cos(a) - (xx - W / 2) * np.sin(a)
    board = ((np.floor(u / side) + np.floor(v / side)) % 2).astype(np.float32)
    img = cv2.resize(0.05 + 0.9 * board, (W, H), interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (0, 0), sigma)
    img += np.random.default_rng(3).normal(0, 0.0005, img.shape).astype(np.float32)
    field, dots, _ = _mtf50(img, tmp_path)
    assert field.fit_ok
    for rho in (0.0, 0.5, 0.9):
        for s in field.sigmas_unclamped(rho):
            assert s == pytest.approx(sigma, rel=0.1)
    assert len(dots) >= 8                                    # the center's and every ring's
    assert all(s == pytest.approx(sigma, rel=0.05) for _, s in dots)


def test_when_all_edges_are_diagonal_radial_and_tangential_come_out_equal():
    rho = np.linspace(0.1, 0.9, 12)
    s2 = 4 + 3 * rho**2
    field = mtf.fit_records(rho, np.full(12, 0.5), s2, OPTICS)
    assert field.sigma2_radial_px2 == pytest.approx(field.sigma2_tangential_px2)
    assert field.sigma2_radial_px2[0] == pytest.approx(4, rel=0.05)


def test_when_directions_are_known_radial_and_tangential_are_separated():
    rho = np.tile(np.linspace(0.1, 0.9, 20), 2)
    c2 = np.r_[np.ones(20), np.zeros(20)]
    s2 = np.r_[4 + 6 * rho[:20] ** 2, 4 + 1 * rho[20:] ** 2]
    field = mtf.fit_records(rho, c2, s2, OPTICS)
    sr, st = field.sigmas_unclamped(0.8)
    assert sr == pytest.approx(math.sqrt(4 + 6 * 0.64), rel=0.08)
    assert st == pytest.approx(math.sqrt(4 + 0.64), rel=0.08)


def test_with_few_groups_there_is_no_radial_tangential_split():
    rho = np.linspace(0.1, 0.9, 10)
    c2 = np.r_[np.ones(5), np.zeros(5)]
    field = mtf.fit_records(rho, c2, 4 + 5 * rho**2, OPTICS)
    assert field.sigma2_radial_px2 == field.sigma2_tangential_px2


def test_too_few_edges_leave_a_diffraction_only_field():
    none = np.zeros(0)
    field, bins, center = mtf.fit_profiles(
        [mtf.EdgeProfiles(none, none, np.zeros((0, 3, len(mtf.T))))], OPTICS)
    assert not field.fit_ok and bins == [] and center is None
    assert field.diffraction_sigma_px == pytest.approx(mtf.diffraction_sigma_px(OPTICS))


def _pooled_sigma(sigmas):
    """The MTF50 sigma of Gaussian edges of `sigmas` averaged with equal weight: where their mean
    MTF falls to 0.5."""
    from scipy.optimize import brentq

    f = brentq(lambda f: np.mean([math.exp(-2 * (math.pi * s * f) ** 2) for s in sigmas]) - 0.5,
               1e-6, 1.0)
    return mtf.SIGMA_PER_F50 / f


def _ring_profiles(c2, sigma, n, seed=0):
    """`n` edge profiles at random places in the middle ring band (rho 0.4 to 0.6), each facing
    by `c2` with blur `sigma` (either may be per profile)."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * math.pi, n)
    r = rng.uniform(0.4, 0.6, n) * np.hypot((W - 1) / 2, (H - 1) / 2)
    x, y = (W - 1) / 2 + r * np.cos(a), (H - 1) / 2 + r * np.sin(a)
    return _erf_profiles(x, y, np.broadcast_to(c2, (n,)).astype(float),
                         np.broadcast_to(sigma, (n,)).astype(float), seed)


@pytest.mark.parametrize("c2", [1.0, 0.5, 0.0])
def test_a_ring_whose_edges_all_face_one_way_still_gets_a_dot_of_their_blur(c2):
    """Along the radius, across it, or all at 45 degrees to it: the ring's dot is its edges' own
    blur, whatever way they face."""
    s = _ring_profiles(c2, 1.8, 3000)
    dots = mtf.ring_dots([s], np.array([0.4, 0.6]), s.profiles.shape[1:], s.step, 1.0)
    assert len(dots) == 1 and dots[0][1] == pytest.approx(1.8, rel=0.02)


@pytest.mark.parametrize("radial_share", [0.5, 0.9])
def test_a_rings_dot_averages_its_directions_with_equal_weight(radial_share):
    """Edges along the radius blurred 1.5 px, across it 2.5 px: the dot is the two averaged
    (their mean MTF's 50 % point, between them), however many of each there are."""
    n = 6000
    k = int(n * radial_share)
    s = _ring_profiles(np.r_[np.ones(k), np.zeros(n - k)], np.r_[np.full(k, 1.5),
                                                                  np.full(n - k, 2.5)], n)
    dots = mtf.ring_dots([s], np.array([0.4, 0.6]), s.profiles.shape[1:], s.step, 1.0)
    assert dots[0][1] == pytest.approx(_pooled_sigma([1.5, 2.5]), rel=0.03)
    assert 1.5 < dots[0][1] < 2.5


def _erf_profiles(x, y, c2, sigma, seed=0):
    """Edge profiles of Gaussian-blurred steps (`sigma` px each) at (x, y), as strips keep them:
    each color's part of gray's profile, with a little noise."""
    from lenstuner import series

    t = mtf.T
    prof = 0.5 * (1 + erf(t[None, :] / (np.asarray(sigma)[:, None] * math.sqrt(2))))
    prof = prof + np.random.default_rng(seed).normal(0, 0.002, prof.shape)
    parts = np.stack([g * prof for g in series.GRAY], 1).astype(np.float32)
    rho = np.hypot(x - (W - 1) / 2, y - (H - 1) / 2) / np.hypot((W - 1) / 2, (H - 1) / 2)
    return mtf.EdgeProfiles(rho, c2, parts, np.zeros(len(x)), x, y)


def _local(sets, field):
    length = np.hypot(W, H) / 24
    return mtf.local_blur(sets, field, W, H, 50.0, length, 100)


def test_the_blur_map_reads_each_places_own_blur():
    """Edges of every direction, sharper on the left than the right and none past x = 1300: each
    place reads its own MTF50 sigma, and where there are no edges, nothing."""
    rng = np.random.default_rng(1)
    n = 20000
    x, y = rng.uniform(0, 1300, n), rng.uniform(0, H, n)
    sigma = np.where(x < W / 2, 1.5, 2.5)
    field = BlurField((4.0, 0.0, 0.0), (4.0, 0.0, 0.0), 1.0, (0.0, 0.0), 0.5)
    s2, near = _local([_erf_profiles(x, y, rng.uniform(0, 1, n), sigma)], field)
    cx = (np.arange(s2.shape[1]) + 0.5) * 50
    rows = slice(4, -4)
    assert np.nanmedian(s2[rows, cx < 600]) == pytest.approx(1.5 ** 2, rel=0.05)
    assert np.nanmedian(s2[rows, (cx > 1000) & (cx < 1150)]) == pytest.approx(2.5 ** 2, rel=0.05)
    assert np.isnan(s2[:, cx > 1450]).all() and (near[:, cx < 1200] > 100).all()


def test_the_blur_map_reads_its_edges_own_blur_whichever_way_they_face():
    """Every edge faces along the radius, blurred 1.5 px; the field model says across it is
    2 px: the map shows the edges' own 1.5 px, as the blur graph's dots do. With half the edges
    across the radius at 2.5 px, the two directions averaged."""
    rng = np.random.default_rng(2)
    n = 20000
    x, y = rng.uniform(0, W, n), rng.uniform(0, H, n)
    field = BlurField((2.25, 0.0, 0.0), (4.0, 0.0, 0.0), 1.0, (0.0, 0.0), 0.5)
    s2, _ = _local([_erf_profiles(x, y, np.ones(n), np.full(n, 1.5))], field)
    assert np.nanmedian(s2[4:-4, 4:-4]) == pytest.approx(1.5 ** 2, rel=0.05)
    c2 = (np.arange(n) % 2).astype(float)                   # alternately along and across
    s2, _ = _local([_erf_profiles(x, y, c2, np.where(c2 > 0.5, 1.5, 2.5))], field)
    assert np.nanmedian(s2[4:-4, 4:-4]) == pytest.approx(_pooled_sigma([1.5, 2.5]) ** 2,
                                                         rel=0.06)


def test_the_center_is_measured_as_a_disc_the_way_a_ring_is():
    """Blur 1.2 px within 100 px of the center, 2.5 px beyond: the center's dot comes first, from
    a disc just wide enough for one (as a ring's, all its edges whichever way they face), reads the
    inner blur, and the first ring starts where it ends; with few edges near the center the disc
    is wider, and still reads it."""
    rng = np.random.default_rng(3)
    n = 40000
    x, y = rng.uniform(0, W, n), rng.uniform(0, H, n)
    r = np.hypot(x - (W - 1) / 2, y - (H - 1) / 2)
    sigma = np.where(r < 100, 1.2, 2.5)
    c2 = rng.uniform(0, 1, n)
    half = np.hypot((W - 1) / 2, (H - 1) / 2)
    _, dots, center = mtf.fit_profiles([_erf_profiles(x, y, c2, sigma)], OPTICS)
    assert center[0] == pytest.approx(1.2, rel=0.05) and center[1] < 100 / half
    assert dots[0][0] < center[1] < dots[1][0]                  # first, inside its disc
    ring = blur.ring_edges(float(np.quantile(r / half, blur.RHO_MAX_QUANTILE)))[1]
    assert dots[1][0] - center[1] > ring / 4        # no sliver of a ring crowding it
    few = (r > 60) | (rng.uniform(0, 1, n) < 0.2)               # most edges near it taken out
    _, _, sparse = mtf.fit_profiles([_erf_profiles(x[few], y[few], c2[few], sigma[few])], OPTICS)
    assert sparse[1] > center[1] and sparse[0] == pytest.approx(1.2, rel=0.05)


def test_the_profile_window_grows_with_the_blur_and_keeps_its_sample_count():
    assert mtf.grid(1.6) == (mtf.HALF, mtf.STEP)                    # sharp edges: as before
    half, step = mtf.grid(13.0)
    assert half == pytest.approx(mtf.HALF_PER_B * 13.0) and step > mtf.STEP
    assert len(np.arange(-half, half + step / 2, step)) == mtf.SAMPLES == len(mtf.T)
    assert mtf.flat_px(mtf.HALF) == mtf.FLAT_PX and mtf.flat_px(2 * mtf.HALF) == 2 * mtf.FLAT_PX


def test_a_diffraction_blurred_edge_reads_its_blur_with_a_window_scaled_to_it():
    """An ideal circular lens's edge (its tails fall slowly), 17 px blur by 1 / (2 MTF50): a
    fixed 24 px window reads it 10 % low, one scaled to its blur scale (about 13 px) within 3 %."""
    blur_px = 17.0
    fc = 1 / (2 * blur_px) / mtf._AIRY_X50                       # cutoff, cycles per px
    f = np.linspace(0, fc, 4000)
    u = f / fc
    m = 2 / math.pi * (np.arccos(u) - u * np.sqrt(1 - u * u))
    x = np.arange(-1500, 1500.01, 0.25)
    lsf = np.empty_like(x)
    for i in range(0, len(x), 2000):
        xs = x[i:i + 2000]
        lsf[i:i + 2000] = 2 * np.trapezoid(
            m[None, :] * np.cos(2 * math.pi * f[None, :] * xs[:, None]), f, axis=1)
    esf = np.cumsum(lsf) * 0.25
    esf /= esf[-1]

    def read(half, step):
        t = np.linspace(-half, half, mtf.SAMPLES)
        v = np.interp(t, x, esf)
        n = int(mtf.flat_px(half) / step)
        v = (v - v[:n].mean()) / (v[-n:].mean() - v[:n].mean())
        return 1 / (2 * mtf.f50(v, step))

    assert read(*mtf.grid(0.0)) == pytest.approx(blur_px, rel=0.12)
    assert read(*mtf.grid(13.0)) == pytest.approx(blur_px, rel=0.03)
    assert read(*mtf.grid(0.0)) < 0.93 * read(*mtf.grid(13.0))


def _ideal_edge(lam_na_px, n=1024, dx=0.125):
    """An aberration-free lens's edge from its 2-D pupil (lambda / NA in px), over square pixels,
    and its true MTF50 (cycles/px)."""
    f = np.fft.fftfreq(n, dx)
    fx, fy = np.meshgrid(f, f)
    pupil = ((fx * fx + fy * fy) * lam_na_px ** 2 <= 1).astype(float)
    lsf = np.fft.fftshift((np.abs(np.fft.ifft2(pupil)) ** 2).sum(0))
    k = int(round(1 / dx))
    lsf = np.convolve(lsf, np.ones(k) / k, mode="same")
    otf = np.abs(np.fft.rfft(np.fft.ifftshift(lsf)))
    otf /= otf[0]
    nu = np.fft.rfftfreq(n, dx)
    j = np.nonzero(otf < 0.5)[0][0]
    true = nu[j - 1] + (otf[j - 1] - 0.5) / (otf[j - 1] - otf[j]) * (nu[j] - nu[j - 1])
    esf = np.cumsum(lsf)
    return (np.arange(n) - n // 2) * dx, esf / esf[-1], true


@pytest.mark.parametrize("lam_na_px", [4.5, 6.8, 10.7])
def test_the_window_gain_takes_out_what_the_window_cuts_from_diffractions_tails(lam_na_px):
    """f50's window cuts an ideal lens's slowly falling tails and reads its blur 2 to 4 % low;
    divided by window_gain, the reading is the true MTF50."""
    x, esf, true = _ideal_edge(lam_na_px)
    half, step = mtf.grid(0.235 * lam_na_px)
    read = mtf.f50(np.interp(np.arange(-half, half + step / 2, step), x, esf), step)
    sigma_d = mtf.SIGMA_PER_F50 / (mtf._AIRY_X50 * 2 / lam_na_px)
    gain = mtf.window_gain(sigma_d, step)
    assert read / true - 1 == pytest.approx(gain - 1, abs=0.005)
    assert read / gain == pytest.approx(true, rel=0.005)


def test_the_window_gain_grows_with_the_pixels_the_blur_spans():
    step = mtf.grid(1.0)[1]
    gains = [mtf.window_gain(mtf.SIGMA_PER_F50 / (mtf._AIRY_X50 * 2 / lam), step)
             for lam in (2.0, 4.5, 10.7)]
    assert 1.0 < gains[0] < gains[1] < gains[2] < 1.06
