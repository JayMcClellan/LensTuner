import cv2
import numpy as np
import pytest
from synth import airy_kernel, edge_sigmas, make_label, scene

from lenstuner import blur
from lenstuner.profile import Optics

W, H = 1600, 1000


def _fit(planes):
    luma = sum(planes) / 3
    return blur.fit_field(edge_sigmas(luma), W, H)


def _sigma(coeffs, rho):
    q = rho * rho
    return float(np.sqrt(coeffs[0] + coeffs[1] * q + coeffs[2] * q * q))


@pytest.mark.parametrize("sigma", [1.5, 3.5])
def test_constant_blur_reads_slightly_low(sigma):
    planes, _ = make_label(W, H, seed=0, sigma2_radial=(sigma**2, 0, 0))
    fit = _fit(planes)
    for rho in (0.0, 0.5, 0.9):
        for c in (fit.sigma2_radial, fit.sigma2_tangential):
            assert 0.85 * sigma < _sigma(c, rho) < 1.02 * sigma
    assert np.hypot(*fit.stretch) < 0.15            # no false stretch


@pytest.mark.parametrize("tilt", [5, 45])
def test_a_checkerboard_of_large_squares_gives_edges_only_at_its_edges(tilt):
    """The flat squares hold faint steps (stacking seams, dust); they are not target edges."""
    ss, sigma, side = 3, 1.6, 330
    yy, xx = np.mgrid[0:H * ss, 0:W * ss].astype(np.float32) / ss
    a = np.radians(tilt)

    def uv(x, y):
        return ((x - W / 2) * np.cos(a) + (y - H / 2) * np.sin(a),
                (y - H / 2) * np.cos(a) - (x - W / 2) * np.sin(a))

    u, v = uv(xx, yy)
    board = ((np.floor(u / side) + np.floor(v / side)) % 2).astype(np.float32)
    img = cv2.resize(0.05 + 0.9 * board, (W, H), interpolation=cv2.INTER_AREA)
    rng = np.random.default_rng(2)
    for _ in range(150):                      # faint steps: seams between stacked frames
        x, y = rng.integers(20, W - 200), rng.integers(20, H - 200)
        img[y:y + rng.integers(20, 150), x:x + rng.integers(20, 150)] += 0.004
    img = cv2.GaussianBlur(img, (0, 0), sigma)
    img += rng.normal(0, 0.0005, img.shape).astype(np.float32)
    e = edge_sigmas(img)
    eu, ev = uv(e.x, e.y)
    off = np.minimum(np.abs((eu + side / 2) % side - side / 2),
                     np.abs((ev + side / 2) % side - side / 2))
    assert len(e) > 2000
    assert np.mean(off > 4) < 0.02            # nearly every edge pixel lies on a square's edge


def test_radial_and_tangential_blur_vary_across_the_field():
    rad, tan = (2.0, 3.0, 6.0), (2.0, 0.5, 0.0)
    planes, _ = make_label(W, H, seed=1, sigma2_radial=rad, sigma2_tangential=tan)
    fit = _fit(planes)
    for rho in (0.0, 0.5, 0.85):
        for got, true in ((fit.sigma2_radial, rad), (fit.sigma2_tangential, tan)):
            assert 0.88 * _sigma(true, rho) < _sigma(got, rho) < 1.03 * _sigma(true, rho)
    assert _sigma(fit.sigma2_radial, 0.85) > 1.5 * _sigma(fit.sigma2_tangential, 0.85)


def test_target_stretch_is_recovered_and_separated():
    planes, truth = make_label(W, H, seed=2, sigma2_radial=(3.0, 0, 0), stretch=(0.6, -0.4))
    fit = _fit(planes)
    assert fit.stretch == pytest.approx((0.6, -0.4), abs=0.1)
    # the stretch kernel's isotropic part stays in the blur, the lens part is not inflated
    true = np.sqrt(3.0 + truth.iso_extra)
    assert 0.9 * true < _sigma(fit.sigma2_radial, 0.0) < 1.02 * true


@pytest.mark.parametrize("mag,na", [(10, 0.28), (20, 0.4), (2, 0.055)])
def test_diffraction_sigma_matches_what_the_estimator_reads_on_an_airy_psf(mag, na):
    optics = Optics(mag, 35.64, 35.64e3 / 8192, na)
    k = airy_kernel(na, optics.wavelength_um, optics.pixel_um / mag)
    luma = cv2.filter2D(scene(W, H, 0), -1, k, borderType=cv2.BORDER_REFLECT_101)
    read = np.sqrt(_fit_luma(luma).sigma2_radial[0])
    assert 0.9 < read / blur.diffraction_sigma_px(optics) < 1.15


def _fit_luma(luma):
    return blur.fit_field(edge_sigmas(luma), W, H)


def test_too_few_edges_falls_back_to_diffraction():
    optics = Optics(10, 35.64, 4.35, 0.28)
    e = edge_sigmas(np.full((300, 400), 0.5, np.float32))
    field, fit = blur.fit_edges(e, 400, 300, optics)
    assert not field.fit_ok and fit is None
    sr, st = field.sigmas(0.7)
    assert sr == pytest.approx(blur.diffraction_sigma_px(optics))
    assert st == pytest.approx(sr)


def _bars(width_px, sigma=1.6, size=600):
    img = np.ones((size, size), np.float32)
    for x in range(40, size - 40, 40):
        img[:, x:x + width_px] = 0.0
    return cv2.GaussianBlur(img, (0, 0), sigma)


def test_thin_bars_are_dropped_but_wide_bars_still_read_the_blur():
    # a thin bar is not a step: it reads too sharp, so its edges must not be used
    thin = edge_sigmas(_bars(2))
    wide = edge_sigmas(_bars(20))
    assert len(wide) > 20 * max(len(thin), 1)
    assert 0.85 * 1.6 < np.sqrt(np.median(wide.s2)) < 1.02 * 1.6
    if len(thin):
        assert np.sqrt(np.median(thin.s2)) > 0.85 * 1.6
