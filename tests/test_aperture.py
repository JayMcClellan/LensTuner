"""The NA from how fast edges blur with focus (`aperture.py`)."""

import numpy as np
import pytest

from lenstuner import aperture


def _curvature(na):
    """The variance's growth across one direction, per um^2 of focus, for an evenly lit pupil,
    as the window reads it."""
    return 0.5 * (-1 - np.log1p(-na * na) / (na * na)) * aperture.WINDOW_SHARE


@pytest.mark.parametrize("na", [0.055, 0.14, 0.28, 0.42, 0.75])
def test_the_na_comes_back_from_its_curvature(na):
    um_per_px, step = 0.4, 3.0
    b = _curvature(na) * (step / um_per_px) ** 2                 # px^2 per frame^2
    assert aperture.na(b, um_per_px, step) == pytest.approx(na, rel=1e-6)


def _spread(na, um_per_px, step, offsets, a=9.0, lean=0.3):
    b = _curvature(na) * (step / um_per_px) ** 2
    k = np.asarray(offsets, float)
    return aperture.Spread(k, a + lean * k + b * k * k, np.full(len(k), 1000), 5000)


def test_the_curvature_is_fitted_over_two_depths_of_field():
    na, um_per_px, step, lam = 0.28, 0.41, 3.5, 0.55
    sp = _spread(na, um_per_px, step, range(-12, 13))
    b, reach = aperture.curvature(sp, um_per_px, step, lam, dof_frames=4.0)
    assert aperture.na(b, um_per_px, step) == pytest.approx(na, rel=1e-6)
    assert reach == pytest.approx(2 * lam / na ** 2 / step, rel=0.02)     # 2 DOF, in frames


def test_too_little_to_fit_gives_nothing():
    sp = _spread(0.28, 0.41, 3.5, range(0, 6))                   # one side of focus only
    assert aperture.curvature(sp, 0.41, 3.5, 0.55, 4.0) is None
    sp = _spread(0.28, 0.41, 3.5, range(-5, 6))
    sp.seeds = 10
    assert aperture.curvature(sp, 0.41, 3.5, 0.55, 4.0) is None


def test_a_series_mostly_soft_at_focus_is_soft():
    """Edges much wider at focus than the optics' blur scale (text on paper, dust) are left out
    of the NA (`strips._na`); a few among sharp ones leave it measured, but a target whose edges
    are mostly soft is too soft to measure it."""
    none = np.zeros(0)
    assert not aperture.soft(aperture.Spread(none, none, none, 300, soft=100))     # some dust
    assert aperture.soft(aperture.Spread(none, none, none, 0, soft=1200))          # text
    assert not aperture.soft(aperture.Spread(none, none, none, 0, soft=aperture.MIN_SEEDS - 1))


# ---- a perfect lens, by wave optics -----------------------------------------------------------

def _edge(na, z_um, t_um, pixel_um, n=1024):
    """An edge's profile through an evenly lit circular pupil of `na`, defocused by `z_um` at
    the subject (the exact phase, k z sqrt(1 - s^2)), incoherent light, averaged over a sensor
    pixel, at `t_um` from the edge."""
    dx = 2 * (t_um[-1] + 4 * pixel_um * 3) / n * 1.6
    ds = 0.55 / (n * dx)
    s = (np.arange(n) - n // 2) * ds
    sx, sy = np.meshgrid(s, s)
    s2 = sx * sx + sy * sy
    pupil = np.where(s2 <= na * na,
                     np.exp(2j * np.pi / 0.55 * z_um * np.sqrt(np.clip(1 - s2, 0, 1))), 0)
    amp = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(pupil)))
    lsf = (np.abs(amp) ** 2).sum(0)
    esf = np.cumsum(lsf / lsf.sum())
    k = max(1, int(round(pixel_um / dx)))
    esf = np.convolve(esf, np.ones(k) / k, mode="same")
    return np.interp(t_um, (np.arange(n) - n // 2) * dx, esf)


@pytest.mark.parametrize("na,mag", [(0.14, 5.31), (0.42, 21.29)])
def test_a_perfect_lens_reads_its_own_na(na, mag):
    """Edges through an evenly lit pupil of known NA, half a depth of field apart, their line
    spread measured over the window a strip gives it (STRIP_B blur scales either side, the blur
    scale the edges' own width at focus: diffraction's here), every half px, and fitted: the NA
    comes back (the window's share, WINDOW_SHARE and WINDOW_READ, accounted for)."""
    from lenstuner import blur, strips

    step, pixel = 0.55 / na ** 2 / 2, 4.35 / mag
    b = blur.DIFFRACTION_FACTOR * 0.55 / na / pixel
    half = np.ceil(strips.STRIP_B * b)
    t = np.arange(-half, half + 0.25, 0.5)
    ks = np.arange(-6, 7)
    var = []
    for k in ks:
        p = _edge(na, k * step, t * pixel, pixel)
        lsf = np.gradient(p, t[1] - t[0])
        c = (lsf * t).sum() / lsf.sum()
        var.append((lsf * (t - c) ** 2).sum() / lsf.sum())
    sp = aperture.Spread(ks.astype(float), np.array(var), np.full(len(ks), 1000), 5000)
    b, _ = aperture.curvature(sp, pixel, step, 0.55, 2.0, half * pixel)
    assert aperture.na(b, pixel, step, half * pixel) == pytest.approx(na, rel=0.01)
