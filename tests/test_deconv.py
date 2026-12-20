import cv2
import numpy as np
import pytest
from synth import edge_sigmas, make_label

from lenstuner import blur, deconv
from lenstuner.profile import BlurField

# half-diagonal of a 120 x 90 image is 74.4 px; sigma 1.0 -> 2.2 radially, 1.0 -> 1.4 tangentially
SMALL = BlurField((1.0, 4.0, 0.0), (1.0, 0.5, 0.0), 0.95, (0, 0), 0.5)


def test_adjoint_identity():
    rng = np.random.default_rng(0)
    shape = (90, 120)
    psf = deconv.make_psf(SMALL, shape)
    # reflect101 at the border is not mirrored in the adjoint, so the identity
    # is exact for images that are zero within one kernel radius of the border
    m = psf.radius + 1
    x, y = (np.pad(rng.random((shape[0] - 2 * m, shape[1] - 2 * m)), m) for _ in range(2))
    lhs = float(np.sum(deconv.field_blur(x, psf) * y))
    rhs = float(np.sum(x * deconv.field_blur(y, psf, adjoint=True)))
    assert lhs == pytest.approx(rhs, rel=1e-12)


def test_flat_image_stays_flat_and_constant_field_is_a_gaussian():
    const = BlurField((2.25, 0, 0), (2.25, 0, 0), 0.95, (0, 0), 0.5)
    shape = (120, 160)
    psf = deconv.make_psf(const, shape)
    assert np.allclose(deconv.field_blur(np.full(shape, 0.7), psf), 0.7, atol=1e-9)
    rng = np.random.default_rng(1)
    img = cv2.GaussianBlur(rng.random(shape).astype(np.float64), (0, 0), 1.5)
    ref = cv2.GaussianBlur(img, (0, 0), 1.5, borderType=cv2.BORDER_REFLECT_101)
    got = deconv.field_blur(img, psf)
    assert np.abs(got - ref)[20:-20, 20:-20].max() < 1e-3


def test_support_and_clamp():
    wide = BlurField((900.0, 0, 0), (900.0, 0, 0), 0.9, (0, 0), 0.95)
    psf = deconv.make_psf(wide, (100, 100))
    assert psf.sigma_max == pytest.approx(5 * 0.95)      # held at X * diffraction
    assert psf.radius == 19
    tiny = BlurField((0.01, 0, 0), (0.01, 0, 0), 0.9, (0, 0), 0.95)
    assert deconv.make_psf(tiny, (100, 100)).sigma_max == pytest.approx(0.95)


def test_gain_amount_follows_rms_blur():
    amount = deconv.gain_amount(SMALL, (90, 120), 1.0)
    assert amount[45, 60] == pytest.approx(1.0, abs=0.02)         # center
    assert amount[0, 0] > 1.4
    assert deconv.gain_amount(SMALL, (90, 120), 0.0).max() == 0.0


def test_zero_strength_is_identity_and_rl_sharpens():
    field = BlurField((4.0, 3.0, 0.0), (4.0, 0.5, 0.0), 0.93, (0, 0), 0.5)
    planes, _ = make_label(600, 400, seed=5, sigma2_radial=field.sigma2_radial_px2,
                           sigma2_tangential=field.sigma2_tangential_px2, noise=0.0005)
    same = deconv.deconvolve(planes, field, 0.0)
    for a, b in zip(planes, same, strict=True):
        assert np.allclose(a, b)
    out = deconv.deconvolve(planes, field, 1.0)
    # all three channels get the same gain, so color ratios are kept
    ratio = (out[0] + 1e-3) / (out[1] + 1e-3) / ((planes[0] + 1e-3) / (planes[1] + 1e-3))
    assert np.abs(ratio - 1).max() < 0.05

    def read(ps):
        luma = sum(ps) / 3
        return blur.fit_field(edge_sigmas(luma), 600, 400)

    before, after = read(planes), read(out)
    assert np.sqrt(after.sigma2_radial[0]) < 0.9 * np.sqrt(before.sigma2_radial[0])


def _noisy_blurred():
    field = BlurField((4.0, 3.0, 0.0), (4.0, 0.5, 0.0), 0.93, (0, 0), 0.5)
    planes, _ = make_label(600, 400, seed=6, sigma2_radial=field.sigma2_radial_px2,
                           sigma2_tangential=field.sigma2_tangential_px2, noise=0.004)
    return planes, field


def test_plain_rl_runs_the_requested_count():
    planes, field = _noisy_blurred()
    changes = []
    deconv.deconvolve(planes, field, 1.0, 4, report=lambda i, c: changes.append(c))
    assert len(changes) == 4
