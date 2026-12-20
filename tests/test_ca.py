import cv2
import numpy as np
import pytest
from synth import apply_ca as synth_ca
from synth import corner_difference, make_label, measure_strips

from lenstuner import ca
from lenstuner.profile import CaModel

R_TRUE = CaModel(-1.37, -0.343, -0.095, -0.055)
B_TRUE = CaModel(0.361, 0.946, 0.149, 0.320)


@pytest.fixture(scope="module")
def label():
    return make_label(1600, 1000, seed=3, sigma2_radial=(2.0, 0, 0),
                      ca={"R": R_TRUE, "B": B_TRUE})


def _edges(planes, top):
    """A single image's edge records with both color shifts, measured from its strips."""
    r, _ = measure_strips(top, [planes])
    ok = np.isfinite(r.shift_r) & np.isfinite(r.shift_b)
    return (r.x[ok], r.y[ok], r.nx[ok], r.ny[ok]), {"R": r.shift_r[ok], "B": r.shift_b[ok]}


def _fit(planes, top):
    h, w = planes[0].shape
    where, shifts = _edges(planes, top)
    return ca.fit_edge_shifts(*where, shifts, w, h)


def test_recovers_known_ca(label, tmp_path):
    planes, _ = label
    got = _fit(planes, tmp_path)
    h, w = planes[0].shape
    for name, true in (("R", R_TRUE), ("B", B_TRUE)):
        assert corner_difference(got[name], true, w, h) < 0.03
        assert got[name].tx == pytest.approx(true.tx, abs=0.02)
        assert got[name].ty == pytest.approx(true.ty, abs=0.02)


def test_recovers_ca_on_a_checkerboard_with_large_flat_squares(tmp_path):
    """Most pixels are flat, with only sensor noise in them; the fit rests on the edges."""
    w, h, ss = 1600, 1000, 3
    yy, xx = np.mgrid[0:h * ss, 0:w * ss].astype(np.float32) / ss
    a = np.radians(5)
    u = (xx - w / 2) * np.cos(a) + (yy - h / 2) * np.sin(a)
    v = (yy - h / 2) * np.cos(a) - (xx - w / 2) * np.sin(a)
    board = (np.floor(u / 330) + np.floor(v / 330)) % 2
    img = cv2.resize(0.05 + 0.9 * board.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (0, 0), 1.8)
    half = float(np.hypot((w - 1) / 2, (h - 1) / 2))
    rng = np.random.default_rng(5)
    planes = [g * img for g in (0.8, 1.0, 0.7)]
    planes[0], planes[2] = synth_ca(planes[0], R_TRUE, half), synth_ca(planes[2], B_TRUE, half)
    planes = [np.maximum(p + rng.normal(0, 0.0005, p.shape), 0).astype(np.float32) for p in planes]
    got = _fit(planes, tmp_path)
    for name, true in (("R", R_TRUE), ("B", B_TRUE)):
        assert corner_difference(got[name], true, w, h) < 0.05


def test_correction_then_refit_leaves_little(label, tmp_path):
    planes, _ = label
    fixed = ca.apply_ca(planes, {"R": R_TRUE, "B": B_TRUE})
    assert fixed[1] is planes[1]
    left = _fit(fixed, tmp_path)
    h, w = planes[0].shape
    for m in left.values():
        assert corner_difference(m, CaModel(), w, h) < 0.03


def test_rings_follow_the_true_shift(label, tmp_path):
    planes, _ = label
    h, w = planes[0].shape
    where, shifts = _edges(planes, tmp_path)
    models = ca.fit_edge_shifts(*where, shifts, w, h)
    rings = ca.ring_shifts(*where, shifts, models, w, h, np.linspace(0, 0.95, 9))
    assert len(rings) >= 6
    for rho, r, b in rings:
        assert r == pytest.approx(R_TRUE.radial(rho), abs=0.06)
        assert b == pytest.approx(B_TRUE.radial(rho), abs=0.06)


def test_rings_see_a_model_that_is_wrong(label, tmp_path):
    planes, _ = label
    h, w = planes[0].shape
    where, shifts = _edges(planes, tmp_path)
    wrong = {"R": CaModel(R_TRUE.k1 * 0.5, R_TRUE.k3, R_TRUE.tx, R_TRUE.ty), "B": B_TRUE}
    rings = ca.ring_shifts(*where, shifts, wrong, w, h, np.linspace(0, 0.95, 9))
    rho, r, _ = rings[-1]
    assert r == pytest.approx(R_TRUE.radial(rho), abs=0.1)      # the ring finds the real shift
    assert abs(wrong["R"].radial(rho) - R_TRUE.radial(rho)) > 0.3


def test_zero_model_is_identity():
    rng = np.random.default_rng(0)
    planes = [rng.random((64, 80)).astype(np.float32) for _ in range(3)]
    out = ca.apply_ca(planes, {"R": CaModel(), "B": CaModel()})
    for a, b in zip(planes, out, strict=True):
        assert np.abs(a - b).max() < 1e-5


def test_edge_replication_keeps_magnification():
    # A model that shrinks the plane must not pull in black or mirrored pixels at the border.
    plane = np.tile(np.linspace(0.2, 0.8, 100, dtype=np.float32), (60, 1))
    out = ca.apply_ca([plane, plane, plane], {"R": CaModel(k1=-3.0)})[0]
    assert out[:, 0].min() >= 0.2 - 1e-4 and out[:, -1].max() <= 0.8 + 1e-4
