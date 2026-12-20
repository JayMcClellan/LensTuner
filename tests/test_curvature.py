"""Field curvature, axial color and astigmatism from the per-color focus of focus series."""

import numpy as np
import pytest

from lenstuner import curvature

W, H, STEP, NA, FRAMES = 1200, 800, 2.0, 0.28, 60
HALF = np.hypot((W - 1) / 2, (H - 1) / 2)
CURVE = (-6.0, -4.0)                    # um: green's rho^2 and rho^4 terms
RED, BLUE = (1.0, 0.0, 0.5), (-0.5, 1.5, 0.0)   # um: a + b rho^2 + c rho^4 from green


def _truth(rho, terms):
    return terms[0] + terms[1] * rho**2 + terms[2] * rho**4


def _set(seed, tilt=(10.0, -6.0), z0=30.0, noise=0.3, n=4000, extra=None, astig=None):
    """One series' focus samples (frames): a tilt plane plus the curvature, per color. With
    `astig` (tangential and sagittal rho^2, rho^4 terms in um), each sample also gets an edge
    direction, and green's curvature is cos^2 T + sin^2 S by that direction."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, W - 1, n), rng.uniform(0, H - 1, n)
    u, v = (x - (W - 1) / 2) / HALF, (y - (H - 1) / 2) / HALF
    rho = np.hypot(u, v)
    green = z0 * STEP + tilt[0] * u + tilt[1] * v + CURVE[0] * rho**2 + CURVE[1] * rho**4
    out = {}
    if astig is not None:
        # edges along or across the radius, a few degrees off, and a few slanted ones
        a = np.arctan2(v, u) + rng.choice([0, np.pi / 2], n) + rng.normal(0, np.radians(4), n)
        slant = rng.random(n) < 0.1
        a[slant] = rng.uniform(0, np.pi, slant.sum())
        nx, ny = np.cos(a), np.sin(a)
        cos2 = ((nx * u + ny * v) / np.maximum(rho, 1e-9)) ** 2
        tangential = astig[0] * rho**2 + astig[1] * rho**4
        sagittal = astig[2] * rho**2 + astig[3] * rho**4
        green = z0 * STEP + tilt[0] * u + tilt[1] * v + cos2 * tangential + (1 - cos2) * sagittal
        out = dict(nx=nx, ny=ny)
    if extra is not None:
        green = green + extra(u, v)
    z = np.stack([green + _truth(rho, RED), green, green + _truth(rho, BLUE)])
    z = z / STEP + rng.normal(0, noise, z.shape)
    return dict(x=x, y=y, z=z, frames=FRAMES, step_um=STEP, **out)


def test_curvature_and_color_come_back_through_any_tilt():
    sets = [_set(k, tilt=(8.0 * k - 8, 5.0 - 4 * k), z0=25 + 4 * k) for k in range(3)]
    fc = curvature.fit(sets, W, H, NA)
    for rho in (0.3, 0.6, 0.9):
        i = np.argmin(np.abs(fc.rho - rho))
        r = fc.rho[i]
        green = CURVE[0] * r**2 + CURVE[1] * r**4
        assert fc.curves[1, i] == pytest.approx(green, abs=0.15)
        assert fc.curves[0, i] == pytest.approx(green + _truth(r, RED), abs=0.15)
        assert fc.curves[2, i] == pytest.approx(green + _truth(r, BLUE), abs=0.15)
    assert fc.curves[1, 0] == 0.0
    assert fc.color == pytest.approx((1.0, -0.5), abs=0.1)
    assert len(fc.rings) == curvature.RINGS and fc.series == 3
    assert fc.dof_um == pytest.approx(curvature.depth_of_field_um(NA))
    assert not fc.notes
    assert fc.astigmatism is None and not fc.astig_rings      # no edge directions given


def test_astigmatism_splits_green_by_edge_direction():
    astig = (-2.0, -3.0, -8.0, -2.0)        # tangential flatter than sagittal
    fc = curvature.fit([_set(k, astig=astig, z0=25 + 3 * k) for k in range(3)], W, H, NA)
    for rho in (0.4, 0.8):
        i = np.argmin(np.abs(fc.rho - rho))
        r = fc.rho[i]
        assert fc.astigmatism[0, i] == pytest.approx(astig[0] * r**2 + astig[1] * r**4, abs=0.2)
        assert fc.astigmatism[1, i] == pytest.approx(astig[2] * r**2 + astig[3] * r**4, abs=0.2)
    assert fc.astigmatism[:, 0] == pytest.approx([0, 0])
    assert len(fc.astig_rings) >= curvature.RINGS - 1
    outer = fc.astig_rings[-1]
    assert outer[1] > outer[2]                          # the tangential dots sit above
    # the field curvature is midway between the two, whatever mix of edges there is
    assert fc.curves[1] == pytest.approx(fc.astigmatism.mean(0))
    rho, red, green, blue = next(r for r in fc.rings if r[0] == outer[0])
    assert green == pytest.approx((outer[1] + outer[2]) / 2)
    assert red - green == pytest.approx(_truth(rho, RED), abs=0.3)



def test_astigmatism_stops_where_it_cant_be_measured_reliably():
    """Beyond rho 0.6 the focus of each sample scatters by 3 depths of field (a target that is
    hard to measure there): the rings wholly out there have no astigmatism dot (one partly out
    there still reads through it, by a robust fit); the field curvature's rings, a median of all
    the samples, are all there."""
    rng = np.random.default_rng(7)

    def outer(u, v):
        return np.where(np.hypot(u, v) > 0.6, rng.normal(0, 20.0, u.size), 0.0)

    astig = (-2.0, -3.0, -8.0, -2.0)
    fc = curvature.fit([_set(k, astig=astig, z0=25 + 3 * k, extra=outer) for k in range(3)],
                       W, H, NA)
    assert fc.astig_rings and max(r[0] for r in fc.astig_rings) < 0.7
    assert len(fc.rings) == curvature.RINGS

def test_a_series_with_camera_and_target_moving_closer_has_a_negative_step():
    """A capture system may run its focus either way. The same series taken with camera and
    target moving closer (its frames in the opposite order), the step negative, measures the
    same."""
    def reversed_run(d):
        d = dict(d, z=(FRAMES - 1) - d["z"], step_um=-STEP)
        d["z_err"] = np.full_like(d["z"], 0.05)
        return d

    forward = [dict(_set(k, astig=(-2.0, -3.0, -8.0, -2.0), z0=25 + 3 * k),
                    z_err=np.full((3, 4000), 0.05)) for k in range(3)]
    a = curvature.fit(forward, W, H, NA)
    b = curvature.fit([reversed_run(d) for d in forward], W, H, NA)
    assert b.samples == a.samples and b.step_um == STEP
    assert b.curves == pytest.approx(a.curves, abs=1e-6)
    assert b.astigmatism == pytest.approx(a.astigmatism, abs=1e-6)
    assert b.color == pytest.approx(a.color, abs=1e-6)


def test_samples_whose_focus_is_poorly_measured_are_left_out():
    d = _set(0)
    d["z_err"] = np.full_like(d["z"], 0.05)
    poor = np.random.default_rng(3).random(d["z"].shape[1]) < 0.1
    d["z"][0, poor] -= 50                      # nonsense, where the fit through focus was loose
    d["z_err"][0, poor] = curvature.MAX_FOCUS_ERROR_DOF * curvature.depth_of_field_um(NA) / STEP * 2
    fc = curvature.fit([d, _set(1)], W, H, NA)
    assert fc.samples == 2 * 4000 - poor.sum()
    assert fc.color == pytest.approx((1.0, -0.5), abs=0.1)


def test_a_short_series_is_measured_to_its_ends():
    """Twelve frames over a nearly level target, its focus from frame 1 (the corners, curving
    toward the lens) to frame 7: every sample is used, however near an end, and the curvature
    and color come back. Five frames from either end, nearly all would have been left out."""
    sets = []
    for k in range(3):
        d = _set(k, tilt=(1.0, -0.5), z0=6.5, noise=0.05)
        d["frames"] = 12
        d["z_err"] = np.full_like(d["z"], 0.05)
        assert d["z"].min() > 0.5 and d["z"].max() < 7.5
        sets.append(d)
    fc = curvature.fit(sets, W, H, NA)
    assert fc.samples == 3 * 4000
    assert fc.color == pytest.approx((1.0, -0.5), abs=0.1)
    i = np.argmin(np.abs(fc.rho - 0.8))
    assert fc.curves[1, i] == pytest.approx(CURVE[0] * 0.8**2 + CURVE[1] * 0.8**4, abs=0.2)


def test_a_rail_getting_up_to_speed_leaves_out_no_samples():
    """The rail covers half a step per frame for the first 4 frames, so a tilted target's side
    that focuses there reads twice as deep: every sample is still used (nothing tells them from
    the rest)."""
    def slow_start(z):
        return np.where(z < 2, 2 * z, z + 2)

    sets = []
    for k in range(3):
        d = _set(k, tilt=(20.0, 0.0), z0=10.0, noise=0.05)
        d["z"] = slow_start(d["z"])
        sets.append(d)
    assert np.mean([(d["z"][1] < 4).mean() for d in sets]) > 0.1
    fc = curvature.fit(sets, W, H, NA)
    assert fc.samples == 3 * 4000


def test_too_few_samples():
    notes = []
    assert curvature.fit([_set(0, n=100)], W, H, NA, notes) is None
    assert "needs more" in notes[0]


def test_the_profile_section_is_in_mm_on_the_sensor_and_um_at_the_subject():
    fc = curvature.fit([_set(k, astig=(-2.0, -3.0, -8.0, -2.0)) for k in range(2)], W, H, NA)
    d = curvature.to_profile(fc, 20.0)
    assert d["radius_mm"][-1] == pytest.approx(fc.rho[-1] * 20.0, abs=1e-4)
    assert d["green_um"] == pytest.approx(list(fc.curves[1]), abs=1e-3)
    assert d["tangential_um"] == pytest.approx(list(fc.astigmatism[0]), abs=1e-3)
    assert len(d["rings"]) == len(fc.rings) and len(d["rings"][0]) == 4
    assert d["depth_of_field_um"] == pytest.approx(fc.dof_um) and d["series"] == 2


def test_edges_at_another_height_are_left_out():
    """Dust on a target is in focus frames away from the surface around it; those samples would
    pass for edges of the lens."""
    astig = (-2.0, -3.0, -8.0, -2.0)
    clean = curvature.fit([_set(k, astig=astig, z0=25 + 3 * k) for k in range(3)], W, H, NA)
    dusty_sets = []
    for k in range(3):
        d = _set(k, astig=astig, z0=25 + 3 * k)
        rng = np.random.default_rng(10 + k)
        dust = rng.random(d["x"].size) < 0.15
        d["z"][:, dust] += rng.uniform(5, 15, dust.sum())       # frames: 10 to 30 um off
        dusty_sets.append(d)
    dusty = curvature.fit(dusty_sets, W, H, NA)
    for a, b in zip(clean.astig_rings, dusty.astig_rings, strict=True):
        assert abs((a[1] - a[2]) - (b[1] - b[2])) < 0.3
    assert dusty.curves[1] == pytest.approx(clean.curves[1], abs=0.3)


STRONG = (-2.0, -3.0, -20.0, -6.0)      # T - S 21 um at the corner: 3 depths of field at NA 0.28


def test_astigmatism_of_several_depths_of_field_is_not_taken_for_dust():
    """Tangential and sagittal edges focused 3 depths of field apart at the corner, each well
    over one from the focus between them: both kinds are kept, and the astigmatism reads in full
    out to the corner."""
    fc = curvature.fit([_set(k, astig=STRONG, z0=40 + 3 * k) for k in range(3)], W, H, NA)
    assert fc.samples > 0.98 * 3 * 4000
    for rho in (0.4, 0.8, 0.95):
        i = np.argmin(np.abs(fc.rho - rho))
        r = fc.rho[i]
        truth = (STRONG[0] - STRONG[2]) * r**2 + (STRONG[1] - STRONG[3]) * r**4
        assert fc.astigmatism[0, i] - fc.astigmatism[1, i] == pytest.approx(truth, abs=0.3)
    outer = fc.astig_rings[-1]
    truth = (STRONG[0] - STRONG[2]) * outer[0]**2 + (STRONG[1] - STRONG[3]) * outer[0]**4
    assert outer[1] - outer[2] == pytest.approx(truth, abs=0.5)


def test_dust_is_left_out_beside_strong_astigmatism():
    """With astigmatism of 3 depths of field, dust a few depths of field off the surface is
    still left out: it is far from where an edge of its direction comes to focus."""
    clean = curvature.fit([_set(k, astig=STRONG, z0=40 + 3 * k) for k in range(3)], W, H, NA)
    dusty_sets = []
    for k in range(3):
        d = _set(k, astig=STRONG, z0=40 + 3 * k)
        rng = np.random.default_rng(10 + k)
        dust = rng.random(d["x"].size) < 0.15
        d["z"][:, dust] += rng.choice([-1, 1], dust.sum()) * rng.uniform(8, 15, dust.sum())
        dusty_sets.append(d)
    dusty = curvature.fit(dusty_sets, W, H, NA)
    assert dusty.samples < 0.87 * clean.samples                  # the dust, left out
    for a, b in zip(clean.astig_rings, dusty.astig_rings, strict=True):
        assert abs((a[1] - a[2]) - (b[1] - b[2])) < 0.5
    assert dusty.curves[1] == pytest.approx(clean.curves[1], abs=0.4)


def test_astigmatism_from_edges_far_apart():
    """A coarse target's tangential and sagittal edges can be far apart: the fit doesn't need
    them near each other."""
    astig = (-2.0, -3.0, -8.0, -2.0)
    sets = []
    for k in range(3):
        d = _set(k, astig=astig, z0=25 + 3 * k)
        u = d["x"] - (W - 1) / 2
        v = d["y"] - (H - 1) / 2
        c2 = ((d["nx"] * u + d["ny"] * v) / np.maximum(np.hypot(u, v), 1e-9)) ** 2
        # tangential edges in every other 45 degree sector around the center, sagittal in the
        # rest: both kinds all round (as on a real target), but rarely near each other
        sector = ((np.arctan2(v, u) + np.pi) / (np.pi / 4)).astype(int) % 2
        keep = np.where(c2 >= 0.5, sector == 0, sector == 1)
        sets.append({key: (val[..., keep] if isinstance(val, np.ndarray)
                           and val.shape[-1] == keep.size else val) for key, val in d.items()})
    fc = curvature.fit(sets, W, H, NA)
    assert len(fc.astig_rings) >= curvature.RINGS - 2
    for r, t, s in fc.astig_rings[2:]:
        truth = (astig[0] - astig[2]) * r**2 + (astig[1] - astig[3]) * r**4
        assert t - s == pytest.approx(truth, abs=0.4)


def test_astigmatism_through_focus_that_varies_around_the_field():
    """A target bowed one way across the frame and the other way down it (a saddle), and
    sloping further at one side than a plane allows, the same in every series: none of it is
    astigmatism, and none of it reads as astigmatism, though it moves edges of either kind
    differently from place to place."""
    astig = (-2.0, -3.0, -8.0, -2.0)

    def shape(u, v):
        r2 = u * u + v * v
        return 3.0 * (u * u - v * v) + 2.0 * u * r2

    fc = curvature.fit([_set(k, astig=astig, z0=25 + 3 * k, extra=shape) for k in range(3)],
                       W, H, NA)
    for rho in (0.4, 0.8):
        i = np.argmin(np.abs(fc.rho - rho))
        r = fc.rho[i]
        truth = (astig[0] - astig[2]) * r**2 + (astig[1] - astig[3]) * r**4
        assert fc.astigmatism[0, i] - fc.astigmatism[1, i] == pytest.approx(truth, abs=0.2)
    for r, t, s in fc.astig_rings[1:]:
        truth = (astig[0] - astig[2]) * r**2 + (astig[1] - astig[3]) * r**4
        assert t - s == pytest.approx(truth, abs=0.4)


def test_astigmatism_with_its_axes_turned_is_taken_up_not_reported():
    """Astigmatism whose axes aren't along and across the radius (sin 2a), as a tilted or
    decentered lens might have, doesn't change T and S."""
    astig = (-2.0, -3.0, -8.0, -2.0)
    sets = []
    for k in range(3):
        d = _set(k, astig=astig, z0=25 + 3 * k)
        u, v = (d["x"] - (W - 1) / 2) / HALF, (d["y"] - (H - 1) / 2) / HALF
        rho = np.maximum(np.hypot(u, v), 1e-9)
        sin2 = 2 * (d["nx"] * u + d["ny"] * v) * (d["nx"] * v - d["ny"] * u) / rho**2
        d["z"] = d["z"] + 4.0 * rho**2 * sin2 / STEP
        sets.append(d)
    fc = curvature.fit(sets, W, H, NA)
    i = np.argmin(np.abs(fc.rho - 0.8))
    r = fc.rho[i]
    truth = (astig[0] - astig[2]) * r**2 + (astig[1] - astig[3]) * r**4
    assert fc.astigmatism[0, i] - fc.astigmatism[1, i] == pytest.approx(truth, abs=0.2)


def test_astigmatism_that_the_fit_would_bend_back_only_grows():
    astig = (4.0, -10.0, -4.0, 10.0)            # T - S = 8 rho^2 - 20 rho^4: peaks inside the field
    fc = curvature.fit([_set(k, astig=astig, z0=25 + 3 * k, noise=3.0) for k in range(3)],
                       W, H, NA)
    size = np.abs(fc.astigmatism[0] - fc.astigmatism[1])
    assert np.all(np.diff(size) >= -1e-6)
