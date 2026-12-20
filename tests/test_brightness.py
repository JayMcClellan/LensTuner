"""Brightness across the frame, from a flat field."""

import numpy as np
import pytest

from lenstuner import brightness

W, H = 1600, 1000
HALF = np.hypot((W - 1) / 2, (H - 1) / 2)


def _falloff(power=4.0, cut=None):
    """Brightness against position: cos^power of an angle that reaches 35 degrees in the corner,
    falling to nothing past `cut` (share of the half-diagonal) if given."""
    yy, xx = np.mgrid[0:H, 0:W]
    rho = np.hypot(xx - (W - 1) / 2, yy - (H - 1) / 2) / HALF
    f = np.cos(np.radians(35) * rho) ** power
    if cut is not None:
        f = f * np.clip((cut + 0.08 - rho) / 0.08, 0, 1)
    return f, rho


def test_the_curve_rides_through_a_ring_off_the_trend():
    """One ring pulled off the trend moves the curve less than half as far as the ring; a
    vignette falling to nothing over a few rings is still followed."""
    r = 20.0 * np.sqrt(np.linspace(0.03, 1.0, 16))          # rings of equal area
    smooth = np.cos(np.radians(30) * r / 20) ** 4
    dip = smooth.copy()
    dip[5] -= 0.08
    curve, _ = brightness.curve({"radius_mm": list(r), "relative": list(dip)})
    assert abs(curve(r[5]) - smooth[5]) < 0.5 * 0.08
    # a hard vignette (as a cheap 2x's): from 90% to nothing over the outer half of the rings
    cliff = smooth / (1 + np.exp((r - 14.5) / 1.3))
    curve, peak = brightness.curve({"radius_mm": list(r), "relative": list(cliff)})
    assert curve(r) == pytest.approx(cliff / peak, abs=0.05)
    assert curve(0.0) == pytest.approx(1.0) and curve(r[-1]) < 0.03


def test_how_far_the_light_reaches():
    section = {"radius_mm": [2.0, 6.0, 10.0, 14.0, 18.0], "relative": [1.0, 0.9, 0.5, 0.15, 0.0]}
    # the curve through the rings falls under a quarter between 10 mm (0.5) and 14 mm (0.15),
    # near 10 + 4 x 0.25/0.35 as a straight line between them would
    reach = brightness.lit_radius(section, 20.0)
    curve, _ = brightness.curve(section)
    assert reach == pytest.approx((10 + 4 * 0.25 / 0.35) / 20, abs=0.03)
    assert curve(20.0 * reach) == pytest.approx(brightness.LIT, abs=1e-3)
    bright = {"radius_mm": [2.0, 18.0], "relative": [1.0, 0.6]}
    assert brightness.lit_radius(bright, 20.0) is None and brightness.lit_radius(None, 20.0) is None


def test_measure_leaves_out_what_the_light_does_not_reach():
    from lenstuner import measure

    x, y = np.array([799.5, 10.0]), np.array([499.5, 10.0])
    assert list(measure._inside(x, y, W, H, 0.5)) == [True, False]   # the center stays
    assert measure._inside(x, y, W, H, None).all()


def test_the_gain_evens_out_the_light_and_stops_at_the_dark():
    section = {"radius_mm": [2.0, 8.0, 14.0, 18.0], "relative": [1.0, 0.8, 0.5, 0.1]}
    g = brightness.gain(section, 400, 300, 90.0)        # 90 um px: half-diagonal 22.5 mm
    assert g[150, 200] == pytest.approx(1.0, abs=1e-3)            # the light's peak: no gain
    mm = 90.0 / 1000
    col = int(round(199.5 + 8.0 / mm))                  # 8 mm right of the center
    curve, _ = brightness.curve(section)
    there = float(np.hypot(col - 199.5, 0.5) * mm)
    assert g[150, col] == pytest.approx(1 / curve(there), rel=1e-3)    # one over the curve,
    assert g[150, col] == pytest.approx(1 / 0.8, rel=0.05)            # near the ring there
    assert g.max() == pytest.approx(1 / brightness.LIT)           # 0.1 is too dark: capped


def _flat(cx=0.0, cy=0.0, exposure=1.0, seed=0):
    """A flat field: cos^4 light centered `cx`, `cy` px right and up of the frame's center, with
    a little noise and a dust spot."""
    yy, xx = np.mgrid[0:H, 0:W]
    rho = np.hypot(xx - (W - 1) / 2 - cx, yy - (H - 1) / 2 + cy) / HALF
    f = exposure * np.cos(np.radians(35) * rho) ** 4
    f = f + np.random.default_rng(seed).normal(0, 0.003, f.shape)
    f[400:440, 300:340] *= 0.6
    return f.astype(np.float32)


def test_a_flat_field_gives_the_light_and_its_center():
    mm = 20.0 / HALF                                  # half-diagonal 20 mm
    flat = brightness.flat_field([brightness.flat_frame(_flat(48, -32, e, k))
                                  for k, e in enumerate((1.0, 0.5))], W, H, 20.0)
    assert flat.frames == 2 and flat.section["from"] == "flat field"
    assert flat.center_mm == pytest.approx((48 * mm, -32 * mm), abs=2 * mm)
    assert flat.section["center_mm"] == pytest.approx(list(flat.center_mm), abs=1e-3)
    assert flat.light.shape == (H // brightness.FLAT_SHRINK, W // brightness.FLAT_SHRINK)
    assert np.nanmax(flat.light) == pytest.approx(1.0, abs=0.02)
    curve, peak = brightness.curve(flat.section)
    assert peak == pytest.approx(1.0, abs=0.01)
    corner = float(curve(20.0))                       # the rings about the frame's center
    # the curve itself is in the section too, sampled out to the corner
    r, v = flat.section["curve_radius_mm"], flat.section["curve_relative"]
    assert len(r) == brightness.CURVE_SAMPLES and r[0] == 0.0 and r[-1] == pytest.approx(20.0)
    assert v == pytest.approx(list(curve(np.asarray(r))), abs=1e-4)
    assert corner == pytest.approx(np.cos(np.radians(35)) ** 4, abs=0.05)


def test_a_centered_flat_field_is_centered():
    flat = brightness.flat_field([brightness.flat_frame(_flat())], W, H, 20.0)
    assert np.hypot(*flat.center_mm) < 0.05


def test_the_map_is_the_light_over_the_frame_coarser():
    flat = brightness.flat_field([brightness.flat_frame(_flat(48, -32))], W, H, 20.0)
    m = np.asarray(flat.section["map"])
    assert m.shape == (round(brightness.MAP_COLUMNS * H / W), brightness.MAP_COLUMNS)
    # its cells evenly over the frame, the first row the top: each the light there
    light, rho = _falloff()
    for r, c in ((0, 0), (20, 32), (39, 10)):
        y = (r + 0.5) * H / m.shape[0]
        x = (c + 0.5) * W / m.shape[1]
        want = np.cos(np.radians(35) * np.hypot(x - (W - 1) / 2 - 48, y - (H - 1) / 2 - 32)
                      / HALF) ** 4
        assert m[r, c] == pytest.approx(want, abs=0.03)


def test_a_hard_vignette_reads_dark_in_the_corner():
    _, rho = _falloff()
    hard = (np.clip((0.68 - rho) / 0.08, 0, 1) + 0.002).astype(np.float32)
    flat = brightness.flat_field([brightness.flat_frame(hard)], W, H, 20.0)
    curve, _ = brightness.curve(flat.section)
    assert float(curve(0.0)) == pytest.approx(1.0, abs=0.04) and float(curve(20.0)) < 0.03
    assert brightness.lit_radius(flat.section, 20.0) == pytest.approx(0.66, abs=0.04)   # 25%: 0.66


def test_only_a_flat_fields_section_is_measured():
    """Older profiles' sections, read off the target's bright areas, have no "from": unused."""
    flat = brightness.flat_field([brightness.flat_frame(_flat())], W, H, 20.0)
    assert brightness.measured(flat.section) is flat.section
    old = {"radius_mm": [2.0, 18.0], "relative": [1.0, 0.6]}
    assert brightness.measured(old) is None and brightness.measured(None) is None
