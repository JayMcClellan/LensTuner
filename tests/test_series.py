"""Edge records: a single image, and the filter for edges focused far from their area. Series
are measured from their strips (tests/test_strips.py)."""

import numpy as np
from synth import make_focus_series, measure_strips

from lenstuner import series


def test_a_single_image_is_measured_as_it_is(tmp_path):
    frames, _ = make_focus_series(channel_shift=(1.5, 0.0, -1.0))
    r, _ = measure_strips(tmp_path, [frames[10]])
    assert r.frames == 1 and len(r) > 500 and r.focus is None
    assert not r.defocus2.any()
    assert r.profile_ok.mean() > 0.8


def test_edges_focused_far_from_their_area_are_left_out():
    """A deep series over a tilted target: the strong edges' focus follows the tilt, and weak
    'edges' found sharpest in frames far from it (dust, a faint ring beside a defocused edge)
    are left out."""
    rng = np.random.default_rng(4)
    n = 4000
    x, y = rng.uniform(0, 1600, n), rng.uniform(0, 1000, n)
    z = 10 + 30 * x / 1600 + rng.normal(0, 0.3, n)          # 30 frames of tilt across the frame
    pa = rng.uniform(0.8, 1.2, n)
    stray = rng.random(n) < 0.1
    z[stray] += rng.choice([-1, 1], stray.sum()) * rng.uniform(4, 15, stray.sum())
    pa[stray] *= 0.1
    valid = np.ones(n, bool)
    off = series._off_focus(x, y, z, pa, valid, 1600, 1000, 2.0)
    assert off[stray].mean() > 0.9 and off[~stray].mean() < 0.02


def _astigmatic(seed, n=6000, w=1600, h=1000, dof=2.0, apart_dof=3.0):
    """Edges over a tilted target with astigmatism: at the corner, edges running around the
    center come to focus `apart_dof` depths of field (`dof` frames) from edges pointing at it,
    the strongest edges a mix of the two. Returns x, y, nx, ny, z, pa."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, w, n), rng.uniform(0, h, n)
    half = np.hypot((w - 1) / 2, (h - 1) / 2)
    u, v = (x - (w - 1) / 2) / half, (y - (h - 1) / 2) / half
    a = np.arctan2(v, u) + rng.choice([0, np.pi / 2], n) + rng.normal(0, np.radians(4), n)
    nx, ny = np.cos(a), np.sin(a)
    rho = np.maximum(np.hypot(u, v), 1e-9)
    cos2a = 2 * ((nx * u + ny * v) / rho) ** 2 - 1
    z = 10 + 30 * x / w + 0.5 * apart_dof * dof * cos2a * rho**2 + rng.normal(0, 0.3, n)
    return x, y, nx, ny, z, rng.uniform(0.8, 1.2, n)


def test_astigmatism_of_several_depths_of_field_is_not_off_focus():
    """Edges of one direction focused 1.5 depths of field from the focus between the two kinds,
    and 3 from the other kind around them, are the lens, not dust: no more are left out than
    without astigmatism (a few, where the tilt runs steeply across an area at the frame's edge).
    Without the edge normals, about 15 % would be."""
    x, y, nx, ny, z, pa = _astigmatic(5, apart_dof=0.0)         # the same edges, no astigmatism
    everyone = np.ones(len(z), bool)
    flat = series._off_focus(x, y, z, pa, everyone, 1600, 1000, 2.0, nx, ny)
    x, y, nx, ny, z, pa = _astigmatic(5)
    off = series._off_focus(x, y, z, pa, everyone, 1600, 1000, 2.0, nx, ny)
    assert off.mean() < 0.02 and off.sum() <= flat.sum() + 10


def test_dust_is_off_focus_beside_strong_astigmatism():
    x, y, nx, ny, z, pa = _astigmatic(6)
    rng = np.random.default_rng(7)
    stray = rng.random(len(z)) < 0.1
    z[stray] += rng.choice([-1, 1], stray.sum()) * rng.uniform(6, 15, stray.sum())
    pa[stray] *= 0.1
    off = series._off_focus(x, y, z, pa, np.ones(len(z), bool), 1600, 1000, 2.0, nx, ny)
    assert off[stray].mean() > 0.9 and off[~stray].mean() < 0.02
