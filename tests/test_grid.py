"""The magnification from a checkerboard (`grid.py`)."""

import numpy as np
import pytest

from lenstuner import grid

W, H, SQUARE = 4000, 2500, 300.0


def board(distortion=0.0, angle=7.0, skip=(), seed=0):
    """A checkerboard's edge points (and normals) at `angle` degrees, its squares SQUARE px at
    the center, imaged with radial distortion (r -> r (1 + d r^2), r a share of the
    half-diagonal); the lines numbered in `skip` have no edges."""
    rng = np.random.default_rng(seed)
    half = np.hypot(W / 2, H / 2)
    pts = []
    for fam in (0, 1):
        phi = np.radians(angle) + fam * np.pi / 2
        for k in range(-12, 13):
            if k in skip:
                continue
            u = rng.uniform(-2500, 2500, 3000)
            x = k * SQUARE * np.cos(phi) - u * np.sin(phi)
            y = k * SQUARE * np.sin(phi) + u * np.cos(phi)
            r2 = (x * x + y * y) / half ** 2
            x, y = x * (1 + distortion * r2), y * (1 + distortion * r2)
            m = (np.abs(x) < W / 2 - 5) & (np.abs(y) < H / 2 - 5)
            pts.append((x[m] + (W - 1) / 2 + rng.normal(0, 0.2, m.sum()), y[m] + (H - 1) / 2,
                        np.full(m.sum(), np.cos(phi)), np.full(m.sum(), np.sin(phi))))
    return [np.concatenate([p[i] for p in pts]) for i in range(4)]


@pytest.mark.parametrize("distortion", [0.0, 0.02, -0.015])
def test_the_square_and_distortion_are_measured(distortion):
    s = grid.scale([grid.squares(*board(distortion), W, H)], 4.35, 1.0)
    assert s.square_px == pytest.approx(SQUARE, rel=2e-4)
    assert s.magnification == pytest.approx(SQUARE * 4.35 / 1000, rel=2e-4)
    assert s.distortion == pytest.approx(distortion, abs=0.001)


def test_a_line_without_edges_is_no_double_square():
    s = grid.scale([grid.squares(*board(0.01, skip=(3,)), W, H)], 4.35, 1.0)
    assert s.square_px == pytest.approx(SQUARE, rel=2e-4)


def test_series_pool_and_too_few_lines_give_nothing():
    one = grid.squares(*board(0.0, angle=8.0, seed=1), W, H)
    two = grid.squares(*board(0.0, angle=-20.0, seed=2), W, H)
    assert grid.scale([one, two], 4.35, 1.0).spacings == len(one.spacing) + len(two.spacing)
    few = [a[:400] for a in board(0.0)]
    assert grid.scale([grid.squares(*few, W, H)], 4.35, 1.0) is None


def test_one_square_in_view_still_gives_the_magnification():
    """At high magnification one square may span most of the frame: two lines, one spacing per
    series. The square comes out; the distortion isn't fitted."""
    x, y, nx, ny = board(0.0, skip=tuple(k for k in range(-12, 13) if k not in (0, 1)))
    s = grid.scale([grid.squares(x, y, nx, ny, W, H)], 4.35, 1.0)
    assert s.square_px == pytest.approx(SQUARE, rel=2e-4) and s.distortion is None


def test_texture_and_dust_dont_hide_the_lines():
    """A raw frame's ridges are mostly faint texture pointing every way; the board's few strong
    lines still stand out."""
    x, y, nx, ny = board(0.0)
    rng = np.random.default_rng(5)
    k = 8 * len(x)
    a = rng.uniform(-np.pi, np.pi, k)
    noise = (rng.uniform(0, W, k), rng.uniform(0, H, k), np.cos(a), np.sin(a))
    both = [np.r_[p, q] for p, q in zip((x, y, nx, ny), noise, strict=True)]
    s = grid.scale([grid.squares(*both, W, H)], 4.35, 1.0)
    assert s.square_px == pytest.approx(SQUARE, rel=5e-4)


def test_a_line_found_twice_is_no_square():
    """At 20x a few series give one spacing each; one line found twice (a sliver of a spacing)
    swung the fit to a square 12 % too large and -121 % distortion."""
    found = [grid.Squares(np.array([4591.2]), np.array([0.19])),
             grid.Squares(np.array([4603.6]), np.array([0.27])),
             grid.Squares(np.array([4581.4, 1.3, 4577.7]), np.array([-0.02, -0.48, 0.01])),
             grid.Squares(np.array([4586.5]), np.array([0.17])),
             grid.Squares(np.array([4592.0, 4600.4]), np.array([0.25, 0.29])),
             grid.Squares(np.array([4583.6]), np.array([-0.14])),
             grid.Squares(np.array([4580.5]), np.array([-0.13])),
             grid.Squares(np.array([4579.7]), np.array([0.07]))]
    s = grid.scale(found, 4.35, 1.0)
    assert s.square_px == pytest.approx(4580, abs=10)
    assert s.spacings == 10
