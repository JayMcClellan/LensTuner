"""Frame-to-frame alignment: each frame's motion found, and the path of a drifting series."""

import cv2
import numpy as np
import pytest
from synth import make_focus_series, measure_strips, moved

from lenstuner import align, series

W, H, N, SIGMA0 = 800, 500, 21, 1.2


def drift(n, seed=3, jump=None):
    """A stage's motion per frame: a slow walk and a little scale change with focus (a lens that
    isn't telecentric), no turn; `jump` (frame, dx, dy): a stage moved by hand there."""
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.normal(0.08, 0.05, (n, 2)), 0)
    if jump is not None:
        k, dx, dy = jump
        t[k:] += (dx, dy)
    a = np.linspace(-1, 1, n) * 4e-4                  # +-0.19 px at this frame's corner
    b = np.zeros(n)
    return np.c_[t, a, b]


def _prepared(gray):
    return align.Prepared(align.bands(gray), (gray.shape[1], gray.shape[0]))


@pytest.fixture(scope="module")
def still():
    frames, z = make_focus_series(W, H, N, SIGMA0)
    return frames, z


def test_motion_between_two_frames(still):
    frames, _ = still
    m = np.array([1.7, -0.6, 3e-4, 0.0])
    a = _prepared(series.gray(frames[10]))
    b = _prepared(series.gray(moved([frames[10]], [m])[0]))
    got, resid = align.motion(a, b)
    assert align.reach(got[:4] - m, W, H) < 0.03
    assert resid < 0.2
    assert got[4] >= align.MIN_SCALE_INDEPENDENT and align.pinned(got)   # a full target


def _corner(blur, shift=(0.0, 0.0)):
    """A lone checkerboard corner (two edges, slightly off the axes) left of and below the
    center, blurred by `blur` px, moved by `shift`."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    px, py = 0.4 * W + shift[0], 0.7 * H + shift[1]
    u = (xx - px) * np.cos(0.05) + (yy - py) * np.sin(0.05)
    v = (yy - py) * np.cos(0.05) - (xx - px) * np.sin(0.05)
    img = np.where((u > 0) == (v > 0), 0.9, 0.1).astype(np.float32)
    return cv2.GaussianBlur(img, (0, 0), blur)


def test_a_lone_corner_does_not_pin_the_scale_down():
    a = _prepared(_corner(1.5))
    b = _prepared(_corner(2.5, (0.5, -0.3)))           # more blur: no scale, a small shift
    got, _ = align.motion(a, b)
    assert got[4] < align.MIN_SCALE_INDEPENDENT and not align.pinned(got)
    # whatever scale it read, on the series' line (none: no comparison pins it) the shift is
    # the corner's own
    (_, _, m), = align.on_scale_line([(0, 1, got)], 0, 2, W)[0]
    assert m[2] == 0.0 and m[3] == 0.0
    assert np.hypot(m[0] - 0.5, m[1] + 0.3) < 0.15


def test_the_scale_line_comes_from_the_comparisons_that_pin_it_down():
    rate = 2e-4
    pinned = [(k, k + 1, np.array([0.1, 0.0, rate, 0.0, 0.4, 0.0, 0.0])) for k in range(4)]
    # an unpinned comparison reading a wild scale, and the shift to go with it
    wild = (4, 5, np.array([5.1, -20.0, -8e-3, 0.0, 0.01, -600.0, 2500.0]))
    links, slope = align.on_scale_line([*pinned, wild], 2, 4, W)
    assert slope == pytest.approx(rate)
    _, _, m = links[-1]
    assert m[2] == pytest.approx(rate)
    assert m[:2] == pytest.approx([5.1 - 600.0 * (rate + 8e-3), -20.0 + 2500.0 * (rate + 8e-3)])
    # none pin it down: the scale holds
    links, slope = align.on_scale_line([wild], 2, 4, W)
    assert slope == 0.0 and links[0][2][2] == 0.0


def test_a_free_scale_keeps_each_comparisons_own_where_it_is_pinned():
    """Focus steps of uneven size change the scale unevenly: with `free`, a comparison that pins
    the scale down keeps its own, not the series' straight line."""
    pinned = [(k, k + 1, np.array([0.1, 0.0, rate, 0.0, 0.4, 0.0, 0.0]))
              for k, rate in enumerate((1e-4, 5e-4, 2e-4, 6e-4))]
    line, slope = align.on_scale_line(pinned, 2, 4, W)
    free, _ = align.on_scale_line(pinned, 2, 4, W, free=True)
    assert [m[2] for _, _, m in line] == pytest.approx([slope] * 4)
    assert [m[2] for _, _, m in free] == pytest.approx([1e-4, 5e-4, 2e-4, 6e-4])


def test_the_path_of_a_drifting_series(still, tmp_path):
    frames, z = still
    truth = drift(N, jump=(12, 9.0, -6.0))
    _, sv = measure_strips(tmp_path, moved(frames, truth))
    ref, motion = sv.reference, sv.motion
    # the frames with sharp edges, found to well under a tenth of a px over the whole frame (a
    # steep target, a drifting stage, a lens changing scale with focus and a jump by hand)
    lo, hi = max(int(np.floor(z.min())) - 1, 0), min(int(np.ceil(z.max())) + 1, N - 1)
    for k in range(lo, hi + 1):
        assert align.reach((motion[k] - motion[ref]) - (truth[k] - truth[ref]), W, H) < 0.1, k
    corner = np.hypot(W - 1, H - 1) / 2
    want = np.ptp(truth[:, 2]) * corner
    assert max(align.reach(m, W, H) for m in motion) > 5
    assert np.ptp(motion[:, 2]) * corner == pytest.approx(want, rel=0.2)


STEP = np.array([0.5, -0.2, 1e-5, 0.0])


def _chain(n, step=STEP, gaps=(1, 2, 4)):
    """Comparisons along a steady drift: frame j against i moved (j - i) steps."""
    return [(k - d, k, d * step) for k in range(n) for d in gaps if k - d >= 0], step


def test_one_false_match_moves_the_path_little():
    """A grid can match itself a square away: one such comparison, kept, must not drag the path
    (a least-squares path took frames hundreds of px off)."""
    n, ref = 27, 21
    links, step = _chain(n)
    links.append((22, 26, np.array([3355.6, 764.4, 2.2e-3, -1.8e-4])))
    got = align.path(n, links, ref, 4096.0)
    want = (np.arange(n) - ref)[:, None] * step
    assert np.abs(got[:, :2] - want[:, :2]).max() < 0.05


def test_frames_are_compared_no_more_than_a_depth_of_field_apart():
    assert align.gaps(4.0) == (1, 2, 4)          # DOF/4: 4 frames are one depth of field
    assert align.gaps(2.0) == (1, 2)             # DOF/2: 4 frames would be two
    assert align.gaps(0.5) == (1,)               # always the next frame


def test_a_false_match_is_left_out():
    ok = np.array([2.0, -1.0, 1e-4, 0.0])
    assert align.plausible(ok, 0.3, 8192)
    assert not align.plausible(np.array([3355.6, 764.4, 0.0, 0.0]), 0.3, 8192)   # too far
    assert not align.plausible(np.array([0.0, 0.0, 0.05, 0.0]), 0.3, 8192)      # scale
    assert not align.plausible(ok, 0.81, 8192)                                  # residual


def test_the_scale_is_a_line_from_the_comparisons_near_the_reference():
    """A steep target's sharp band sweeping across the frame reads as a scale far from the
    reference frame, many times the lens's own; near it the comparisons are true."""
    n, ref = 60, 34
    true = 2e-5
    links = []
    for k in range(1, n):
        for d in (1, 2, 4):
            if k - d >= 0:
                rate = true if k >= 28 else -7.5e-3         # frames 0-27: the sweeping band
                links.append((k - d, k, np.array([0.1 * d, 0.0, rate * d, 0.0])))
    slope = align.scale_slope(links, ref, 8)
    assert slope == pytest.approx(true)
    motion = align.linear_scale(align.path(n, links, ref, 4096.0), slope, ref)
    assert motion[:, 2] == pytest.approx(true * (np.arange(n) - ref))
    assert not motion[:, 3].any()
