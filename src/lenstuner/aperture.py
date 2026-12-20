"""The working NA, measured from how fast edges blur with focus.

The second-moment law: the variance of a beam's spread across its axis is exactly a parabola in
focus, whatever its aberrations, diffraction or the light's coherence, and the parabola's
curvature is the spread of the light's directions through the pupil. A pixel's size, the
frames' smear in focus (a moving focus during the exposure) and axial color (each color's
parabola at its own focus) only add constants. So each sharp edge's line spread variance
(`kernels.strip_fits`) is followed through the frames either side of its focus, the median at each
offset fitted with a + b k + c k^2 over 2 depths of field either side (of the NA being measured,
so iterated), and c gives the pupil's spread.

For an evenly lit circular pupil of numerical aperture NA, rays at their true angles (the blur
at defocus z is z tan theta, sin theta evenly over the disk), the variance across one direction
grows as z^2 (-1 - ln(1 - NA^2) / NA^2) / 2: NA^2 / 4 for a small NA. An unevenly lit pupil (an
illumination that doesn't fill the lens's aperture, a tube lens that clips it) reads as the NA of an
evenly lit one with the same spread: the working NA, which is what sets the depth of field.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SEED_RHO = 0.5           # edges within this share of the half-diagonal of the center
SEED_STRENGTH = 0.25     # ... at least this share as strong as the series' strongest (99th %)
REACH_DOF = 2.0          # the fit over this many depths of field either side of focus
MIN_COUNT = 50           # an offset's median needs this many edges
MIN_SEEDS = 200          # and the fit this many edges at focus
MIN_OFFSETS = 5          # ... at this many offsets, some each side of focus
ROUNDS = 5
WINDOW_SHARE = 0.932     # of the growth a window of +-7.5 lambda / NA holds: a perfect lens's
#                          line spread has long diffraction tails, and cutting them trims this
#                          share. From a wave-optics simulation of an evenly lit circular pupil
#                          (tests/test_aperture.py), 0.932 +- 0.003 from NA 0.055 to 0.6.
#: A narrower window holds less and a wider one more: the NA read through a window of
#: WINDOW_LAMBDA lambda / NA either side, as a share of the true NA (the same simulation, the mean
#: over NA 0.14 to 0.42, which differ by under 0.012), which `na` takes out
WINDOW_LAMBDA = (3.0, 4.0, 5.0, 6.0, 7.5, 9.0, 12.0)
WINDOW_READ = (0.936, 0.967, 0.981, 0.993, 1.002, 1.007, 1.014)
SOFT_U2 = 30.0           # an edge whose line spread at focus is over this many blur scales
#                          squared is too soft to measure it: its tails run past the window, which
#                          cuts more of its growth. A line spread's variance counts its tails, so
#                          a sharp but aberrated lens (a wide-open macro lens: core 1 px, tails
#                          to 10 blur scales squared) reads high too; text on paper reads about
#                          19 and still gives an NA within 10 %, a chrome board's edges 1 to 7,
#                          the dust and texture beside them 25 and more. Each such edge is left
#                          out; a series left with too few is soft


@dataclass
class Spread:
    """A series' line spread against focus: per offset from each edge's focus (frames), the
    median variance (px^2) and how many edges."""

    offsets: np.ndarray
    variance: np.ndarray
    counts: np.ndarray
    seeds: int
    soft: int = 0                # edges left out as too soft at focus (SOFT_U2)


def soft(sp: Spread) -> bool:
    """Whether a series' edges were too soft at focus for the NA: most of them were left out as
    soft (a few sharp ones left among them don't make a target that measures it)."""
    return sp.soft >= MIN_SEEDS and sp.soft > sp.seeds


def curvature(sp: Spread, um_per_px: float, step_um: float, wavelength_um: float,
              dof_frames: float, window_um: float | None = None) -> tuple[float, float] | None:
    """The parabola's curvature (px^2 per frame^2) over REACH_DOF depths of field either side of
    focus, the depth of field from the NA it gives (so iterated, from `dof_frames`, frames per
    depth of field), and the reach it settled on (frames). `um_per_px` is the subject's um per
    image px, `step_um` the focus step, `window_um` how far either side of an edge its line
    spread was measured, at the subject (`na`). None if too little to fit."""
    if sp.seeds < MIN_SEEDS:
        return None
    ok = np.isfinite(sp.variance) & (sp.counts >= MIN_COUNT)
    reach = REACH_DOF * dof_frames
    b = None
    for _ in range(ROUNDS):
        m = ok & (np.abs(sp.offsets) <= reach + 1e-9)
        k = sp.offsets[m]
        if m.sum() < MIN_OFFSETS or not ((k < 0).any() and (k > 0).any()):
            return None
        a = np.c_[np.ones(m.sum()), k, k * k]
        b = float(np.linalg.lstsq(a, sp.variance[m], rcond=None)[0][2])
        value = na(b, um_per_px, step_um, window_um, wavelength_um) if b > 0 else float("nan")
        if not np.isfinite(value):
            return None
        new = REACH_DOF * wavelength_um / value ** 2 / step_um
        if abs(new - reach) < 0.05:
            break
        reach = new
    return b, reach


def na(b_px: float, um_per_px: float, step_um: float, window_um: float | None = None,
       wavelength_um: float = 0.55) -> float:
    """The NA (rays at their true angles) from the curvature b (px^2 per frame^2) as the window
    reads it (WINDOW_SHARE), the subject's um per px and the focus step (um per frame). With
    `window_um`, how far either side of an edge its line spread was measured (um at the
    subject), its share as WINDOW_READ has it is taken out; without, a window of 7.5 lambda / NA
    is assumed."""
    from scipy.optimize import brentq

    c = b_px * (um_per_px / step_um) ** 2 / WINDOW_SHARE     # subject um^2 per um^2 of focus
    if not c > 0:
        return float("nan")

    def f(x):
        return 0.5 * (-1 - np.log1p(-x * x) / (x * x)) - c

    if not f(0.999) > 0:
        return float("nan")
    read = float(brentq(f, 1e-6, 0.999))
    if window_um is None:
        return read
    value = read                       # the window in lambda / NA depends on the NA: iterated
    for _ in range(ROUNDS):
        value = read / float(np.interp(window_um * value / wavelength_um, WINDOW_LAMBDA,
                                       WINDOW_READ))
    return value
