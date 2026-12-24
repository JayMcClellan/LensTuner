"""Edge records: what a series, or a single image (a series of one frame), is measured into
(`strips.analyze`).

Every edge of gray (the brightness: the three colors together, by the standard luminance weights
GRAY) is measured at its own best focus: gray's blur along the normal, gray's profile across the
edge (for the MTF50, `mtf.fit_profiles`), where red's and blue's edges sit along the normal
against green's (lateral CA), and each color's focus. Gray's profile is the three colors'
profiles, each centered on its own edge (so lateral CA, which is easily corrected, doesn't
count), added by the weights GRAY. Red and blue come to focus a little nearer or further (axial
CA), so where gray is sharpest they are a little soft, and that counts, as it does in a stack of
a gray subject. The results are a `SeriesResult`, one record per edge.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GRAY = (0.2126, 0.7152, 0.0722)    # the brightness of R, G, B: the standard luminance weights
AREA = 1 / 16              # an edge's focus is compared with the strongest edges' in its area
#                            (this share of the frame diagonal, and the areas around it):
OFF_FOCUS_DOF = 1.0        # ... more than this many depths of field away, it is left out


class SeriesError(ValueError):
    """The frames can't be measured as a series; the message says why."""


@dataclass
class SeriesResult:
    """The measurements of one series (or single image): one record per edge, at its own best
    focus."""

    name: str
    frames: int
    width: int
    height: int
    x: np.ndarray
    y: np.ndarray
    nx: np.ndarray
    ny: np.ndarray
    s2: np.ndarray               # gray's core blur sigma^2 along the normal at best focus, px^2
    shift_r: np.ndarray          # red's edge beyond green's along the normal, px (nan: unusable)
    shift_b: np.ndarray
    profiles: np.ndarray         # (n, len(mtf.T)) float16, gray across the edge, 0 to 1; or
    #                              per color (n, 3, len(mtf.T)) (`mtf.EdgeProfiles`)
    profile_ok: np.ndarray       # the clean profiles (`mtf.clean`)
    defocus2: np.ndarray         # sigma^2 (px^2) from the profile's frame being off the surface
    focus: dict | None = None    # per-color focus samples for `curvature.fit`, in frames
    at_ends: float = 0.0         # share of the edges sharpest in the first or last frame
    blur_per_frame2: float = 0.0     # how fast sigma^2 grows with focus: px^2 per frame^2
    #: how far the series reaches past its edges' focus at its first and last ends, in depths of
    #: field (`strips.analyze`); None for a single image
    spare_dof: tuple[float, float] | None = None
    spread: object | None = None     # the line spread against focus (`aperture.Spread`)
    na_curvature: float | None = None    # its fitted curvature, px^2 per frame^2 (`aperture`)
    na_window_px: float | None = None    # how far either side of an edge its spread reached
    profile_step: float = 0.25   # px between the profiles' samples (`mtf.grid`)
    focus_width: float = 0.0     # the edges' focus width, frames (0: a single image)
    dof_frames: float = 0.0      # a depth of field, frames (0: a single image)

    def __len__(self):
        return len(self.x)


def gray(planes: list[np.ndarray]) -> np.ndarray:
    """The brightness of an image, by the standard luminance weights."""
    return sum(w * p.astype(np.float32) for w, p in zip(GRAY, planes, strict=True))


def _off_focus(x, y, z, pa, valid, w, h, dof_frames, nx=None, ny=None):
    """Which records are focused far from the strongest edges around them. A deep series, or a
    tilted target, has many frames far from the focus of any one area, and in them something
    that isn't the target's surface (dust, a reflection, the faint ring beside a defocused edge)
    can be found sharpest and pass for an edge. So each edge's best focus (frames) is compared
    with its area's: per area of AREA of the frame diagonal, the median focus of the records in
    it and the areas around it, weighted by their strength squared, so the strongest edges
    decide. More than OFF_FOCUS_DOF depths of field from it is off focus.

    Astigmatism brings edges facing different ways to focus apart, by depths of field in the
    outer field of some lenses, and the area's median follows whichever kind is stronger there.
    So with the edge normals (nx, ny), each edge's focus is first taken less what its direction
    adds (the astigmatism terms of `curvature.smooth_focus`, fitted to the series' records), and
    edges are compared as if all faced one way. Dust and the faint ring beside an edge are still
    far from where an edge of their direction comes to focus."""
    out = np.zeros(len(z), bool)
    idx = np.nonzero(valid)[0]
    if len(idx) < 10:
        return out
    cell = AREA * float(np.hypot(w, h))
    gx, gy = (x[idx] // cell).astype(int), (y[idx] // cell).astype(int)
    zi, wi = z[idx].astype(float), pa[idx].astype(float) ** 2
    if nx is not None and len(idx) >= 20:
        from lenstuner import curvature

        zi = zi - curvature.smooth_focus(x[idx].astype(float), y[idx].astype(float), zi, w, h,
                                         nx[idx], ny[idx])[1]
    ref = np.zeros(len(idx))
    for cx, cy in set(zip(gx.tolist(), gy.tolist(), strict=True)):
        mine = (gx == cx) & (gy == cy)
        around = (np.abs(gx - cx) <= 1) & (np.abs(gy - cy) <= 1)
        order = np.argsort(zi[around])
        cum = np.cumsum(wi[around][order])
        ref[mine] = zi[around][order][np.searchsorted(cum, cum[-1] / 2)]
    dev = np.abs(zi - ref)
    out[idx[dev > OFF_FOCUS_DOF * dof_frames]] = True
    return out


def _signature(frames: list[Path]) -> str:
    """The frames' names and sizes, so extracted edges are only reused for the same frames, and
    the tone curve they are read through if it isn't linear (so a change in how it is read remakes
    them; linear frames' signatures are as they always were)."""
    from lenstuner import encoding

    h = hashlib.sha1()
    for f in frames:
        f = Path(f)
        h.update(f"{f.name}:{f.stat().st_size};".encode())
    if frames:
        e = encoding.of(frames[0])
        if not e.linear:
            h.update(f"curve:{e.name}:{e.source}".encode())
    return h.hexdigest()
