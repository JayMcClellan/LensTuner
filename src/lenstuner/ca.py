"""Lateral chromatic aberration: a fit of R and B against G from where each color's edges sit,
and the correction.

Model (see DESIGN.md): channel C is sampled at x + s(x) with s = (k1 + k3 rho^2) u + (tx, ty),
where u is the position from the image center over the half-diagonal and rho = |u|. At an edge
with unit normal n, only the part of s along n can be seen: the channel's edge sits n.s further
along the normal than green's. That is linear in (k1, k3, tx, ty), so the fit is a robust linear
least squares over every edge pixel.
"""

from __future__ import annotations

import cv2
import numpy as np

from lenstuner.profile import CaModel

CHANNELS = {"R": 0, "B": 2}      # plane index of each corrected channel; G (1) is the reference
MIN_RING_EDGES = 100             # edge pixels a ring needs for its dot


class _Grid:
    """Pixel coordinates and the position relative to the center, over the half-diagonal."""

    def __init__(self, w: int, h: int):
        self.cx, self.cy = (w - 1) / 2, (h - 1) / 2
        self.half_diagonal = float(np.hypot(self.cx, self.cy))
        self.y, self.x = np.mgrid[0:h, 0:w].astype(np.float32)
        self.ux = (self.x - self.cx) / self.half_diagonal
        self.uy = (self.y - self.cy) / self.half_diagonal
        self.rho2 = self.ux * self.ux + self.uy * self.uy

    def map(self, model: CaModel) -> tuple[np.ndarray, np.ndarray]:
        f = np.float32(model.k1) + np.float32(model.k3) * self.rho2
        return (self.x + f * self.ux + np.float32(model.tx),
                self.y + f * self.uy + np.float32(model.ty))


def _positions(x, y, w, h):
    half = float(np.hypot((w - 1) / 2, (h - 1) / 2))
    return (np.asarray(x, np.float64) - (w - 1) / 2) / half, \
        (np.asarray(y, np.float64) - (h - 1) / 2) / half


def fit_edge_shifts(x, y, nx, ny, shifts: dict[str, np.ndarray], w: int, h: int
                    ) -> dict[str, CaModel]:
    """Fit each channel's model to edge measurements: at (x, y), with unit normal (nx, ny), the
    channel's edge sits `shifts[channel]` px further along the normal than green's. That is the
    normal part of s, which is linear in (k1, k3, tx, ty)."""
    from lenstuner.blur import _robust_lstsq

    ux, uy = _positions(x, y, w, h)
    along = nx * ux + ny * uy
    design = np.c_[along, (ux**2 + uy**2) * along, nx, ny]
    return {name: CaModel(*map(float, _robust_lstsq(design, np.asarray(v, np.float64))[0]))
            for name, v in shifts.items()}


def ring_shifts(x, y, nx, ny, shifts: dict[str, np.ndarray], models: dict[str, CaModel],
                w: int, h: int, ring_edges) -> list[tuple[float, float, float]]:
    """For the chart: (rho, R shift, B shift) per ring between `ring_edges` (rho), each channel's
    radial shift in px against green measured from that ring's edges alone (less the model's
    centering offset), so the rings show how far the smooth model is from the data. Rings with
    too few edges are left out."""
    from lenstuner.blur import _robust_lstsq

    ux, uy = _positions(x, y, w, h)
    rho = np.hypot(ux, uy)
    along = (nx * ux + ny * uy) / np.maximum(rho, 1e-9)    # the normal's part along the radius
    ring = np.digitize(rho, ring_edges) - 1
    out = []
    for i in range(len(ring_edges) - 1):
        m = ring == i
        if m.sum() < MIN_RING_EDGES or float(np.sum(along[m] ** 2)) < MIN_RING_EDGES / 10:
            continue
        radial = []
        for name in ("R", "B"):
            mod = models[name]
            r = np.asarray(shifts[name], np.float64)[m] - (nx[m] * mod.tx + ny[m] * mod.ty)
            radial.append(float(_robust_lstsq(along[m, None], r)[0][0]))
        out.append((float(rho[m].mean()), *radial))
    return out


def apply_ca(planes: list[np.ndarray], models: dict[str, CaModel]) -> list[np.ndarray]:
    """Resample R and B with Lanczos so they line up with G. G is returned untouched. Where a
    plane shrinks, edge pixels are replicated, so the image keeps its overall magnification."""
    h, w = planes[0].shape
    grid = _Grid(w, h)
    out = list(planes)
    for name, index in CHANNELS.items():
        if name in models:
            mx, my = grid.map(models[name])
            out[index] = cv2.remap(planes[index], mx, my, cv2.INTER_LANCZOS4,
                                   borderMode=cv2.BORDER_REPLICATE)
    return out
