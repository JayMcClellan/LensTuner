"""Blur from the gradient ratio at two Gaussian scales, evaluated at every edge pixel.

For a blurred step whose blur along the edge normal is sigma,
|grad(I*G_a)| / |grad(I*G_b)| = sqrt(sigma^2 + b^2) / sqrt(sigma^2 + a^2), so contrast, shape,
gray level and lighting cancel. Each edge pixel then gives sigma_n^2 = n' Sigma(x) n, which is
linear in a low-order field model (radial and tangential sigma^2 as polynomials in rho^2, equal
at the center) plus a constant trace-free "target stretch". The field is fitted by robust linear
least squares over the whole image.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import cv2
import numpy as np

from lenstuner.profile import BlurField, Optics

SCALE_A, SCALE_B = 1.0, 3.0       # the two smoothing scales, px
SCALE_MID = 2.0                   # third scale, used only to check that an edge is a clean step
STEP_TOLERANCE = 0.35             # allowed disagreement between the two scale pairs, relative
STEP_FLOOR = 4.0                  # ... to the edge's width sigma^2 or this (px^2), whichever is
#                                   more: a very sharp edge's pairs disagree by more than its
#                                   width says, from the pixel sampling (without it, three in
#                                   four of a sharp lens's edge points are left out)
GLOBAL_EDGE_REL = 0.1             # an edge must be at least this fraction of the strongest ones
STENCIL_VAR = 1 / 3               # variance added by the central-difference stencil, px^2
MIN_EDGES = 2000                  # fewer edge pixels than this and the fit is not trusted
EDGE_MARGIN = 16                  # px ignored at the image border
RHO_MAX_QUANTILE = 0.995          # the model is trusted out to this quantile of edge radii
SHEAR_MIN_COLUMN = 0.3          # the diagonal-shear term needs normals this far from the axes
DIFFRACTION_FACTOR = 0.21         # sigma_d = factor * wavelength / NA at the subject


def diffraction_sigma_px(optics: Optics) -> float:
    """Blur from diffraction alone at the working NA, as a Gaussian sigma in px on the image."""
    return DIFFRACTION_FACTOR * optics.wavelength_um / optics.na * (
        optics.magnification / optics.pixel_um)


def diffraction_only(optics: Optics) -> BlurField:
    """A blur field of diffraction alone at the working NA, the same everywhere: what the
    sharpening assumes where the blur couldn't be measured (`fit_ok` False)."""
    sd = diffraction_sigma_px(optics)
    flat = (sd * sd, 0.0, 0.0)
    return BlurField(flat, flat, 0.0, (0.0, 0.0), sd, fit_ok=False)


def _gradients(y: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    g = cv2.GaussianBlur(y, (0, 0), sigma)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = (g[:, 2:] - g[:, :-2]) / 2
    gy[1:-1] = (g[2:] - g[:-2]) / 2
    return gx, gy


@dataclass
class Edges:
    """Edge pixels: sub-pixel position, unit normal, and the blur sigma^2 (px^2) along it."""

    x: np.ndarray
    y: np.ndarray
    nx: np.ndarray
    ny: np.ndarray
    s2: np.ndarray

    def __len__(self):
        return len(self.s2)


@dataclass
class Maps:
    """A plane's fine gradient magnitude, and the unit edge normal (from the coarse scale), at
    every pixel."""

    ma: np.ndarray
    nx: np.ndarray
    ny: np.ndarray


def maps(luma: np.ndarray) -> Maps:
    ax, ay = _gradients(luma, SCALE_A)
    bx, by = _gradients(luma, SCALE_B)
    ma, mb = np.hypot(ax, ay), np.hypot(bx, by)
    inv = 1 / np.maximum(mb, 1e-12)
    return Maps(ma, bx * inv, by * inv)


@functools.lru_cache(maxsize=1)
def _pixel_grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return xx, yy


def ridges(m: Maps, rel: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """The edge pixels (rows, columns): ridge pixels of the fine gradient along the normal,
    strong against the strongest edge nearby and against the whole image."""
    ma, nx, ny = m.ma, m.nx, m.ny
    h, w = ma.shape
    xx, yy = _pixel_grid(h, w)
    fwd = cv2.remap(ma, xx + nx, yy + ny, cv2.INTER_LINEAR)
    bwd = cv2.remap(ma, xx - nx, yy - ny, cv2.INTER_LINEAR)
    local = cv2.dilate(ma, np.ones((31, 31), np.uint8))
    some = ma[::4, ::4]                       # the image's statistics, from a sixteenth of it
    floor = 8 * 1.4826 * float(np.median(np.abs(some - np.median(some))))
    # In an image that is mostly flat (large squares) the median gradient is noise, so the floor
    # above lets noise through; also ask for a share of the strongest edges' gradient.
    strong = GLOBAL_EDGE_REL * float(np.percentile(some, 99.9))
    ok = (ma >= fwd) & (ma > bwd) & (ma > rel * local) & (ma > max(floor, strong))
    b = EDGE_MARGIN
    ok[:b] = ok[-b:] = False
    ok[:, :b] = ok[:, -b:] = False
    return np.nonzero(ok)


def _geometry(e: Edges, w: int, h: int):
    cx, cy = (w - 1) / 2, (h - 1) / 2
    half = np.hypot(cx, cy)
    dx, dy = e.x - cx, e.y - cy
    rr = np.maximum(np.hypot(dx, dy), 1e-6)
    cos2 = ((e.nx * dx + e.ny * dy) / rr) ** 2       # normal against the radial direction
    return rr / half, cos2


def _robust_lstsq(design, target, iters=8):
    wt = np.ones_like(target)
    for _ in range(iters):
        sw = np.sqrt(wt)
        p = np.linalg.lstsq(design * sw[:, None], target * sw, rcond=None)[0]
        r = target - design @ p
        # the floor keeps perfect data (a zero scale) from giving every point zero weight
        scale = max(1.4826 * np.median(np.abs(r)), 1e-3 * float(np.median(np.abs(target))) + 1e-9)
        wt = np.minimum(1, 1.345 * scale / np.maximum(np.abs(r), 1e-12))
    return p, scale


@dataclass
class FieldFit:
    sigma2_radial: tuple[float, float, float]
    sigma2_tangential: tuple[float, float, float]
    stretch: tuple[float, float]
    rho_max: float


def fit_field(e: Edges, w: int, h: int) -> FieldFit:
    rho, c2 = _geometry(e, w, h)
    rho2, s2n = rho**2, 1 - c2
    design = np.c_[np.ones_like(rho2), rho2 * c2, rho2**2 * c2, rho2 * s2n, rho2**2 * s2n,
                   e.nx**2 - e.ny**2, 2 * e.nx * e.ny]
    # Edges that all lie close to the pixel axes (a grid square to the frame) can't tell a
    # diagonal shear from nothing, so leave that term out rather than let it absorb noise.
    shear = float(np.quantile(np.abs(2 * e.nx * e.ny), 0.9)) > SHEAR_MIN_COLUMN
    p, _ = _robust_lstsq(design if shear else design[:, :6], e.s2)
    p = np.r_[p, 0.0] if not shear else p
    return FieldFit((p[0], p[1], p[2]), (p[0], p[3], p[4]), (p[5], p[6]),
                    float(np.quantile(rho, RHO_MAX_QUANTILE)))


def ring_edges(rho_max: float, bins: int = 8) -> np.ndarray:
    """The radius bins (rho) the chart's dots are measured in, for blur and for CA."""
    return np.linspace(0, rho_max, bins + 1)


def fit_edges(e: Edges, w: int, h: int, optics: Optics) -> tuple[BlurField, FieldFit | None]:
    """The field model fitted to edge records, as a `BlurField`, and the fit. With fewer than
    MIN_EDGES edges the fit isn't trusted: diffraction only, `fit_ok` False, and no fit."""
    sd = diffraction_sigma_px(optics)
    if len(e) < MIN_EDGES:
        return diffraction_only(optics), None
    fit = fit_field(e, w, h)
    field = BlurField(tuple(map(float, fit.sigma2_radial)),
                      tuple(map(float, fit.sigma2_tangential)),
                      fit.rho_max, tuple(map(float, fit.stretch)), sd)
    return field, fit
