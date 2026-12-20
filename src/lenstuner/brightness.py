"""Brightness across the frame, from a flat field: frames of an even, out-of-focus white (the
`light` folder), at the target's image size. It measures the lens's vignetting and the evenness
of the light together, relative to the brightest part, at every place in the frame.

The frames are made smaller, cleaned of dust and hot pixels, scaled to their own median (their
exposures can differ) and averaged (`flat_frame`, `flat_field`). The profile's brightness section
holds the light in rings about the frame's center, of equal area, each its median; the smooth curve
through them (`curve`), which the chart draws and the light correction applies, sampled out to the
corner; a coarse map of the light over the frame (MAP_COLUMNS wide), which the chart draws as the
Light and Centering map; and where the light is centered (`light_center`), which shows a decentered
lens. The rings are scaled so the curve's peak is 1.

The target's own images don't measure the light: their bright areas, picked out between the
target's features, read the light falloff high (most at the corner, where it falls fastest).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

LIT = 0.25                 # light under this share of the brightest: too dark to measure the rest
SMOOTH = 1.5               # the curve through the rings: how stiff (`curve`)
KNOTS = 12                 # ... and its spline's intervals over r^2
FLAT_SHRINK = 16           # a flat field: worked on this many times smaller
FLAT_MEDIAN = 5            # ... with a median over this many px of that (dust, hot pixels)
FLAT_RINGS = 24            # ... in this many rings of equal area
FLAT_TERMS = 5             # the light about its center: a polynomial in r^2 of this many terms
CURVE_SAMPLES = 65         # a flat field's curve, sampled this finely for the profile
MAP_COLUMNS = 64           # ... and its map, this many cells across (the light is smooth)
FROM = "flat field"        # a brightness section's "from": one measured from a flat field


def measured(section: dict | None) -> dict | None:
    """The profile's brightness section if it was measured from a flat field, else None: older
    profiles' sections, read off the target's bright areas, are left unused."""
    ok = section and section.get("from") == FROM and len(section.get("relative", [])) >= 2
    return section if ok else None


def curve(section: dict):
    """The light through a brightness section's rings, as a function of the radius in mm (held
    beyond the outermost ring), scaled so its peak is 1; and that scale (the rings divided by it
    sit on the curve's scale). A cubic smoothing spline (P-spline: B-splines on KNOTS even
    intervals, least squares, a penalty SMOOTH on the second differences of their weights) in
    r^2, not r: the light of a lens (cos^4, the vignetting of its stops) is smooth in r^2, which
    leaves the curve flat at the center, and the rings, of equal area, are even in it. Stiff
    enough to ride through a ring a little off the trend, supple enough to follow a hard
    vignette down to nothing in a few rings."""
    from scipy.interpolate import BSpline

    r = np.asarray(section["radius_mm"], float)
    v = np.asarray(section["relative"], float)
    end = float(r[-1]) if len(r) and r[-1] > 0 else 1.0
    k = 3
    t = np.r_[[0.0] * k, np.linspace(0, 1, KNOTS + 1), [1.0] * k]
    nb = len(t) - k - 1
    basis = BSpline(t, np.eye(nb), k)((r / end) ** 2)
    d2 = np.diff(np.eye(nb), 2, axis=0)
    c = np.linalg.solve(basis.T @ basis + SMOOTH * len(r) / KNOTS * d2.T @ d2, basis.T @ v)
    spline = BSpline(t, c, k)
    peak = float(spline(np.linspace(0, 1, 512)).max())
    peak = peak if peak > 0 else 1.0

    def light(mm):
        u = np.clip(np.asarray(mm, float) / end, 0, 1) ** 2
        return np.maximum(spline(u) / peak, 0.0)

    return light, peak


def lit_radius(section: dict | None, half_diagonal_mm: float) -> float | None:
    """How far out (rho, a share of the half-diagonal) the light (`curve`) stays at LIT of its
    peak or more: beyond, the image is too dark to measure anything but the light itself. None
    if it never falls that low."""
    if not section or len(section.get("relative", [])) < 2:
        return None
    light, _ = curve(section)
    q = np.linspace(0, float(section["radius_mm"][-1]), 2048)
    v = light(q)
    below = np.nonzero(v < LIT)[0]
    if len(below) == 0:
        return None
    k = int(below[0])
    if k == 0:
        return 0.0
    mm = q[k - 1] + (q[k] - q[k - 1]) * (v[k - 1] - LIT) / (v[k - 1] - v[k])
    return float(mm / half_diagonal_mm)


def gain(section: dict, width: int, height: int, pixel_um: float) -> np.ndarray:
    """The gain (height x width, float32) that evens out the light falloff of a profile's
    brightness section on an image `width` x `height` px with `pixel_um` px on the sensor: one
    over the light as on the chart (`curve`, its peak 1), held at the outermost ring beyond it.
    Where the light is under LIT of the peak the gain stops at 1 / LIT: that dark, the image
    holds mostly noise."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    mm = np.hypot(xx - (width - 1) / 2, yy - (height - 1) / 2) * (pixel_um / 1000)
    # the light on a fine radius grid, then looked up per pixel
    q = np.linspace(0, float(mm.max()), 2048)
    if len(section.get("relative", [])) > 1:
        light = np.maximum(curve(section)[0](q), LIT)
    else:
        light = np.full_like(q, max(float(section["relative"][0]), LIT))
    return (1 / np.interp(mm, q, light)).astype(np.float32)


@dataclass
class FlatField:
    """The light over the frame from a flat field, relative to the peak of its rings' curve (as
    the profile's brightness section): a map FLAT_SHRINK times smaller than the frame, its cells'
    centers at `x_mm` x `y_mm` on the sensor from the frame's center, right and up positive."""
    light: np.ndarray
    x_mm: np.ndarray
    y_mm: np.ndarray
    section: dict                                 # the profile's brightness section
    center_mm: tuple[float, float] | None         # where the light is centered (`light_center`)
    frames: int


def flat_frame(luma: np.ndarray) -> np.ndarray:
    """One flat-field frame for `flat_field`: FLAT_SHRINK times smaller, a median over
    FLAT_MEDIAN px of that (dust on the sensor, a hot pixel), scaled to its own median (the
    frames' exposures can differ)."""
    h, w = luma.shape
    small = cv2.resize(luma.astype(np.float32), (w // FLAT_SHRINK, h // FLAT_SHRINK),
                       interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(small, FLAT_MEDIAN)
    mid = float(np.median(small))
    return small / mid if mid > 0 else small


def flat_field(frames: list[np.ndarray], width: int, height: int, half_diagonal_mm: float
               ) -> FlatField | None:
    """The light from flat-field frames (`flat_frame` each) of a frame `width` x `height` px:
    their mean; its rings about the frame's center (FLAT_RINGS, of equal area, each its median)
    as the profile's brightness section, scaled to the peak of the curve through them; the map
    on that scale; and where the light is centered. None without frames."""
    if not frames:
        return None
    m = np.mean(np.stack(frames), axis=0)
    sh, sw = m.shape
    half_px = np.hypot((width - 1) / 2, (height - 1) / 2)
    mm = half_diagonal_mm / half_px                       # mm on the sensor per px
    xs = ((np.arange(sw) + 0.5) * width / sw - width / 2) * mm
    ys = (height / 2 - (np.arange(sh) + 0.5) * height / sh) * mm
    gx, gy = np.meshgrid(xs, ys)
    rho = np.hypot(gx, gy) / half_diagonal_mm
    edges = (float(rho.max()) + 1e-9) * np.sqrt(np.linspace(0, 1, FLAT_RINGS + 1))
    r, v = [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        sel = (rho >= lo) & (rho < hi) & np.isfinite(m)
        if sel.any():
            r.append(float(rho[sel].mean()))
            v.append(float(np.median(m[sel])))
    if len(v) < 2 or max(v) <= 0:
        return None
    radius = [x * half_diagonal_mm for x in r]
    _, peak = curve({"radius_mm": radius, "relative": v})
    light = m / peak
    center = light_center(gx, gy, light)
    section = {"radius_mm": [round(x, 4) for x in radius],
               "relative": [round(max(x, 0.0) / peak, 4) for x in v],
               "from": FROM, "frames": len(frames)}
    # the smooth curve itself, sampled out to the frame's corner, for tools that apply it
    # without fitting it again
    smooth, _ = curve(section)
    at = np.linspace(0.0, half_diagonal_mm, CURVE_SAMPLES)
    section["curve_radius_mm"] = [round(float(x), 4) for x in at]
    section["curve_relative"] = [round(float(x), 4) for x in smooth(at)]
    if center is not None:
        section["center_mm"] = [round(c, 4) for c in center]
    # the map, coarser: its rows from the top of the frame, its cells evenly over the frame
    cols = min(MAP_COLUMNS, sw)
    rows = max(1, round(cols * sh / sw))
    small = cv2.resize(np.nan_to_num(light).astype(np.float32), (cols, rows),
                       interpolation=cv2.INTER_AREA)
    section["map"] = [[round(float(v), 3) for v in row] for row in small]
    return FlatField(light, xs, ys, section, center, len(frames))


def light_center(x: np.ndarray, y: np.ndarray, light: np.ndarray
                 ) -> tuple[float, float] | None:
    """Where the light (`light` at `x`, `y`) is centered: the center of the light that is round
    about it, a polynomial (FLAT_TERMS terms) in the square of the distance from it, fitted by
    least squares to the light at LIT of its peak or more. Off the frame's center, the lens (or
    the light on the flat field) is decentered. None with too little lit."""
    from scipy.optimize import least_squares

    ok = np.isfinite(light) & (light >= LIT)
    if ok.sum() < 4 * FLAT_TERMS:
        return None
    x, y, v = x[ok].astype(float), y[ok].astype(float), light[ok].astype(float)
    scale = float((x * x + y * y).max()) or 1.0

    def misfit(c):
        u = ((x - c[0]) ** 2 + (y - c[1]) ** 2) / scale
        a = np.vander(u, FLAT_TERMS, increasing=True)
        return a @ np.linalg.lstsq(a, v, rcond=None)[0] - v

    fit = least_squares(misfit, [0.0, 0.0], diff_step=1e-4)
    return (float(fit.x[0]), float(fit.x[1])) if fit.success else None
