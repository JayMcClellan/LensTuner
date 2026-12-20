"""Field deconvolution with the profile's core blur.

Every pixel has its own kernel, an elliptical Gaussian whose long axis is along the radius, sized
by smooth functions of position (no tiles): the sigma^2 polynomials in rho^2 (rho = r over the
half-diagonal), held between diffraction and X times diffraction as the profile's
BlurField.sigmas does. Richardson-Lucy runs on luma and the resulting gain is applied to all three
channels, which keeps the hue. See DESIGN.md, Deconvolution.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numba
import numpy as np

from lenstuner.profile import MAX_SIGMA_FACTOR, BlurField

Z_TABLE = 256            # entries of the normalization table, linear in rho^2
MAX_RADIUS = 32          # px, largest kernel support
ITERATIONS = 3           # Richardson-Lucy iterations
STRENGTH = 1.5           # default overall gain amount
GAIN_FLOOR = 0.015       # noise floor in the gain ratio
GAIN_LIMIT = 2.0         # the gain stays within 1/limit .. limit


@dataclass
class FieldPsf:
    p: np.ndarray        # scalar parameters, see _P
    zinv: np.ndarray     # 1 / kernel sum, linear in q = rho^2 over [0, q_max]
    sigma_max: float

    @property
    def radius(self) -> int:
        return int(self.p[_P["radius"]])


_P = {name: i for i, name in enumerate([
    "cx", "cy", "hd2", "qmax", "sr0", "sr1", "sr2", "st0", "st1", "st2", "lo2", "hi2",
    "radius", "taper_in2", "taper_out2"])}


def make_psf(field: BlurField, shape: tuple[int, int], limit: float = MAX_SIGMA_FACTOR
             ) -> FieldPsf:
    """Kernel parameters for an image of `shape` (rows, cols), with the field centered on it."""
    h, w = shape
    cx, cy = (w - 1) / 2, (h - 1) / 2
    sd = field.diffraction_sigma_px
    p = np.zeros(len(_P))
    p[_P["cx"]], p[_P["cy"]], p[_P["hd2"]] = cx, cy, cx * cx + cy * cy
    p[_P["qmax"]] = field.rho_max**2
    p[_P["sr0"]:_P["sr2"] + 1] = field.sigma2_radial_px2
    p[_P["st0"]:_P["st2"] + 1] = field.sigma2_tangential_px2
    p[_P["lo2"]], p[_P["hi2"]] = sd * sd, (limit * sd) ** 2
    # the largest sigma anywhere sets the one support radius: 4 sigma, tapering from 3
    q = np.linspace(0, p[_P["qmax"]], 65)
    smax = float(max(np.sqrt(_sigma2(p, "sr", q)).max(), np.sqrt(_sigma2(p, "st", q)).max()))
    radius = min(MAX_RADIUS, math.ceil(4.0 * smax))
    r0 = min(3.0 * smax, 0.75 * radius)
    p[_P["radius"]], p[_P["taper_in2"]], p[_P["taper_out2"]] = radius, r0 * r0, radius * radius
    # normalization: the sum of the unrotated kernel, a function of rho^2 only
    j, i = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(np.float64)
    d2 = i * i + j * j
    taper = _taper_np(p, d2) * (d2 < p[_P["taper_out2"]])
    qt = np.linspace(0, p[_P["qmax"]], Z_TABLE)
    zinv = np.array([1.0 / np.sum(np.exp(-0.5 * (i * i / _sigma2(p, "sr", t)
                                                 + j * j / _sigma2(p, "st", t))) * taper)
                     for t in qt])
    return FieldPsf(p, zinv, smax)


def _sigma2(p, which, q):
    c0, c1, c2 = (p[_P[which + str(k)]] for k in range(3))
    return np.clip(c0 + q * (c1 + q * c2), p[_P["lo2"]], p[_P["hi2"]])


def _taper_np(p, d2):
    lo, hi = p[_P["taper_in2"]], p[_P["taper_out2"]]
    t = np.clip((hi - d2) / max(hi - lo, 1e-12), 0, 1)
    return np.where(d2 <= lo, 1.0, t * t * (3 - 2 * t))


@numba.njit(cache=True, inline="always")
def _reflect101(i, n):
    last = n - 1
    if last == 0:
        return 0
    i = abs(i) % (2 * last)
    return 2 * last - i if i > last else i


@numba.njit(cache=True, inline="always")
def _sigma2_at(p, k0, qc):
    s = p[k0] + qc * (p[k0 + 1] + qc * p[k0 + 2])
    return min(max(s, p[10]), p[11])


@numba.njit(cache=True, inline="always")
def _quad(p, zinv, x, y):
    """K(i, j) = exp(-0.5 (a i^2 + 2 b i j + c j^2)) at pixel (x, y), and 1 / its sum."""
    dx, dy = x - p[0], y - p[1]
    r2 = dx * dx + dy * dy
    q = r2 / p[2]
    qc = min(q, p[3])
    ir = 1.0 / _sigma2_at(p, 4, qc)
    it = 1.0 / _sigma2_at(p, 7, qc)
    c2, s2, cs = 1.0, 0.0, 0.0
    if r2 > 1e-6:
        c2, s2, cs = dx * dx / r2, dy * dy / r2, dx * dy / r2
    t = qc / p[3] * (len(zinv) - 1) if p[3] > 0 else 0.0
    i0 = min(int(t), len(zinv) - 2)
    u = t - i0
    return (c2 * ir + s2 * it, cs * (ir - it), s2 * ir + c2 * it,
            zinv[i0] * (1.0 - u) + zinv[i0 + 1] * u)


@numba.njit(cache=True, inline="always")
def _weight(p, a, b, c, i, j, d2):
    """Kernel value times the smooth taper at squared distance d2 (inside the support)."""
    t = 1.0
    if d2 > p[13]:
        t = (p[14] - d2) / (p[14] - p[13])
        t = t * t * (3.0 - 2.0 * t)
    return math.exp(-0.5 * (a * i * i + 2.0 * b * i * j + c * j * j)) * t


@numba.njit(parallel=True, cache=True)
def _field_blur(src, p, zinv, adjoint):
    rows, cols = src.shape
    dst = np.empty_like(src)
    radius = int(p[12])
    out2 = p[14]
    for y in numba.prange(rows):
        for x in range(cols):
            acc = 0.0
            if not adjoint:
                # point symmetry: one weight serves the taps at +k and -k; the center weight is 1
                a, b, c, invz = _quad(p, zinv, x, y)
                acc = src[y, x]
                for j in range(0, radius + 1):
                    for i in range(-radius, radius + 1):
                        if j == 0 and i <= 0:
                            continue
                        d2 = float(i * i + j * j)
                        if d2 >= out2:
                            continue
                        wgt = _weight(p, a, b, c, i, j, d2)
                        acc += wgt * (src[_reflect101(y + j, rows), _reflect101(x + i, cols)]
                                      + src[_reflect101(y - j, rows), _reflect101(x - i, cols)])
                acc *= invz
            else:
                # each tap weighted by the kernel of the pixel it comes from, including that
                # pixel's own normalization
                for j in range(-radius, radius + 1):
                    for i in range(-radius, radius + 1):
                        d2 = float(i * i + j * j)
                        if d2 >= out2:
                            continue
                        a, b, c, invz = _quad(p, zinv, x + i, y + j)
                        wgt = _weight(p, a, b, c, i, j, d2) * invz
                        acc += wgt * src[_reflect101(y + j, rows), _reflect101(x + i, cols)]
            dst[y, x] = acc
    return dst


def field_blur(src: np.ndarray, psf: FieldPsf, adjoint: bool = False) -> np.ndarray:
    """Apply the space-variant blur H (or its exact adjoint H') to a 2-D float plane."""
    return _field_blur(np.ascontiguousarray(src), psf.p, psf.zinv, adjoint)


def gain_amount(field: BlurField, shape: tuple[int, int], strength: float) -> np.ndarray:
    """strength * sigma_rms(r) / sigma_rms(0), where sigma_rms^2 = (sigma_r^2 + sigma_t^2) / 2."""
    h, w = shape
    cx, cy = (w - 1) / 2, (h - 1) / 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rho = np.sqrt(((xx - cx) ** 2 + (yy - cy) ** 2) / (cx * cx + cy * cy))
    sr, st = field.sigmas(rho)
    sr0, st0 = field.sigmas(0.0)
    return (strength * np.sqrt(0.5 * (sr**2 + st**2)) / np.sqrt(0.5 * (sr0**2 + st0**2))
            ).astype(np.float32)


def deconvolve(planes: list[np.ndarray], field: BlurField, strength: float = STRENGTH,
               iterations: int = ITERATIONS,
               report: Callable[[int, float], None] | None = None) -> list[np.ndarray]:
    """Richardson-Lucy on luma, `iterations` times, then the luma gain on all three channels.
    `report(i, change)` is called after each iteration with the RMS relative change of the
    estimate."""
    shape = planes[0].shape
    psf = make_psf(field, shape)
    obs = np.maximum(sum(planes) / 3, 0).astype(np.float32)
    est = obs.copy()
    for i in range(1, iterations + 1):
        conv = field_blur(est, psf)
        ratio = np.divide(obs, conv, out=np.zeros_like(obs), where=conv != 0)
        new = est * field_blur(ratio, psf, adjoint=True)
        change = float(np.sqrt(np.mean(((new - est) / (est + GAIN_FLOOR)) ** 2)))
        est = new
        if report:
            report(i, change)
    gain = np.clip((est + GAIN_FLOOR) / (obs + GAIN_FLOOR), 1 / GAIN_LIMIT, GAIN_LIMIT)
    gain = np.clip(1 + gain_amount(field, shape, strength) * (gain - 1),
                   1 / GAIN_LIMIT, GAIN_LIMIT)
    return [p * gain for p in planes]
