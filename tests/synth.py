"""Synthetic label image with known lateral CA, known radial and tangential blur, and a known
target stretch. Independent of the package's own blur code, so it can test it.

Pipeline, as on a real stack: scene (oblong blobs of random orientation and gray level, uneven
lighting) -> target stretch (a fixed anisotropic blur) -> lens blur (an elliptical Gaussian per
pixel, long axis along the radius) -> lateral CA (R and B resampled) -> noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numba
import numpy as np

from lenstuner.profile import CaModel


@dataclass
class Truth:
    sigma2_radial: tuple[float, float, float]       # px^2, polynomial in rho^2
    sigma2_tangential: tuple[float, float, float]
    stretch: tuple[float, float]                    # (t1, t2), px^2, trace-free
    iso_extra: float                                # isotropic px^2 added by the stretch kernel
    ca: dict[str, CaModel]
    half_diagonal: float


def scene(w, h, seed, ss=4, n_blobs=None):
    rng = np.random.default_rng(seed)
    big = np.zeros((h * ss, w * ss), np.float32)
    for _ in range(n_blobs or int(500 * w * h / 2.4e6)):
        c = (int(rng.uniform(0, w * ss)), int(rng.uniform(0, h * ss)))
        ax = (int(rng.uniform(10, 40) * ss), int(rng.uniform(5, 20) * ss))
        cv2.ellipse(big, c, ax, float(rng.uniform(0, 180)), 0, 360,
                    float(rng.uniform(0.3, 1.0)), -1)
    dark = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[0:h, 0:w] / max(w, h)
    light = 0.6 + 0.4 * np.cos(2 * xx) * np.cos(1.5 * yy)
    return (light * (1 - 0.9 * dark)).astype(np.float32)


def stretch_kernel(t1, t2, iso):
    """Gaussian with covariance iso*I + [[t1, t2], [t2, -t1]]."""
    cov = np.array([[iso + t1, t2], [t2, iso - t1]])
    r = int(np.ceil(4 * np.sqrt(np.linalg.eigvalsh(cov).max())))
    j, i = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    inv = np.linalg.inv(cov)
    k = np.exp(-0.5 * (inv[0, 0] * i * i + 2 * inv[0, 1] * i * j + inv[1, 1] * j * j))
    return (k / k.sum()).astype(np.float32)


@numba.njit(parallel=True, cache=True)
def _field_blur(img, sr, st, radius):
    h, w = img.shape
    out = np.zeros_like(img)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    for y in numba.prange(h):
        for x in range(w):
            dx, dy = x - cx, y - cy
            r2 = dx * dx + dy * dy
            c2, s2, cs = 1.0, 0.0, 0.0
            if r2 > 1e-6:
                c2, s2, cs = dx * dx / r2, dy * dy / r2, dx * dy / r2
            ir, it = 1.0 / sr[y, x], 1.0 / st[y, x]
            a, b, c = c2 * ir + s2 * it, cs * (ir - it), s2 * ir + c2 * it
            acc = 0.0
            zsum = 0.0
            for j in range(-radius, radius + 1):
                for i in range(-radius, radius + 1):
                    wgt = np.exp(-0.5 * (a * i * i + 2 * b * i * j + c * j * j))
                    xx = min(max(x + i, 0), w - 1)
                    yy = min(max(y + j, 0), h - 1)
                    acc += wgt * img[yy, xx]
                    zsum += wgt
            out[y, x] = acc / zsum
    return out


def apply_ca(plane, model: CaModel, half_diag):
    """C(y) = I(x) with x + s(x) = y, so correcting C with `model` recovers I."""
    h, w = plane.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    x, y = xx.copy(), yy.copy()
    for _ in range(4):
        sx, sy = model.shift((x - cx) / half_diag, (y - cy) / half_diag)
        x, y = xx - sx.astype(np.float32), yy - sy.astype(np.float32)
    return cv2.remap(plane, x, y, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)


def make_label(w=1200, h=800, seed=0, sigma2_radial=(1.0, 0.0, 0.0),
               sigma2_tangential=None, stretch=(0.0, 0.0), ca=None, noise=0.002,
               gains=(0.8, 1.0, 0.7)):
    """Return ([R, G, B] float32 planes, Truth). With no `sigma2_tangential` the blur is the
    same in both directions."""
    sigma2_tangential = sigma2_tangential or sigma2_radial
    ca = ca or {}
    rng = np.random.default_rng(seed + 1)
    half = float(np.hypot((w - 1) / 2, (h - 1) / 2))
    img = scene(w, h, seed)
    iso = 0.0
    if stretch != (0.0, 0.0):
        iso = 0.3 + float(np.hypot(*stretch))
        img = cv2.filter2D(img, -1, stretch_kernel(*stretch, iso),
                           borderType=cv2.BORDER_REFLECT_101)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rho2 = ((xx - (w - 1) / 2) ** 2 + (yy - (h - 1) / 2) ** 2) / half**2
    poly = lambda c: np.maximum(c[0] + rho2 * (c[1] + rho2 * c[2]), 0.05)  # noqa: E731
    sr, st = poly(sigma2_radial), poly(sigma2_tangential)
    radius = int(np.ceil(4 * np.sqrt(max(sr.max(), st.max()))))
    img = _field_blur(img, sr.astype(np.float64), st.astype(np.float64), radius)
    planes = [g * img for g in gains]
    for k, ch in ((0, "R"), (2, "B")):
        if ch in ca:
            planes[k] = apply_ca(planes[k], ca[ch], half)
    planes = [p + rng.normal(0, noise, p.shape).astype(np.float32) for p in planes]
    truth = Truth(tuple(sigma2_radial), tuple(sigma2_tangential), tuple(stretch), iso,
                  ca, half)
    return [np.maximum(p, 0).astype(np.float32) for p in planes], truth


def airy_kernel(na, wavelength_um, um_per_px, ss=8, half=24):
    """Airy PSF integrated over square pixels, as a (2*half+1)^2 kernel summing to 1."""
    from scipy.special import j1

    n = half * ss
    ax = np.arange(-n, n + 1) / ss * um_per_px
    x, y = np.meshgrid(ax, ax)
    v = 2 * np.pi * na * np.hypot(x, y) / wavelength_um
    v[v == 0] = 1e-9
    psf = (2 * j1(v) / v) ** 2
    k = cv2.resize(psf.astype(np.float32), (2 * half + 1, 2 * half + 1),
                   interpolation=cv2.INTER_AREA)
    return k / k.sum()


def focus_surface_truth(w, h, n):
    """A tilted, curved and bent best-focus surface, in frames, inside a series of n frames."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    xs, ys = 2 * xx / (w - 1) - 1, 2 * yy / (h - 1) - 1
    return (n - 1) / 2 + 0.15 * n * xs - 0.1 * n * ys + 0.08 * n * (xs**2 + ys**2) \
        + 0.05 * n * xs * ys


def make_focus_series(w=800, h=500, n=21, sigma0=1.2, per_frame=0.9, checker=50, seed=0,
                      noise=0.002, depth=None, channel_shift=None):
    """Frames of a flat checkerboard (5 degrees off the grid, unevenly lit) through focus: each
    pixel blurred by sigma(k) = sqrt(sigma0^2 + (per_frame (k - z(x, y)))^2), z the surface of
    `focus_surface_truth` plus `depth` (extra frames per pixel, for a target that isn't flat).
    `channel_shift` (R, G, B frames): each channel's focus moved by that much (axial color).
    Returns (frames as [R, G, B] planes, z)."""
    rng = np.random.default_rng(seed)
    ss = 3
    yy, xx = np.mgrid[0:h * ss, 0:w * ss].astype(np.float32) / ss
    a = np.radians(5)
    u = (xx - w / 2) * np.cos(a) + (yy - h / 2) * np.sin(a)
    v = (yy - h / 2) * np.cos(a) - (xx - w / 2) * np.sin(a)
    board = ((np.floor(u / checker) + np.floor(v / checker)) % 2).astype(np.float32)
    sharp = cv2.resize(0.05 + 0.9 * board, (w, h), interpolation=cv2.INTER_AREA)
    gy, gx = np.mgrid[0:h, 0:w] / max(w, h)
    sharp *= (0.7 + 0.3 * np.cos(2 * gx) * np.cos(1.5 * gy)).astype(np.float32)
    z = focus_surface_truth(w, h, n) + (0 if depth is None else depth)
    # a bank of blurs, blended per pixel between the two nearest sigmas
    sig = np.linspace(sigma0, np.sqrt(sigma0**2 + (per_frame * n) ** 2), 48)
    bank = np.stack([cv2.GaussianBlur(sharp, (0, 0), s) for s in sig])
    def at(k, shift):
        s = np.sqrt(sigma0**2 + (per_frame * (k - z - shift)) ** 2)
        f = np.interp(s, sig, np.arange(len(sig)))
        i0 = np.clip(np.floor(f).astype(int), 0, len(sig) - 2)
        t = (f - i0).astype(np.float32)
        return np.take_along_axis(bank, i0[None], 0)[0] * (1 - t) \
            + np.take_along_axis(bank, i0[None] + 1, 0)[0] * t

    frames = []
    for k in range(n):
        imgs = [at(k, d) for d in channel_shift] if channel_shift else [at(k, 0.0)] * 3
        frames.append([np.maximum(g * img + rng.normal(0, noise, img.shape), 0).astype(np.float32)
                       for g, img in zip((0.8, 1.0, 0.7), imgs, strict=True)])
    return frames, z


def make_astig_series(w=800, h=520, n=17, sigma0=1.2, per_frame=0.6, z0=6.5,
                      tangential=0.0, sagittal=4.0, seed=0, noise=0.002, n_blobs=None,
                      image=None):
    """Frames of `make_label`'s blobs through focus with astigmatism: edges running around the
    center (blurred along the radius) come to focus at frame z0 + tangential rho^2, edges
    pointing at it at z0 + sagittal rho^2. In frame k the blur along the radius is
    sqrt(sigma0^2 + (per_frame (k - zT))^2) and around it the same with zS. Returns (frames as
    [R, G, B] planes, zT, zS) with zT and zS per pixel. `image`: the scene to use instead (h x w,
    float32), such as a checkerboard."""
    rng = np.random.default_rng(seed + 1)
    img = scene(w, h, seed, n_blobs=n_blobs) if image is None else image
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    rho2 = ((xx - (w - 1) / 2) ** 2 + (yy - (h - 1) / 2) ** 2) / ((w - 1) ** 2 + (h - 1) ** 2) * 4
    zt, zs = z0 + tangential * rho2, z0 + sagittal * rho2
    frames = []
    for k in range(n):
        sr = sigma0**2 + (per_frame * (k - zt)) ** 2
        st = sigma0**2 + (per_frame * (k - zs)) ** 2
        radius = int(np.ceil(4 * np.sqrt(max(sr.max(), st.max()))))
        blurred = _field_blur(img, sr, st, radius)
        frames.append([np.maximum(g * blurred + rng.normal(0, noise, img.shape), 0)
                       .astype(np.float32) for g in (0.8, 1.0, 0.7)])
    return frames, zt, zs


def corner_difference(a: CaModel, b: CaModel, w: int, h: int) -> float:
    """The largest difference in px between two CA models' shifts at the four image corners."""
    half = float(np.hypot((w - 1) / 2, (h - 1) / 2))
    u = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]]) * np.array([(w - 1) / 2, (h - 1) / 2])
    u = u / half
    return float(max(np.hypot(*np.subtract(a.shift(*q), b.shift(*q))) for q in u))


def motion_matrix(m, width, height):
    """The 2 x 3 affine taking a point of the still frame to the moved one, for a motion
    (tx, ty, scale, rotation) about the frame's center, as `align.motion` reads it."""
    tx, ty, a, b = m
    cx, cy = (width - 1) / 2, (height - 1) / 2
    return np.array([[1 + a, -b, tx - a * cx + b * cy],
                     [b, 1 + a, ty - a * cy - b * cx]], np.float64)


def moved(frames, motion):
    """The frames ([R, G, B] planes each) with their content moved by `motion` (per frame: a point
    at x in the still frame is at x + u(x) in the moved one)."""
    h, w = frames[0][0].shape
    return [[cv2.warpAffine(p, motion_matrix(m, w, h), (w, h), flags=cv2.INTER_LANCZOS4,
                            borderMode=cv2.BORDER_REPLICATE) for p in f]
            for f, m in zip(frames, motion, strict=True)]


def edge_sigmas(luma):
    """A plane's clean edge points and the blur along each one's normal, as strips' pass 1
    measures them (`strips.edge_widths`): a `blur.Edges`."""
    from lenstuner import blur, strips

    _, _, x, y, nx, ny, _, s2, good = strips.edge_widths(np.ascontiguousarray(luma, np.float32))
    return blur.Edges(x[good], y[good], nx[good], ny[good], s2[good])


def measure_strips(top, frames, step_um=1.5, mag=10.0, limit=None, say=lambda *_: None):
    """Frames in memory ([R, G, B] planes each: a focus series, or one image) written as 16-bit
    TIFFs to top/target1 and measured from their strips as a measurement would. Returns
    the `series.SeriesResult` and the series' survey (`strips.Survey`: its motion and the
    rest of pass 1)."""
    from lenstuner import io, strips

    folder = top / "target1"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, f in enumerate(frames):
        paths.append(folder / f"{k:03d}.tif")
        io.write_rgb(paths[-1], f, "uint16")
    w = frames[0][0].shape[1]
    (r,) = strips.measure_all([folder], [paths], ["target1"], say,
                              step_um if len(frames) > 1 else None, mag, w * 44.55 / 1000, 0.55,
                              limit)
    return r, strips.survey(folder, len(frames))


def checkerboard(w, h, side, angle_deg=5.0, offset=(0.0, 0.0), ss=4):
    """A checkerboard of `side` px squares at `angle_deg`, shifted by `offset` px, 0.05 to 0.95,
    each pixel the mean over its area."""
    yy, xx = np.mgrid[0:h * ss, 0:w * ss].astype(np.float32) / ss
    a = np.radians(angle_deg)
    x, y = xx - w / 2 - offset[0], yy - h / 2 - offset[1]
    u = x * np.cos(a) + y * np.sin(a)
    v = y * np.cos(a) - x * np.sin(a)
    b = ((np.floor(u / side) + np.floor(v / side)) % 2).astype(np.float32)
    return cv2.resize(0.05 + 0.9 * b, (w, h), interpolation=cv2.INTER_AREA)
