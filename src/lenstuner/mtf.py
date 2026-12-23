"""MTF50 blur of the whole imaging system, from the edges of any target.

The MTF50 is the standard way to quote sharpness (MTFMapper and Imatest report it), and it counts
everything between the target and the sensor, tails and the target's own softness included. It
normally needs a long straight edge. Here every edge site gives a short profile across its
edge (`strips.py`); each is aligned on its own edge position (so a rough or curved edge
doesn't smear), the profiles are averaged by radius ring and edge direction, and the MTF50 of each
average is read off, less what a profile too short for diffraction's tails adds to it
(`window_gain`). The result goes through the same smooth field model as the core blur, so it
is a Gaussian-equivalent sigma (sigma = 0.187 / MTF50 in cycles per px). The chart shows blur =
1 / (2 MTF50): the width of the thinnest line the system can show at 50 % contrast, which is
2.67 sigma.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from lenstuner import blur
from lenstuner.profile import BlurField, Optics

SIGMA_PER_F50 = math.sqrt(math.log(2) / 2) / math.pi    # sigma = this / MTF50 (cycles/px)
BLUR_PER_SIGMA = 1 / (2 * SIGMA_PER_F50)                # blur = 1 / (2 MTF50) = 2.67 sigma
STEP = 0.25               # px between samples along a profile of a sharp edge (4x oversampled)
HALF = 24.0               # px each side of the edge, at least: grows with the blur (`grid`)
FLAT_PX = 6.0             # px at each end taken as the flat dark and bright levels, for HALF
HALF_PER_B = 10.0         # a profile reaches this many of the edges' blur scale b either side:
#                           a lens's tails (diffraction's fall slowly) go on much farther than a
#                           Gaussian's, and a window that cuts them reads the blur too low
SAMPLES = int(2 * HALF / STEP) + 1      # samples per profile, however wide it is
MAX_FLAT_ERROR = 0.04     # of the contrast; a profile with more unevenness is dropped
MIN_CONTRAST = 0.2        # of the 90th percentile contrast; weaker edges are dropped
ANGLE_BINS = 4            # edge directions per ring, by angle from the radius
MIN_GROUP = 20            # profiles needed for an MTF50 from a (ring, direction) group
MIN_PROFILES = 500        # fewer clean profiles than this and the fit is not trusted
MIN_DOT_PROFILES = 100    # profiles needed for a dot on the chart
CENTER_PROFILES = MIN_DOT_PROFILES   # the center's disc starts with this many (`fit_profiles`)
CENTER_GROWTH = 1.25      # ... and grows by this share of its profiles until it gives a dot
RIDGE = 0.05
MAX_WEIGHT = 300          # of a group's profile count, for the field fit
MIN_SPLIT = 24            # groups needed to tell radial blur from tangential
BATCH = 30000             # profiles pooled at a time for the blur map (`local_blur`)
T = np.arange(-HALF, HALF + STEP / 2, STEP)


def grid(b_px: float) -> tuple[float, float]:
    """A profile's half width and sample spacing (px) for edges of blur scale `b_px` (their
    narrowest width, px): HALF for sharp ones, else HALF_PER_B of b either side, with the same
    SAMPLES, so a soft edge's profile is as long in samples, and coarser in px."""
    half = max(HALF, HALF_PER_B * b_px)
    return half, 2 * half / (SAMPLES - 1)


def flat_px(half: float) -> float:
    """The px at each end of a profile of half width `half` taken as its flat levels."""
    return FLAT_PX * half / HALF


def f50(esf: np.ndarray, step: float = STEP) -> float | None:
    """Frequency (cycles/px) where the MTF of the edge profile `esf` (sampled every `step` px,
    rising from 0 to 1) falls to 0.5."""
    lsf = np.diff(esf) / step
    total = lsf.sum()
    if total <= 0:
        return None
    n = len(lsf)
    i = np.arange(n)
    c = float((lsf * i).sum() / total)
    if abs(c - (n - 1) / 2) > (n - 1) / 12:             # another edge or dirt in the band
        return None
    half = min(c, n - 1 - c)
    far = np.clip((np.abs(i - c) - 0.5 * half) / (0.5 * half), 0, 1)    # flat, then a cosine taper
    win = np.where(np.abs(i - c) <= half, 0.5 * (1 + np.cos(np.pi * far)), 0.0)
    spec = np.abs(np.fft.rfft(lsf * win, 8192))
    f = np.fft.rfftfreq(8192, step)
    mtf = spec / spec[0] / np.sinc(f * step)            # undo the finite-difference response
    below = np.nonzero(mtf < 0.5)[0]
    if len(below) == 0 or below[0] == 0:
        return None
    j = below[0]
    t = (mtf[j - 1] - 0.5) / (mtf[j - 1] - mtf[j])
    return float(f[j - 1] + t * (f[j] - f[j - 1]))


# the frequency, as a fraction of the cutoff, where a diffraction-limited circular lens has MTF 0.5
_AIRY_X50 = brentq(lambda x: 2 / math.pi * (math.acos(x) - x * math.sqrt(1 - x * x)) - 0.5,
                   0.01, 0.99)


def diffraction_sigma_px(optics: Optics) -> float:
    """The sigma that an ideal lens of the working NA would give by the same MTF50 rule."""
    cutoff = (2 * optics.na / optics.wavelength_um * optics.pixel_um
              / optics.magnification)
    return SIGMA_PER_F50 / (_AIRY_X50 * cutoff)


def window_gain(diffraction_sigma: float, step: float) -> float:
    """How much higher than its true MTF50 (optics and a square pixel, nothing cut) `f50` reads
    an ideal lens's edge, for the lens whose diffraction sigma is `diffraction_sigma` (px) and
    profiles sampled every `step` px (their half width follows, `grid`). A profile is only so
    long, and `f50` tapers its outer half: diffraction's tails fall slowly, so some of them are
    cut, which raises the middle frequencies and reads the blur 1 to 4 % low, the more the more
    pixels the blur spans. Measured MTF50s are divided by it. Every lens has at least these
    tails, so this never makes a blur read too soft; an aberrated lens's heavier tails still
    read a little sharp (about 1 % in a wave-optics simulation)."""
    lam_na_px = 2 * diffraction_sigma * _AIRY_X50 / SIGMA_PER_F50     # lambda / NA, px
    return _window_gain(round(lam_na_px, 4), round(step, 6))


@functools.lru_cache(maxsize=64)
def _window_gain(lam_na_px: float, step: float) -> float:
    cutoff = 2 / lam_na_px                                  # cycles per px
    dx = min(0.05, lam_na_px / 1000)                        # the fine grid the edge is made on
    n = 2 ** 18
    nu = np.fft.fftfreq(n, dx)
    u = np.clip(np.abs(nu) / cutoff, 0, 1)
    otf = np.where(u < 1, 2 / math.pi * (np.arccos(u) - u * np.sqrt(1 - u * u)), 0.0)
    lsf = np.fft.fftshift(np.real(np.fft.ifft(otf)))
    x = (np.arange(n) - n // 2) * dx
    k = max(1, int(round(1 / dx)))
    lsf = np.convolve(lsf, np.ones(k) / k, mode="same")    # a square pixel
    esf = np.cumsum(lsf)
    esf /= esf[-1]
    half = step * (SAMPLES - 1) / 2
    read = f50(np.interp(np.arange(-half, half + step / 2, step), x, esf), step)

    def true_mtf(f):
        v = min(f / cutoff, 1.0)
        return 2 / math.pi * (math.acos(v) - v * math.sqrt(1 - v * v)) * abs(np.sinc(f)) - 0.5

    true = brentq(true_mtf, 1e-9, cutoff * (1 - 1e-9))
    return read / true if read else 1.0


def _solve(x: np.ndarray, y: np.ndarray, weight: np.ndarray, shrink: list[int]) -> np.ndarray:
    """Weighted least squares with Huber outlier weights. The coefficients in `shrink` are held
    towards zero (a ridge a twentieth of the data's own curvature) so that what the data can't
    tell apart, such as radial from tangential blur when every edge lies at 45 degrees to the
    radius, falls back to a single value."""
    w = weight.copy()
    for _ in range(8):
        xw = x * w[:, None]
        a = x.T @ xw
        a[shrink, shrink] += RIDGE * np.diag(a)[shrink]
        beta = np.linalg.lstsq(a, xw.T @ y, rcond=None)[0]
        r = y - x @ beta
        scale = max(1.4826 * float(np.median(np.abs(r))), 1e-3 * float(np.median(np.abs(y))), 1e-9)
        w = weight * np.minimum(1, 1.345 * scale / np.maximum(np.abs(r), 1e-12))
    return beta


def fit_records(rho: np.ndarray, c2: np.ndarray, s2: np.ndarray, optics: Optics,
                weight: np.ndarray | None = None) -> BlurField:
    """The field model for records of MTF50 sigma^2 (px^2) along edge normals at radius `rho`,
    `c2` being cos^2 of the normal's angle to the radius, radial and tangential apart. Each
    record counts `weight` times (default once). The chart's dots and curve don't come from it
    (`ring_dots`); the edge map's colors and the fallback do."""
    weight = np.ones(len(s2)) if weight is None else np.asarray(weight, float)
    q, d = rho**2, 2 * c2 - 1                           # d: +1 along the radius, -1 around it
    y = np.asarray(s2, np.float64)
    wt = np.sqrt(np.minimum(weight, MAX_WEIGHT))        # a few huge groups must not rule the fit
    x = np.c_[np.ones_like(q), q, q * q, q * d, q * q * d]
    # A radial / tangential split needs plenty of records; with few, the same blur both ways.
    cols = [0, 1, 2, 3, 4] if len(y) >= MIN_SPLIT else [0, 1, 2]
    shrink = [3, 4] if len(cols) == 5 else []

    def coefficients(beta: np.ndarray, used: list[int]) -> np.ndarray:
        out = np.zeros(5)
        out[used] = beta
        return out

    b = coefficients(_solve(x[:, cols], y, wt, shrink), cols)
    floor = diffraction_sigma_px(optics) ** 2
    if b[0] < floor:                                    # sharper than diffraction at the center
        b = coefficients(np.r_[floor, _solve(x[:, cols[1:]], y - floor, wt,
                                             [i - 1 for i in shrink])], cols)
    rho_max = float(np.quantile(rho, blur.RHO_MAX_QUANTILE))
    return BlurField((b[0], b[1] + b[3], b[2] + b[4]), (b[0], b[1] - b[3], b[2] - b[4]),
                     rho_max, (0.0, 0.0), diffraction_sigma_px(optics))


def _flat_field(optics: Optics) -> BlurField:
    sd = diffraction_sigma_px(optics)
    flat = (sd * sd, 0.0, 0.0)
    return BlurField(flat, flat, 0.0, (0.0, 0.0), sd, fit_ok=False)


@dataclass
class EdgeProfiles:
    """The clean edge profiles of one image: where each edge is (rho, and cos^2 of its normal's
    angle to the radius) and its profile, centered on its own edge and scaled from 0 to 1."""

    rho: np.ndarray
    c2: np.ndarray
    #: (n, len(T)) float32 or float16; or (n, 3, len(T)) from raw pixels (`strips.py`): each
    #: color's part of gray's profile (its 0 to 1 profile times its share of gray's rise), nan
    #: where none of its pixels fell, the colors added once the group is pooled
    profiles: np.ndarray
    #: per profile, the blur sigma^2 (px^2) it carries from being taken a little off best focus,
    #: which the fit takes off each group's MTF50 sigma^2; None: none
    defocus2: np.ndarray | None = None
    #: where each edge is in the frame (px), for the blur map (`local_blur`); None: not kept
    x: np.ndarray | None = None
    y: np.ndarray | None = None
    #: px between the profiles' samples (`grid`)
    step: float = STEP

    def __len__(self):
        return len(self.rho)


def clean(contrast: np.ndarray, flat: np.ndarray, center: np.ndarray,
          relax: float = 1.0) -> np.ndarray:
    """Which profiles are clean: strong enough for their image (against its 90th percentile),
    flat at both ends (to within MAX_FLAT_ERROR times `relax`, more for softer series), with the
    edge near the middle."""
    if len(contrast) == 0:
        return np.zeros(0, bool)
    c = np.abs(contrast)
    return (c > MIN_CONTRAST * np.percentile(c, 90)) & (flat < MAX_FLAT_ERROR * relax * c) \
        & (np.abs(center) < 4)


def _filled(total: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """A group's average profile: each sample's total over the profiles with it. Profiles made
    from raw pixels (`strips.py`) leave some samples empty; any sample no profile in the group
    has is interpolated from its neighbors."""
    with np.errstate(invalid="ignore", divide="ignore"):
        p = total / seen
    ok = seen > 0
    if ok.all() or not ok.any():
        return p
    i = np.arange(len(p))
    return np.interp(i, i[ok], p[ok])


def _gray(total, seen, shape) -> np.ndarray:
    """A pooled group's average profile, gray: its colors' parts added (`_filled` each)."""
    if len(shape) == 1:
        return _filled(total, seen)
    return sum(_filled(total[c], seen[c]) for c in range(shape[0]))


def _group_sigma2(total, seen, count, defocus, shape, step: float = STEP,
                  gain: float = 1.0) -> float | None:
    """A pooled group's MTF50 sigma^2 (px^2), its MTF50 taken down by `gain` (`window_gain`),
    less the blur its profiles carry from being off focus (their mean defocus^2); None where
    its average profile has no MTF50."""
    f = f50(_gray(total, seen, shape), step)
    if f is None:
        return None
    return (SIGMA_PER_F50 * gain / f) ** 2 - defocus / count


def local_blur(sets: list[EdgeProfiles], field: BlurField, w: int, h: int, cell: float,
               length: float, min_profiles: float) -> tuple[np.ndarray, np.ndarray]:
    """The MTF50 blur by place, as the blur graph's but pooled by where the edges are, not by
    ring: on a grid of cells `cell` px apart, each cell's profiles averaged with a Gaussian of
    `length` px over its neighbors, apart for edges facing along the radius and across it (cos^2
    of the normal's angle to it at least 0.5, or less). The two kinds' average profiles are
    averaged with equal weight (a kind only where it has MIN_GROUP profiles near), as `ring_dots`
    does with a ring's direction groups, and the cell's MTF50 sigma^2 read off that, taken down
    by the window gain, less the kinds' mean defocus^2. Returns that sigma^2 (px^2; nan where
    fewer than `min_profiles` profiles lie within about a smoothing length, or neither kind has
    MIN_GROUP) and the profiles within about a smoothing length, per cell."""
    from scipy import ndimage

    sets = [s for s in sets if len(s) and s.x is not None]
    gw, gh = int(math.ceil(w / cell)), int(math.ceil(h / cell))
    if not sets:
        return np.full((gh, gw), np.nan), np.zeros((gh, gw))
    shape = sets[0].profiles.shape[1:]
    size = int(np.prod(shape))
    step = sets[0].step
    gain = window_gain(field.diffraction_sigma_px, step)
    sm = length / cell
    near = 2 * math.pi * sm * sm               # cells within about a smoothing length

    def smooth(a):
        return ndimage.gaussian_filter(a.reshape(gh, gw, -1), (sm, sm, 0), mode="constant",
                                       truncate=3.0).reshape(gh * gw, -1)

    kinds = []
    for radial in (True, False):
        total = np.zeros((gh * gw, size))
        seen = np.zeros((gh * gw, size))
        sums = np.zeros((gh * gw, 2))                   # profiles, defocus^2
        for s in sets:
            m = (s.c2 >= 0.5) == radial
            idx = np.nonzero(m)[0]
            cells = (np.clip((s.y[idx] / cell).astype(int), 0, gh - 1) * gw
                     + np.clip((s.x[idx] / cell).astype(int), 0, gw - 1))
            d2 = s.defocus2[idx] if s.defocus2 is not None else np.zeros(len(idx))
            np.add.at(sums, cells, np.c_[np.ones(len(idx)), d2])
            for a in range(0, len(idx), BATCH):
                part = np.asarray(s.profiles[idx[a:a + BATCH]], np.float32).reshape(-1, size)
                c = cells[a:a + BATCH]
                order = np.argsort(c, kind="stable")
                c, part = c[order], part[order]
                starts = np.r_[0, np.nonzero(np.diff(c))[0] + 1]
                total[c[starts]] += np.add.reduceat(np.nan_to_num(part), starts, 0)
                seen[c[starts]] += np.add.reduceat(np.isfinite(part).astype(np.float32),
                                                   starts, 0)
        kinds.append((smooth(total), smooth(seen), smooth(sums)))
    out = np.full(gh * gw, np.nan)
    profiles_near = sum(k[2][:, 0] for k in kinds) * near
    for i in np.nonzero(profiles_near >= min_profiles)[0]:
        used = [k for k in kinds if k[2][i, 0] * near >= MIN_GROUP]
        if not used:
            continue
        esf = np.mean([_gray(tot[i].reshape(shape), sn[i].reshape(shape), shape)
                       for tot, sn, _ in used], 0)
        f = f50(esf, step)
        if f is None:
            continue
        defocus = np.mean([sums[i, 1] / sums[i, 0] for _, _, sums in used])
        out[i] = (SIGMA_PER_F50 * gain / f) ** 2 - defocus
    return out.reshape(gh, gw), profiles_near.reshape(gh, gw)


def _pooled(sets: list[EdgeProfiles], edges: np.ndarray, shape) -> tuple[np.ndarray, ...]:
    """The profiles pooled by (ring, direction) group, ring k's ANGLE_BINS groups at k *
    ANGLE_BINS onward (by the normal's angle to the radius): per group the profiles' total and
    the count with each sample, the profile count, the sums of rho and c2, and of defocus^2. The
    rings lie between `edges` (rho); profiles past the last one count in it."""
    rings = len(edges) - 1
    n_groups = rings * ANGLE_BINS
    total = np.zeros((n_groups, *shape))
    count = np.zeros(n_groups)
    seen = np.zeros((n_groups, *shape))                  # per sample, profiles with it
    pos = np.zeros((n_groups, 2))                       # sum of rho, c2
    defocus = np.zeros(n_groups)
    for s in sets:
        ring = np.minimum(np.digitize(s.rho, edges) - 1, rings - 1)
        angle = np.arccos(np.sqrt(np.clip(s.c2, 0, 1)))  # 0 along the radius, 90 degrees around
        group = ring * ANGLE_BINS + np.minimum(
            (angle / (math.pi / 2) * ANGLE_BINS).astype(int), ANGLE_BINS - 1)
        for k in np.unique(group):
            m = group == k
            total[k] += np.nansum(s.profiles[m], 0, dtype=np.float64)
            count[k] += m.sum()
            seen[k] += np.isfinite(s.profiles[m]).sum(0)
            pos[k] += [s.rho[m].sum(), s.c2[m].sum()]
            if s.defocus2 is not None:
                defocus[k] += s.defocus2[m].sum()
    return total, seen, count, pos, defocus


def _records(sets: list[EdgeProfiles], edges: np.ndarray, shape, gain: float = 1.0
             ) -> tuple[np.ndarray, ...]:
    """Each (ring, direction) group's record (`_pooled`): its profiles' mean rho and c2, its
    MTF50 sigma^2 (`_group_sigma2`, with `gain`) and its profile count, for the groups with at
    least MIN_GROUP profiles and an MTF50: what the field model is fitted to."""
    total, seen, count, pos, defocus = _pooled(sets, edges, shape)
    rs, cs, s2, counts = [], [], [], []
    for k in np.nonzero(count >= MIN_GROUP)[0]:
        g = _group_sigma2(total[k], seen[k], count[k], defocus[k], shape, sets[0].step, gain)
        if g is None:
            continue
        rs.append(pos[k, 0] / count[k])
        cs.append(pos[k, 1] / count[k])
        s2.append(g)
        counts.append(count[k])
    return np.array(rs), np.array(cs), np.array(s2), np.array(counts)


def ring_dots(sets: list[EdgeProfiles], edges: np.ndarray, shape, step: float, gain: float,
              min_profiles: float = MIN_DOT_PROFILES) -> list[tuple[float, float]]:
    """The chart's dots: per ring between `edges` (`_pooled`), the blur of all its edges
    whichever way they face. Each direction group's profiles are averaged, and the groups with
    at least MIN_GROUP profiles averaged with equal weight, so an uneven mix of directions
    doesn't lean the dot toward one of them (a checkerboard's two edge families balance anyway,
    and so give the average of radial and tangential blur at any angle). Its MTF50 taken down
    by `gain`, less the used groups' mean defocus^2, as `_group_sigma2`. A ring needs
    `min_profiles` profiles. Returns (the ring's mean rho, sigma in px) per ring that gives one."""
    total, seen, count, pos, defocus = _pooled(sets, edges, shape)
    dots = []
    for k in range(len(edges) - 1):
        groups = range(k * ANGLE_BINS, (k + 1) * ANGLE_BINS)
        used = [j for j in groups if count[j] >= MIN_GROUP]
        n = count[list(groups)].sum()
        if n < min_profiles or not used:
            continue
        f = f50(np.mean([_gray(total[j], seen[j], shape) for j in used], 0), step)
        if f is None:
            continue
        s2 = (SIGMA_PER_F50 * gain / f) ** 2 - np.mean([defocus[j] / count[j] for j in used])
        dots.append((float(pos[list(groups), 0].sum() / n), float(np.sqrt(max(s2, 0.0)))))
    return dots


def fit_profiles(sets: list[EdgeProfiles], optics: Optics, bins: int = 8
                 ) -> tuple[BlurField, list[tuple[float, float]], tuple[float, float] | None]:
    """The MTF50 blur field and the chart's dots from the edge profiles of one or more images.
    The dots (`ring_dots`) are each ring's blur over all its edges, whichever way they face; the
    field model (`fit_records`) keeps radial and tangential apart, for the edge map's colors.
    The center is measured the same way, as a disc: the smallest around it, starting with the
    CENTER_PROFILES profiles nearest it and growing by CENTER_GROWTH, that gives a dot, with the
    rings starting where it ends (those it covers give way, and a leftover under half a ring
    wide joins the next), so no profile counts twice. On a coarse target few edges lie near the
    center and the disc is wider: a little less local, still a measurement. Its dot is the
    first, at its profiles' mean radius, and the curve through the dots then reaches the
    center. Returns the field, the dots (rho, sigma in px), and the center's (sigma in px, the
    disc's radius in rho; None where no disc short of the outermost ring gives a dot). If there
    are too few clean profiles, the result is diffraction only with `fit_ok` False."""
    sets = [s for s in sets if len(s)]
    if sum(len(s) for s in sets) < MIN_PROFILES:
        return _flat_field(optics), [], None
    rho_all = np.sort(np.concatenate([s.rho for s in sets]))
    rho_max = float(np.quantile(rho_all, blur.RHO_MAX_QUANTILE))
    rings = blur.ring_edges(rho_max, bins)
    shape = sets[0].profiles.shape[1:]                   # (len(T)) or (3, len(T))
    step = sets[0].step
    gain = window_gain(diffraction_sigma_px(optics), step)
    rs, cs, s2, counts = _records(sets, rings, shape, gain)
    if len(s2) < 8:
        return _flat_field(optics), [], None
    field = fit_records(rs, cs, s2, optics, counts)
    n = CENTER_PROFILES
    while n <= len(rho_all):
        reach = float(rho_all[n - 1])
        if reach >= rings[-2]:                   # as wide as all but the outermost ring
            break
        # the rings it covers give way; what is left of one less than half a ring wide joins
        # the next, so its dot doesn't crowd the center's
        after = rings[rings > reach]
        if len(after) > 1 and after[0] - reach < rings[1] / 2:
            after = after[1:]
        dots = ring_dots(sets, np.r_[0.0, reach, after], shape, step, gain)
        if dots and dots[0][0] < reach:                  # the center gave a dot
            return field, dots, (dots[0][1], reach)
        n = max(n + 1, int(n * CENTER_GROWTH))
    return field, ring_dots(sets, rings, shape, step, gain), None   # no center dot: the rings
