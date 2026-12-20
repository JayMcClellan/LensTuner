"""Compiled loops for measuring focus series (`strips.py`): what numpy
would do in many whole-frame passes, each pixel or edge once, on every core. Each pixel's or
edge's result depends on it alone, so the result is the same however the work is split."""

from __future__ import annotations

import math

import numba
import numpy as np


@numba.njit(cache=True, inline="always")
def _bilinear(img, x, y):
    h, w = img.shape
    x0 = min(max(int(math.floor(x)), 0), w - 2)
    y0 = min(max(int(math.floor(y)), 0), h - 2)
    fx, fy = x - x0, y - y0
    top = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    bot = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bot * fy


@numba.njit(cache=True, inline="always")
def _grad(img, y, x):
    """Central differences of a smoothed plane at a pixel, 0 across the image's border."""
    h, w = img.shape
    gx = (img[y, x + 1] - img[y, x - 1]) / 2 if 0 < x < w - 1 else 0.0
    gy = (img[y + 1, x] - img[y - 1, x]) / 2 if 0 < y < h - 1 else 0.0
    return gx, gy


@numba.njit(cache=True, inline="always")
def _magnitude_at(img, x, y):
    """The gradient magnitude of a smoothed plane at (x, y), bilinear between pixels."""
    h, w = img.shape
    x0 = min(max(int(math.floor(x)), 1), w - 3)
    y0 = min(max(int(math.floor(y)), 1), h - 3)
    fx, fy = x - x0, y - y0
    out = 0.0
    for dy in range(2):
        for dx in range(2):
            gx, gy = _grad(img, y0 + dy, x0 + dx)
            wt = (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
            out += wt * math.sqrt(gx * gx + gy * gy)
    return out


def gray(rgb: np.ndarray, wr: float, wg: float, wb: float):
    """A frame's gray (the colors by weights wr, wg, wb), from its pixels (height, width, 3),
    half or full floats."""
    if rgb.dtype == np.float16:
        return _gray_half(rgb.view(np.uint16), _HALVES, wr, wg, wb)
    return _gray(np.ascontiguousarray(rgb, np.float32), wr, wg, wb)


#: Every half float's value, by its 16 bits: a table is quicker than decoding each one.
_HALVES = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)


@numba.njit(parallel=True, cache=True)
def _gray(rgb, wr, wg, wb):
    h, w = rgb.shape[0], rgb.shape[1]
    gray = np.empty((h, w), np.float32)
    for y in numba.prange(h):
        for x in range(w):
            r, g, b = rgb[y, x, 0], rgb[y, x, 1], rgb[y, x, 2]
            gray[y, x] = np.float32(wr) * r + np.float32(wg) * g + np.float32(wb) * b
    return gray


@numba.njit(parallel=True, cache=True)
def _gray_half(bits, halves, wr, wg, wb):
    h, w = bits.shape[0], bits.shape[1]
    gray = np.empty((h, w), np.float32)
    for y in numba.prange(h):
        for x in range(w):
            r, g, b = halves[bits[y, x, 0]], halves[bits[y, x, 1]], halves[bits[y, x, 2]]
            gray[y, x] = np.float32(wr) * r + np.float32(wg) * g + np.float32(wb) * b
    return gray


@numba.njit(parallel=True, cache=True)
def magnitude(img):
    """The gradient magnitude of a smoothed plane at every pixel (`blur._gradients`)."""
    h, w = img.shape
    out = np.empty((h, w), np.float32)
    for y in numba.prange(h):
        for x in range(w):
            gx, gy = _grad(img, y, x)
            out[y, x] = math.sqrt(gx * gx + gy * gy)
    return out


@numba.njit(cache=True, inline="always")
def _normal(coarse, y, x):
    bx, by = _grad(coarse, y, x)
    inv = 1.0 / max(math.sqrt(bx * bx + by * by), 1e-12)
    return bx * inv, by * inv


@numba.njit(parallel=True, cache=True)
def ridges(ma, coarse, local, floor, rel, margin):
    """The edge pixels (as `blur.ridges`): the fine gradient `ma` a ridge along the normal (from
    the `coarse` plane's gradient), over `floor` and over `rel` of the strongest nearby (`local`).
    A mask, 1 at each."""
    h, w = ma.shape
    out = np.zeros((h, w), np.uint8)
    for y in numba.prange(margin, h - margin):
        for x in range(margin, w - margin):
            m = ma[y, x]
            if m <= floor or m <= rel * local[y, x]:
                continue
            nx, ny = _normal(coarse, y, x)
            if m >= _bilinear(ma, x + nx, y + ny) and m > _bilinear(ma, x - nx, y - ny):
                out[y, x] = 1
    return out


@numba.njit(parallel=True, cache=True)
def widths(ma, coarse, mid, xs, ys, a2, b2, c2, tolerance, floor):
    """At edge pixels (xs, ys), the blur from the gradient ratio at two scales (`blur.py`), the
    normal from `coarse`: the normal, the sub-pixel position (the fine gradient's peak along the
    normal, a log-parabola through -n, 0, +n, within half a pixel), that peak, the blur sigma^2
    (px^2) and whether the edge is a clean step (the widths from the scales (a, c) and (c, b)
    agree within `tolerance` of the width or of `floor`, a speck or a thin line reading too
    sharp)."""
    n = len(xs)
    nx = np.empty(n, np.float32)
    ny = np.empty(n, np.float32)
    xo = np.empty(n, np.float32)
    yo = np.empty(n, np.float32)
    pa = np.empty(n, np.float32)
    s2 = np.empty(n, np.float32)
    good = np.zeros(n, np.bool_)
    for i in numba.prange(n):
        x, y = xs[i], ys[i]
        ux, uy = _normal(coarse, y, x)
        nx[i], ny[i] = ux, uy
        l0 = np.log(ma[y, x])
        lm = np.log(_bilinear(ma, x - ux, y - uy))
        lp = np.log(_bilinear(ma, x + ux, y + uy))
        den = lm - 2 * l0 + lp
        off = 0.5 * (lm - lp) / (den if den < 0 else -1e-9)
        off = min(max(off, -0.5), 0.5)
        p = math.exp(l0 - 0.25 * (lm - lp) * off)
        px, py = x + off * ux, y + off * uy
        xo[i], yo[i], pa[i] = px, py, p
        pb = _magnitude_at(coarse, px, py)
        pc = _magnitude_at(mid, px, py)
        r2 = (p / pb) ** 2 if pb > 0 else np.inf
        s = (b2 - r2 * a2) / (r2 - 1) if r2 != 1 else np.nan
        s2[i] = s
        rac = (p / pc) ** 2 if pc > 0 else np.inf
        rcb = (pc / pb) ** 2 if pb > 0 else np.inf
        wac = (c2 - rac * a2) / (rac - 1) if rac != 1 else np.nan
        wcb = (b2 - rcb * c2) / (rcb - 1) if rcb != 1 else np.nan
        step = abs(wac - wcb) < tolerance * max(s, floor)
        good[i] = (pb > 0 and p / pb > 1.0000499 and math.isfinite(s) and 0.0 < s < 100
                   and step)
    return nx, ny, xo, yo, pa, s2, good


@numba.njit(cache=True, inline="always")
def _center(q, lo_i, hi_i, t, nf, half, window, flat_error):
    """As `series._centers` on q[lo_i:hi_i] (sampled at t[lo_i:hi_i]): where the edge is and
    whether it's usable."""
    m = hi_i - lo_i
    lo = 0.0
    hi = 0.0
    for k in range(nf):
        lo += q[lo_i + k]
        hi += q[hi_i - nf + k]
    lo /= nf
    hi /= nf
    vlo = 0.0
    vhi = 0.0
    for k in range(nf):
        vlo += (q[lo_i + k] - lo) ** 2
        vhi += (q[hi_i - nf + k] - hi) ** 2
    flat = math.sqrt(max(vlo, vhi) / nf)
    c = hi - lo
    center = 0.0
    for _ in range(3):
        tot = 0.0
        acc = 0.0
        for k in range(m - 1):
            tm = 0.5 * (t[lo_i + k] + t[lo_i + k + 1])
            d = q[lo_i + k + 1] - q[lo_i + k]
            wt = d * math.exp(-0.5 * ((tm - center) / window) ** 2)
            tot += wt
            acc += wt * tm
        center = acc / (tot if tot != 0 else 1.0)
        center = min(max(center, -half / 2), half / 2)
    return center, (c > 0) and (flat < flat_error * c)


@numba.njit(parallel=True, cache=True)
def centers(p, t, lo_i, hi_i, nf, half, window, flat_error):
    """`_center` for each row of p (n, len(t))."""
    n = p.shape[0]
    out = np.empty(n, np.float32)
    ok = np.zeros(n, np.bool_)
    for i in numba.prange(n):
        c, good = _center(p[i], lo_i, hi_i, t, nf, half, window, flat_error)
        out[i], ok[i] = c, good
    return out, ok


@numba.njit(cache=True, inline="always")
def _held(img, x, y):
    """Bilinear at (x, y), the border held beyond the image (as cv2's BORDER_REPLICATE)."""
    h, w = img.shape
    x = min(max(x, 0.0), w - 1.0)
    y = min(max(y, 0.0), h - 1.0)
    x0 = min(int(x), w - 2)
    y0 = min(int(y), h - 2)
    fx, fy = x - x0, y - y0
    top = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    bot = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bot * fy


MOTION_CHUNKS = 64     # the sums are made in this many fixed parts, added in order: the same
#                        whatever the number of threads


@numba.njit(parallel=True, cache=True)
def motion_sums(a_img, a_gx, a_gy, b_img, b_gx, b_gy, ax, ay, a_val, a_px_gx, a_px_gy,
                bx, by, b_val, b_px_gx, b_px_gy, p0, p1, p2, cx, cy, scale):
    """One round of `align.motion`'s fit: a's points read in b where the motion (p0, p1 shift,
    p2 scale about (cx, cy)) takes them, and b's in a, their residuals and gradients (each the
    mean of both frames') and the normal equations of the shift and scale. Returns J'J (3 x 3),
    J'r (3) and the sum of r^2."""
    na, nb = len(ax), len(bx)
    n = na + nb
    parts = np.zeros((MOTION_CHUNKS, 10))
    size = (n + MOTION_CHUNKS - 1) // MOTION_CHUNKS
    for c in numba.prange(MOTION_CHUNKS):
        s = np.zeros(10)
        for i in range(c * size, min((c + 1) * size, n)):
            if i < na:
                x, y = ax[i], ay[i]
                qx, qy = x + p0 + p2 * (x - cx), y + p1 + p2 * (y - cy)
                r = _held(b_img, qx, qy) - a_val[i]
                gx = 0.5 * (_held(b_gx, qx, qy) + a_px_gx[i])
                gy = 0.5 * (_held(b_gy, qx, qy) + a_px_gy[i])
                px, py = x - cx, y - cy
            else:
                j = i - na
                x, y = bx[j], by[j]
                sx, sy = x - (p0 + p2 * (x - cx)), y - (p1 + p2 * (y - cy))
                r = b_val[j] - _held(a_img, sx, sy)
                gx = 0.5 * (b_px_gx[j] + _held(a_gx, sx, sy))
                gy = 0.5 * (b_px_gy[j] + _held(a_gy, sx, sy))
                px, py = sx - cx, sy - cy
            j2 = (gx * px + gy * py) / scale
            s[0] += gx * gx
            s[1] += gx * gy
            s[2] += gx * j2
            s[3] += gy * gy
            s[4] += gy * j2
            s[5] += j2 * j2
            s[6] += gx * r
            s[7] += gy * r
            s[8] += j2 * r
            s[9] += r * r
        parts[c] = s
    tot = np.zeros(10)
    for c in range(MOTION_CHUNKS):
        tot += parts[c]
    jtj = np.array([[tot[0], tot[1], tot[2]], [tot[1], tot[3], tot[4]],
                    [tot[2], tot[4], tot[5]]])
    return jtj, tot[6:9].copy(), tot[9]


@numba.njit(parallel=True, cache=True)
def rise(p, f):
    """Per row of p (n, 2f): the mean of its last f samples less that of its first f, summed in
    the order `gray_measures` sums them, so the two agree exactly."""
    n = p.shape[0]
    out = np.empty(n, np.float32)
    for i in numba.prange(n):
        lo = 0.0
        hi = 0.0
        for k in range(f):
            lo += p[i, k]
            hi += p[i, f + k]
        out[i] = (hi - lo) / f
    return out


# ---- strips (`strips.py`) -----------------------------------------------------------------------

@numba.njit(cache=True, inline="always")
def band_pixel(px, py, nx, ny, i, r, half):
    """The pixel (column, row) at place i (0 .. 2 half) along a strip's normal line through
    (px, py), and r (-1, 0, 1) across it: stepping one pixel at a time along the line's major
    axis, the pixel nearest the line in that column (or row), and one either side."""
    if abs(nx) >= abs(ny):
        col = int(math.floor(px + 0.5)) + i - half
        y = py + (col - px) * ny / nx
        row = int(math.floor(y + 0.5)) + r
    else:
        row = int(math.floor(py + 0.5)) + i - half
        x = px + (row - py) * nx / ny
        col = int(math.floor(x + 0.5)) + r
    return col, row


@numba.njit(parallel=True, cache=True)
def band_sample(img, pos, nrm, half):
    """Strips from one image (height, width, 3): per strip (position, normal), its pixels'
    R, G, B as they are, (strips, 2 half + 1, 3 across, 3 colors); nan off the image."""
    h, w = img.shape[0], img.shape[1]
    m = pos.shape[0]
    s = 2 * half + 1
    out = np.full((m, s, 3, 3), np.nan, np.float32)
    for k in numba.prange(m):
        for i in range(s):
            for r in range(3):
                col, row = band_pixel(pos[k, 0], pos[k, 1], nrm[k, 0], nrm[k, 1], i, r - 1, half)
                if 0 <= col < w and 0 <= row < h:
                    for c in range(3):
                        out[k, i, r, c] = img[row, col, c]
    return out


@numba.njit(cache=True, inline="always")
def _phi(u):
    return 0.5 * (1.0 + math.erf(u * 0.7071067811865476))


@numba.njit(cache=True)
def _fit_edge(d, v, n, b, half):
    """A blurred step lo + (hi - lo) Phi((d - c) / s) fitted to n samples (d: distance along
    the normal, px; v: value) by damped Gauss-Newton, over |d - c| up to 4 s (at least 2.5 b,
    at most the strip). Returns (c, s, lo, hi, rms over the step, samples used); s is nan when it
    fails."""
    nan = np.nan
    # start: the step's levels a blur or three either side, its center at the strip's middle
    sl = 0.0
    nl = 0
    sr = 0.0
    nr = 0
    for j in range(n):
        if -3 * b <= d[j] <= -b:
            sl += v[j]
            nl += 1
        elif b <= d[j] <= 3 * b:
            sr += v[j]
            nr += 1
    if nl < 2 or nr < 2:
        return nan, nan, nan, nan, nan, 0
    lo, hi, c, s = sl / nl, sr / nr, 0.0, b
    if lo == hi:
        return nan, nan, nan, nan, nan, 0
    lam = 1e-3
    jtj = np.zeros((4, 4))
    jtr = np.zeros(4)
    used = 0

    def cost(lo, hi, c, s, reach):
        tot = 0.0
        cnt = 0
        for j in range(n):
            if abs(d[j] - c) <= reach:
                e = v[j] - (lo + (hi - lo) * _phi((d[j] - c) / s))
                tot += e * e
                cnt += 1
        return tot, cnt

    for _ in range(30):
        reach = min(max(4.0 * s, 2.5 * b), float(half))
        jtj[:] = 0.0
        jtr[:] = 0.0
        tot = 0.0
        used = 0
        for j in range(n):
            if abs(d[j] - c) > reach:
                continue
            u = (d[j] - c) / s
            p = _phi(u)
            g = math.exp(-0.5 * u * u) * 0.3989422804014327
            e = v[j] - (lo + (hi - lo) * p)
            jac = (1.0 - p, p, -(hi - lo) * g / s, -(hi - lo) * g * u / s)
            for a in range(4):
                jtr[a] += jac[a] * e
                for q in range(4):
                    jtj[a, q] += jac[a] * jac[q]
            tot += e * e
            used += 1
        if used < 8:
            return nan, nan, nan, nan, nan, used
        step_ok = False
        for _try in range(8):
            m = jtj.copy()
            for a in range(4):
                m[a, a] += lam * (jtj[a, a] + 1e-12)
            dp = np.linalg.solve(m, jtr)
            nlo, nhi, nc = lo + dp[0], hi + dp[1], c + dp[2]
            ns = max(s + dp[3], 0.05)
            new, cnt = cost(nlo, nhi, nc, ns, reach)
            if cnt >= 8 and new <= tot:
                lo, hi, c, s = nlo, nhi, nc, ns
                lam = max(lam * 0.3, 1e-7)
                step_ok = True
                break
            lam *= 10.0
        if not step_ok or (abs(dp[2]) < 1e-4 and abs(dp[3]) < 1e-4):
            break
        if abs(c) > half / 2 or s > half / 2:
            return nan, nan, nan, nan, nan, used
    reach = min(max(4.0 * s, 2.5 * b), float(half))
    tot, cnt = cost(lo, hi, c, s, reach)
    if cnt < 8 or lo == hi or abs(c) > half / 2 or s > half / 2:
        return nan, nan, nan, nan, nan, cnt
    return c, s, lo, hi, math.sqrt(tot / cnt) / abs(hi - lo), cnt


@numba.njit(parallel=True, cache=True)
def strip_fits(strips, pos, nrm, half, b, weights, spread_reach):
    """Per strip (strips, 2 half + 1, 3 across, 3 colors) at its position and normal (in the
    image the pixels came from): each color's fitted edge (`_fit_edge`: center, width, levels,
    rms) and gray's line spread variance: the second moment of gray's slope (gray by `weights`,
    the samples binned every half px out to `spread_reach`, the ends taken as flat) about its
    center, px^2."""
    m = strips.shape[0]
    s = strips.shape[1]
    out = np.full((m, 3, 5), np.nan)
    used = np.zeros((m, 3), np.int32)
    spread = np.full(m, np.nan)
    nb = int(2 * math.ceil(2 * spread_reach)) + 1
    for k in numba.prange(m):
        px, py, nx, ny = pos[k, 0], pos[k, 1], nrm[k, 0], nrm[k, 1]
        d = np.empty(s * 3)
        n = 0
        for i in range(s):
            for r in range(3):
                col, row = band_pixel(px, py, nx, ny, i, r - 1, half)
                d[n] = (col - px) * nx + (row - py) * ny
                n += 1
        for c in range(3):
            dd = np.empty(s * 3)
            vv = np.empty(s * 3)
            q = 0
            j = 0
            for i in range(s):
                for r in range(3):
                    val = strips[k, i, r, c]
                    if not math.isnan(val):
                        dd[q] = d[j]
                        vv[q] = val
                        q += 1
                    j += 1
            fc, fs, flo, fhi, frms, cnt = _fit_edge(dd, vv, q, b, half)
            out[k, c, 0], out[k, c, 1], out[k, c, 2], out[k, c, 3], out[k, c, 4] = (
                fc, fs, flo, fhi, frms)
            used[k, c] = cnt
        # gray's line spread, binned every half px
        tot = np.zeros(nb)
        cnt_b = np.zeros(nb)
        j = 0
        for i in range(s):
            for r in range(3):
                g = (weights[0] * strips[k, i, r, 0] + weights[1] * strips[k, i, r, 1]
                     + weights[2] * strips[k, i, r, 2])
                t = d[j]
                j += 1
                if math.isnan(g) or abs(t) > spread_reach:
                    continue
                bi = int(math.floor((t + spread_reach) * 2 + 0.5))
                if 0 <= bi < nb:
                    tot[bi] += g
                    cnt_b[bi] += 1
        good = 0
        for bi in range(nb):
            if cnt_b[bi] > 0:
                tot[bi] /= cnt_b[bi]
                good += 1
            else:
                tot[bi] = np.nan
        if good < nb // 2:
            continue
        # fill gaps from the neighbors, then the ends' levels and the slope's moments
        last = -1
        for bi in range(nb):
            if not math.isnan(tot[bi]):
                if last < 0:
                    for q in range(bi):
                        tot[q] = tot[bi]
                elif bi - last > 1:
                    for q in range(last + 1, bi):
                        tot[q] = tot[last] + (tot[bi] - tot[last]) * (q - last) / (bi - last)
                last = bi
        for q in range(last + 1, nb):
            tot[q] = tot[last]
        e = max(2, nb // 8)
        lo = 0.0
        hi = 0.0
        for q in range(e):
            lo += tot[q]
            hi += tot[nb - 1 - q]
        rise = (hi - lo) / e
        if rise == 0:
            continue
        w0 = 0.0
        w1 = 0.0
        w2 = 0.0
        for q in range(nb - 1):
            sl = (tot[q + 1] - tot[q]) / rise
            t = (q + 0.5) / 2 - spread_reach
            w0 += sl
            w1 += sl * t
            w2 += sl * t * t
        if w0 > 0:
            cen = w1 / w0
            spread[k] = w2 / w0 - cen * cen
    return out, used, spread


MIN_WIDTH2 = 0.01      # px^2: the floor under a width^2 in its weight, 1 / y^2


@numba.njit(parallel=True, cache=True)
def focus_fits(start, count, frame, y, reach, n_frames):
    """Per site and per column of y (each a width^2 per strip, nan where unmeasured): the
    parabola y = y0 + g (z - v)^2 through the site's strips (frames `frame`) within `reach`
    frames of its narrowest, each weighted 1 / y^2: a width^2 is known to a share of itself, and
    away from focus it grows faster than any parabola does (on a thin stroke, the fitted width
    balloons once the stroke blurs), so with equal weights those strips would pull the vertex
    down, below the narrowest measured or even below zero. Returns v, y0, g, the standard error
    of v, and a flag: 0 found, 1 too few strips, 2 narrowest at the series' end or v outside the
    strips used, 3 no minimum."""
    ns = len(start)
    nc = y.shape[1]
    v = np.full((ns, nc), np.nan)
    y0 = np.full((ns, nc), np.nan)
    gg = np.full((ns, nc), np.nan)
    ve = np.full((ns, nc), np.nan)
    flag = np.ones((ns, nc), np.int32)
    for i in numba.prange(ns):
        a, m = start[i], count[i]
        for c in range(nc):
            best = -1
            for j in range(a, a + m):
                if not math.isnan(y[j, c]) and (best < 0 or y[j, c] < y[best, c]):
                    best = j
            if best < 0:
                continue
            if m == 1 or n_frames == 1:
                v[i, c] = frame[best]
                y0[i, c] = y[best, c]
                gg[i, c] = 0.0
                ve[i, c] = 0.0
                flag[i, c] = 0
                continue
            kb = frame[best]
            if kb == 0 or kb == n_frames - 1:
                flag[i, c] = 2
                continue
            s0 = 0.0
            s1 = 0.0
            s2 = 0.0
            s3 = 0.0
            s4 = 0.0
            t0 = 0.0
            t1 = 0.0
            t2 = 0.0
            npts = 0
            left = 0
            right = 0
            tmin = 1e9
            tmax = -1e9
            for j in range(a, a + m):
                if math.isnan(y[j, c]):
                    continue
                t = float(frame[j] - kb)
                if abs(t) > reach:
                    continue
                wt = 1.0 / max(y[j, c], MIN_WIDTH2) ** 2
                s0 += wt
                s1 += wt * t
                s2 += wt * t * t
                s3 += wt * t * t * t
                s4 += wt * t * t * t * t
                t0 += wt * y[j, c]
                t1 += wt * t * y[j, c]
                t2 += wt * t * t * y[j, c]
                npts += 1
                left += t < 0
                right += t > 0
                tmin = min(tmin, t)
                tmax = max(tmax, t)
            if npts < 4 or left == 0 or right == 0:
                flag[i, c] = 1
                continue
            mat = np.array([[s0, s1, s2], [s1, s2, s3], [s2, s3, s4]])
            rhs = np.array([t0, t1, t2])
            p = np.linalg.solve(mat, rhs)
            if p[2] <= 0:
                flag[i, c] = 3
                continue
            tv = -p[1] / (2 * p[2])
            if tv < tmin or tv > tmax:
                flag[i, c] = 2
                continue
            ssr = 0.0
            for j in range(a, a + m):
                if math.isnan(y[j, c]):
                    continue
                t = float(frame[j] - kb)
                if abs(t) > reach:
                    continue
                e = y[j, c] - (p[0] + p[1] * t + p[2] * t * t)
                ssr += e * e / max(y[j, c], MIN_WIDTH2) ** 2
            cov = np.linalg.inv(mat) * (ssr / max(npts - 3, 1))
            gr = np.array([0.0, -1 / (2 * p[2]), p[1] / (2 * p[2] * p[2])])
            var = 0.0
            for q in range(3):
                for r in range(3):
                    var += gr[q] * cov[q, r] * gr[r]
            v[i, c] = kb + tv
            y0[i, c] = p[0] - p[1] * p[1] / (4 * p[2])
            gg[i, c] = p[2]
            ve[i, c] = math.sqrt(max(var, 0.0))
            flag[i, c] = 0
    return v, y0, gg, ve, flag


@numba.njit(parallel=True, cache=True)
def strip_profiles(strips, pos, nrm, half, fits, weights, scale, t0, dt, nt, flat):
    """Per strip: each color's part of gray's profile across the edge, on the grid t0 + k dt
    (k < nt, px of the full frame, `scale` of them to a strip's px): its samples at their
    distance from its own fitted center, scaled 0 to 1 between its own levels at the window's
    ends (the mean of its samples within `flat` px of each end; its fitted levels where it has
    too few there), times its share of gray's rise (`weights` times its rise, over the three's
    total), averaged in each bin; nan in a bin none of its samples falls in. (m, 3, nt). The
    colors are kept apart: a strip has about one sample of each color per bin, and adding them
    bin by bin would weigh a color by whether it happened to fall there. Sites fall at every
    fraction of a pixel from their edges, so the colors' parts pooled over many fill every bin,
    and added then they are gray's profile."""
    m = strips.shape[0]
    s = strips.shape[1]
    out = np.full((m, 3, nt), np.nan, np.float32)
    t1 = t0 + (nt - 1) * dt
    for k in numba.prange(m):
        px, py, nx, ny = pos[k, 0], pos[k, 1], nrm[k, 0], nrm[k, 1]
        dist = np.empty(s * 3)
        q = 0
        for i in range(s):
            for r in range(3):
                col, row = band_pixel(px, py, nx, ny, i, r - 1, half)
                dist[q] = (col - px) * nx + (row - py) * ny
                q += 1
        lo = np.zeros(3)
        hi = np.zeros(3)
        ok = np.zeros(3, np.bool_)
        for c in range(3):
            cen = fits[k, c, 0]
            if math.isnan(cen):
                continue
            sl = 0.0
            nl = 0
            sh = 0.0
            nh = 0
            q = 0
            for i in range(s):
                for r in range(3):
                    val = strips[k, i, r, c]
                    t = (dist[q] - cen) * scale
                    q += 1
                    if math.isnan(val):
                        continue
                    if t0 <= t <= t0 + flat:
                        sl += val
                        nl += 1
                    elif t1 - flat <= t <= t1:
                        sh += val
                        nh += 1
            if nl >= 2 and nh >= 2:
                lo[c], hi[c] = sl / nl, sh / nh
            else:
                lo[c], hi[c] = fits[k, c, 2], fits[k, c, 3]
            ok[c] = not (math.isnan(lo[c]) or math.isnan(hi[c]) or hi[c] == lo[c])
        rise = 0.0
        for c in range(3):
            if ok[c]:
                rise += weights[c] * abs(hi[c] - lo[c])
        if rise == 0:
            continue
        for c in range(3):
            if not ok[c]:
                continue
            share = weights[c] * abs(hi[c] - lo[c]) / rise
            cen = fits[k, c, 0]
            tot = np.zeros(nt)
            cnt = np.zeros(nt)
            q = 0
            for i in range(s):
                for r in range(3):
                    val = strips[k, i, r, c]
                    t = (dist[q] - cen) * scale
                    q += 1
                    if math.isnan(val):
                        continue
                    bi = int(math.floor((t - t0) / dt + 0.5))
                    if 0 <= bi < nt:
                        tot[bi] += (val - lo[c]) / (hi[c] - lo[c])
                        cnt[bi] += 1
            for bi in range(nt):
                if cnt[bi] > 0:
                    out[k, c, bi] = share * tot[bi] / cnt[bi]
    return out
