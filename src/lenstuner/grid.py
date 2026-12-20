"""The magnification, measured from a checkerboard of known square size.

A checkerboard's edges lie on two families of parallel lines, one square apart. In each series
the edges are sorted into the two families by their normal's direction (the board's angle: the
peak of the edges' angles, folded to a quarter turn, so the few strong lines stand out from
texture and dust pointing every way), each family's lines found as peaks in its points'
distance along the normal, and a parabola fitted to each line's points; neighboring lines'
spacing at the frame's center is one square. Distortion makes the squares bigger or smaller
away from the center, so the spacings, pooled over the series, are fitted as s0 (1 + 3 d r^2)
in their midpoint's distance r from the center (a share of the half-diagonal): s0 is the square
at the center, and d the distortion at the corner as it's usually given (a point at r is imaged
at r (1 + d r^2), so the scale across there is 1 + 3 d r^2). With few spacings, or all near the
same r, only s0. The magnification is s0 x the pixel pitch / the square size.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FAMILY_DEG = 3.0          # an edge belongs to a family within this many degrees of its direction
ANGLE_BIN_DEG = 0.5       # the board's angle: the peak of a histogram of the folded angles
BIN_PX = 4.0              # a family's lines: peaks of a histogram of distance along the normal,
LINE_PEAK = 8.0           # ... at least this many times its typical bin
MIN_POINTS = 300          # ... and with this many points
LINE_PX = 6.0             # a line's points: within this many px of its peak, then of its parabola
MIN_SEPARATION_PX = 40.0  # peaks closer than this are one line
MIN_DISTORTION_SPACINGS = 4   # the distortion is fitted from this many spacings or more,
MIN_DISTORTION_SPREAD = 0.1   # ... spread over this much of r^2; else the square alone
ROUNDS = 3


@dataclass
class Squares:
    """One series' neighboring lines: their spacing (px) and midpoint (a share of the
    half-diagonal from the center)."""

    spacing: np.ndarray
    middle: np.ndarray


@dataclass
class Scale:
    magnification: float      # at the center
    square_px: float          # the square at the center, px
    distortion: float | None  # at the corner, a share (+: pincushion, -: barrel); None: not fitted
    spacings: int             # how many neighboring lines it came from
    scatter_px: float         # their typical misfit


def board_angle(ang: np.ndarray) -> float:
    """The board's angle (radians, 0 to a quarter turn): the peak of the edge normals' angles
    folded to a quarter turn, refined as the mean within a degree of it."""
    a = np.degrees(ang) % 90.0
    bins = np.arange(0, 90 + ANGLE_BIN_DEG, ANGLE_BIN_DEG)
    hist = np.histogram(a, bins)[0].astype(float)
    smooth = hist + 0.5 * (np.roll(hist, 1) + np.roll(hist, -1))     # round: 0 and 90 meet
    peak = (int(np.argmax(smooth)) + 0.5) * ANGLE_BIN_DEG
    off = (a - peak + 45) % 90 - 45
    near = np.abs(off) < 1.0
    return float(np.radians(peak + (off[near].mean() if near.any() else 0.0)))


def squares(x, y, nx, ny, width: int, height: int) -> Squares:
    """The neighboring lines of a checkerboard's edge points (positions, unit normals)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ang = np.arctan2(ny, nx).astype(float)
    if len(x) < 2 * MIN_POINTS:
        return Squares(np.zeros(0), np.zeros(0))
    board = board_angle(ang)
    xc, yc = x - (width - 1) / 2, y - (height - 1) / 2
    half = np.hypot(width / 2, height / 2)
    sp, mid = [], []
    for fam in (0, 1):
        phi = board + fam * np.pi / 2
        sel = np.abs(np.angle(np.exp(2j * (ang - phi))) / 2) < np.radians(FAMILY_DEG)
        d = xc[sel] * np.cos(phi) + yc[sel] * np.sin(phi)
        u = -xc[sel] * np.sin(phi) + yc[sel] * np.cos(phi)
        lines = _lines(d, u)
        for a, b in zip(lines, lines[1:], strict=False):
            sp.append(b - a)
            mid.append(0.5 * (a + b) / half)
    return Squares(np.array(sp), np.array(mid))


def _lines(d, u) -> list[float]:
    """Each line's distance along the normal at the center (u = 0), in order: the peaks of a
    histogram of the points' distance (texture and dust between the lines make a low floor),
    and a parabola fitted (in u: distortion bends a line) to the points near each, then near the
    parabola, dropping points off it."""
    if len(d) < MIN_POINTS:
        return []
    edges_ = np.arange(d.min() - BIN_PX, d.max() + 2 * BIN_PX, BIN_PX)
    hist = np.histogram(d, edges_)[0].astype(float)
    floor = max(float(np.median(hist)), 1.0)            # texture between lines, or nothing
    is_peak = (hist >= LINE_PEAK * floor) & (hist >= MIN_POINTS / 4) \
        & (hist >= np.roll(hist, 1)) & (hist > np.roll(hist, -1))
    centers = 0.5 * (edges_[:-1] + edges_[1:])
    peaks: list[float] = []
    for c in centers[is_peak][np.argsort(-hist[is_peak])]:       # strongest first
        if all(abs(c - q) >= MIN_SEPARATION_PX for q in peaks):
            peaks.append(float(c))
    out = []
    for c in peaks:
        near = np.abs(d - c) < LINE_PX * 2
        if near.sum() < MIN_POINTS:
            continue
        q = u / 1000.0
        a = np.c_[np.ones(len(d)), q, q * q]
        coef = np.array([c, 0.0, 0.0])
        for _ in range(ROUNDS + 1):
            keep = near & (np.abs(d - a @ coef) < LINE_PX)
            if keep.sum() < MIN_POINTS:
                break
            coef = np.linalg.lstsq(a[keep], d[keep], rcond=None)[0]
            near = keep
        else:
            out.append(float(coef[0]))
    merged: list[float] = []            # two peaks whose fits settled on one line: one line
    for c in sorted(out):
        if not merged or c - merged[-1] >= MIN_SEPARATION_PX:
            merged.append(c)
    return merged


def scale(found: list[Squares], pixel_um: float, square_mm: float) -> Scale | None:
    """The magnification at the center and the distortion, from every series' lines (the
    distortion only from enough spacings across the field). None without any."""
    sp = np.concatenate([s.spacing for s in found]) if found else np.zeros(0)
    mid = np.concatenate([s.middle for s in found]) if found else np.zeros(0)
    if len(sp) == 0:
        return None
    # a missing line makes two squares, one line found twice a sliver: neither is a square
    keep = (sp < 1.5 * np.median(sp)) & (sp > 0.5 * np.median(sp))
    sp, mid = sp[keep], mid[keep]
    if len(sp) == 0:
        return None
    if len(sp) >= MIN_DISTORTION_SPACINGS and np.ptp(mid ** 2) >= MIN_DISTORTION_SPREAD:
        a = np.c_[np.ones(len(sp)), mid ** 2]
    else:                                   # too few, or all alike: the square alone
        a = np.ones((len(sp), 1))
    coef = np.linalg.lstsq(a, sp, rcond=None)[0]
    for _ in range(ROUNDS):
        r = sp - a @ coef
        ok = np.abs(r) <= max(3 * 1.4826 * float(np.median(np.abs(r))), 0.5)
        if ok.sum() < a.shape[1] + 1:
            break
        coef = np.linalg.lstsq(a[ok], sp[ok], rcond=None)[0]
    s0 = float(coef[0])
    distortion = float(coef[1]) / s0 / 3 if len(coef) > 1 else None
    scatter = 1.4826 * float(np.median(np.abs(sp - a @ coef)))
    return Scale(s0 * pixel_um / (1000 * square_mm), s0, distortion, int(len(sp)), scatter)
