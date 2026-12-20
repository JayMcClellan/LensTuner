"""Frame-to-frame alignment of a focus series.

A frame's motion against a reference is a shift and a scale about the frame's center c: a point
at x in the reference is at x + u(x) in the frame, u(x) = t + a (x - c), with parameters
(tx, ty, a, b): a shift in px and a scale change; b, a rotation, is kept in the motion's form
but always 0 (nothing in a focus series turns the image, short of a twisted stage, and fitting
one only adds noise). A motion stage drifts a little between frames; a stage moved by hand can
jump; and a lens that isn't telecentric changes its magnification with focus, which is a scale.
That scale is in proportion to the defocus, so it is taken as a straight line across the frames
(`scale_slope`), from the comparisons near the reference frame: further out a steep target's
sharp band sweeps across the frame as focus steps, which the comparisons read as a scale, many
times the lens's own, adding up frame after frame. Only comparisons whose frames pin the scale
down count (`scale_info`, `pinned`): about a lone corner a scale leaves both its edges where
they were, so the fit is free to explain the corner blurring with one, a percent a frame, and a
shift to match. With none, the scale doesn't change. Every comparison is then put on the line,
its shift moved to the best one at that scale (`on_scale_line`): nothing physical changes the
scale abruptly.

Each frame is compared with the frames LINKS before it (`motion`), as far as LINK_DOF of a depth
of field (`gaps`: frames further apart in focus look too different to match reliably): on gray,
band-passed and halved, by Lucas-Kanade (Gauss-Newton on the difference) at the strongest
gradient pixels, from a start found by phase correlation at an eighth of the size (for a jump).
The band-pass keeps what defocus moves least. A comparison that moves the frame more than
MAX_MOVE of its width (or scales it by more than that), or leaves more than
MAX_RESIDUAL of it unexplained, is a false match (a grid can match itself a square away) and is
left out (`plausible`), as focus stacking software limits its adjustment. The path (`path`) is
the motion of every frame that best agrees with the comparisons, robustly: one that disagrees
with the others is weighed down, so one poor comparison doesn't carry on to the frames after
it. A frame no comparison reaches takes the motion of the nearest that one does
(`strips._path`).
"""

from __future__ import annotations

import cv2
import numpy as np

from lenstuner import kernels

LINKS = (1, 2, 4)          # each frame is compared with the frames this many before it
SHRINK = 2                 # compared at this fraction of full size
BAND = (3.0, 9.0)          # band-pass sigmas, px of the halved image: coarse, where reading
#                            between pixels (bilinear) and the gradient (a central difference)
#                            are nearly exact; finer detail biases the motion by a few hundredths
POINTS = 400_000           # at most this many of the strongest gradient pixels
POINT_SHARE = 0.05         # ... or this share of the image, whichever is fewer
MARGIN = 16                # px of the halved image left out at its borders
SAMPLE_STEP = 97           # the strongest points: a threshold from every this-many'th value,
STRONGEST_MARGIN = 1.5     # ... set to keep this many times as many as wanted
ITERATIONS = 8
COARSE = 8                 # the start: phase correlation at this fraction of full size
MIN_RESPONSE = 0.05        # ... trusted when its peak is at least this strong
LINK_DOF = 1.0             # frames compared only this many depths of field apart, or less
MAX_MOVE = 0.03            # a comparison moving a frame more than this share of its width (or
#                            scaling it by more) is a false match
MAX_RESIDUAL = 0.6         # ... and so is one leaving more than this of the frame unexplained
#                            (true matches leave under 0.45, even 1 DOF apart)
MIN_SCALE_INDEPENDENT = 0.1    # a comparison pins the scale down where this much of what it says
#                            about the scale is beyond what a shift says (`scale_info`): a full
#                            target 0.15 to 0.5, a lone corner under 0.05
SCALE_DOF = 2.0            # the scale's slope from comparisons this many depths of field of the
SCALE_FRAMES = 2           # ... reference frame, or this many frames, whichever is more
PATH_ROUNDS = 6            # the robust path: reweighing rounds,
PATH_K = 2.5               # ... a comparison further off the path than this many of the typical
#                            misfits is weighed down,
PATH_FLOOR_PX = 0.05       # ... where the typical misfit is at least this


def bands(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What `Prepared` compares a frame on: its gray halved and band-passed, and an eighth-size
    band-pass for phase correlation."""
    h, w = gray.shape
    half = cv2.resize(gray.astype(np.float32), (w // SHRINK, h // SHRINK),
                      interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(half, (0, 0), BAND[0]) - cv2.GaussianBlur(half, (0, 0), BAND[1])
    small = cv2.resize(half, (w // COARSE, h // COARSE), interpolation=cv2.INTER_AREA)
    small = (cv2.GaussianBlur(small, (0, 0), 1.0)
             - cv2.GaussianBlur(small, (0, 0), 4.0)).astype(np.float32)
    return img, small


class Prepared:
    """A frame ready for comparing: its bands (`bands`), the halved band-pass's gradients and its
    strongest points. `size`: the frame's (width, height)."""

    def __init__(self, band: tuple[np.ndarray, np.ndarray], size: tuple[int, int]):
        w, h = size
        self.img = np.asarray(band[0], np.float32)
        self.small = np.asarray(band[1], np.float32)
        self.gx = cv2.Sobel(self.img, cv2.CV_32F, 1, 0, ksize=3) / 8
        self.gy = cv2.Sobel(self.img, cv2.CV_32F, 0, 1, ksize=3) / 8
        self.size = (w, h)
        # the strongest gradient pixels, away from the borders
        mag = np.hypot(self.gx, self.gy)
        mag[:MARGIN] = mag[-MARGIN:] = 0
        mag[:, :MARGIN] = mag[:, -MARGIN:] = 0
        flat = _strongest(mag.ravel(), int(min(POINTS, POINT_SHARE * mag.size)))
        flat = flat[mag.ravel()[flat] > 0]
        self.py, self.px = np.divmod(flat, mag.shape[1])


def _strongest(values: np.ndarray, k: int) -> np.ndarray:
    """The indices of the k largest values, in order of index. Partitioned among the values over
    a threshold a little below the k-th largest (from a sample), not all of them: numpy's
    partition of a whole frame's gradient took over a second (its slow path, on an image's
    structure), of a few hundred thousand, milliseconds."""
    if k >= values.size:
        return np.arange(values.size)
    sample = values[::SAMPLE_STEP]
    share = min(1.0, STRONGEST_MARGIN * k / values.size)
    cand = np.flatnonzero(values >= np.quantile(sample, 1 - share)) if share < 1 else None
    if cand is None or len(cand) < k:
        cand = np.arange(values.size)
    return np.sort(cand[np.argpartition(values[cand], -k)[-k:]])


def _window(shape):
    return cv2.createHanningWindow((shape[1], shape[0]), cv2.CV_32F)


def scale_info(jtj: np.ndarray, unit: float) -> tuple[float, np.ndarray]:
    """From a shift-and-scale fit's normal equations `jtj` (3 x 3: the shifts in px, the scale as
    px at `unit` px from the center): how much of what the frames say about the scale is their
    own, beyond what a shift could say as well (0 to 1: under MIN_SCALE_INDEPENDENT the scale is
    not pinned down: about a lone corner, a scale leaves both its edges where they were, and the
    fit uses it to explain the corner blurring instead); and how the best shift moves with the
    scale (px per unit of scale: at scale s instead of the fitted s0, the shift is
    t0 + (s - s0) * that)."""
    tt, ts = jtj[:2, :2], jtj[:2, 2]
    inv_tt = np.linalg.pinv(tt)
    own = float(jtj[2, 2] - ts @ inv_tt @ ts)
    independent = max(own, 0.0) / jtj[2, 2] if jtj[2, 2] > 0 else 0.0
    return independent, -(inv_tt @ ts) * unit


def motion(a: Prepared, b: Prepared) -> tuple[np.ndarray, float]:
    """b's motion against a: (tx, ty, scale, 0, how independent the scale is, shift per unit of
    scale x, y) in full-size px about the center (a point at x in a is at x + u(x) in b; the last
    three from `scale_info`), and the fit's residual over a's (0 to 1: how much of a is left
    unexplained)."""
    (dx, dy), resp = cv2.phaseCorrelate(a.small, b.small, _window(a.small.shape))
    t0 = np.array([dx, dy]) * COARSE / SHRINK if resp >= MIN_RESPONSE else np.zeros(2)
    h, w = a.img.shape
    cx, cy = (w - 1) / 2, (h - 1) / 2
    ax, ay = a.px.astype(np.float32), a.py.astype(np.float32)
    bx, by = b.px.astype(np.float32), b.py.astype(np.float32)
    a_val, b_val = a.img[a.py, a.px], b.img[b.py, b.px]
    a_gx, a_gy = a.gx[a.py, a.px], a.gy[a.py, a.px]
    b_gx, b_gy = b.gx[b.py, b.px], b.gy[b.py, b.px]
    p = np.array([t0[0], t0[1], 0.0, 0.0])
    scale = max(cx, cy)                    # a and b in units of px at the frame's edge
    f64 = [np.ascontiguousarray(v, np.float64) for v in
           (ax, ay, a_val, a_gx, a_gy, bx, by, b_val, b_gx, b_gy)]
    rr = 0.0
    jtj = np.eye(3)
    for _ in range(ITERATIONS):
        # The strongest pixels of both frames, each read at its own pixels and in the other
        # frame where the motion takes it: the points stay on their edges however far the
        # frames moved (one frame's points read half the motion each way would sit to one side
        # of their edges after a jump, where a change of focus between the frames reads as
        # motion); and interpolating b at a's points and a at b's smooths both alike, so it
        # doesn't pull the fit either way. The shift and scale's normal equations, in one pass
        # (`kernels.motion_sums`).
        jtj, jtr, rr = kernels.motion_sums(a.img, a.gx, a.gy, b.img, b.gx, b.gy, *f64[:5],
                                           *f64[5:], p[0], p[1], p[2], cx, cy, scale)
        step = np.linalg.solve(jtj + 1e-9 * np.eye(3), -jtr)
        step[2] /= scale
        p[:3] += step
        if np.all(np.abs(step[:2]) < 1e-4) and abs(step[2]) * scale < 1e-4:
            break
    ref = np.concatenate([a_val, b_val]).astype(np.float64)
    resid = float(np.sqrt(rr / len(ref) / max(np.mean(ref * ref), 1e-30)))
    independent, couple = scale_info(jtj, scale)
    return (np.array([p[0] * SHRINK, p[1] * SHRINK, p[2], p[3], independent, *(couple * SHRINK)]),
            resid)


def gaps(dof_frames: float) -> tuple[int, ...]:
    """The LINKS used for a series with `dof_frames` frames per depth of field: those at most
    LINK_DOF of a depth of field apart (always the next frame)."""
    return tuple(d for d in LINKS if d == 1 or d <= LINK_DOF * dof_frames)


def pinned(m: np.ndarray) -> bool:
    """Whether a comparison's scale is pinned down by the frames (`scale_info`); one without that
    measure (four numbers) is taken to be."""
    return len(m) < 7 or m[4] >= MIN_SCALE_INDEPENDENT


def plausible(m: np.ndarray, residual: float, width: int) -> bool:
    """Whether a comparison's motion `m` (`motion`) can be a true match: it moves the frame no
    more than MAX_MOVE of its width, scales it by no more than MAX_MOVE (where the frames pin the
    scale down: otherwise it is set later, `on_scale_line`), and leaves no more than
    MAX_RESIDUAL of it unexplained."""
    return bool(np.hypot(m[0], m[1]) <= MAX_MOVE * width
                and (abs(m[2]) <= MAX_MOVE or not pinned(m)) and residual <= MAX_RESIDUAL)


def on_scale_line(links: list[tuple[int, int, np.ndarray]], ref: int, reach: float,
                  width: int, free: bool = False
                  ) -> tuple[list[tuple[int, int, np.ndarray]], float]:
    """The comparisons (i, j, motion of j against i, `motion`) with their scale on the series'
    straight line (`scale_slope`, from the comparisons that pin the scale down, `pinned`; none
    do: no scale change, as for a series of crosses), each shift moved to the best one at that
    scale (`scale_info`), and the rotation 0: (tx, ty, scale, 0) each, those still moving the
    frame no more than MAX_MOVE of its width; and the slope. Nothing physical changes the scale
    abruptly, so a scale the frames don't pin down only drags the shift along with it (a lone
    corner's frames read a scale of a percent per frame, its blur growing, and a shift to
    match). With `free` (focus steps of unknown, uneven size: a lens's focus ring), a comparison
    that pins the scale keeps its own, since the scale is no straight line over such frames."""
    slope = scale_slope([c for c in links if pinned(c[2])], ref, reach)
    out = []
    for i, j, m in links:
        s = m[2] if free and pinned(m) else slope * (j - i)
        t = np.asarray(m[:2], float) + (np.asarray(m[5:7]) * (s - m[2]) if len(m) >= 7 else 0.0)
        if np.hypot(*t) <= MAX_MOVE * width:
            out.append((i, j, np.array([t[0], t[1], s, 0.0])))
    return out, slope


def path(n: int, links: list[tuple[int, int, np.ndarray]], ref: int,
         edge: float = 1.0) -> np.ndarray:
    """Each frame's motion against frame `ref`, (n, 4): the path that best agrees with the
    comparisons (i, j, motion of j against i), robustly. Small motions add, so u_j - u_i =
    motion. Least squares, reweighed PATH_ROUNDS times: a comparison further off the path than
    PATH_K typical misfits (px, the scale as far at `edge`, px from the center) is
    weighed down in proportion, so a false match that slipped through moves the path little. A
    frame no comparison reaches stays with the reference (`strips._path` sets such frames)."""
    if n == 1:
        return np.zeros((1, 4))
    rows = np.zeros((len(links) + 1, n))
    rhs = np.zeros((len(links) + 1, 4))
    for r, (i, j, m) in enumerate(links):
        rows[r, i], rows[r, j] = -1.0, 1.0
        rhs[r] = m
    rows[-1, ref] = 1.0                  # the reference doesn't move
    unit = np.array([1.0, 1.0, edge, edge])
    w = np.ones(len(rows))
    sol = np.zeros((n, 4))
    for _ in range(PATH_ROUNDS):
        sol, *_ = np.linalg.lstsq(rows * w[:, None], rhs * w[:, None], rcond=None)
        if len(links) < 2:
            break
        miss = np.linalg.norm((rows @ sol - rhs) * unit, axis=1)[:-1]
        typical = max(1.4826 * float(np.median(miss)), PATH_FLOOR_PX)
        w[:-1] = np.minimum(1.0, PATH_K * typical / np.maximum(miss, 1e-12))
    return sol - sol[ref]


def scale_slope(links: list[tuple[int, int, np.ndarray]], ref: int, reach: float) -> float:
    """The scale change per frame: the median of the comparisons' (scale over frames apart)
    where both frames are within `reach` frames of the reference, where most of the target is
    sharp and the match is best. 0 without such comparisons: further out, defocus reads as a
    scale many times the lens's own (up to a percent a frame), so those don't stand in."""
    near = [m[2] / (j - i) for i, j, m in links if abs(i - ref) <= reach and abs(j - ref) <= reach]
    return float(np.median(near)) if near else 0.0


def linear_scale(motion: np.ndarray, slope: float, ref: int) -> np.ndarray:
    """The motion with its scale on a straight line through the reference (`slope` per frame)
    and no rotation; the shifts as they are."""
    out = motion.copy()
    out[:, 2] = slope * (np.arange(len(motion)) - ref)
    out[:, 3] = 0.0
    return out


def reach(m: np.ndarray, width: int, height: int) -> float:
    """How far a motion moves any point of the frame (the most at its corners), px."""
    cx, cy = (width - 1) / 2, (height - 1) / 2
    tx, ty, a, b = m
    corners = np.array([[-cx, -cy], [cx, -cy], [-cx, cy], [cx, cy]])
    ux = tx + a * corners[:, 0] - b * corners[:, 1]
    uy = ty + a * corners[:, 1] + b * corners[:, 0]
    return float(np.hypot(ux, uy).max())
