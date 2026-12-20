"""Field curvature, axial color and astigmatism, from the per-color focus of focus series.

For each series, `series.py` gives at samples along the target's edges the frame (to a fraction
of a frame) where each color channel is sharpest, and the direction of the edge there. With the
focus step, frames become um at the subject, and the series are pooled:

- Green, by the direction of the edge, is the astigmatism: edges running around the center
  come to focus at the tangential focus T, edges pointing at it at the sagittal one S. As in the
  blur model, a sample whose edge normal makes an angle with the radius has cos^2 of one and
  sin^2 of the other. Each is b rho^2 + c rho^4, zero at the center, on top of a tilt plane per
  series. The plane takes up the target's tilt, and the lag of a rolling shutter while the
  focus moves, which is a tilt too.
- The field curvature is the mean of the two, (T + S) / 2: the focus that is best for edges of
  every direction, whatever mix of directions the target has. Without edge directions it is
  green's focus over all the edges.
- Red minus green and blue minus green, at the same sample, are the axial color: a + b rho^2 +
  c rho^4 each. Tilt, focus speed and the target's own shape are the same in all three channels,
  so they cancel exactly.

Heights are the change in working distance (lens to subject) for best focus, in um at the subject:
negative is the subject closer to the lens. The focus step's sign says which way the frames run:
+ when camera and target move apart from one frame to the next, - when they move closer. A sample
is used where its focus is measured reliably in all three colors: `kernels.focus_fits` found it
(strips on both sides of it, narrowest in neither end frame) and its standard error is at most
MAX_FOCUS_ERROR_DOF of a depth of field. Where in the series it lands doesn't matter: a rule by
place would leave out the corners of a tilted target, more of one kind of edge than the other
where astigmatism splits them, and on a short series nearly everything.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lenstuner import blur

WAVELENGTH_UM = 0.55
MAX_FOCUS_ERROR_DOF = 0.25  # a sample's focus known to this share of a depth of field in each
#                            color, or it is left out
MIN_SAMPLES = 500          # pooled samples needed for a fit
RING_MIN = 50              # samples needed for a ring's dot
RINGS = 8
RHO_QUANTILE = 0.98        # the curves stop where the samples do
CLEAR_DIRECTION = 0.75     # astigmatism: cos^2 (or sin^2) of the edge normal to the radius at
#                            least this, so the edge is clearly one kind or the other; the fit
#                            needs RING_MIN of each kind, and a ring's dot RING_KIND
RING_KIND = 10
MAX_ERROR_DOF = 0.05       # astigmatism dots: a ring's T - S known to this share of a depth of
#                            field
OFF_SURFACE_DOF = 1.0      # a sample focused further than this from its series' smooth focus
#                            for an edge of its direction is something at another height (dust,
#                            debris): left out


def depth_of_field_um(na: float, wavelength_um: float = WAVELENGTH_UM) -> float:
    """lambda / NA^2 at the subject."""
    return wavelength_um / (na * na)


@dataclass
class FieldCurvature:
    rho: np.ndarray                    # from 0 to the outermost samples, share of the half-diagonal
    curves: np.ndarray                 # 3 x len(rho), R G B, um at the subject
    rings: list[tuple[float, float, float, float]]   # rho, R, G, B (um): medians per ring
    dof_um: float
    series: int
    samples: int
    notes: list[str] = field(default_factory=list)
    astigmatism: np.ndarray | None = None              # 2 x len(rho): tangential, sagittal (um)
    astig_rings: list[tuple[float, float, float]] = field(default_factory=list)   # rho, T, S
    step_um: float | None = None       # the focus step between frames, at the subject

    @property
    def color(self) -> tuple[float, float]:
        """Red and blue focus at the center, um from green's."""
        return (float(self.curves[0, 0] - self.curves[1, 0]),
                float(self.curves[2, 0] - self.curves[1, 0]))


def to_profile(fc: FieldCurvature, half_diagonal_mm: float) -> dict:
    """The profile's focus section: radii in mm on the sensor, depths in um at the subject."""
    def r(rho):
        return round(float(rho) * half_diagonal_mm, 5)

    def um(v):
        return [round(float(x), 4) for x in v]

    d = {"depth_of_field_um": fc.dof_um, "series": fc.series, "samples": fc.samples,
         **({"step_um": round(fc.step_um, 4)} if fc.step_um else {}),
         "radius_mm": [r(x) for x in fc.rho],
         "red_um": um(fc.curves[0]), "green_um": um(fc.curves[1]), "blue_um": um(fc.curves[2]),
         "rings": [[r(q[0]), *um(q[1:])] for q in fc.rings]}
    if fc.astigmatism is not None:
        d.update(tangential_um=um(fc.astigmatism[0]), sagittal_um=um(fc.astigmatism[1]),
                 astigmatism_rings=[[r(q[0]), *um(q[1:])] for q in fc.astig_rings])
    return d


def fit(sets, width: int, height: int, na: float, notes: list[str] | None = None,
        wavelength_um: float = WAVELENGTH_UM) -> FieldCurvature | None:
    """The fit described above, from one dict per series: "x", "y" (px), "z" (3 x n, frames),
    "frames", "step_um" (+ when camera and target move apart from one frame to the next, -
    when they move closer: the heights take its sign), and optionally "z_err" (3 x n, frames:
    each focus's standard error; without it every sample is taken as reliable) and "nx", "ny"
    (the edge normal) in every one for the astigmatism."""
    notes = [] if notes is None else notes
    half = np.hypot((width - 1) / 2, (height - 1) / 2)
    with_dirs = all("nx" in d and "ny" in d for d in sets)
    dof = depth_of_field_um(na, wavelength_um)
    planes, zg, dr, db, rhos, us, vs, turns = [], [], [], [], [], [], [], []
    for k, d in enumerate(sets):
        z = np.asarray(d["z"], float)
        keep = np.ones(z.shape[1], bool)
        if "z_err" in d:
            err = np.asarray(d["z_err"], float) * abs(float(d["step_um"]))
            keep &= np.all(err <= MAX_FOCUS_ERROR_DOF * dof, axis=0)
        keep &= _on_surface(np.asarray(d["x"], float), np.asarray(d["y"], float),
                            z[1] * float(d["step_um"]), width, height, dof,
                            *((d["nx"], d["ny"]) if with_dirs else ()))
        u = (np.asarray(d["x"], float)[keep] - (width - 1) / 2) / half
        v = (np.asarray(d["y"], float)[keep] - (height - 1) / 2) / half
        zz = z[:, keep] * float(d["step_um"])
        plane = np.zeros((u.size, 3 * len(sets)))
        plane[:, 3 * k:3 * k + 3] = np.c_[np.ones_like(u), u, v]
        planes.append(plane)
        zg.append(zz[1])
        dr.append(zz[0] - zz[1])
        db.append(zz[2] - zz[1])
        rho = np.hypot(u, v)
        rhos.append(rho)
        us.append(u)
        vs.append(v)
        if with_dirs:
            turns.append(np.column_stack(turn(u, v, np.asarray(d["nx"], float)[keep],
                                              np.asarray(d["ny"], float)[keep])))
    plane, zg = np.vstack(planes), np.concatenate(zg)
    if len(zg) < MIN_SAMPLES:
        notes.append(f"only {len(zg)} samples with a clear focus in all three colors; "
                     "the field curvature needs more")
        return None
    rho = np.concatenate(rhos)
    r2 = rho * rho
    dr, db = np.concatenate(dr), np.concatenate(db)
    radial = np.c_[np.ones_like(r2), r2, r2 * r2]
    qr, _ = blur._robust_lstsq(radial, dr)
    qb, _ = blur._robust_lstsq(radial, db)
    rho_max = float(np.quantile(rho, RHO_QUANTILE))
    grid = np.linspace(0, rho_max, 120)
    g2 = grid * grid
    edges = np.linspace(0, rho_max, RINGS + 1)
    ring = np.digitize(rho, edges) - 1

    astig, astig_rings = None, []
    if with_dirs:
        astig, astig_rings, green, ring_green = _astigmatism(
            plane, zg, np.concatenate(us), np.concatenate(vs), np.vstack(turns), ring, grid, dof)
    if astig is not None:
        g = astig.mean(0)                           # field curvature: (T + S) / 2
    else:
        p, _ = blur._robust_lstsq(np.c_[plane, r2, r2 * r2], zg)
        green = zg - plane @ p[:-2]                 # less each series' plane
        g = p[-2] * g2 + p[-1] * g2 * g2
        ring_green = {}
    curves = np.stack([g + qr[0] + qr[1] * g2 + qr[2] * g2 * g2, g,
                       g + qb[0] + qb[1] * g2 + qb[2] * g2 * g2])
    rings = []
    for i in range(RINGS):
        m = ring == i
        if m.sum() >= RING_MIN:
            gm = ring_green.get(i, float(np.median(green[m])))
            rings.append((float(rho[m].mean()), gm + float(np.median(dr[m])), gm,
                          gm + float(np.median(db[m]))))

    step = float(np.median([abs(float(d["step_um"])) for d in sets]))
    return FieldCurvature(grid, curves, rings, dof, len(sets), len(zg), notes, astig, astig_rings,
                          step)


def turn(u, v, nx, ny) -> tuple[np.ndarray, np.ndarray]:
    """cos 2a and sin 2a, with a the angle of the edge normal (nx, ny) to the radius at (u, v):
    cos 2a is 1 for an edge running around the center (tangential), -1 for one pointing at it
    (sagittal)."""
    rho = np.maximum(np.hypot(u, v), 1e-9)
    along = (nx * u + ny * v) / rho                 # cos and sin of the angle
    across = (nx * v - ny * u) / rho                # of the normal to the radius
    return along * along - across * across, 2 * along * across


def smooth_focus(x, y, z, width, height, nx=None, ny=None) -> tuple[np.ndarray, np.ndarray]:
    """A series' smooth focus at each sample, fitted robustly to all of them: a plane (the tilt)
    plus field curvature (rho^2, rho^4) and, with the edge normals (nx, ny), the focus for an edge
    of each one's direction: astigmatism, cos 2a (b rho^2 + c rho^4), and the same in sin 2a
    (`_astigmatism`). So an edge is judged against where edges facing its way come to focus,
    which strong astigmatism puts depths of field from edges facing the other way. Returns the
    smooth focus and the part of it from the edges' directions (zero without the normals)."""
    half = np.hypot((width - 1) / 2, (height - 1) / 2)
    u, v = (x - (width - 1) / 2) / half, (y - (height - 1) / 2) / half
    r2 = u * u + v * v
    a = np.c_[np.ones_like(u), u, v, r2, r2 * r2]
    surface = a.shape[1]
    if nx is not None:
        c, s = turn(u, v, np.asarray(nx, float), np.asarray(ny, float))
        a = np.c_[a, c * r2, c * r2 * r2, s * r2, s * r2 * r2]
    q, _ = blur._robust_lstsq(a, z)
    return a @ q, a[:, surface:] @ q[surface:]


def _on_surface(x, y, z, width, height, dof, nx=None, ny=None):
    """Which of a series' samples are focused within OFF_SURFACE_DOF of its smooth focus for an
    edge of their direction (`smooth_focus`). Dust or debris on a target sits at another height
    and comes into focus frames away from the surface around it, where it would pass for a real
    edge of the lens. Astigmatism can put an edge's focus depths of field from the focus between
    the two kinds of edge, so without the edge normals strong astigmatism would be taken for
    dust."""
    if len(z) < 20:
        return np.ones(len(z), bool)
    return np.abs(z - smooth_focus(x, y, z, width, height, nx, ny)[0]) <= OFF_SURFACE_DOF * dof


def _grows(curve: np.ndarray) -> bool:
    """Whether a curve over the field (from the center out) keeps its sign and never falls in
    size."""
    size = np.abs(curve)
    slack = 1e-6 * max(float(size.max()), 1e-12)
    return bool(np.all(np.diff(size) >= -slack) and np.all(curve * curve[-1] >= -slack))


def _astigmatism(plane, zg, u, v, turn, ring, grid, dof):
    """Green focus as M + (A / 2) cos 2a, with a the angle of the edge normal to the radius,
    M = (T + S) / 2 and A = T - S, each b rho^2 + c rho^4 (zero at the center): an edge at a to
    the radius comes to focus at cos^2 a T + sin^2 a S. One robust fit over every edge, with no
    rings and no pairs, so the curve is smooth by construction and every edge counts, by how
    much its direction tells the two apart. Taken up alongside, and not reported:
    - a plane per series (the target's tilt, a rolling shutter's lag);
    - focus that varies around the field the same way in every series, which no tilt plane
      takes up: (u, v) rho^2, (u^2 - v^2, 2uv) and those times rho^2;
    - sin 2a (b rho^2 + c rho^4): astigmatism whose axes aren't along and across the radius,
      which a centered lens doesn't have.
    A saddle (u^2 - v^2) and the field curvature can't be told apart where a frame wider than
    tall has its outer field only at the sides, so M comes from the same fit without the
    saddle's two terms; A, which goes with cos 2a, can tell them apart and gets all of them.
    `turn`: cos 2a and sin 2a per sample. Returns T and S on `grid` (None with fewer than
    RING_MIN edges clearly of either kind), the rings' (rho, T, S) where they can be measured
    reliably, every sample's green less what was taken up, and per such ring (T + S) / 2.

    The dots check the curve, and don't make it: per ring, a robust fit of M + (A / 2) cos 2a
    to what the curve's fit leaves of green. A ring is kept with at least RING_KIND edges of
    each kind and its T - S known to MAX_ERROR_DOF of a depth of field; the others get no dot,
    so the graph shows astigmatism where it can be measured."""
    c, s_ = turn[:, 0], turn[:, 1]
    tang, sag = c >= 2 * CLEAR_DIRECTION - 1, c <= 1 - 2 * CLEAR_DIRECTION
    if tang.sum() < RING_MIN or sag.sum() < RING_MIN:
        return None, [], None, {}
    r2 = u * u + v * v
    q1, q2 = u * u - v * v, 2 * u * v
    aside = np.c_[plane, u * r2, v * r2, q2, q2 * r2, s_ * r2, s_ * r2 * r2]
    saddle = np.c_[q1, q1 * r2]
    g2 = grid * grid
    for quartic in (True, False):
        model = np.c_[r2, r2 * r2, c * r2, c * r2 * r2] if quartic else \
            np.c_[r2, r2 * r2, c * r2]
        fits = []
        for extra in (saddle, saddle[:, :0]):          # for A, then for M
            a = np.c_[aside, extra]
            p, _ = blur._robust_lstsq(np.c_[a, model], zg)
            fits.append((p, zg - a @ p[:a.shape[1]]))
        (pa, green_a), (pm, green) = fits
        half_diff = pa[-2] * g2 + pa[-1] * g2 * g2 if quartic else pa[-1] * g2
        # astigmatism only grows, and keeps its sign, away from the center: a rho^4 term that
        # bends it back (noisy edges can ask for that) gives way to the rho^2 term alone
        if not quartic or _grows(half_diff):
            break
    mean = pm[-4 if quartic else -3] * g2 + pm[-3 if quartic else -2] * g2 * g2
    curves = np.stack([mean + half_diff, mean - half_diff])
    rings, ring_green = [], {}
    rho = np.sqrt(r2)
    for i in range(RINGS):
        m = ring == i
        if tang[m].sum() < RING_KIND or sag[m].sum() < RING_KIND:
            continue
        a = np.c_[np.ones(m.sum()), c[m]]
        q, scale = blur._robust_lstsq(a, green_a[m])
        error = 2 * scale * np.sqrt(np.linalg.inv(a.T @ a)[1, 1])
        if error > MAX_ERROR_DOF * dof:
            continue
        mid = float(blur._robust_lstsq(a, green[m])[0][0])
        rings.append((float(rho[m].mean()), mid + float(q[1]), mid - float(q[1])))
        ring_green[i] = mid
    return curves, rings, green, ring_green
