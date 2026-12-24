"""Measurement from focus series of a target, or single images, all taken through the same
optics.

Each input is a folder of frames, in focus order: a focus series, or a single image (a folder
holding one frame, taken to be in focus everywhere). Each is measured from short strips of
pixels across its edges, kept beside its folder, every edge at its own best focus
(`strips.py`). The edges of every series are then pooled,
and each model is fitted once to the whole pool, as if they were a single picture of a finer,
irregular target holding all their edges. Moving the target between series fills in what one
placement leaves bare, so a target whose features are too coarse for the lens still gives a dense
measurement.

- Light falloff: from a flat field (frames of an even white, in the `light` folder: the light in
  rings, its map, and where it is centered; `brightness.py`), if there is one. Where the light
  falls under `brightness.LIT` of its brightest, the image is too dark for anything else, so the
  edges there are left out of every other measure.
- Lateral CA: where red's and blue's edges sit against green's (`ca.fit_edge_shifts`).
- Blur: gray's core blur at every edge (`blur.fit_edges`) and the MTF50 of gray's profiles
  across the edges (`mtf.fit_profiles`), at best focus.
- Field curvature, axial CA and astigmatism: from each color's best focus, given the focus step
  (`curvature.fit`). Only from series.

Frames are read several at a time, each in a process of its own, as memory allows; what each
series keeps is per edge.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lenstuner import (
    aperture,
    blur,
    brightness,
    ca,
    curvature,
    grid,
    io,
    mtf,
    raw,
    series,
    strips,
)
from lenstuner.profile import Optics, Profile

IMAGE_SUFFIXES = (".tif", ".tiff", ".png", ".exr", ".jpg", ".jpeg", ".heic", ".heif",
                  *sorted(raw.SUFFIXES))
#: LensTuner's own outputs (image.corrected.tif, image.ca.exr, image.chart.pdf, ...) sit next to
#: the images, which skip them. (The chart's images go in a charts folder.)
OUTPUT_MARKS = (".corrected", ".ca", ".blur", ".light", ".chart", ".edges")
CLIPPED = 0.005             # this share of a frame's pixels at its brightest value is clipping
NEAR_TOP = 0.9              # ... and this share as close as this to the top it can hold is near
MONOCHROME = 0.01           # R and B this close to G (of its brightest) are one color
CORNER_RHO = 0.8            # an edge this far out (of the half-diagonal) is near a corner
MIN_CORNER_EDGES = 100      # fewer edges than this near a corner and it is reported bare (one
#                             every few px along an edge: 100 is a few hundred px of edge)
MAX_BLANK_SHARE = 0.1       # more of the frame than this blank on the edge map: warn
COARSE_FOCUS = 1.0          # edges in focus for fewer frames than this: the steps are too coarse
END_SHARE = 0.02            # more of a series' edges than this sharpest at an end frame: say so
SPARE_DOF = 2.0             # depths of field a series should reach past its edges' focus...
MIN_SPARE_DOF = 1.0         # ... and under this at an end, or under that when it cost the NA or
#                             edges at an end frame, warn
EDGE_MAP_LENGTH = 1 / 24    # the edge map's smoothing length, as a share of the frame's diagonal
EDGE_MAP_CELLS = 8          # grid cells per smoothing length
EDGE_MAP_MIN_PROFILES = 100  # edge profiles within about a smoothing length for the map to show
EDGE_MAP_POOL_CELLS = 2     # the map's MTF50 is read on cells this many of its own wide
EDGE_MAP_HULL_POINTS = 20000   # ... and inside the convex hull of the edges (from this many)
EDGE_MAP_TOP = 1.5          # the maps' colors reach at least this many diffraction limits
EDGE_MAP_BAR_W = 0.2        # the edge map's color bar width, inches
EDGE_MAP_BAR_SPACE = 0.12   # between the bar's um numbers and the subject scale's, inches
EDGE_MAP_DPI = 200          # the edge dots in the PDF, which are an image there
#: The blur map's sweet spot (`sweet_spot`): the cells sharper than this share of the way from
#: its sharpest (the first percentile below) to its blur well out in the field (the second).
SWEET_SPOT_SHARE = 0.3
SWEET_SPOT_PERCENTILES = (2, 90)
GAP_FILL = 3.0              # blank cells inside the edges filled from a smoothing this many times
#                             as wide, for the sweet spot (`_gaps_filled`)
CIRCLE_COLOR = "white"      # the circle: reads on the map's blues and greens (and
#                             vanishes where the map is blank, which is fine)


class MeasureError(ValueError):
    """The images can't be measured together; the message says why."""


def is_output(path: Path) -> bool:
    return Path(path.stem).suffix.lower() in OUTPUT_MARKS


def _is_image(f: Path) -> bool:
    return f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES and not is_output(f)


def frames_of(folder: Path) -> list[Path]:
    """A series' frames: the images in its folder, in name order, without LensTuner's own
    outputs. A folder with camera raw files gives those alone (a camera saving raw + JPEG puts
    both in it)."""
    found = sorted(f for f in Path(folder).iterdir() if _is_image(f))
    if any(raw.is_raw(f) for f in found):
        found = [f for f in found if raw.is_raw(f)]
    if not found:
        raise MeasureError(f"{folder}: no images found in this folder (looked for "
                           f"{', '.join(IMAGE_SUFFIXES)})")
    return found


def names(inputs: list[Path]) -> list[str]:
    """What to call each input in messages: its path from the folder that holds them all. A
    series laid out as `target1/frames` is called by its series folder, `target1`."""
    inputs = [p.parent if p.name == "frames" else p for p in inputs]
    if len(inputs) == 1:
        return [inputs[0].name]
    top = Path(os.path.commonpath([p.resolve().parent for p in inputs]))
    return [p.resolve().relative_to(top).as_posix() for p in inputs]


@dataclass
class SeriesReport:
    name: str
    frames: int                 # 1: a single image
    edges: int                  # edge pixels for the core blur
    profiles: int               # clean edge profiles for the MTF50


@dataclass
class MeasureResult:
    profile: Profile
    blur_ok: bool               # False: too few edges to measure the core blur
    reports: list[SeriesReport] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)      # for the console
    #: What matters to reading the results, also on the chart's first page (the profile's
    #: `warnings`)
    warnings: list[str] = field(default_factory=list)
    edges: blur.Edges | None = None     # every series' edge pixels for the core blur, pooled
    field_curvature: curvature.FieldCurvature | None = None
    flat: brightness.FlatField | None = None    # the light from a flat field, if there was one
    profiles: list[mtf.EdgeProfiles] = field(default_factory=list)   # the MTF50's, with places
    #: the edge map's blur map as `_profile_map` returns it (None: the blur wasn't measured),
    #: made once: its blank areas are also what the coverage warning measures
    edge_map: tuple | None = None
    coverage: str | None = None     # the coverage warning (`_coverage`), also on the edge map page

    @property
    def sources(self) -> str:
        """What the edges came from: "6 series", "2 images", "3 series and 1 image"."""
        s = sum(r.frames > 1 for r in self.reports)
        i = len(self.reports) - s
        parts = ([f"{s} series"] if s else []) + ([f"{i} image{'s' if i != 1 else ''}"]
                                                  if i else [])
        return " and ".join(parts)


def _concat(results: list[series.SeriesResult], key: str, keep: list[np.ndarray]) -> np.ndarray:
    return np.concatenate([getattr(r, key)[k] for r, k in zip(results, keep, strict=True)])


def _run(inputs: list[Path], labels: list[str], say, workers: int | None,
         step_um: float | None, mag: float, sensor_mm: float, wavelength_um: float
         ) -> list[series.SeriesResult]:
    jobs = [frames_of(p) for p in inputs]
    for frames, label in zip(jobs, labels, strict=True):
        if 1 < len(frames) < 3:
            raise series.SeriesError(f"{label}: a focus series needs at least 3 frames, not "
                                     f"{len(frames)}")
    sizes = [io.size(f[0]) for f in jobs]
    for size, label in zip(sizes[1:], labels[1:], strict=True):
        if size != sizes[0]:
            raise MeasureError(f"{label} is {size[0]} x {size[1]} px but {labels[0]} is "
                               f"{sizes[0][0]} x {sizes[0][1]}; all images must be the same size")
    return strips.measure_all(inputs, jobs, labels, say, step_um, mag, sensor_mm, wavelength_um,
                              workers)


def monochrome(path: Path) -> bool:
    """Whether an image is monochrome: one channel, or R, G and B alike (to MONOCHROME of its
    brightest, so a gray JPEG's coding differences still count as alike)."""
    px = io.read_pixels(path)[::4, ::4].astype(np.float32)
    g = px[..., 1]
    apart = max(float(np.percentile(np.abs(px[..., c] - g), 99.9)) for c in (0, 2))
    return apart <= MONOCHROME * max(float(np.percentile(g, 99.5)), 1e-6)


def clipped(frame: Path) -> list[str]:
    """The colors (R, G, B) of which at least CLIPPED of the frame's pixels sit at the frame's
    brightest value for that color: a white that is cut off there, as the sensor's or the
    file's top. Natural values pile up at the very top of their range only when they are cut."""
    px = io.read_pixels(frame)[::2, ::2]
    found = []
    for c, color in enumerate("RGB"):
        plane = px[..., c]
        top = plane.max()
        if top > 0 and np.mean(plane == top) >= CLIPPED:
            found.append(color)
    return found


def near_top(frame: Path) -> bool:
    """Whether at least CLIPPED of the frame's pixels come within NEAR_TOP of the top the camera
    or the file can hold: the sensor's white level for raw files (`raw.near_top`), the format's
    top for 8 and 16-bit images (in linear light, any color). Float images (EXR, float TIFF)
    have no fixed top, so they aren't checked: only `clipped` can tell there."""
    if raw.is_raw(frame):
        return raw.near_top(frame, NEAR_TOP) >= CLIPPED
    planes, kind = io.read_rgb(frame)
    if kind not in ("uint8", "uint16"):
        return False
    return any(np.mean(p[::2, ::2] >= NEAR_TOP) >= CLIPPED for p in planes)


def _say_encoding(first: Path, say) -> None:
    """Say how the images' values are read, unless they are EXR (linear by definition)."""
    from lenstuner import encoding

    if Path(first).suffix.lower() == ".exr":
        return
    if raw.is_raw(first):
        say(f"images: {raw.describe(first)}")
        return
    e = encoding.of(first)
    if e.linear:
        say(f"images: linear ({e.source})")
        return
    say(f"images: {e.describe()}; read as linear light")
    say("  (a camera's picture style - contrast, sharpening - isn't recorded in the file; "
        "use its flattest, least sharpened style)")


def _magnification_from(frame: Path, pixel_um: float, square_mm: float) -> float | None:
    """A first magnification from one frame's checkerboard (`grid.py`), its edge pixels as
    they are: enough to size the edges' sampling before the series is read."""
    g = series.gray(io.read_rgb(frame)[0])
    m = blur.maps(g)
    ys, xs = blur.ridges(m)
    h, w = g.shape
    found = grid.scale([grid.squares(xs, ys, m.nx[ys, xs], m.ny[ys, xs], w, h)], pixel_um,
                       square_mm)
    return found.magnification if found else None


def _weighted_median(values, weights) -> float:
    order = np.argsort(values)
    v, wt = np.asarray(values, float)[order], np.asarray(weights, float)[order]
    cum = np.cumsum(wt)
    return float(v[np.searchsorted(cum, cum[-1] / 2)])


def measure(inputs: list[Path], mag: float | None, pixel_um: float,
            na: float | Callable[[float], float] | None, name: str,
            label: str = "", step_um: float | None = None, say=print,
            workers: int | None = None, wavelength_um: float = curvature.WAVELENGTH_UM,
            grid_square_mm: float | None = None, light: list[Path] = ()) -> MeasureResult:
    """Measure the folders of frames `inputs` together: focus series, and single images (a
    folder of one frame).
    `pixel_um` is the sensor's pixel pitch for the images as saved, `name` the profile's name,
    `label` what the user called the lens, `step_um` the focus step between frames at the
    subject (required with focus series): + when camera and target move apart from one frame to
    the next, - when they move closer; only the focus graphs' heights take its
    sign. `mag` and `na` are as given (None: not given), the
    nominal ones, which only label the lens and draw the chart's diffraction line; `na` may be a
    function of the magnification instead (an f-number given without one: `settings.Settings.
    nominal_na`), which gets the one used, as below. Every result
    is worked out at the working ones: the magnification measured from a checkerboard
    (`grid_square_mm`, its square size; `grid.py`), else as given; the NA measured from the
    focus series' edges (`aperture.py`), else as given. Without either, the measurement
    stops. `workers`: frames read
    at once (default: as memory and cores allow; it never changes the result). `light`: a
    flat field's frames (an even white, out of focus), which measure the light falloff."""
    if not inputs:
        raise MeasureError("no images to measure")
    labels = names(inputs)
    first = frames_of(inputs[0])[0]
    sensor_mm = pixel_um * io.size(first)[0] / 1000
    _say_encoding(first, say)
    mono = all(monochrome(frames_of(i)[0]) for i in inputs)
    notes, warnings = [], []
    for i, label_ in zip(inputs, labels, strict=True):
        frames = frames_of(i)
        middle = frames[len(frames) // 2]
        colors = clipped(middle)
        if colors:
            warnings.append(f"{label_}: the {'/'.join(colors)} white is clipped (many pixels sit "
                            "at the brightest value), which sharpens the edges and reads as "
                            "less blur; use less light or a shorter exposure")
        elif near_top(middle):
            warnings.append(f"{label_}: the white is close to clipping. Use less light or a "
                            "shorter exposure")
    if mono:
        say("images: monochrome (R, G and B alike), so no chromatic aberration is measured")
    signed_step, step_um = step_um, abs(step_um) if step_um else step_um
    if step_um is None and any(len(frames_of(i)) > 1 for i in inputs):
        say("no step given: focus is followed by frame, and the NA and the focus results "
            "(axial CA, astigmatism, field curvature) aren't measured")
    # where to start: the magnification and NA given, or first guesses
    mag_start = mag
    if mag_start is None:
        if not grid_square_mm:
            raise MeasureError("give the magnification, or the checkerboard's square size")
        frames = frames_of(inputs[0])
        mag_start = _magnification_from(frames[len(frames) // 2], pixel_um, grid_square_mm)
        if mag_start is None:
            raise MeasureError("couldn't find the checkerboard's squares to measure the "
                               "magnification; give the magnification too")
    try:
        results = _run(inputs, labels, say, workers, step_um, mag_start, sensor_mm,
                       wavelength_um)
    except series.SeriesError as e:
        raise MeasureError(str(e)) from None
    w, h = results[0].width, results[0].height
    # the magnification: from the checkerboard's squares if there is one
    found = None
    if grid_square_mm:
        found = grid.scale([grid.squares(r.x, r.y, r.nx, r.ny, w, h) for r in results],
                           pixel_um, grid_square_mm)
        if found is None:
            warnings.append("the checkerboard's squares couldn't be measured (no two of its "
                            "parallel lines in any series), so the magnification is "
                            + ("the one given" if mag else "a rough one from one frame's "
                               "squares"))
    mag_used = found.magnification if found else mag_start
    if callable(na):                    # an f-number given without the magnification: at this one
        na = na(mag_used)
    # the NA: from the edges' blur growth, the series pooled (each by its edges at focus)
    fits = [(aperture.na(r.na_curvature, pixel_um / mag_used, step_um,
                         r.na_window_px * pixel_um / mag_used, wavelength_um), r.spread.seeds)
            for r in results if r.na_curvature]
    fits = [(v, k) for v, k in fits if np.isfinite(v)]
    na_used = _weighted_median(*zip(*fits, strict=True)) if fits else na
    if not fits:
        series_given = any(r.frames > 1 for r in results) and step_um is not None
        why = ("the target's edges are too soft at focus"
               if any(r.spread is not None and aperture.soft(r.spread) for r in results)
               else "too few sharp edges near the center, or the series don't reach 2 depths of "
               "field either side of their focus" if series_given
               else "it is measured from focus series with a step_um, and there are only single "
               "images, or no step")
        if na_used is None:
            raise MeasureError(f"the NA couldn't be measured ({why}): give na (or f_number or "
                               "working_f_number) in lenstuner.cfg")
        if series_given:
            warnings.append(f"the NA couldn't be measured ({why})")
    optics = Optics(mag_used, pixel_um * w / 1000, pixel_um, na_used, wavelength_um, na, mag)
    say(f"{w} x {h} px, pixel pitch {optics.pixel_um:.2f} um")
    half_px = float(np.hypot((w - 1) / 2, (h - 1) / 2))
    half_mm = half_px * optics.pixel_um / 1000
    # Where the light falls too low (a hard vignette), only the light itself is measured.
    flat = _flat_field(light, w, h, half_mm, say) if light else None
    light = flat.section if flat else None
    if light:
        say(f"light at the corner {100 * float(brightness.curve(light)[0](half_mm)):.1f}%")
    else:
        say("no flat field (a light folder): the light falloff isn't measured")
    reach = brightness.lit_radius(light, half_mm)
    keep = [_inside(r.x, r.y, w, h, reach) for r in results]

    def pooled(key):
        return _concat(results, key, keep)

    x, y, nx, ny, s2 = (pooled(k) for k in ("x", "y", "nx", "ny", "s2"))
    edges = blur.Edges(x, y, nx, ny, s2)
    shifts = {"R": pooled("shift_r"), "B": pooled("shift_b")}
    both = np.isfinite(shifts["R"]) & np.isfinite(shifts["B"])
    if both.sum() >= 4 and not mono:
        sel = {c: v[both] for c, v in shifts.items()}
        models = ca.fit_edge_shifts(x[both], y[both], nx[both], ny[both], sel, w, h)
    else:
        models = {"R": ca.CaModel(), "B": ca.CaModel()}

    core, fit = blur.fit_edges(edges, w, h, optics)
    if fit is None:
        core = None
        warnings.append("too few sharp edges to measure the blur's core, so sharpening assumes "
                        "diffraction only. Check that the target fills the image and comes "
                        "into focus" + (", or add more series" if len(inputs) > 1 else ""))
    profile_sets = []
    for r, k in zip(results, keep, strict=True):
        ok = k & r.profile_ok
        e = blur.Edges(r.x[ok], r.y[ok], r.nx[ok], r.ny[ok], r.s2[ok])
        rho, c2 = blur._geometry(e, w, h)
        profile_sets.append(mtf.EdgeProfiles(rho, c2, r.profiles[ok], r.defocus2[ok],
                                             r.x[ok], r.y[ok], r.profile_step))
    # the field, the dots and the center's dot (the table's figure)
    mtf_field, dots, center = mtf.fit_profiles(profile_sets, optics)
    if not mtf_field.fit_ok:
        mtf_field, center = None, None
        warnings.append(f"too few clean edge profiles (under {mtf.MIN_PROFILES}) to measure the "
                        "blur: it has no graph or map")
    # the lateral CA as far out as its own edges reach, with a dot per ring
    rho_ca = blur._geometry(blur.Edges(x[both], y[both], nx[both], ny[both], s2[both]), w, h)[0]
    ca_reach = float(np.quantile(rho_ca, blur.RHO_MAX_QUANTILE)) if len(rho_ca) else 0.0
    rings = ca.ring_shifts(x[both], y[both], nx[both], ny[both],
                           {c: v[both] for c, v in shifts.items()}, models, w, h,
                           blur.ring_edges(ca_reach)) if ca_reach > 0 and not mono else []
    profile = Profile(name, w, h, optics, models, core, mtf_field, dots, label, rings)
    profile.ca_rho_max = ca_reach
    profile.monochrome = mono
    profile.brightness = light
    profile.measured = {
        "magnification": mag_used, "magnification_from": "checkerboard" if found else "given",
        **({"magnification_given": mag} if mag else {}),
        **({"distortion_at_corner": found.distortion, "square_px": found.square_px,
            "spacings": found.spacings} if found else {}),
        "na": na_used, "na_from": "edges" if fits else "given",
        **({"na_given": na} if na else {}),
        # at the working NA, as every result is
        "working_f_number": mag_used / (2 * na_used),
        "depth_of_field_um": curvature.depth_of_field_um(na_used, wavelength_um),
        # um at the subject, and the radius on the sensor (mm) of the circle it was measured in
        **({"center_blur_um": mtf.BLUR_PER_SIGMA * center[0] * optics.subject_um_per_px,
            "center_blur_radius_mm": center[1] * half_mm} if center else {}),
        "capture": {"series": sum(r.frames > 1 for r in results),
                    "images": sum(r.frames == 1 for r in results),
                    "frames": sum(r.frames for r in results if r.frames > 1),
                    "edges": int(sum(k.sum() for k in keep))}}
    reports = [SeriesReport(r.name, r.frames, int(k.sum()), int((k & r.profile_ok).sum()))
               for r, k in zip(results, keep, strict=True)]

    if reach is not None:
        notes.append(f"beyond {2 * reach * half_mm:.0f} mm image circle the light falls under "
                     f"{brightness.LIT:.0%} of its brightest, too dark to measure: only the "
                     "illumination is measured there")
    coarse = [r.name for r in results if r.frames > 1 and 0 < r.focus_width < COARSE_FOCUS]
    if coarse:
        warnings.append(f"the focus steps are coarse for {', '.join(coarse)}: their edges are in "
                        f"focus for under {COARSE_FOCUS:g} frame, so the blur may read low")
    for r in results:
        short = _short_range(r, signed_step, na_lost=not fits)
        if short:
            warnings.append(short)
        elif note := _at_ends(r):
            notes.append(note)
    fc = None
    sets = []
    for r in results:
        if r.focus is None:
            continue
        f = r.focus
        inside = _inside(f["x"], f["y"], w, h, reach)
        sets.append({"x": f["x"][inside], "y": f["y"][inside], "z": f["z"][:, inside],
                     "z_err": f["z_err"][:, inside], "nx": f["nx"][inside],
                     "ny": f["ny"][inside], "frames": f["frames"], "step_um": signed_step})
    if sets and signed_step is not None:
        fc = curvature.fit(sets, w, h, na_used, warnings, wavelength_um)
        if fc is not None:
            profile.focus = curvature.to_profile(fc, half_mm)
            if mono:                           # no colors to come to focus apart
                for k in ("red_um", "blue_um"):
                    profile.focus.pop(k, None)
    more, bare = _notes(edges, reports, w, h, fit, reach)
    edge_map = None
    if profile.mtf50 is not None:
        edge_map = _profile_map(profile_sets, profile, w, h, EDGE_MAP_LENGTH * np.hypot(w, h))
        sparse = _coverage(_blank_share(edge_map, w, h, reach), bare, reach is not None)
        if sparse:
            warnings.append(sparse)
    else:
        sparse = None
    profile.warnings = warnings
    return MeasureResult(profile, fit is not None, reports, notes + more, profile.warnings,
                         edges, fc, flat, profile_sets, edge_map, sparse)


def _flat_field(frames: list[Path], w: int, h: int, half_mm: float, say
                ) -> brightness.FlatField | None:
    """The light from the flat-field frames (`brightness.flat_field`), which must be the target
    frames' size."""
    small = []
    for f in frames:
        pixels = io.read_pixels(f)
        if pixels.shape[:2] != (h, w):
            raise MeasureError(f"{f}: the flat field is {pixels.shape[1]} x {pixels.shape[0]} px "
                               f"but the target's frames are {w} x {h}")
        small.append(brightness.flat_frame(pixels.mean(axis=2, dtype=np.float32)))
    flat = brightness.flat_field(small, w, h, half_mm)
    if flat is not None:
        where = ("" if flat.center_mm is None else
                 f", centered at x {flat.center_mm[0]:+.2f} mm, y {flat.center_mm[1]:+.2f} mm")
        say(f"light from {len(frames)} flat-field frame{'s' if len(frames) != 1 else ''}"
            f"{where}")
    return flat


def _inside(x, y, w: int, h: int, reach: float | None) -> np.ndarray:
    """Which points lie inside `reach` (rho): all of them if None."""
    if reach is None:
        return np.ones(len(x), bool)
    return np.hypot(x - (w - 1) / 2, y - (h - 1) / 2) / np.hypot((w - 1) / 2, (h - 1) / 2) <= reach


def _smoothed(x, y, v, w, h, length):
    """Gaussian-weighted mean of v over the frame, the weight behind it (in edge pixels), and
    whether each cell lies outside the edge pixels' convex hull, on a grid of cells `cell` px
    apart."""
    import cv2

    cell = max(4, int(round(length / EDGE_MAP_CELLS)))
    gw, gh = -(-w // cell), -(-h // cell)
    ix = np.clip((x / cell).astype(int), 0, gw - 1)
    iy = np.clip((y / cell).astype(int), 0, gh - 1)
    count = np.zeros((gh, gw))
    total = np.zeros((gh, gw))
    np.add.at(count, (iy, ix), 1.0)
    np.add.at(total, (iy, ix), v)
    # Between the edges the map interpolates, but not beyond the outermost of them: cells
    # outside the convex hull of the edge pixels (past a vignette's edge, say) stay blank.
    pts = np.c_[x, y][:: max(1, len(x) // EDGE_MAP_HULL_POINTS)] / cell
    hull = cv2.convexHull(pts.astype(np.float32)).astype(np.int32)
    inside = np.zeros((gh, gw), np.uint8)
    cv2.fillConvexPoly(inside, hull, 1)
    outside = cv2.dilate(inside, np.ones((3, 3), np.uint8)) == 0     # a cell of grace
    s = length / cell
    count = cv2.GaussianBlur(count, (0, 0), s, borderType=cv2.BORDER_CONSTANT)
    total = cv2.GaussianBlur(total, (0, 0), s, borderType=cv2.BORDER_CONSTANT)
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / count, count, cell, outside


def _profile_map(sets: list[mtf.EdgeProfiles], prof: Profile, w: int, h: int, length: float):
    """The blur map's sigma^2 (px^2, the MTF50 sigma^2 of all edges whichever way they face, nan
    where blank), its weight (profiles within about a smoothing length), its grid's cell (px) and
    the cells outside the edges' convex hull, on the grid `_smoothed` gives. The MTF50 is read on
    cells EDGE_MAP_POOL_CELLS times as wide (`mtf.local_blur`: a few thousand averaged profiles,
    not ten thousand), then interpolated to the grid; the smoothing over a length several such
    cells wide keeps nothing finer than that to lose."""
    from scipy import ndimage

    sets = [s for s in sets if len(s) and s.x is not None]
    x = np.concatenate([s.x for s in sets]) if sets else np.zeros(1)
    y = np.concatenate([s.y for s in sets]) if sets else np.zeros(1)
    _, _, cell, outside = _smoothed(x, y, np.ones(len(x)), w, h, length)
    pool = cell * EDGE_MAP_POOL_CELLS
    s2, near = mtf.local_blur(sets, prof.mtf50, w, h, pool, length, EDGE_MAP_MIN_PROFILES)
    gh, gw = outside.shape
    # each grid cell's center, in pooling cells (whose centers are at index + 0.5)
    iy, ix = np.meshgrid((np.arange(gh) + 0.5) * cell / pool - 0.5,
                         (np.arange(gw) + 0.5) * cell / pool - 0.5, indexing="ij")

    def at(a):
        return ndimage.map_coordinates(a, [iy, ix], order=1, mode="nearest")

    have = np.isfinite(s2).astype(float)
    share = at(have)
    with np.errstate(invalid="ignore", divide="ignore"):
        s2_map = at(np.nan_to_num(s2)) / share
    s2_map[share < 0.5] = np.nan
    return s2_map, at(near), cell, outside


def _gaps_filled(sig_map, s2_map, weight, outside, s_cells: float, k: float) -> np.ndarray:
    """The blur map with its blank cells inside the edges' hull filled from a smoothing
    GAP_FILL times as wide (the same edges): what the sweet spot is found on, so a stretch of
    missing edges (some don't measure) doesn't pull its center aside. The map drawn keeps them
    blank."""
    import cv2

    gap = ~np.isfinite(sig_map) & ~outside
    if not gap.any():
        return sig_map
    total = np.where(np.isfinite(s2_map), s2_map * weight, 0.0)
    count = np.where(np.isfinite(s2_map), weight, 0.0)
    s = GAP_FILL * s_cells
    with np.errstate(invalid="ignore", divide="ignore"):
        wide = cv2.GaussianBlur(total, (0, 0), s) / cv2.GaussianBlur(count, (0, 0), s)
    out = sig_map.copy()
    out[gap] = np.sqrt(np.maximum(wide[gap], 0)) * k
    return out


def _tails_ratio2(e: blur.Edges, prof: Profile) -> np.ndarray:
    """Per edge, (MTF50 sigma / core sigma)^2 from the profile at the edge's place and direction:
    what turns an edge's core width into the chart's blur, which also counts the tails."""
    if prof.mtf50 is None or prof.blur is None:
        return np.ones(len(e))
    rho, c2 = blur._geometry(e, prof.width, prof.height)

    def var(field):
        sr, st = field.sigmas_unclamped(rho)
        return c2 * sr**2 + (1 - c2) * st**2

    core = var(prof.blur)
    return np.where(core > 0, var(prof.mtf50) / np.maximum(core, 1e-12), 1.0)


def _labels_in(lo: float, hi: float) -> float:
    """Width in inches of the widest tick label on an axis from lo to hi (9 pt)."""
    from matplotlib.ticker import AutoLocator, ScalarFormatter

    from lenstuner import chart

    fmt = ScalarFormatter()
    fmt.create_dummy_axis()
    fmt.axis.set_view_interval(lo, hi)
    ticks = [t for t in AutoLocator().tick_values(lo, hi) if lo <= t <= hi]
    return max((chart._width_pt(t) for t in fmt.format_ticks(ticks)), default=0.0) / 72


def _blur_bar(fig, mappable, box, lo, hi, mag, pitch_um, width_px):
    """The color bar, read like the chart's blur scales: on the bar itself the blur on the
    sensor, px left of it and um right, each unit under its numbers, then "Sensor" and the image
    width; beside it, a plain scale with its numbers on its left giving the blur in um at the
    subject, headed by the magnification, with "Subject" under it."""
    from lenstuner import chart

    cax = fig.add_axes(box)
    bar = fig.colorbar(mappable, cax=cax)            # the mappable is in um at the subject
    bar.set_ticks([])                                # the sensor and subject scales say it
    bar.minorticks_off()

    def scale(k, x, side, unit=None, dx=0):
        bar = cax.twinx()
        bar.set_ylim(lo * k, hi * k)
        for spine in bar.spines.values():
            spine.set_visible(False)
        bar.spines[side].set_visible(True)
        bar.spines[side].set_position(("axes", x))
        bar.yaxis.set_ticks_position(side)
        bar.tick_params(labelsize=9)
        if unit:
            cax.annotate(unit, xy=(x, 0), xycoords="axes fraction", xytext=(dx * 14, -4),
                         textcoords="offset points", ha="center", va="top", fontsize=9)

    def under(text, x, dx=0, dy=-18, small=False):    # as the chart's words under its scales
        cax.annotate(text, xy=(x, 0), xycoords="axes fraction", xytext=(dx, dy),
                     textcoords="offset points", ha="center", va="top",
                     fontsize=chart.SMALL_PT if small else 9,
                     fontweight="normal" if small else "bold", color="0.4" if small else "0.25")

    # the subject scale as far right of the bar as the two columns of numbers between them need
    x = 1 + (2 * chart.BAR_TICK_IN + _labels_in(lo * mag, hi * mag) + _labels_in(lo, hi)
             + EDGE_MAP_BAR_SPACE) / EDGE_MAP_BAR_W
    scale(mag / pitch_um, 0, "left", "px", -1)
    scale(mag, 1, "right", "µm", 1)
    scale(1.0, x, "left")
    under("Sensor", 0.5)
    under(f"({width_px} wide)", 0.5, dy=-29, small=True)
    under("Subject", x, -8)
    cax.annotate(f"{mag:.4g}X", xy=(x, 1), xycoords="axes fraction", xytext=(-8, 5),
                 textcoords="offset points", ha="center", va="bottom", fontsize=9,
                 fontweight="bold", color="0.25")


EDGE_MAPS = ("blur_map", "edge_pixels")      # the edge map's two graphs, top to bottom


def sweet_spot(xs, ys, z):
    """The blur map `z` (nan: blank) on the grid `xs` x `ys` (its cells' centers, mm): where its
    sharp region is centered, and how big it is. The region is the cells sharper than
    SWEET_SPOT_SHARE of the way from the map's sharpest (its 2nd percentile, so one noisy cell
    doesn't set it) to its blur well out in the field (its 90th, from well covered field rather
    than the sparse corners): about where the map turns from its darkest colors. Of the
    connected parts under that, the one with the most below it (each cell counted by how far
    under it is), so a stray low cell doesn't take it; its centroid, each cell weighted the same
    way; and the radius of a circle with its area. No contour has to be round, and a region cut
    by the frame or lopsided still has a center. Off the frame's center, the lens is decentered.
    (center, radius), or None for a map with no cells or no spread."""
    from scipy import ndimage

    valid = np.isfinite(z)
    if not valid.any():
        return None
    best, field = np.percentile(z[valid], SWEET_SPOT_PERCENTILES)
    limit = best + SWEET_SPOT_SHARE * (field - best)
    under = valid & (z <= limit)
    depth = np.where(under, limit - np.where(valid, z, limit), 0.0)
    parts, n = ndimage.label(under)
    if n == 0 or depth.sum() <= 0:
        return None
    region = parts == 1 + int(np.argmax(ndimage.sum(depth, parts, range(1, n + 1))))
    w = np.where(region, depth, 0.0)
    gx, gy = np.meshgrid(xs, ys)
    cell = abs(xs[1] - xs[0]) * abs(ys[1] - ys[0]) if len(xs) > 1 and len(ys) > 1 else 0.0
    return ((float((w * gx).sum() / w.sum()), float((w * gy).sum() / w.sum())),
            float(np.sqrt(region.sum() * cell / np.pi)))


def edge_figure(res: MeasureResult, title: str = "", maps: tuple[str, ...] = EDGE_MAPS):
    """Where the measured edges are and how blurred each one is, all images pooled, on a letter
    page: the blur over the frame ("blur_map"), with a circle the size of its sweet spot
    (`sweet_spot`) at its center, and every edge pixel colored by its own blur
    ("edge_pixels"), either or both, top to bottom. Positions are in mm on the sensor from the
    center of the frame, up and right positive. The map is the blur graph's measure, 1 / (2
    MTF50) of all edges whichever way they face, from the same edge profiles pooled by place
    (`mtf.local_blur`), with a color bar. An edge pixel's color is its core sigma times the
    profile's ratio of MTF50 sigma to core sigma at its place and direction: where it is sharper
    or softer than its neighbors, with no bar, since one edge has no MTF50 to read. Under the
    maps, the coverage warning if there is one (`_coverage`), the maps a little smaller to leave
    it room. `title`: the lens's name, over the page as on the chart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lenstuner import chart

    prof, e = res.profile, res.edges
    w, h = prof.width, prof.height
    um = prof.optics.subject_um_per_px          # at the working magnification, as the chart
    mm = prof.optics.pixel_um / 1000                 # mm on the sensor per px
    cx, cy = (w - 1) / 2, (h - 1) / 2
    half_w, half_h = w / 2 * mm, h / 2 * mm

    (fig_w, fig_h), left, top, map_w, gap, between = chart.PAGE, 0.9, 1.2, 5.4, 0.55, 1.3
    # the coverage warning under the maps, as the first page shows its warnings; the maps
    # shrink to leave it room (under the last map's axis label)
    lines = (chart._wrap("Warning: " + res.coverage[:1].upper() + res.coverage[1:],
                         int(map_w / (chart.WARNING_PT * 0.0078)))
             if res.coverage and maps else [])
    below = 0.75 + chart.WARNING_LINE_IN * len(lines) if lines else 0.0
    map_h = min(map_w * h / w, (fig_h - top - below - 0.3 - (len(maps) - 1) * between)
                / max(len(maps), 1))
    map_w = map_h * w / h
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=EDGE_MAP_DPI)    # the dots' resolution in a PDF
    if title:
        chart.page_heading(fig, title)
    rows = [fig_h - top - map_h - k * (between + map_h) for k in range(len(maps))]
    ax = {kind: fig.add_axes((left / fig_w, y / fig_h, map_w / fig_w, map_h / fig_h))
          for kind, y in zip(maps, rows, strict=True)}
    if lines:
        fig.text(left / fig_w, (rows[-1] - 0.65) / fig_h, "\n".join(lines),
                 fontsize=chart.WARNING_PT, color=chart.WARNING_COLOR, ha="left", va="top",
                 linespacing=chart.WARNING_LINE_IN * 72 / chart.WARNING_PT / 1.2)
    for a in ax.values():
        a.set_xlim(-half_w, half_w)
        a.set_ylim(-half_h, half_h)
        a.set_aspect("equal")
        a.set_xlabel("Sensor mm", fontsize=9, fontweight="bold")
        a.tick_params(labelsize=9)
    if "blur_map" in ax:                             # the frame's center, against the sweet
        chart.crosshairs(ax["blur_map"])             # spot's (the edges need no guide)
    if e is None or len(e) == 0:
        for a in ax.values():
            a.text(0, 0, "no edges found", ha="center", va="center")
        return fig
    k = mtf.BLUR_PER_SIGMA * um
    style = dict(loc="left", fontweight="bold", fontsize=11, pad=6)    # as the chart's titles
    drawn = {}
    # each edge on the chart's scale: its core sigma^2 times the tails ratio there
    sigma = np.sqrt(np.maximum(e.s2, 0) * _tails_ratio2(e, prof)) * k
    # Both maps share their colors: from the lowest blur (or the diffraction limit at the nominal
    # NA, if lower) to the highest (or EDGE_MAP_TOP times the limit, if higher). Stretching only
    # the data's own range over the whole sweep shows a few percent of measurement noise on a
    # lens that is the same everywhere.
    limit = chart._Curves(prof, sensor=False).diffraction

    def colors(low, high):
        return min(low, limit), max(high, EDGE_MAP_TOP * limit)

    def edge_dots(lo, hi):
        if "edge_pixels" in ax:
            order = np.random.default_rng(0).permutation(len(e))
            ax["edge_pixels"].scatter(
                (e.x[order] - cx) * mm, -(e.y[order] - cy) * mm, c=sigma[order], s=0.6,
                cmap="viridis", vmin=lo, vmax=hi, linewidths=0,
                rasterized=True)                 # one image in a PDF, not 100 000 objects
            ax["edge_pixels"].set_title(f"{len(e)} edge points from {res.sources}", **style)

    if "blur_map" in ax and prof.mtf50 is None:
        edge_dots(*colors(*np.percentile(sigma, [2, 98])))
        ax["blur_map"].text(0, 0, "the blur couldn't be measured", ha="center", va="center")
    elif "blur_map" in ax:
        length = EDGE_MAP_LENGTH * np.hypot(w, h)
        s2_map, weight, cell, outside = (res.edge_map if res.edge_map is not None
                                         else _profile_map(res.profiles, prof, w, h, length))
        sig_map = np.sqrt(np.maximum(s2_map, 0)) * k
        # nothing beyond the outermost edges: the smoothing would carry their blur out over
        # areas with none (past a vignette's edge, say), which would read as measured
        sig_map[outside] = np.nan
        if not np.isfinite(sig_map).any():
            edge_dots(*colors(*np.percentile(sigma, [2, 98])))
            ax["blur_map"].text(0, 0, "too few edge profiles", ha="center", va="center")
            return fig
        lo, hi = colors(float(np.nanmin(sig_map)), float(np.nanmax(sig_map)))
        edge_dots(lo, hi)
        drawn["blur_map"] = (ax["blur_map"].imshow(
            sig_map, cmap="viridis", vmin=lo, vmax=hi, interpolation="bilinear",
            extent=[-cx * mm, (sig_map.shape[1] * cell - cx) * mm,
                    -(sig_map.shape[0] * cell - cy) * mm, cy * mm]), lo, hi)
        ax["blur_map"].set_title("Blur and Centering", **style)
        xs = ((np.arange(sig_map.shape[1]) + 0.5) * cell - cx) * mm
        ys = (cy - (np.arange(sig_map.shape[0]) + 0.5) * cell) * mm
        circle = sweet_spot(xs, ys, _gaps_filled(sig_map, s2_map, weight, outside,
                                                 length / cell, k))
        if circle is not None:
            from matplotlib.patches import Circle

            (bx, by), r = circle
            ax["blur_map"].add_patch(Circle((bx, by), r, fill=False, color=CIRCLE_COLOR, lw=1.5))
            ax["blur_map"].plot([bx], [by], "+", color=chart.OFF_CENTER_COLOR, ms=14, mew=1.5,
                                zorder=6)
            half_diag = np.hypot(half_w, half_h)      # the center as a share of it, both ways
            ax["blur_map"].set_title(
                f"X: {100 * bx / half_diag:+.1f}% Y: {100 * by / half_diag:+.1f}%",
                **{**style, "loc": "right", "fontweight": "normal"})
    bar_h = 0.8 * map_h
    for kind, y in zip(maps, rows, strict=True):
        if kind not in drawn:
            continue
        box = ((left + map_w + gap) / fig_w, (y + (map_h - bar_h) / 2) / fig_h,
               EDGE_MAP_BAR_W / fig_w, bar_h / fig_h)
        mappable, lo, hi = drawn[kind]
        _blur_bar(fig, mappable, box, lo, hi, prof.optics.magnification,
                  prof.optics.pixel_um, w)
    return fig


def _short_range(r: series.SeriesResult, signed_step: float | None, na_lost: bool = False
                 ) -> str | None:
    """The warning for a series whose focus range reaches too little past its edges' focus
    (`series.SeriesResult.spare_dof`), or None: under MIN_SPARE_DOF depths of field at an end, or
    under SPARE_DOF when it likely cost something (the NA couldn't be measured, `na_lost`, or more
    than END_SHARE of the edges were sharpest at an end frame and left out, which the warning
    mentions). It says how many more steps reach SPARE_DOF at each end short of it. The ends are
    named by distance: with a positive step the camera and target move apart, so the first frames
    are the nearest. Only for a series with its step given."""
    if r.frames <= 1 or r.spare_dof is None or signed_step is None:
        return None
    lost_ends = r.at_ends > END_SHARE
    if min(r.spare_dof) >= (SPARE_DOF if na_lost or lost_ends else MIN_SPARE_DOF):
        return None
    first, last = ("nearest", "farthest") if signed_step > 0 else ("farthest", "nearest")
    steps = [(end, math.ceil((SPARE_DOF - spare) * r.dof_frames))
             for end, spare in zip((first, last), r.spare_dof, strict=True) if spare < SPARE_DOF]
    steps = [s for s in steps if s[1] > 0]
    if not steps:
        return None
    steps.sort(key=lambda s: s[0] != "nearest")             # the nearest end first
    said = (f"at least {steps[0][1]} more step{'s' * (steps[0][1] != 1)} at the {steps[0][0]} "
            "end")
    if len(steps) > 1:
        said += f" and {steps[1][1]} more at the {steps[1][0]}"
    lost = (f" ({100 * r.at_ends:.0f}% of the strong edges are sharpest at an end frame, so "
            "their focus may lie beyond it, and they are left out)" if lost_ends else "")
    return (f"{r.name}: the focus range is too short for the NA and the focus graphs{lost}. "
            f"Capture {said}")


def _at_ends(r: series.SeriesResult) -> str | None:
    """The note for a series with more than END_SHARE of its strong edges sharpest at an end
    frame (left out), for when the range warning (`_short_range`), which says the same, isn't
    given: without `step_um`, or with enough range for the NA and the focus graphs."""
    if r.frames <= 1 or r.at_ends <= END_SHARE:
        return None
    return (f"{r.name}: {100 * r.at_ends:.0f}% of the strong edges are sharpest at the end of the "
            "series, so their best focus may lie beyond; they are left out")


def _notes(edges: blur.Edges, reports: list[SeriesReport], w: int, h: int, fit,
           reach: float | None = None) -> tuple[list[str], list[str]]:
    """What the edges' coverage says: notes for the console (a series that added no edges), and
    the corners with fewer than MIN_CORNER_EDGES edges beyond CORNER_RHO of the lit circle
    (`reach`, rho: the frame's corners when all of it is lit), for `_coverage`."""
    notes = []
    for r in reports:
        if r.edges == 0 and len(reports) > 1:
            notes.append(f"{r.name}: no usable edges; it adds nothing to the measurement")
    if fit is None or len(edges) == 0:
        return notes, []
    rho, _ = blur._geometry(edges, w, h)
    right, below = edges.x > (w - 1) / 2, edges.y > (h - 1) / 2
    far = rho > CORNER_RHO * (1.0 if reach is None else min(reach, 1.0))
    bare = [corner for corner, sel in (("top left", ~right & ~below), ("top right", right & ~below),
                                        ("bottom left", ~right & below),
                                        ("bottom right", right & below))
            if np.sum(far & sel) < MIN_CORNER_EDGES]
    return notes, bare


def _blank_share(edge_map, w: int, h: int, reach: float | None) -> float:
    """The share of the lit part of the frame (inside `reach`, rho: all of it if None) that is
    blank on the edge map (`_profile_map`): too few edge profiles near to measure the blur, or
    outside the edges' hull. Past the lit circle there are no edges to measure, whatever is
    captured, so it isn't counted."""
    s2_map, _, cell, outside = edge_map
    blank = ~np.isfinite(s2_map) | outside
    if reach is None:
        return float(np.mean(blank))
    gh, gw = blank.shape
    y, x = np.meshgrid((np.arange(gh) + 0.5) * cell, (np.arange(gw) + 0.5) * cell, indexing="ij")
    lit = _inside(x.ravel(), y.ravel(), w, h, reach).reshape(gh, gw)
    return float(np.mean(blank[lit])) if lit.any() else 0.0


def _coverage(blank: float, bare: list[str], vignetted: bool = False) -> str | None:
    """The warning for poor edge coverage: more than MAX_BLANK_SHARE of the frame (of its lit
    part, if `vignetted`) blank on the edge map (the share `blank`, where too few edge profiles
    lie near to measure the blur), or corners with too few edges (`bare`); None when neither."""
    if blank <= MAX_BLANK_SHARE and not bare:
        return None
    corners = (" and ".join([", ".join(bare[:-1]), bare[-1]] if len(bare) > 1 else bare)
               + " corner" + "s" * (len(bare) > 1))
    if blank > MAX_BLANK_SHARE:
        frame = "the lit part of the frame" if vignetted else "the frame"
        where = f"edges are missing from {100 * blank:.0f}% of {frame}" + (
            f", including the {corners}" if bare else "")
    else:
        where = f"edges are missing near the {corners}"
    return (f"{where} (the blank areas on the edge map), so the blur there is estimated. Capture "
            "more series with the target moved so its edges cover them")
