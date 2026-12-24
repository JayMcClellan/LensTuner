"""Strips: a focus series measured from short strips of pixels across its edges.

Pass 1 reads every frame once and keeps fixed-size summaries: per cell of the frame (CELL px, at
each level of a pyramid) the sharpest strong edge's width, the strong edge points themselves, and
each frame's comparison with the few before it (`align.motion`). From them:
- the working level, the finest at which the sharpest edges are no wider than MAX_LEVEL_B px (a
  lens whose blur spans many pixels is worked on a smaller copy of each frame);
- the blur scale b (px at that level) and the focus width W (frames): the edges' typical width at
  their focus and the half-width of their sharpness through focus. Every size below is in b and
  every reach in focus in W, so nothing depends on the nominal NA;
- each cell's rough focus, the frames' motion (`align.path`), and the sites: edge points at their
  focus, one per SITE_SPACING px along each edge, in an order that spreads them evenly. They
  depend on the series alone; a measurement uses as many from the start of each series' order
  as its share of the budget (SITE_BUDGET), so its strips are reused in any measurement.

Pass 2 reads only the frames some site needs (its rough focus +- WINDOW_W W, at a stride so a site
has at most MAX_STRIP_FRAMES) and keeps each site's strip in each: the pixels nearest its normal
line out to +- STRIP_B b, three across, as they are (`kernels.band_sample`). Nothing is
interpolated; each pixel's distance from the edge is known from the site's position.

The analysis reads only the strips: an edge fitted to each strip and color
(`kernels.strip_fits`), a parabola through focus per site and color, weighted by relative error
(`kernels.focus_fits`), for its focus and its blur there, lateral CA and the MTF profile at
gray's focus, the line spread for the NA, and the same filters as before; and returns a
`series.SeriesResult`.

Memory is planned from what is free (less RESERVE_BYTES): it sets only how much runs at once,
never what is measured.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numba
import numpy as np

from lenstuner import align, aperture, blur, io, kernels, mtf, series

VERSION = 3          # of the strips folder's files: raised when what pass 1 finds changes
LEVELS = (1, 2, 4, 8)        # the pyramid pass 1 measures at, as fractions of full size
CELL = 16                    # px of a level: the sharpness table's cells
REGISTER_CELLS = 2.0        # frames moving by more than this many cells are registered (`survey`)
MAX_COLUMNS = 256            # the table's columns at most: longer series merge frames
STRONG_CELL = 0.25           # a cell's strongest edge this share of the 99th percentile: strong
FRAME_EDGE_REL = 0.3         # a cell's width in a frame counts where its edge is this share of its
#                              best in any frame (else it is noise, far from focus)
WEAK_CELL = 0.1              # ... and this share at least, to give sites
MIN_STRONG_CELLS = 30        # a level needs this many strong cells to be chosen
MAX_LEVEL_B = 4.0            # the working level: the finest with b no more than this (px)
SITE_SPACING = 2.0           # px of the working level between sites along an edge
SITE_BUDGET = 100_000        # sites per measurement, shared by its series
STRIP_B = 20.0               # a strip reaches this many b either side of its edge
STRIP_WINDOW = 1.25          # ... and at least this many times the MTF profile's half width
WINDOW_W = 3.0               # a site's frames: its rough focus +- this many W
MAX_STRIP_FRAMES = 24        # ... at most this many, at a stride
FOCUS_REACH_W = 2.0          # the parabola through focus over this many W either side
FIT_RMS = 0.2                # a strip's edge fit worse than this (of its step) isn't used, more
#                              for a color whose best fits are worse (`fit_relax`: red, in the dark)
CLEAN_RMS = 0.05             # a clean step at focus: its fit within this (of its step) ...
SHARP_RMS = 0.02             # ... for sharp edges, whose best 10 % fit within about this. Softer
#                              edges (heavy diffraction, noise) fit worse; the limit, and the
#                              flatness limit of `mtf.clean`, grow with the series' best fits
MAX_LEVEL = 1.5              # a profile with a sample beyond this (of its rise) isn't clean:
#                              its levels at the window's ends nearly met, and scaling between
#                              them blew it up. A few such spikes spoil any average they are in
DOF_PER_W = 2.4              # a depth of field is about this many W (diffraction and defocus)
RESERVE_BYTES = 1 << 30      # memory left free for everything else
PASS1_BYTES_PER_PIXEL = 48   # a frame's working memory in pass 1, about
PASS2_BYTES_PER_PIXEL = 24   # ... and in pass 2
CHUNK = 4096                 # sites analyzed at a time
SURFACE_SITES = 50           # a focus surface needs this many edges' focus (`_focus_surface`)
SURFACE_REJECT = 3.0         # ... and leaves out those this many robust sigmas from it
RIDGE_NOISE = 2.0            # an edge point's fine gradient at least this many times the noise
COMPARE_FRAMES = 4           # frames compared with the ones before them per job
PASS1 = "pass1"
BANDS = ".bands.npz"


class StripsError(series.SeriesError):
    pass


# ---- memory and processes ----------------------------------------------------------------------

def _noise(g: np.ndarray) -> float:
    """A frame's pixel noise: the robust spread of what a light blur takes away."""
    sub = g[::2, ::2]
    hp = sub - cv2.GaussianBlur(sub, (0, 0), 1.0)
    return float(1.4826 * np.median(np.abs(hp - np.median(hp))))


def threads(count: int) -> None:
    """Run this process's image work (OpenCV, the compiled loops, EXR reading) on `count`
    threads."""
    import OpenEXR

    cv2.setNumThreads(count)
    numba.set_num_threads(max(1, min(count, numba.config.NUMBA_NUM_THREADS)))
    OpenEXR.set_global_thread_count(count)


_BLAS_THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


@contextmanager
def pool(workers: int):
    """A map over jobs, in order: in processes, or here for one. Each process gets its share of
    the processor's threads, and numpy's linear algebra one (it sets aside memory for every
    thread it may use, over half a gigabyte a process on a large processor, and the jobs make no
    use of it)."""
    if workers <= 1:
        threads(os.cpu_count() or 1)
        yield map
        return
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    share = max(1, (os.cpu_count() or 1) // workers)
    blas = {k: os.environ.get(k) for k in _BLAS_THREADS}
    os.environ.update({k: "1" for k in _BLAS_THREADS})
    try:
        # started fresh ("spawn", as on Windows and macOS): a forked child of a process whose
        # OpenMP threads (OpenCV, the compiled loops) are running can hang
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=threads, initargs=(share,)) as ex:
            yield ex.map
    finally:
        for k, v in blas.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def free_bytes() -> int:
    """Physical memory free now, less RESERVE_BYTES; a few GB if it can't be told."""
    try:
        if os.name == "nt":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            ("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong),
                            ("page_total", ctypes.c_ulonglong), ("page_free", ctypes.c_ulonglong),
                            ("virtual_total", ctypes.c_ulonglong),
                            ("virtual_free", ctypes.c_ulonglong), ("extended", ctypes.c_ulonglong)]

            s = Status()
            s.length = ctypes.sizeof(Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
                return max(int(s.free) - RESERVE_BYTES, 0)
        else:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return max(int(line.split()[1]) * 1024 - RESERVE_BYTES, 0)
    except (AttributeError, OSError, ValueError):
        pass
    return 3 << 30


def processes(jobs: int, job_bytes: int, limit: int | None = None) -> int:
    """How many jobs to run at once: no more than help (one per two processor cores, and the
    jobs there are) and no more than fit in the memory free."""
    if limit:
        return max(1, min(jobs, limit))
    cores = max(1, (os.cpu_count() or 2) // 2)
    return max(1, min(jobs, cores, free_bytes() // max(job_bytes, 1)))


# ---- pass 1 ------------------------------------------------------------------------------------

def folder_for(frames_folder: Path) -> Path:
    """A series' strips folder: in the folder holding its frames (target1/strips), or beside
    the frames folder of a set laid out before (target1/frames)."""
    folder = Path(frames_folder)
    return (folder.parent if folder.name == "frames" else folder) / "strips"


def _level(g: np.ndarray, f: int) -> np.ndarray:
    """g at 1/f size, each pixel the mean of an f x f block (the edge columns and rows that don't
    fill a block left out)."""
    if f == 1:
        return g
    h, w = g.shape[:2]
    return cv2.resize(g[:h // f * f, :w // f * f], (w // f, h // f),
                      interpolation=cv2.INTER_AREA)


def to_full(v, f: int):
    """A level's px to the full frame's (pixel centers)."""
    return v * f + (f - 1) / 2


def to_level(v, f: int):
    return (v - (f - 1) / 2) / f


def edge_widths(g: np.ndarray):
    """A plane's edge points and the blur along each one's normal, from the gradient at two
    scales (`blur.py`): the ridge pixels of the fine gradient, strong against their
    neighborhood, the image's strongest edges and its noise (`kernels.ridges`), and at each its
    sub-pixel position, unit normal, the fine gradient's peak, sigma^2 (px^2) and whether it is a
    clean step, its two scale pairs agreeing (`kernels.widths`). (column, row of the ridge pixel,
    x, y, nx, ny, peak, s2, good), in the plane's px."""
    noise = _noise(g)
    fine = cv2.GaussianBlur(g, (0, 0), blur.SCALE_A)
    ma = kernels.magnitude(fine)
    del fine
    coarse = cv2.GaussianBlur(g, (0, 0), blur.SCALE_B)
    local = cv2.dilate(ma, np.ones((31, 31), np.uint8))
    strong = blur.GLOBAL_EDGE_REL * float(np.percentile(ma[::4, ::4], 99.9))
    mask = kernels.ridges(ma, coarse, local, max(RIDGE_NOISE * noise, strong), 0.3,
                          blur.EDGE_MARGIN)
    ys, xs = np.nonzero(mask)
    mid = cv2.GaussianBlur(g, (0, 0), blur.SCALE_MID)
    v = blur.STENCIL_VAR
    nx, ny, xo, yo, pa, s2, good = kernels.widths(
        ma, coarse, mid, xs.astype(np.int32), ys.astype(np.int32), blur.SCALE_A ** 2 + v,
        blur.SCALE_B ** 2 + v, blur.SCALE_MID ** 2 + v, blur.STEP_TOLERANCE, blur.STEP_FLOOR)
    return xs, ys, xo, yo, nx, ny, pa, s2, good


def _level_points(g: np.ndarray, f: int) -> dict:
    """One level's edge points (`edge_widths`) and its cells: per cell its strongest edge's
    strength (the fine gradient's peak) and the median width (sigma^2) of its strong points (at
    least half that strength, a clean step); the strong points, positions in full-frame px."""
    h, w = g.shape
    gw, gh = -(-w // CELL), -(-h // CELL)
    cs2 = np.full(gw * gh, np.nan, np.float16)
    cpa = np.zeros(gw * gh, np.float32)
    empty = {f"x{f}": np.zeros(0, np.float32), f"y{f}": np.zeros(0, np.float32),
             f"a{f}": np.zeros(0, np.float16), f"s{f}": np.zeros(0, np.float16),
             f"p{f}": np.zeros(0, np.float32), f"c{f}": np.zeros(0, np.int32),
             f"cs{f}": cs2, f"cp{f}": cpa, f"g{f}": np.array([gw, gh], np.int32)}
    if min(h, w) < 4 * blur.EDGE_MARGIN:
        return empty
    xs, ys, xo, yo, nx, ny, pa, s2, good = edge_widths(g)
    keep = np.nonzero(good)[0]
    if len(keep) == 0:
        return empty
    cell = ((ys[keep] // CELL) * gw + xs[keep] // CELL).astype(np.int32)
    np.maximum.at(cpa, cell, pa[keep])
    sel = pa[keep] >= 0.5 * cpa[cell]
    idx, cell = keep[sel], cell[sel]
    order = np.lexsort((s2[idx], cell))
    cs, first, count = np.unique(cell[order], return_index=True, return_counts=True)
    cs2[cs] = s2[idx][order][first + (count - 1) // 2]
    return {f"x{f}": to_full(xo[idx], f).astype(np.float32),
            f"y{f}": to_full(yo[idx], f).astype(np.float32),
            f"a{f}": np.arctan2(ny[idx], nx[idx]).astype(np.float16),
            f"s{f}": s2[idx].astype(np.float16), f"p{f}": pa[idx].astype(np.float32),
            f"c{f}": cell, f"cs{f}": cs2, f"cp{f}": cpa,
            f"g{f}": np.array([gw, gh], np.int32)}


def _pass1_frame(job) -> tuple[int, int, int]:
    """One frame of pass 1 (for a worker process): its levels' edges and cells, and the bands it
    is compared on, written to its files. Returns (frame, width, height)."""
    k, path, folder = job
    px = io.read_pixels(path)
    h, w = px.shape[:2]
    g = kernels.gray(px, *series.GRAY)
    del px
    out = {}
    bands = {}
    for f in LEVELS:
        gl = _level(g, f)
        out.update(_level_points(gl, f))
        if f in (1, 4) and min(gl.shape) >= 64:
            img, small = align.bands(gl)
            bands[f"i{f}"], bands[f"s{f}"] = img.astype(np.float16), small
    np.savez(folder / f"{k:06d}.npz", **out)
    np.savez(folder / f"{k:06d}{BANDS}", **bands)
    return k, w, h


def _compare(job) -> list:
    """Frames first..last-1 compared with the frames align.LINKS before each, on level f's bands:
    (i, j, plausible, motion in full-frame px) per comparison."""
    folder, w, h, first, last, f = job
    wl, hl = w // f, h // f
    prepared: dict[int, align.Prepared] = {}
    out = []
    for k in range(max(0, first - max(align.LINKS)), last):
        with np.load(folder / f"{k:06d}{BANDS}") as z:
            if f"i{f}" not in z:
                return out
            prepared[k] = align.Prepared(band=(z[f"i{f}"], z[f"s{f}"]), size=(wl, hl))
        if k >= first:
            for d in align.LINKS:
                if k - d in prepared:
                    m, residual = align.motion(prepared[k - d], prepared[k])
                    m = np.array(m, float)
                    m[[0, 1, 5, 6]] *= f
                    out.append((k - d, k, bool(align.plausible(m, residual, w)),
                                [float(v) for v in m]))
        prepared.pop(k - max(align.LINKS), None)
    return out


def _pass1_settings(frames: list[Path]) -> dict:
    return {"version": VERSION, "signature": series._signature(frames), "frames": len(frames),
            "levels": list(LEVELS), "cell": CELL}


def pass1(items: list[tuple[Path, list[Path]]], say=lambda *_: None,
          limit: int | None = None) -> None:
    """Pass 1 for the series `items` ((frames folder, frames) each) not done before with these
    frames: every frame read once, in parallel; then each compared with the few before it, at
    full and at quarter size."""
    todo = []
    for frames_folder, frames in items:
        folder = folder_for(frames_folder) / PASS1
        try:
            d = json.loads((folder / "pass1.json").read_text(encoding="utf-8"))
            if all(d.get(k) == v for k, v in _pass1_settings(frames).items()):
                continue
        except (OSError, ValueError):
            pass
        folder.mkdir(parents=True, exist_ok=True)
        for old in [*folder.glob("*.npz"), folder / "pass1.json"]:
            old.unlink(missing_ok=True)
        todo.append((folder, frames))
    if not todo:
        return
    w, h = max((io.size(fr[0]) for _, fr in todo), key=lambda s: s[0] * s[1])
    jobs = [(k, Path(p), folder) for folder, frames in todo for k, p in enumerate(frames)]
    n = processes(len(jobs), PASS1_BYTES_PER_PIXEL * w * h, limit)
    say(f"  pass 1: reading {len(jobs)} frames, {n} at a time...")
    sizes = {}
    with pool(n) as run:
        for (k, _, folder), (_, fw, fh) in zip(jobs, run(_pass1_frame, jobs), strict=True):
            sizes.setdefault(folder, (fw, fh))
            if sizes[folder] != (fw, fh):
                raise StripsError(f"{folder.parent.parent}: frame {k + 1} is {fw} x {fh} px but "
                                  f"the first is {sizes[folder][0]} x {sizes[folder][1]}")
        tasks = [(folder, *sizes[folder], a, min(a + COMPARE_FRAMES, len(frames)), f)
                 for folder, frames in todo for f in (1, 4)
                 for a in range(0, len(frames), COMPARE_FRAMES)]
        found: dict = {}
        for task, part in zip(tasks, run(_compare, tasks), strict=True):
            found.setdefault((task[0], task[5]), []).extend(part)
    for folder, frames in todo:
        for old in folder.glob(f"*{BANDS}"):
            old.unlink()
        fw, fh = sizes[folder]
        d = _pass1_settings(frames)
        d.update(width=fw, height=fh)
        for f in (1, 4):
            part = found.get((folder, f), [])
            d[f"links{f}"] = [[i, j, *m] for i, j, ok, m in part if ok]
            d[f"tried{f}"] = len(part)
        (folder / "pass1.json").write_text(json.dumps(d), encoding="utf-8")


# ---- after pass 1: the series' survey ----------------------------------------------------------

@dataclass
class Survey:
    """What pass 1 found in a series."""

    folder: Path                 # its pass 1 files
    frames: int
    width: int
    height: int
    level: int                   # the working level (1/level size)
    b: float                     # the blur scale at the working level, px of it
    w_frames: float              # the focus width W, frames (0 for a single image)
    cells: int                   # cells across at the working level
    focus: np.ndarray            # per cell its rough focus, frames (nan: none)
    strength: np.ndarray         # ... and its strongest edge's strength
    usable: np.ndarray           # ... and whether it gives sites
    motion: np.ndarray           # per frame (n, 4), against the reference (`align.path`)
    reference: int
    tried: int                   # comparisons made and kept
    kept: int
    registered: bool = False     # its cells are the frames' cells moved to the reference's

    @property
    def dof_frames(self) -> float:
        return DOF_PER_W * self.w_frames


def _reference_cells(grid: tuple[int, int], f: int, motion, width: int, height: int
                     ) -> np.ndarray:
    """For each cell of a frame (at level `f`), the cell of the reference frame it is at, given
    the frame's `motion` (-1: outside the frame)."""
    gw, gh = grid
    cx = to_full((np.arange(gw) + 0.5) * CELL, f)
    cy = to_full((np.arange(gh) + 0.5) * CELL, f)
    xx, yy = np.meshgrid(cx, cy)
    x, y = _to_reference(xx.ravel(), yy.ravel(), motion, width, height)
    return _cell_index(x, y, grid, f)


def _cell_index(x, y, grid: tuple[int, int], f: int) -> np.ndarray:
    """The cell (flat index, -1 outside the grid) of full-frame points `x`, `y`."""
    gw, gh = grid
    i = np.floor(to_level(np.asarray(x, float), f) / CELL).astype(np.int64)
    j = np.floor(to_level(np.asarray(y, float), f) / CELL).astype(np.int64)
    out = j * gw + i
    out[(i < 0) | (i >= gw) | (j < 0) | (j >= gh)] = -1
    return out


def _columns(folder: Path, n: int, register: tuple | None = None):
    """Per level, the sharpness table (columns, cells): each column the narrowest strong width
    over its frames (frames merged when there are more than MAX_COLUMNS), and the cells'
    strongest strength over all frames; and frames per column. A cell's width in a frame counts
    only where its edge there is at least FRAME_EDGE_REL of its strongest edge in any frame: a
    frame far from a cell's focus has no edge there, only noise, whose ridges are narrow and
    would otherwise be taken for the sharpest edges. With `register` (the frames' motion, and
    the frame's width and height) each frame's cells are moved to where they are in the
    reference frame first, so that a cell is the same part of the target in every frame: where
    the frames move by more than a cell, the unregistered cells see an edge in too few frames."""
    per = max(1, math.ceil(n / MAX_COLUMNS))
    ncol = math.ceil(n / per)
    s2: dict[int, np.ndarray] = {}
    pa: dict[int, np.ndarray] = {}
    grid: dict[int, tuple[int, int]] = {}
    for strongest in (True, False):          # the cells' strongest edges first, then the widths
        for k in range(n):
            with np.load(folder / f"{k:06d}.npz") as z:
                for f in LEVELS:
                    cs = z[f"cs{f}"].astype(np.float32)
                    cp = z[f"cp{f}"]
                    if f not in s2:
                        s2[f] = np.full((ncol, len(cs)), np.nan, np.float32)
                        pa[f] = np.zeros(len(cs), np.float32)
                        gw, gh = (int(v) for v in z[f"g{f}"])
                        grid[f] = (gw, gh)
                    col = k // per
                    if register is None:
                        if strongest:
                            pa[f] = np.maximum(pa[f], cp)
                        else:
                            s2[f][col] = np.fmin(s2[f][col], np.where(
                                cp >= FRAME_EDGE_REL * pa[f], cs, np.nan))
                        continue
                    to = _reference_cells(grid[f], f, register[0][k], register[1], register[2])
                    inside = to >= 0
                    if strongest:
                        np.maximum.at(pa[f], to[inside], cp[inside])
                    else:
                        keep = inside.copy()
                        keep[inside] = cp[inside] >= FRAME_EDGE_REL * pa[f][to[inside]]
                        np.fmin.at(s2[f][col], to[keep], cs[keep])
    return s2, pa, grid, per


def _focus_per_cell(s2: np.ndarray, per: int):
    """Per cell (columns of s2): its narrowest column, refined by a parabola through it and its
    neighbors, in frames; and its half-width through focus in frames: how far either side its
    width^2 first rises past min + max(min, 1 px^2) (nan where either side never does)."""
    ncol, nc = s2.shape
    with np.errstate(invalid="ignore", all="ignore"):
        smin = np.nanmin(np.where(np.isfinite(s2), s2, np.inf), axis=0)
    smin[~np.isfinite(smin)] = np.nan
    has = np.isfinite(smin)
    j = np.argmin(np.where(np.isfinite(s2), s2, np.inf), axis=0)
    cols = np.arange(nc)
    left = s2[np.clip(j - 1, 0, ncol - 1), cols]
    mid = s2[j, cols]
    right = s2[np.clip(j + 1, 0, ncol - 1), cols]
    den = left - 2 * mid + right
    ok = (j > 0) & (j < ncol - 1) & np.isfinite(den) & (den > 0)
    delta = np.where(ok, np.clip(0.5 * (left - right) / np.where(ok, den, 1), -0.5, 0.5), 0.0)
    focus = np.where(has, (j + delta) * per + (per - 1) / 2, np.nan)
    thr = smin + np.maximum(smin, 1.0)
    above = np.isfinite(s2) & (s2 > thr[None, :])
    rows = np.arange(ncol)[:, None]
    lmask = above & (rows < j[None, :])
    rmask = above & (rows > j[None, :])
    lpos = np.where(lmask.any(0), ncol - 1 - np.argmax(lmask[::-1], axis=0), -1)
    rpos = np.where(rmask.any(0), np.argmax(rmask, axis=0), -1)
    half = np.where((lpos >= 0) & (rpos >= 0), (rpos - lpos) / 2 - 0.5, np.nan) * per
    return focus, smin, half, np.isfinite(s2).sum(0)


def survey(frames_folder: Path, n: int, free_scale: bool = False) -> Survey:
    """The series' survey from its pass 1 files (`Survey`). `free_scale`: the frames' scale
    needn't lie on a straight line over them (steps of unknown, uneven size)."""
    folder = folder_for(frames_folder) / PASS1
    d = json.loads((folder / "pass1.json").read_text(encoding="utf-8"))
    w, h = int(d["width"]), int(d["height"])
    s2, pa, grid, per = _columns(folder, n)
    choice = _choose(s2, pa, per)
    if choice is None:
        raise StripsError(f"{frames_folder}: no sharp edges at any size: the target needs sharp "
                          "edges, and the series must pass through focus")
    f, b, focus, half, usable, strong = choice
    wf, ref = _width_and_reference(n, focus, half, strong)
    motion = np.zeros((n, 4))
    tried = kept = 0
    registered = False
    if n > 1:
        key = 4 if f >= 4 else 1
        all_links = [(int(a), int(c), np.array(m)) for a, c, *m in d[f"links{key}"]]
        links = [c for c in all_links if c[1] - c[0] in set(align.gaps(DOF_PER_W * wf))]
        tried, kept = int(d[f"tried{key}"]), len(links)
        motion = _path(n, links, ref, w, h, DOF_PER_W * wf, free_scale)
        # Where the frames move by many cells, a cell isn't the same part of the target in each
        # of them and sees an edge in too few: tabulate again with the cells registered.
        if max(align.reach(m, w, h) for m in motion) > REGISTER_CELLS * CELL * f:
            s2, pa, grid, per = _columns(folder, n, (motion, w, h))
            again = _choose(s2, pa, per)
            registered = again is not None
            if registered:
                f, b, focus, half, usable, strong = again
                wf, _ = _width_and_reference(n, focus, half, strong)
                links = [c for c in all_links if c[1] - c[0] in set(align.gaps(DOF_PER_W * wf))]
                tried, kept = int(d[f"tried{key}"]), len(links)
                motion = _path(n, links, ref, w, h, DOF_PER_W * wf, free_scale)
    return Survey(folder, n, w, h, f, b, wf, grid[f][0], focus, pa[f], usable, motion, ref,
                  tried, kept, registered)


def _choose(s2: dict, pa: dict, per: int):
    """The working level (the finest whose strong cells' narrowest width is MAX_LEVEL_B or less)
    and its cells: (level, b, focus, half-width, usable, strong), or None."""
    for f in LEVELS:
        focus, smin, half, seen = _focus_per_cell(s2[f], per)
        valid = np.isfinite(smin) & (seen >= min(3, s2[f].shape[0]))
        if valid.sum() < MIN_STRONG_CELLS:
            continue
        top = float(np.percentile(pa[f][valid], 99))
        strong = valid & (pa[f] >= STRONG_CELL * top)
        if strong.sum() < MIN_STRONG_CELLS:
            continue
        b = math.sqrt(max(float(np.median(smin[strong])), 0.01))
        if b <= MAX_LEVEL_B:
            return f, b, focus, half, valid & (pa[f] >= WEAK_CELL * top), strong
    return None


def _width_and_reference(n: int, focus, half, strong) -> tuple[float, int]:
    """The focus width W (frames) and the reference frame (the median rough focus) of a series."""
    wf = float(np.nanmedian(half[strong])) if n > 1 and np.isfinite(half[strong]).any() else (
        0.0 if n == 1 else max(n / 6, 1.0))
    ref = int(np.clip(round(float(np.nanmedian(focus[strong]))), 0, n - 1)) if n > 1 else 0
    return wf, ref


def _path(n, links, ref, width, height, dof, free_scale=False):
    """The frames' motion: the path through the comparisons (`align.path`), its change of scale
    held to a line (or, with `free_scale`, each frame's own), and frames no comparison reaches
    given the nearest one's motion."""
    reach = max(align.SCALE_DOF * dof, align.SCALE_FRAMES)
    links, slope = align.on_scale_line(links, ref, reach, width, free_scale)
    mo = align.path(n, links, ref, max(width, height) / 2)
    if free_scale:
        mo[:, 3] = 0.0                       # no rotation
    else:
        mo = align.linear_scale(mo, slope, ref)
    linked = sorted({ref} | {i for i, _, _ in links} | {j for _, j, _ in links})
    for k in range(n):
        if k not in linked:
            mo[k] = mo[min(linked, key=lambda q: (abs(q - k), q))]
    return mo


def _to_reference(x, y, m, w, h):
    """Points of a frame (full px) where they are in the reference frame."""
    cx, cy = (w - 1) / 2, (h - 1) / 2
    return cx + (x - cx - m[0]) / (1 + m[2]), cy + (y - cy - m[1]) / (1 + m[2])


def _to_frame(x, y, m, w, h):
    cx, cy = (w - 1) / 2, (h - 1) / 2
    return x + m[..., 0] + m[..., 2] * (x - cx), y + m[..., 1] + m[..., 2] * (y - cy)


def candidates(sv: Survey) -> dict:
    """The series' sites, in the order they are taken: each usable cell's strong edge points in
    the frame nearest its rough focus, in the reference frame, one per SITE_SPACING px of the
    working level (the strongest), at most SITE_BUDGET. They depend on the series alone, so
    its strips do too; a measurement takes as many from the start as its share of the budget
    (`allocate`)."""
    f = sv.level
    keep = np.nonzero(sv.usable)[0]
    frame_of = np.clip(np.round(sv.focus[keep]), 0, sv.frames - 1).astype(int)
    parts = []
    for k in np.unique(frame_of):
        cells = keep[frame_of == k]
        with np.load(sv.folder / f"{k:06d}.npz") as z:
            px, py = z[f"x{f}"].astype(float), z[f"y{f}"].astype(float)
            if sv.registered:             # the cells are the reference's: where its points fall
                px, py = _to_reference(px, py, sv.motion[k], sv.width, sv.height)
                c = _cell_index(px, py, tuple(int(v) for v in z[f"g{f}"]), f)
                sel = np.isin(c, cells)
                x, y = px[sel], py[sel]
            else:
                c = z[f"c{f}"]
                sel = np.isin(c, cells)
                if sel.any():
                    x, y = _to_reference(px[sel], py[sel], sv.motion[k], sv.width, sv.height)
            if not sel.any():
                continue
            parts.append((x, y, z[f"a{f}"][sel].astype(np.float32), z[f"p{f}"][sel], c[sel]))
    if not parts:
        return {k: np.zeros(0) for k in ("x", "y", "angle", "strength", "cell")}
    x, y, a, p, c = (np.concatenate(v) for v in zip(*parts, strict=True))
    step = SITE_SPACING * f
    key = np.floor(y / step).astype(np.int64) * 1_000_003 + np.floor(x / step).astype(np.int64)
    order = np.lexsort((-p, key))
    first = np.ones(len(order), bool)
    first[1:] = key[order][1:] != key[order][:-1]
    pick = order[first]
    # the order sites are taken in: every cell's strongest, then every cell's second, and so on
    # (cells in a fixed shuffled order), so any number of them taken from the start is spread
    # as evenly as the cells allow
    by_cell = np.lexsort((-p[pick], c[pick]))
    _, start, counts = np.unique(c[pick][by_cell], return_index=True, return_counts=True)
    rank = np.empty(len(pick), np.int64)
    rank[by_cell] = np.arange(len(pick)) - np.repeat(start, counts)
    mix = (c[pick].astype(np.uint64) * np.uint64(2654435761)) % np.uint64(1 << 32)
    pick = pick[np.lexsort((mix, rank))][:SITE_BUDGET]
    return {"x": x[pick], "y": y[pick], "angle": a[pick], "strength": p[pick], "cell": c[pick]}


def allocate(counts: list[int], budget: int = SITE_BUDGET) -> list[int]:
    """Each series' share of the budget, in proportion to its candidates."""
    total = sum(counts)
    if total <= budget:
        return list(counts)
    return [int(budget * c // total) for c in counts]


# ---- pass 2 ------------------------------------------------------------------------------------

@dataclass
class Sites:
    """A series' sites and their strips: per site its place in the reference frame (full px),
    normal, rough focus and strength; per strip its site, frame and position in that frame
    (px of the working level), the strips sorted by site."""

    x: np.ndarray
    y: np.ndarray
    nx: np.ndarray
    ny: np.ndarray
    focus: np.ndarray
    strength: np.ndarray
    start: np.ndarray            # each site's first strip
    count: np.ndarray
    site: np.ndarray             # per strip
    frame: np.ndarray
    pos: np.ndarray              # (strips, 2)
    half: int                    # a strip's reach, px of the working level
    stride: int

    def arrays(self) -> dict:
        return {k: getattr(self, k) for k in ("x", "y", "nx", "ny", "focus", "strength",
                                                "start", "count", "site", "frame", "pos")} | {
            "half": np.int32(self.half), "stride": np.int32(self.stride)}

    def prefix(self, k: int) -> Sites:
        """The first k sites, and their strips (the first ones: they are sorted by site)."""
        if k >= len(self.x):
            return self
        end = int(self.start[k])
        return Sites(self.x[:k], self.y[:k], self.nx[:k], self.ny[:k], self.focus[:k],
                     self.strength[:k], self.start[:k], self.count[:k], self.site[:end],
                     self.frame[:end], self.pos[:end], self.half, self.stride)

    def digest(self) -> str:
        h = hashlib.sha1()
        for v in self.arrays().values():
            h.update(np.ascontiguousarray(v).tobytes())
        return h.hexdigest()


def plan_sites(sv: Survey, c: dict, window: float = mtf.HALF) -> Sites:
    """The sites' strips: frames within WINDOW_W W of each site's rough focus, on one
    grid of frames for the series (a stride, so no site has more than MAX_STRIP_FRAMES), and
    where the site is in each. Each reaches STRIP_B b either side of its edge, and at least
    STRIP_WINDOW times the MTF profiles' half width `window` (px): for a very sharp edge
    20 b is less than the profile window, which would then have empty bins at its ends."""
    f, n = sv.level, sv.frames
    x, y = c["x"], c["y"]
    a = c["angle"].astype(float)
    nx, ny = np.cos(a), np.sin(a)
    cell_focus = sv.focus[c["cell"]]
    if n == 1:
        stride, lo, hi = 1, np.zeros(len(x), int), np.zeros(len(x), int)
    else:
        reach = WINDOW_W * sv.w_frames
        stride = max(1, math.ceil((2 * reach + 1) / MAX_STRIP_FRAMES))
        reach = max(reach, 2.5 * stride)
        lo = np.clip(np.ceil((cell_focus - reach) / stride), 0, None).astype(int) * stride
        hi = np.minimum(np.floor((cell_focus + reach) / stride).astype(int) * stride,
                        (n - 1) // stride * stride)
    count = np.maximum((hi - lo) // stride + 1, 0)
    start = np.r_[0, np.cumsum(count)[:-1]]
    site = np.repeat(np.arange(len(x)), count)
    frame = (np.repeat(lo, count) + (np.arange(count.sum()) - np.repeat(start, count)) * stride)
    xf, yf = _to_frame(x[site], y[site], sv.motion[frame], sv.width, sv.height)
    pos = np.c_[to_level(xf, f), to_level(yf, f)]
    half = max(int(math.ceil(STRIP_B * sv.b)), int(math.ceil(STRIP_WINDOW * window / f)))
    return Sites(x, y, nx.astype(np.float32), ny.astype(np.float32),
                 cell_focus.astype(np.float32), c["strength"].astype(np.float32),
                 start, count, site, frame.astype(np.int32), pos, half, stride)


def _pass2_frame(job) -> int:
    """One frame of pass 2 (for a worker process): its strips, written into the series' file."""
    path, f, idx, pos, nrm, half, strips_path = job
    px = io.read_pixels(path).astype(np.float32)
    img = np.ascontiguousarray(_level(px, f), np.float32)
    del px
    out = kernels.band_sample(img, pos, nrm, half)
    mm = np.load(strips_path, mmap_mode="r+")
    mm[idx] = out.astype(np.float16)
    mm.flush()
    del mm
    return len(idx)


def _strips_settings(frames: list[Path], sv: Survey, sites: Sites) -> dict:
    return {"version": VERSION, "signature": series._signature(frames), "level": sv.level,
            "half": sites.half, "sites": sites.digest()}


def pass2(work: list[tuple[Path, list[Path], Survey, Sites]], say=lambda *_: None,
          limit: int | None = None) -> None:
    """Pass 2 for the series `work` ((frames folder, frames, survey, sites) each) not done before
    with these sites: only the frames some strip needs, read once each, in parallel."""
    jobs = []
    sizes = []
    made = []                           # (the strips file as made, where it belongs)
    # Each frame's rows are scattered through the series' file, and the workers write and flush
    # them through a memory map. That is slow on a network drive, and can fail there (WinError 59),
    # so the file is made in a local temporary folder and copied to the series' folder in one go.
    with tempfile.TemporaryDirectory(prefix="lenstuner-") as tmp:
        for frames_folder, frames, sv, sites in work:
            folder = folder_for(frames_folder)
            want = _strips_settings(frames, sv, sites)
            try:
                d = json.loads((folder / "strips.json").read_text(encoding="utf-8"))
                if d == want and (folder / "strips.npy").is_file():
                    continue
            except (OSError, ValueError):
                pass
            (folder / "strips.json").unlink(missing_ok=True)
            s = 2 * sites.half + 1
            local = Path(tmp) / f"{len(made)}.npy"
            np.lib.format.open_memmap(local, mode="w+", dtype=np.float16,
                                      shape=(len(sites.site), s, 3, 3))
            made.append((local, folder / "strips.npy"))
            np.savez(folder / "sites.npz", **sites.arrays())
            nrm = np.c_[sites.nx, sites.ny].astype(np.float64)
            used = np.unique(sites.frame)
            for k in used:
                idx = np.nonzero(sites.frame == k)[0]
                jobs.append((Path(frames[k]), sv.level, idx, sites.pos[idx],
                             nrm[sites.site[idx]], sites.half, local))
            sizes.append(sv.width * sv.height)
            say(f"  {folder.parent.name}: pass 2 reads {len(used)} of {len(frames)} frames "
                f"for {len(sites.x)} sites")
            (folder / "pending.json").write_text(json.dumps(want), encoding="utf-8")
        if not jobs:
            return
        n = processes(len(jobs), PASS2_BYTES_PER_PIXEL * max(sizes), limit)
        say(f"  pass 2: reading {len(jobs)} frames, {n} at a time...")
        with pool(n) as run:
            for _ in run(_pass2_frame, jobs):
                pass
        for local, final in made:
            shutil.copyfile(local, final)
    for frames_folder, *_ in work:
        folder = folder_for(frames_folder)
        pending = folder / "pending.json"
        if pending.is_file():
            pending.replace(folder / "strips.json")


# ---- the analysis ------------------------------------------------------------------------------

def analyze(frames_folder: Path, sv: Survey, sites: Sites, name: str, scale: tuple | None,
            grid: tuple[float, float]) -> tuple[series.SeriesResult, list[str]]:
    """A series measured from its strips (see the module's notes). `grid`: the MTF profiles'
    half width and sample spacing (`mtf.grid`). `scale`: (the subject's um
    per px, the focus step um, the wavelength um) to measure the NA, or None."""
    f, n, w, h = sv.level, sv.frames, sv.width, sv.height
    strips = np.load(folder_for(frames_folder) / "strips.npy", mmap_mode="r")
    ns, nslot = len(sites.x), len(sites.site)
    weights = np.array(series.GRAY, np.float64)
    fits = np.full((nslot, 3, 5), np.nan, np.float32)
    spread = np.full(nslot, np.nan, np.float32)
    nrm_site = np.c_[sites.nx, sites.ny].astype(np.float64)
    reach_spread = float(sites.half)
    for a in range(0, ns, CHUNK):
        b_ = min(a + CHUNK, ns)
        s0, s1 = int(sites.start[a]), int(sites.start[b_ - 1] + sites.count[b_ - 1])
        if s1 <= s0:
            continue
        arr = np.asarray(strips[s0:s1], np.float32)
        out, _, sp = kernels.strip_fits(arr, sites.pos[s0:s1].astype(np.float64),
                                        nrm_site[sites.site[s0:s1]], sites.half, sv.b,
                                        weights, reach_spread)
        fits[s0:s1] = out
        spread[s0:s1] = sp
    # each strip's widths^2 (px of the working level), gray's the colors' by their share of
    # gray's step; fits worse than FIT_RMS left out
    sig2 = fits[:, :, 1].astype(np.float64) ** 2
    relax_c = np.array([fit_relax(fits[:, c, 4]) for c in range(3)])    # per color: red is noisier
    bad = ~(fits[:, :, 4] <= FIT_RMS * relax_c[None, :])
    sig2[bad] = np.nan
    step = np.abs(fits[:, :, 3] - fits[:, :, 2]).astype(np.float64)
    share = weights[None, :] * np.where(bad, np.nan, step)
    with np.errstate(invalid="ignore"):
        gray2 = np.nansum(share * sig2, 1) / np.nansum(share, 1)
    gray2[np.isnan(sig2).any(1)] = np.nan
    y = np.c_[sig2, gray2]
    reach = max(FOCUS_REACH_W * sv.w_frames, 2 * sites.stride)
    v, y0, grow, verr, flag = kernels.focus_fits(sites.start.astype(np.int64),
                                                 sites.count.astype(np.int64),
                                                 sites.frame.astype(np.int64), y, reach, n)
    # each site's strip nearest gray's focus (its narrowest where there is none)
    slot_site = sites.site
    target = np.where(np.isfinite(v[:, 3]), v[:, 3], np.nan)
    narrow = np.where(np.isfinite(gray2), gray2, np.inf)
    dist = np.abs(sites.frame - target[slot_site])
    key = np.where(np.isfinite(dist), dist, narrow + 1e9)
    order = np.lexsort((key, slot_site))
    first = np.ones(nslot, bool)
    first[1:] = slot_site[order][1:] != slot_site[order][:-1]
    focus_slot = np.full(ns, -1)
    focus_slot[slot_site[order[first]]] = order[first]
    has = focus_slot >= 0
    fs = np.where(has, focus_slot, 0)
    fit_f = fits[fs]
    gstep = np.nansum(weights[None, :] * (fit_f[:, :, 3] - fit_f[:, :, 2]), 1)
    shares = weights[None, :] * np.abs(fit_f[:, :, 3] - fit_f[:, :, 2])
    with np.errstate(invalid="ignore"):
        cen = np.nansum(shares * fit_f[:, :, 0], 1) / np.nansum(shares, 1)
    narrowest = np.full(ns, np.inf)
    np.minimum.at(narrowest, slot_site, narrow)
    with np.errstate(invalid="ignore", divide="ignore"):
        sharp = np.abs(gstep) / np.sqrt(np.maximum(narrowest, 0.01))
    usable = has & np.isfinite(sharp) & np.isfinite(gray2[fs])
    ok = usable & (flag[:, 3] == 0)
    ends = usable & (flag[:, 3] == 2)
    # strong edges and real steps, against the series' own
    strong = usable.copy()
    if usable.any():
        strong &= sharp >= blur.GLOBAL_EDGE_REL * float(np.percentile(sharp[usable], 99.9))
        strong &= np.abs(gstep) >= mtf.MIN_CONTRAST * float(np.percentile(np.abs(gstep[usable]),
                                                                          90))
    at_ends = float((strong & ends).sum() / max((strong & (ok | ends)).sum(), 1))
    valid = strong & ok
    # where each site is: its place in the reference frame, moved to gray's edge at focus
    xs = sites.x + np.nan_to_num(cen) * f * sites.nx
    ys = sites.y + np.nan_to_num(cen) * f * sites.ny
    # the NA, from the line spread through focus (`aperture.py`)
    k_focus = sites.frame[fs]
    rho = np.hypot(xs - (w - 1) / 2, ys - (h - 1) / 2) / math.hypot(w / 2, h / 2)
    full_spread = spread.astype(np.float64) * f * f
    central = valid & (rho < aperture.SEED_RHO) & np.isfinite(full_spread[fs])
    if central.any():
        central &= sharp >= aperture.SEED_STRENGTH * float(np.percentile(sharp[valid], 99))
    sp, na_fit = _na(central, sites, fs, k_focus, full_spread, scale, sv, n)
    dof = sv.dof_frames if sv.w_frames > 0 else 1.0
    if na_fit is not None:
        um_per_px, step_um, wavelength_um = scale
        na = aperture.na(na_fit[0], um_per_px, step_um, sites.half * f * um_per_px,
                         wavelength_um)
        if np.isfinite(na):
            dof = wavelength_um / na ** 2 / step_um
    # off focus: far from the strongest edges around it (dust, or what isn't the target's surface)
    spare = None
    if n > 1:
        valid &= ~series._off_focus(xs, ys, v[:, 3], sharp, valid, w, h, dof, sites.nx,
                                    sites.ny)
        spare = _spare_range(v[:, 3], valid, n, dof)
    relax = fit_relax(fit_f[valid, 1, 4])
    clean = fit_f[:, 1, 4] <= CLEAN_RMS * relax
    rec = np.nonzero(valid & clean & np.isfinite(y0[:, 3]))[0]
    rate = float(np.nanmedian(grow[valid, 3])) * f * f if n > 1 and valid.any() else 0.0
    s2_full = y0[rec, 3] * f * f - (f * f - 1) / 12
    defocus2 = (np.nan_to_num(grow[rec, 3]) * (v[rec, 3] - k_focus[rec]) ** 2 * f * f
                if n > 1 else np.zeros(len(rec)))
    shift = (fit_f[rec, :, 0] - fit_f[rec, 1:2, 0]) * f
    good_c = fit_f[rec, :, 4] <= FIT_RMS * relax_c[None, :]
    shift_r = np.where(good_c[:, 0] & good_c[:, 1], shift[:, 0], np.nan).astype(np.float32)
    shift_b = np.where(good_c[:, 2] & good_c[:, 1], shift[:, 2], np.nan).astype(np.float32)
    # The MTF profiles are taken on the series' focus surface, not at each edge's own focus: a
    # stack takes each place from one depth, and an edge at its own focus would leave out the
    # blur astigmatism gives the other way (`_focus_surface`)
    pslot, on_surface = focus_slot[rec], np.ones(len(rec), bool)
    surface = _focus_surface(xs, ys, v[:, 3], valid, w, h) if n > 1 else None
    if surface is not None:
        at, gap = _slots_at(sites, surface[0](xs, ys))
        on_surface = np.isfinite(gap[rec])
        pslot = np.where(on_surface, at[rec], focus_slot[rec])
        defocus2 = np.where(on_surface, rate * np.nan_to_num(gap[rec]) ** 2, 0.0)
    fit_p = fits[pslot]
    pstep = np.nansum(weights[None, :] * (fit_p[:, :, 3] - fit_p[:, :, 2]), 1)
    profiles = _profiles(strips, sites, pslot, fits, weights, f, grid)
    con = pstep.astype(np.float32)
    flat = (fit_p[:, 1, 4] * np.abs(pstep)).astype(np.float32)
    res = series.SeriesResult(
        name, n, w, h, xs[rec].astype(np.float32), ys[rec].astype(np.float32),
        sites.nx[rec], sites.ny[rec], s2_full.astype(np.float32), shift_r, shift_b,
        profiles.astype(np.float16),
        mtf.clean(con, flat, np.zeros(len(rec), np.float32), relax) & ~blown_up(profiles)
        & on_surface,
        defocus2.astype(np.float32), None, at_ends, rate, spare, sp,
        na_fit[0] if na_fit else None, float(sites.half * f), grid[1], float(sv.w_frames),
        float(dof) if n > 1 else 0.0)
    if n > 1:
        all3 = valid & (flag[:, :3] == 0).all(1) & ~_near_corner(sites, sv.b * f)
        idx = np.nonzero(all3)[0]
        if len(idx):
            res.focus = {"x": xs[idx].astype(np.float32), "y": ys[idx].astype(np.float32),
                         "z": v[idx, :3].T.astype(np.float32),
                         "z_err": verr[idx, :3].T.astype(np.float32), "nx": sites.nx[idx],
                         "ny": sites.ny[idx], "frames": n}
    size = "full size" if f == 1 else f"1/{f} size"
    lines = [f"  {name}: worked at {size}, blur scale {sv.b * f:.2f} px, focus width "
             f"{sv.w_frames:.2f} frames; the frames moved up to "
             f"{max(align.reach(m, w, h) for m in sv.motion):.2f} px ({sv.kept} of {sv.tried} "
             f"comparisons kept)",
             f"  {name}: {ns} sites, {len(rec)} edges at focus"]
    if surface is not None:
        lines.append(f"  {name}: blur profiles on the focus surface, which the edges' own focus "
                     f"scatters about by {surface[1] / dof:.2f} depths of field (rms), "
                     f"{int(on_surface.sum())} of {len(rec)} edges reaching it")
    if n > 1 and sv.w_frames < 1.5:
        lines.append(f"  {name}: the step is coarse: about {sv.w_frames:.1f} frames across the "
                     "edges' focus; a finer step would measure focus better")
    return res, lines


def _spare_range(z, valid, n, dof) -> tuple[float, float] | None:
    """How far a series of `n` frames reaches past the focus `z` (frames) of its nearest and
    farthest edges, at its first and last ends, in depths of field (`dof` frames). The nearest
    and farthest are the 2nd and 98th percentiles of the valid edges' focus. None without valid
    edges."""
    if not valid.any():
        return None
    lo, hi = np.percentile(z[valid], [2, 98])
    return float(lo / dof), float((n - 1 - hi) / dof)


def _focus_surface(xs, ys, z, use, w, h):
    """The series' focus surface, frames: a tilted plane plus rho^2 and rho^4 about the frame's
    center (rho over the half diagonal), fitted to the focus of the edges `use` and again
    without those SURFACE_REJECT robust sigmas from it. A target is flat or nearly, so its
    edges' focus differs from the surface only by noise, the lens's field curvature (which the
    surface follows) and its astigmatism (the surface goes between the two). Returns (the
    surface as a function of x, y px; the edges' rms about it, frames), or None with fewer
    than SURFACE_SITES."""
    m = use & np.isfinite(z)
    if m.sum() < SURFACE_SITES:
        return None
    cx, cy, r = (w - 1) / 2, (h - 1) / 2, math.hypot(w / 2, h / 2)

    def basis(x, y):
        u, t = (np.asarray(x, float) - cx) / r, (np.asarray(y, float) - cy) / r
        q = u * u + t * t
        return np.c_[np.ones_like(u), u, t, q, q * q]

    a, zz = basis(xs[m], ys[m]), z[m].astype(np.float64)
    keep = np.ones(len(zz), bool)
    for _ in range(2):
        coef = np.linalg.lstsq(a[keep], zz[keep], rcond=None)[0]
        res = zz - a @ coef
        scale = 1.4826 * float(np.median(np.abs(res[keep] - np.median(res[keep]))))
        keep = np.abs(res) <= SURFACE_REJECT * max(scale, 1e-6)
    coef = np.linalg.lstsq(a[keep], zz[keep], rcond=None)[0]
    rms = float(np.sqrt(np.mean((zz[keep] - a[keep] @ coef) ** 2)))
    return (lambda x, y: basis(x, y) @ coef), rms


def _slots_at(sites: Sites, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per site, its strip nearest frame z (its surface's depth there) and how far that strip's
    frame is from it, frames; nan where z lies outside the site's strips (by more than half
    their stride)."""
    ns = len(sites.x)
    d = np.abs(sites.frame - z[sites.site])
    order = np.lexsort((d, sites.site))
    first = np.ones(len(order), bool)
    first[1:] = sites.site[order][1:] != sites.site[order][:-1]
    at = np.zeros(ns, int)
    gap = np.full(ns, np.nan)
    at[sites.site[order[first]]] = order[first]
    gap[sites.site[order[first]]] = d[order[first]]
    lo = np.full(ns, np.inf)
    hi = np.full(ns, -np.inf)
    np.minimum.at(lo, sites.site, sites.frame)
    np.maximum.at(hi, sites.site, sites.frame)
    inside = (z >= lo - sites.stride / 2) & (z <= hi + sites.stride / 2)
    gap[~inside] = np.nan
    return at, gap


NA_ROUNDS = 4                # the NA and the soft edges it leaves out, worked out in turn
CORNER_B = 8.0               # a site this many b from an edge running another way is at a corner
CORNER_COS = math.cos(math.radians(30))     # ... another way: normals over 30 degrees apart


def _near_corner(sites: Sites, b: float) -> np.ndarray:
    """Which sites are at a corner: within CORNER_B b (px) of a site whose edge runs another way.
    There a strip takes in the other edge too, more the further from focus, and that pulls the
    site's focus; so its focus isn't used (for field curvature, axial color and astigmatism).
    The sites at a corner are also every pair's nearest partner of the other kind, so they would
    weigh on the astigmatism far more than their number."""
    from scipy.spatial import cKDTree

    xy = np.c_[sites.x, sites.y]
    out = np.zeros(len(xy), bool)
    if len(xy) < 2:
        return out
    pairs = cKDTree(xy).query_pairs(CORNER_B * b, output_type="ndarray")
    if len(pairs):
        i, j = pairs[:, 0], pairs[:, 1]
        other = np.abs(sites.nx[i] * sites.nx[j] + sites.ny[i] * sites.ny[j]) < CORNER_COS
        out[i[other]] = True
        out[j[other]] = True
    return out


def _na(central, sites: Sites, focus_slot, k_focus, spread, scale, sv: Survey, n: int):
    """The line spread against focus of the central strong edges that are sharp at focus, and
    the NA it gives (`aperture.curvature`; None without one). An edge is too soft to measure it
    when its line spread at focus is over aperture.SOFT_U2 blur scales squared, the blur scale
    being the optics' (wavelength over 2 NA, in px), not the edges': a soft target (text on
    paper) reads soft against what the lens can do. The NA isn't known until measured, so it is
    first measured from every central edge, then again from those sharp at that NA, until it
    settles."""
    at_focus = spread[focus_slot]
    if not scale or n == 1:
        return _spread(central, sites, k_focus, spread, 0), None
    um_per_px, step_um, wavelength_um = scale
    window = sites.half * sv.level * um_per_px      # the spread's reach, um at the subject
    dof = max(sv.dof_frames, 1.0) if sv.w_frames > 0 else 1.0
    seeds, soft = central, 0
    fit = None
    na_prev = None
    for _ in range(NA_ROUNDS):
        sp = _spread(seeds, sites, k_focus, spread, soft)
        fit = aperture.curvature(sp, um_per_px, step_um, wavelength_um, dof, window)
        if fit is None:
            return sp, None
        na = aperture.na(fit[0], um_per_px, step_um, window, wavelength_um)
        if not np.isfinite(na):
            return sp, None
        if na_prev is not None and abs(na - na_prev) < 0.005 * na:
            break
        na_prev = na
        u = wavelength_um / (2 * na * um_per_px)
        sharp = at_focus <= aperture.SOFT_U2 * u * u
        seeds, soft = central & sharp, int((central & ~sharp).sum())
    return sp, fit


def _spread(seeds, sites: Sites, k_focus, spread, soft: int) -> aperture.Spread:
    """The seeds' line spread against their frame's offset from focus: the median at each offset
    with enough of them (`aperture.Spread`)."""
    sel = seeds[sites.site]
    off = (sites.frame - k_focus[sites.site])[sel]
    val = spread[sel]
    fin = np.isfinite(val)
    off, val = off[fin], val[fin]
    offsets, variance, counts = [], [], []
    for o in np.unique(off):
        m = off == o
        if m.sum() >= aperture.MIN_COUNT:
            offsets.append(float(o))
            variance.append(float(np.median(val[m])))
            counts.append(int(m.sum()))
    return aperture.Spread(np.array(offsets), np.array(variance), np.array(counts),
                           int(seeds.sum()), soft)


def fit_relax(rms: np.ndarray) -> float:
    """How much the clean-edge limits grow for a series whose edges at focus fit worse than
    sharp ones do (1 for sharp edges): the series' 10th percentile fit residual over SHARP_RMS."""
    rms = rms[np.isfinite(rms)]
    if len(rms) < 20:
        return 1.0
    return max(1.0, float(np.percentile(rms, 10)) / SHARP_RMS)


def blown_up(profiles: np.ndarray) -> np.ndarray:
    """Which profiles (n, ...) have a sample beyond MAX_LEVEL of their rise (nan: no sample)."""
    if not len(profiles):
        return np.zeros(0, bool)
    level = np.abs(np.where(np.isfinite(profiles), profiles, 0)).reshape(len(profiles), -1)
    return level.max(1, initial=0.0) > MAX_LEVEL


def _profiles(strips, sites: Sites, slots, fits, weights, f, grid) -> np.ndarray:
    """Each color's part of gray's MTF profile, on `grid` (half width and step, `mtf.grid`),
    from each strip `slots` (`kernels.strip_profiles`), (n, 3, mtf.SAMPLES)."""
    half, step = grid
    out = np.full((len(slots), 3, mtf.SAMPLES), np.nan, np.float32)
    nrm = np.c_[sites.nx, sites.ny].astype(np.float64)
    order = np.argsort(slots)
    for a in range(0, len(order), CHUNK):
        part = order[a:a + CHUNK]
        sl = slots[part]
        arr = np.asarray(strips[sl], np.float32)
        out[part] = kernels.strip_profiles(arr, sites.pos[sl].astype(np.float64),
                                           nrm[sites.site[sl]], sites.half,
                                           fits[sl].astype(np.float64), weights, float(f),
                                           -half, step, mtf.SAMPLES, mtf.flat_px(half))
    return out


# ---- a measurement's series --------------------------------------------------------------------

def measure_all(inputs: list[Path], jobs: list[list[Path]], labels: list[str], say,
                step_um: float | None, mag: float, sensor_mm: float, wavelength_um: float,
                limit: int | None = None, budget: int = SITE_BUDGET
                ) -> list[series.SeriesResult]:
    """Every input (a folder of frames) measured from its strips: pass 1 for all, each one's
    sites (`candidates`) and pass 2 for all, then each analyzed from as many of its sites as its
    share of the budget. `limit`: processes at once (default: as memory and cores allow); it
    never changes the result."""
    pass1(list(zip(inputs, jobs, strict=True)), say, limit)
    surveys = [survey(p, len(fr), step_um is None) for p, fr in zip(inputs, jobs, strict=True)]
    # one profile window for the measurement (its series' profiles are pooled): wide enough for
    # its softest series
    grid = mtf.grid(max(sv.b * sv.level for sv in surveys))
    cands = [candidates(sv) for sv in surveys]
    shares = allocate([len(c["x"]) for c in cands], budget)
    work = []
    for p, fr, sv, c, share, label in zip(inputs, jobs, surveys, cands, shares, labels,
                                         strict=True):
        if share == 0:
            raise StripsError(f"{label}: no edges sharp enough to measure")
        work.append((p, fr, sv, plan_sites(sv, c, grid[0])))
    pass2(work, say, limit)
    out = []
    for (p, _, sv, sites), label, share in zip(work, labels, shares, strict=True):
        from lenstuner.profile import Optics

        optics = Optics(mag, sensor_mm, sensor_mm * 1000 / sv.width, 0.1, wavelength_um)
        scale = (optics.subject_um_per_px, step_um, wavelength_um) if step_um else None
        r, lines = analyze(p, sv, sites.prefix(share), label, scale, grid)
        for line in lines:
            say(line)
        out.append(r)
    return out
