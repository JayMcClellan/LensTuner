"""Chart of one or more lens profiles: how each lens does against position in the image.

Every graph has one curve per lens: blur, astigmatism, lateral CA, axial CA, relative illumination
and field curvature (the last three only for profiles measured from focus series with their focus
step). Smaller is better on all of them but relative illumination, which is the standard measure and
reads the other way: 100 % is none of the light lost. The legend (one colored line per lens; one
lens: its name, centered) sits under the optional title on each portrait letter page, above two
stacked graphs with the same x axis. The graphs flow two to a page in that order, leaving out those
no lens has data for; relative illumination has a page of its own, with each lens's light map
(Light and Centering) under the graph. The chart is written as a PDF, and each graph on its own
as a PNG and a small JPG (at most 1024 px and 300 KB, the limits for posting on a forum) in a
`charts` folder beside it.
"""

from __future__ import annotations

import io
import math
import textwrap
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, PathPatch  # noqa: E402
from matplotlib.textpath import TextPath, text_to_path  # noqa: E402
from matplotlib.ticker import AutoLocator, ScalarFormatter  # noqa: E402
from matplotlib.transforms import Affine2D, Bbox, ScaledTranslation  # noqa: E402
from PIL import Image  # noqa: E402

from lenstuner import __version__, mtf  # noqa: E402
from lenstuner.curvature import depth_of_field_um  # noqa: E402
from lenstuner.profile import MAX_SIGMA_FACTOR, Profile  # noqa: E402

COLORS = ("#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860", "#da8bc3")
#: Line style and dot shape per lens, repeating after four, so curves still tell apart on a black
#: and white printout: solid, dashed, dotted, dash-dot.
LINE_STYLES = ("-", (0, (5, 3)), (0, (1, 2)), (0, (5, 2, 1, 2)))
MARKERS = ("o", "s", "^", "D")
SMALL_PT = 8               # the small labels inside the graphs: just readable in the 1024 px JPEG
MAG_MERGE = 0.10           # magnifications within this share of each other share their scales
REF_COLOR = "0.35"         # a reference line: thin, dashed, gray, named in a small legend
REF_STYLE = (0, (4, 3))
#: A white outline round small text inside a graph, so a curve passing behind does not hide it.
HALO = [patheffects.withStroke(linewidth=3, foreground="white")]
TWO_COLUMN_LEGEND_FROM = 1   # more entries than this: two half-width columns, smaller text
LEGEND_SMALL_PT = 8
HEADING_PT = 12           # one lens: its name, centered over the page, a size above the graphs'
HEADING_LINE_IN = 0.24    # ... and its line spacing
SAMPLE_IN = 0.5           # length of the line sample beside a legend entry, inches
#: Familiar sensor diagonals (mm), marked on the image-circle axis, which ends at the camera's own.
SENSOR_DIAGONALS = (("Micro 4/3", 21.6), ("APS-C", 28.3), ("Full Frame", 43.3))
FRAME_MATCH = 0.10        # a camera this close to a familiar size (relative) is named by it
FRAME_EDGE = 0.01         # ... and this close, the axis end itself is the mark (no dotted line)
BLUR_PER_SIGMA = mtf.BLUR_PER_SIGMA     # reported blur = 1 / (2 MTF50) = 2.67 sigma
MIN_DEPTH_TOP = 1.0       # the focus graphs reach at least this share of the depth of field:
#                           well under it is mostly noise, which drawn large looks like shape
BELOW_DIFFRACTION = 0.95   # the blur curve under this share of the Diffraction Limit line warns:
#                            a few percent is within what a blur is measured to
MIN_CA_TOP = 1.0          # the lateral CA graph reaches at least this many times the largest
#                           diffraction limit of its lenses (at the working NA): CA well
#                           under the finest blur the lens can give is minor, and drawn large
#                           it looks severe

PAGE = (8.5, 11.0)        # letter, portrait, inches
MARGINS = dict(left=0.9, right=0.0, top=0.55, bottom=0.45)     # right: set by the scale bars
RIGHT_PAD_IN = 0.12       # beyond the widest thing right of the graphs
BAR_TICK_IN = 0.1         # a scale bar's tick and the gap before its numbers
BAR_GAP_IN = 0.1          # between the graph and the first numbers, and between neighboring scales
DEPTH_BAR_GAP_IN = 0.15   # ... between a focus graph and its right-hand scale (numbers face out)
HEADING_GAP_IN = 0.08     # between neighboring right-aligned scale headings
UNIT_DY_PT = 3            # the unit under a zero: down (points); sideways it centers on the 0 label
SUBJECT_MM = "Subject mm"
SUBJECT_ROW_IN = 0.4      # each horizontal subject scale under the graphs
SUBJECT_LABEL_IN = 0.2    # the words Subject mm, under the lowest of them
SENSOR_DY_PT = 16         # the word Sensor, below a bar's zero: under its px and um units
PANEL_IN = 2.7            # height of each graph; less only when a long legend needs the room
PAD_IN = 0.12             # whitespace left around the chart in the PNG and JPEG
PNG_DPI = 200
JPEG_MAX_PX = 1024        # longest side
JPEG_MAX_BYTES = 300_000
EXTENSIONS = (".pdf", ".png", ".jpg", ".jpeg")
CHARTS_FOLDER = "charts"   # beside the PDF: each graph as a PNG and a JPG
UNITS = ("sensor", "subject")   # what the widths' main (left) axis reads in: chart.cfg's units
#: Each graph: its title, its type, and the label of its reference line. A width across the
#: image reads on the sensor (um and px), with um at the subject on the right, or with `units`
#: "subject" the other way round; a depth along the axis (the focus graphs) in depths of field,
#: with um at the subject on the right, one bar per NA; a share from 0 to 100 % has no other
#: scale.
WIDTH, DEPTH, FRACTION = "width", "depth", "fraction"
DIFFRACTION_LABEL = "Diffraction Limit"   # the reference line: at the lens's nominal NA (as
#                                          given, else the working one)
GRAPHS = {               # in page order: blur under the summary, relative illumination (with
    #                          the light maps), the two CA together, ...
    "blur": ("Blur", WIDTH, DIFFRACTION_LABEL),
    "relative_illumination": ("Relative Illumination", FRACTION, None),
    "lateral_ca": ("Lateral Chromatic Aberration", WIDTH, None),
    "axial_ca": ("Axial Chromatic Aberration", DEPTH, None),
    "astigmatism": ("Astigmatism", DEPTH, None),
    "field_curvature": ("Field Curvature", DEPTH, None),
}
GRAPH_ORDER = tuple(GRAPHS)


def nice_top(v: float) -> float:
    """Axis top: `v` plus a little headroom, rounded up to whole um (to 0.1 um below 1)."""
    step = 1.0 if v > 1 else 0.1
    return round(math.ceil(v * 1.03 / step - 1e-9) * step, 6) if v > 0 else step


def frame_marks(end: float) -> list[tuple[str, float, bool]]:
    """The familiar sensor sizes to mark on an image-circle axis that ends at `end` mm, as (label,
    x, dotted line?). A smaller familiar size gets a labeled dotted line. A familiar size within
    FRAME_MATCH of `end` that the axis doesn't pass (a bigger one, or the axis end itself) gets its
    label at the right edge, and no line. Anything else, such as a sensor well below Micro 4/3,
    gets nothing."""
    marks = []
    for label, d in SENSOR_DIAGONALS:
        if abs(d - end) <= FRAME_EDGE * end:
            marks.append((label, end, False))
        elif d < end:
            marks.append((label, d, True))
        elif d / end - 1 <= FRAME_MATCH:
            marks.append((label, end, False))
    return marks


def legend_text(p: Profile) -> str:
    """The name the user gave, or the profile's name with its nominal magnification and NA (as
    given, else as measured)."""
    o = p.optics
    return p.label or f"{p.name}: {o.nominal_magnification:g}x / {o.nominal_na:g}"


def _heading_lines(text: str, note: str = "") -> tuple[list[str], list[str], float]:
    """The heading's lines, its note's, and the inches they take."""
    chars = int((PAGE[0] - 2 * MARGINS["left"]) / (HEADING_PT * 0.0085))
    lines = _wrap(text, chars)
    notes = _wrap(note, int(chars * 1.2)) if note else []
    return lines, notes, HEADING_LINE_IN * len(lines) + 0.17 * len(notes)


def page_heading(fig, text: str, top_in: float | None = None, note: str = "") -> float:
    """A one-lens chart's legend, and the title of the pages after it: the lens's name centered
    on the page, in the first lens color, with an optional note under it. Returns the inches it
    takes from `top_in` (from the top of the page; the chart's top margin by default)."""
    h = fig.get_size_inches()[1]
    top = MARGINS["top"] if top_in is None else top_in
    lines, notes, used = _heading_lines(text, note)
    fig.text(0.5, 1 - top / h, "\n".join(lines), fontsize=HEADING_PT, color=COLORS[0],
             fontweight="bold", ha="center", va="top")
    if notes:
        fig.text(0.5, 1 - (top + HEADING_LINE_IN * len(lines)) / h, "\n".join(notes),
                 fontsize=HEADING_PT - 3, color=COLORS[0], ha="center", va="top")
    return used


def blur_curve(p: Profile):
    """The chart's blur curve, sigma in px as a function of rho: the blur of all edges whichever
    way they face, fitted (sigma^2 in 1, rho^2, rho^4 from 4 rings, rho^6 from 5) to the rings'
    own values, the chart's dots (`mtf.ring_dots`). Curve and dots are then one measure, and the
    dots' scatter about the curve shows the noise. Each dot counts by its error as a share of its
    own sigma^2, which a ring's measurement has (an equal error in sigma^2 would let the blurry
    corners of a steep field decide the fit, and leave the curve under the center's dots and over
    the middle's). The terms can't be negative, so the curve never falls toward the edge: blur
    doesn't get better toward the corners, and a free fit bends down after a jump between rings.
    The rho^6 term lets a field stay flat through the middle and still rise steeply at the edge.
    With fewer than two rings, the field model's radial and tangential blur averaged (in
    sigma^2)."""
    from scipy.optimize import nnls

    b = p.mtf50
    bins = p.chart_bins
    if len(bins) < 2:
        return lambda rho: np.sqrt(np.mean(np.square(b.sigmas_unclamped(rho)), 0))
    rho = np.array([r[0] for r in bins])
    s2 = np.array([r[1] ** 2 for r in bins])
    q = rho * rho
    cols = ([np.ones_like(q), q] + ([q * q] if len(bins) >= 4 else [])
            + ([q**3] if len(bins) >= 5 else []))
    weight = 1 / np.maximum(s2, 1e-12)                 # each dot's error, relative to its own
    coef = nnls(np.stack(cols, 1) * weight[:, None], s2 * weight)[0]

    def sigma(r):
        r2 = np.asarray(r, float) ** 2
        return np.sqrt(np.maximum(sum(c * r2**k for k, c in enumerate(coef)), 0.0))
    return sigma


def furthest_apart(red, blue) -> np.ndarray:
    """The lateral CA as a size: how far apart the furthest-apart pair of the three color images
    are, from red's and blue's shifts against green (any units), max(|R|, |B|, |R - B|). Red
    and blue shifted alike are both off green, which |R - B| alone would read as none; the
    Axial CA graph takes the furthest-apart pair the same way."""
    red, blue = np.asarray(red, float), np.asarray(blue, float)
    return np.maximum(np.maximum(np.abs(red), np.abs(blue)), np.abs(red - blue))


def _rising_line(radius_mm, size, dots_x, n=120):
    """The astigmatism's curve: the profile's own |tangential - sagittal| (one fit over every
    edge, not one through the dots), on the image circle diameter, from the center to half a
    ring past the last dot, and held at its highest beyond its peak: astigmatism doesn't get
    better toward the corners, so where the fit turns back down, the curve stays level. None
    without dots."""
    if len(dots_x) == 0:
        return None
    end = float(dots_x[-1] + (dots_x[-1] - dots_x[-2]) / 2 if len(dots_x) > 1
                else dots_x[-1] * 1.25)
    d = 2 * np.asarray(radius_mm, float)
    x = np.linspace(0, min(end, float(d[-1])), n)
    y = np.interp(x, d, np.abs(np.asarray(size, float)))
    return x, np.maximum.accumulate(y)


def _ring_curve(rx, values, through_zero=False, n=120):
    """A smooth curve through ring values, as the blur graph's curve is fitted to its rings, so
    curve and dots are one measure: (x, y), from the center to half a ring past the last one.
    Terms r^2 and r^4 (r^4 from four rings), with a constant unless `through_zero` (a size that
    is nothing at the center). None with too few rings."""
    terms = 1 if through_zero else 0
    if len(values) < 2 - terms:
        return None
    end = float(rx[-1] + (rx[-1] - rx[-2]) / 2 if len(rx) > 1 else rx[-1])
    x = np.linspace(0, end, n)

    def cols(r):
        q = (r / end) ** 2
        c = ([] if through_zero else [np.ones_like(q)]) + [q]
        return c + ([q * q] if len(values) >= 4 else [])

    coef = np.linalg.lstsq(np.stack(cols(rx), 1), values, rcond=None)[0]
    return x, np.maximum(sum(c * t for c, t in zip(coef, cols(x), strict=True)), 0.0)


class _Curves:
    """What one profile contributes to the chart: heights in um at the subject, or on the sensor
    with `sensor`, and positions in mm on the sensor (image circle diameter)."""

    def __init__(self, p: Profile, sensor: bool = False):
        self.p = p
        self.mm_per_rho = 2 * p.half_diagonal_px * p.optics.pixel_um / 1000   # image circle
        self.um = p.optics.pixel_um if sensor else p.optics.subject_um_per_px

        b = p.mtf50                                   # None: the blur wasn't measured
        bins = p.chart_bins if b is not None else []
        self.dots_x = np.array([r[0] for r in bins]) * self.mm_per_rho
        self.dots_y = np.array([BLUR_PER_SIGMA * r[1] * self.um for r in bins])
        if b is not None:      # from the center (whose own dot, measured, is the first)
            rho = np.linspace(0.0, b.rho_max, 120)
            self.blur_x = rho * self.mm_per_rho
            self.blur_y = BLUR_PER_SIGMA * blur_curve(p)(rho) * self.um
        # The diffraction limit the Blur graph draws: at the nominal NA (as given, else the
        # working one), at the working magnification as the data are
        self.diffraction = (BLUR_PER_SIGMA * self.um
                            * mtf.diffraction_sigma_px(replace(p.optics, na=p.optics.nominal_na)))
        # ... and at the working NA, which every check against diffraction uses
        own = BLUR_PER_SIGMA * mtf.diffraction_sigma_px(p.optics) * self.um
        self.own_diffraction = own
        rho = np.linspace(0, p.ca_reach, 120)          # no curve past the data
        self.monochrome = p.monochrome
        r, bl = p.lateral_ca["R"], p.lateral_ca["B"]
        self.ca_x = rho * self.mm_per_rho
        self.ca_y = furthest_apart(r.radial(rho), bl.radial(rho)) * self.um
        self.ca_dots_x = np.array([b[0] for b in p.ca_bins]) * self.mm_per_rho
        self.ca_dots_y = furthest_apart(np.array([b[1] for b in p.ca_bins]),
                                        np.array([b[2] for b in p.ca_bins])) * self.um
        limit = MAX_SIGMA_FACTOR * own
        self.beyond_limit = bool(len(self.dots_y) and self.dots_y.max() > limit)
        # what the graph shows: its curve well under its Diffraction Limit line
        curve = getattr(self, "blur_y", None)
        self.below_diffraction = bool(curve is not None and len(curve)
                                      and curve.min() < BELOW_DIFFRACTION * self.diffraction)
        # one depth of field at the subject, um, at the working NA: the focus graphs' unit and
        # their right-hand scale
        self.dof_subject_um = (depth_of_field_um(p.optics.na, p.optics.wavelength_um)
                               if p.focus else None)
        self.focus = self._focus(p.focus, self.dof_subject_um)
        self.relative_illumination = self._relative_illumination(p.brightness)

    @staticmethod
    def _relative_illumination(b: dict | None):
        """The light, % of its peak, from the profile's brightness section if it was measured
        from a flat field (`brightness.measured`): the rings as dots, and the smooth curve
        through them (`brightness.curve`), which follows a vignette down to nothing."""
        from lenstuner import brightness

        b = brightness.measured(b)
        if b is None:
            return None
        light, peak = brightness.curve(b)
        dx = 2 * np.asarray(b["radius_mm"], float)
        dy = 100 * np.asarray(b["relative"], float) / peak
        x = np.linspace(0, dx[-1], 200)
        return x, np.clip(100 * light(x / 2), 0, 100), dx, dy, None

    @staticmethod
    def _focus(f: dict | None, dof_um: float | None) -> dict:
        """The three focus graphs, each (x, y, dots x, dots y, None), from the profile's focus
        section's ring values, as a fraction of the lens's depth of field `dof_um` (lambda / NA^2
        at its nominal NA), which
        says directly how fine a focus step has to be, whatever the units of the other graphs.
        All are sizes, so smaller is better: field curvature |green|, axial CA the furthest-apart
        pair of colors, and astigmatism |tangential - sagittal|."""
        if not f:
            return {}
        k = 1 / float(dof_um)
        rings = np.asarray(f.get("rings") or np.zeros((0, 4)), float).reshape(-1, 4)
        astig = np.asarray(f.get("astigmatism_rings") or np.zeros((0, 3)), float).reshape(-1, 3)
        # each graph's dots, a size per ring, and its curve fitted to them
        dots = {"field_curvature": (2 * rings[:, 0], np.abs(rings[:, 2]), True),
                "axial_ca": (2 * rings[:, 0], np.ptp(rings[:, 1:], axis=1) if len(rings)
                             else np.zeros(0), False)}
        if "tangential_um" in f:
            dots["astigmatism"] = (2 * astig[:, 0], np.abs(astig[:, 1] - astig[:, 2]), True)
        # no reference line: the focus step of the series measured needn't be the one a user
        # captures with; whole depths of field are drawn instead (`_figure`)
        out = {}
        for kind, (dx, dy, zero) in dots.items():
            if kind == "astigmatism":
                curve = _rising_line(f["radius_mm"], np.subtract(f["tangential_um"],
                                                                 f["sagittal_um"]), dx)
            else:
                curve = _ring_curve(dx, dy, zero)
            if curve is not None:
                out[kind] = (curve[0], curve[1] * k, dx, dy * k, None)
        return out

    def data(self, kind: str):
        """(x, y, dots x, dots y, reference line or None) for a graph, or None if this profile
        has nothing for it."""
        if kind == "relative_illumination":
            return self.relative_illumination
        if kind == "blur":
            if self.p.mtf50 is None:
                return None
            return self.blur_x, self.blur_y, self.dots_x, self.dots_y, self.diffraction
        if kind in ("lateral_ca", "axial_ca") and self.monochrome:
            return None                        # no colors, so no chromatic aberration
        if kind == "lateral_ca":     # no reference line: its sensor px scale says what matters
            return self.ca_x, self.ca_y, self.ca_dots_x, self.ca_dots_y, None
        return self.focus.get(kind)

    def warnings(self) -> list[str]:
        """What the blur graph shows that a reader should be warned of."""
        out = []
        if self.below_diffraction:
            out.append("the blur reads sharper than the predicted diffraction limit")
        if self.beyond_limit:
            out.append("the blur is beyond what the correction will undo")
        return out


def _wrap(text: str, width: int, indent: str = "") -> list[str]:
    return textwrap.wrap(text, width, subsequent_indent=indent) or [""]


def _tick_labels(top: float) -> list[str]:
    """The tick labels matplotlib puts on an axis from 0 to top, 0 first."""
    fmt = ScalarFormatter()
    fmt.create_dummy_axis()
    fmt.axis.set_view_interval(0, top)
    return fmt.format_ticks(AutoLocator().tick_values(0, top))


def _width_pt(text: str, **font) -> float:
    """Width in points of `text` in 9 pt type."""
    return text_to_path.get_text_width_height_descent(
        text, FontProperties(size=9, **font), False)[0]


def _numbers_in(top: float) -> float:
    """Width in inches of the widest tick label on an axis from 0 to top."""
    return max(_width_pt(t) for t in _tick_labels(top)) / 72


def widths_text(profiles: list[Profile], pitches: list[float]) -> str:
    """The images' widths (px) as "5792 / 8192", in the order of the sensor's px bars from left
    to right: the bars run outward from the graph in order of `pitches`, so the leftmost is the
    last. Each pixel size has the widths of the profiles that have it."""
    out = []
    for pitch in reversed(pitches):
        out += [str(w) for w in sorted({p.width for p in profiles
                                        if abs(p.optics.pixel_um / pitch - 1) < 0.01})
                if str(w) not in out]
    return " / ".join(out)


def _distinct(values: list[float]) -> list[float]:
    """The values, without any within 1 % of one before, smallest first."""
    out: list[float] = []
    for v in sorted(values):
        if not any(abs(v / u - 1) < 0.01 for u in out):
            out.append(v)
    return out


def mag_label(mag: float) -> str:
    """A magnification as the scales head it: two significant digits ("2.1X", "11X")."""
    return f"{float(f'{mag:.2g}'):g}X"


def _by_closeness(values: list[float]) -> list[float]:
    """The values grouped, each group as its smallest value, smallest first: a value joins
    the group it is within MAG_MERGE of the smallest of."""
    groups: list[list[float]] = []
    for v in sorted(values):
        if groups and v / groups[-1][0] - 1 <= MAG_MERGE:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [g[0] for g in groups]


def graphs(profiles: list[Profile]) -> list[str]:
    """The graphs these profiles have something for, in page order: blur unless no profile has
    it measured, lateral CA unless every profile is monochrome, relative illumination and the
    focus graphs when at least one profile has them (axial CA, like lateral, from color ones
    only)."""
    curves = [_Curves(p) for p in profiles]
    return [k for k in GRAPH_ORDER if any(c.data(k) is not None for c in curves)]


def page_graphs(profiles: list[Profile]) -> list[tuple[str, ...]]:
    """The graphs after the first page (which has the blur, under the summary), in order: two to
    a page, but relative illumination on a page of its own, with the light maps under it."""
    pages: list[tuple[str, ...]] = []
    run: list[str] = []
    for kind in (k for k in graphs(profiles) if k != "blur"):
        if kind == "relative_illumination":
            pages += [tuple(run)] if run else []
            pages.append((kind,))
            run = []
            continue
        run.append(kind)
        if len(run) == 2:
            pages.append(tuple(run))
            run = []
    return pages + ([tuple(run)] if run else [])


SUMMARY_GAP_IN = 0.3       # between the summary table and the blur graph's title under it
WARNING_PT = 9             # the warnings under the summary table
WARNING_LINE_IN = 0.155    # ... a line of them
WARNING_GAP_IN = 0.12      # ... between the table and them
WARNING_COLOR = "#a33"     # ... in a dark red


def page_warnings(profiles: list[Profile]) -> list[str]:
    """What the first page warns of, under the summary table: what each measurement warned of
    that matters to reading its results (the profile's `warnings`), and what its blur graph
    shows (`_Curves.warnings`). Each once: in a comparison headed by the letters of the lenses
    it is about."""
    found: dict[str, list[str]] = {}
    for i, p in enumerate(profiles):
        for text in [*p.warnings, *_Curves(p).warnings()]:
            found.setdefault(text, []).append(series_letter(i))
    lettered = len(profiles) > 1
    return [f"Warning{' (' + ', '.join(who) + ')' if lettered else ''}: "
            f"{text[:1].upper()}{text[1:]}" for text, who in found.items()]


def first_pages(profiles: list[Profile], title: str = "", notes: str = "",
                units: str = "sensor") -> list:
    """The chart's first page: the title and legend, the summary table (`summary.table`), the
    warnings (`page_warnings`), the blur graph (where any lens has it measured), and the
    user's note under it; and if the note is too long for the page, the pages it runs on to.
    Where the warnings leave the blur graph too little room, it goes on the next page. `units`
    as for `_figure`."""
    from lenstuner import summary

    warnings = page_warnings(profiles)
    kinds = ("blur",) if any(p.mtf50 is not None for p in profiles) else ()
    fig = _figure(profiles, title, kinds, table=True, warnings=warnings, units=units)
    figs = [fig]
    if fig is None:
        figs = [_figure(profiles, title, (), table=True, warnings=warnings, units=units),
                _figure(profiles, title, kinds, units=units)]
    if not notes.strip():
        return figs
    last = figs[-1]
    lowest = last.get_tightbbox(last.canvas.get_renderer()).y0    # inches up from the bottom
    return [*figs, *summary.note_pages(last, notes, PAGE[1] - lowest + summary.NOTE_GAP_IN)]


def page_figures(profiles: list[Profile], title: str = "", notes: str = "", after_first=(),
                 units: str = "sensor") -> list:
    """The chart's pages: the first (`first_pages`), the figures `after_first` (the user's own
    graphs, `plot.py`), then the other graphs two to a page (`page_graphs`). `units` as for
    `_figure`."""
    return first_pages(profiles, title, notes, units) + list(after_first) + [
        _figure(profiles, title, kinds, units=units) for kinds in page_graphs(profiles)]


# ---- light maps ----------------------------------------------------------------------------
LIGHT_TITLE = "Brightness Contours, 10%"     # over the light maps
LIGHT_CONTOUR_STEP = 10      # % between a map's contour lines
LIGHT_CONTOUR_SMOOTH = 1.0   # ... drawn on the map smoothed this much, its cells (the flat
#                              field's noise makes small loops otherwise)
LIGHT_CONTOUR_PAD = 3        # ... the map carried on past the frame's edge this many cells first
#                              (its slope continued, `_continued`), so they reach the edge unbent
LIGHT_GAP_IN = 0.35          # between the graph's scales and the maps' title
LIGHT_PANEL_IN = 2.2         # the graph's height over more than two maps, to leave them room
MAP_MAX_IN = 5.4             # a map's width at most (one lens's)
MAP_SMALL_IN = 2.5           # a map narrower than this has no axes' numbers
MAP_TITLE_IN = 0.12          # the title over the maps (its own height is in MAP_HEAD_IN)
MAP_HEAD_IN = 0.24           # over each map: its letter and where its light is centered
MAP_BELOW_IN = (0.5, 0.08)   # under each map: its numbers and Sensor mm (a large map; a small)
MAP_GAP_IN = (0.55, 0.15)    # between maps across: the next one's numbers (a large map; a small)
OFF_CENTER_COLOR = "red"     # on a map, where the light (or the blur map's sweet spot) is centered
CROSSHAIR_COLOR = "0.5"      # ... and the frame's center: thin lines from edge to edge
CROSSHAIR_LW = 0.6
CONTOUR_COLOR = "black"      # the contour lines
#: The light maps' colors, 0 to 100 %: viridis's way from blue through green to yellow, but from
#: a brighter blue, so the contour lines still show at the dark end
CONTOUR_COLORS = ((0.0, "#4f86d9"), (0.4, "#2fb3a8"), (0.75, "#93d741"), (1.0, "#fde725"))
LIGHT_MAPS_IMAGE = "light_maps"  # the charts folder's image of the maps, apart from the graph


def _mapped(profiles: list[Profile]) -> list[tuple[int, Profile]]:
    """The lenses (their index in `profiles`, and profile) with a light map: those measured from
    a flat field by this version."""
    from lenstuner import brightness

    return [(i, p) for i, p in enumerate(profiles)
            if (b := brightness.measured(p.brightness)) is not None and b.get("map")]


def _map_grid(n: int, width: float, height: float, aspect: float
              ) -> tuple[float, int, int, bool]:
    """The largest maps `n` of them fit in `width` x `height` inches, each `aspect` (height over
    width) with its head and its numbers under it: (map width, columns, rows, small)."""
    best = (0.0, 1, n, True)
    for small in (False, True):
        below, gap = MAP_BELOW_IN[small], MAP_GAP_IN[small]
        for cols in range(1, n + 1):
            rows = -(-n // cols)
            w = min((width - (cols - 1) * gap) / cols,
                    (height - rows * (MAP_HEAD_IN + below)) / rows / aspect, MAP_MAX_IN)
            if (w >= MAP_SMALL_IN) != small and w > best[0]:
                best = (w, cols, rows, small)
    return best


def _light_maps(fig, maps: list[tuple[int, Profile]], top_in: float, left_in: float,
                lettered: bool) -> None:
    """The light maps `maps` (index, profile) on `fig`, from `top_in` (inches down the page) to
    the bottom margin, under the title Light and Centering: each the light over the frame, % of
    its peak, its colors always from 0 to 100 % (so a color means the same on every map, and
    no scale is needed), with contour lines every LIGHT_CONTOUR_STEP %, the
    frame's center (gray crosshairs) and where its light is centered (red; its offset, as a
    share of the half-diagonal, over the map). With `lettered` (a comparison) each map has its
    lens's letter; the maps are as large as fit, in a grid."""
    import cv2

    W, H = fig.get_size_inches()
    fig.text(left_in / W, (H - top_in) / H, LIGHT_TITLE, fontsize=11, fontweight="bold",
             ha="left", va="top")
    top = top_in + MAP_TITLE_IN
    aspect = max(p.height / p.width for _, p in maps)
    room_w = W - left_in - RIGHT_PAD_IN
    room_h = H - top - MARGINS["bottom"]
    map_w, cols, rows, small = _map_grid(len(maps), room_w, room_h, aspect)
    map_h = map_w * aspect
    below, gap = MAP_BELOW_IN[small], MAP_GAP_IN[small]
    for k, (i, p) in enumerate(maps):
        r, c = divmod(k, cols)
        x = left_in + c * (map_w + gap)
        y = top + r * (MAP_HEAD_IN + map_h + below) + MAP_HEAD_IN     # the map's top, down
        ax = fig.add_axes((x / W, (H - y - map_h) / H, map_w / W, map_h / H))
        sec = p.brightness
        pct = 100 * np.asarray(sec["map"], float)
        mm = p.optics.pixel_um / 1000
        hw, hh = p.width / 2 * mm, p.height / 2 * mm
        ax.imshow(pct, cmap=contour_cmap(), vmin=0, vmax=100, interpolation="bilinear",
                  extent=[-hw, hw, -hh, hh])
        n_r, n_c = pct.shape
        # the contours on the map smoothed, and a cell past each edge (cropped by the frame)
        k = LIGHT_CONTOUR_PAD
        smooth = cv2.GaussianBlur(_continued(pct, k), (0, 0), LIGHT_CONTOUR_SMOOTH)
        xs = ((np.arange(-1, n_c + 1) + 0.5) / n_c - 0.5) * 2 * hw
        ys = (0.5 - (np.arange(-1, n_r + 1) + 0.5) / n_r) * 2 * hh
        contours(ax, xs, ys, smooth[k - 1:-(k - 1), k - 1:-(k - 1)])
        ax.set_xlim(-hw, hw)
        ax.set_ylim(-hh, hh)
        ax.set_aspect("equal")
        ms, mew = (14, 1.5) if not small else (8, 1.0)
        crosshairs(ax)
        center = sec.get("center_mm")
        if center:
            ax.plot([center[0]], [center[1]], "+", color=OFF_CENTER_COLOR, ms=ms, mew=mew,
                    zorder=6)
            cx, cy = (100 * v / math.hypot(hw, hh) for v in center)
            ax.text(1.0, 1.0, f"X: {cx:+.1f}% Y: {cy:+.1f}%", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=9 if not small else 7.5)
        if lettered:
            circled(fig, x + 0.1, y - MAP_HEAD_IN / 2 + 0.02, series_letter(i),
                    COLORS[i % len(COLORS)], 8)
        if small:
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.tick_params(labelsize=9)
            if r == rows - 1 or k + cols >= len(maps):
                ax.set_xlabel("Sensor mm", fontsize=9, fontweight="bold")


def _continued(m: np.ndarray, k: int) -> np.ndarray:
    """The map `m` carried on `k` cells past each edge, its slope continued there (each cell
    beyond, twice the edge cell less its mirror image inside: an odd reflection), as float32. A
    smoothing of it keeps a straight-line trend straight up to the edge and past it, where one of
    the map mirrored (or held) flattens it there and bends its contours to meet the edge square."""
    return np.pad(np.asarray(m, np.float32), k, mode="reflect", reflect_type="odd")


def contour_cmap():
    """The contour maps' color map (CONTOUR_COLORS), for 0 to 100 %."""
    return LinearSegmentedColormap.from_list("contours", CONTOUR_COLORS)


def contours(ax, x, y, pct) -> None:
    """Contour lines every LIGHT_CONTOUR_STEP % over `pct` (rows from the top; nan: blank) at
    cell centers `x` x `y` (y falling), as on every contour map."""
    z = np.ma.masked_invalid(np.asarray(pct, float))
    if z.count() == 0:
        return
    levels = [v for v in range(LIGHT_CONTOUR_STEP, 100, LIGHT_CONTOUR_STEP)
              if z.min() < v < z.max()]
    if levels:
        ax.contour(x, y[::-1], z[::-1], levels=levels, colors=CONTOUR_COLOR, linewidths=0.7)


def crosshairs(ax) -> None:
    """The frame's center on a map (its axes centered on it): thin lines from edge to edge."""
    for line in (ax.axhline, ax.axvline):
        line(0, color=CROSSHAIR_COLOR, lw=CROSSHAIR_LW, zorder=5)


def series_letter(i: int) -> str:
    """The letter that names the i-th lens of a comparison: A, B, C, ..."""
    return chr(ord("A") + i % 26)


def circled(fig, x_in: float, y_in: float, letter: str, color, pt: float) -> None:
    """`letter` in a circle of `color`, centered at `x_in` across and `y_in` down the page (inches
    from its left and top): a lens's mark in a comparison. Drawn rather than typed (as U+24B6
    and on): the fonts that have those are serif or not everywhere. The letter is the graphs'
    bold sans, as an outline whose own ink is centered in the circle (a text box would center
    room for descenders too, and sit the letter high). Placed on the figure (its fraction), and
    sized in inches from there, so it stays in place in an image cropped from the page."""
    W, H = fig.get_size_inches()
    at = ScaledTranslation(x_in / W, 1 - y_in / H, fig.transFigure)
    glyph = TextPath((0, 0), letter, size=pt / 72, prop=FontProperties(weight="bold"))
    (x0, y0), (x1, y1) = glyph.get_extents().get_points()
    radius = CIRCLE_PER_PT * pt / 72
    fig.add_artist(Circle((0, 0), radius, transform=fig.dpi_scale_trans + at, fc="white",
                          ec=color, lw=1.0))
    fig.add_artist(PathPatch(glyph, transform=Affine2D().translate(
        -(x0 + x1) / 2, -(y0 + y1) / 2) + fig.dpi_scale_trans + at, fc=color, ec="none"))


CIRCLE_PER_PT = 0.82       # a circled letter's radius, in its type size


LETTER_IN = 0.2            # a legend entry's circled letter: the inches it takes, gap included
LEGEND_LETTER_PT = 7.5     # a circled letter heading a px bar: the legend's size
BRAND = f"LensTuner {__version__}"     # printed over each graph (`-brand=` replaces it)
VERSION_INSET_PT = 24      # the version over a graph ends this far in from its right edge


DEPTH_MM_FROM_UM = 1000.0  # a depth at the subject this large or more reads in mm, not um


def depth_bar(top: float, um_per_dof: float) -> tuple[float, str]:
    """A focus graph's depth bar, for depths of field 0 to `top` of `um_per_dof` each: its
    scale (per depth of field) and unit, um or, where its numbers would reach DEPTH_MM_FROM_UM,
    mm (a camera lens's depth of field runs to mm and more)."""
    if top * um_per_dof >= DEPTH_MM_FROM_UM:
        return um_per_dof / 1000, "mm"
    return um_per_dof, "μm"


def _bars(depth: bool, top: float, mags, pitches, depth_scales=(), groups=None):
    """Where one graph's scale bars sit, in inches from the graph's edges: (right-hand bars,
    left-hand bars, inches the right ones take, inches the left ones take). Blur and lateral CA
    on the sensor convert to the subject by M and have px bars too; at the subject (with
    `groups`, `subject_groups`), a bar per (magnification, pixel size) on the right gives them
    on the sensor, px left of it and um right of it. The axial graphs, in depths of field, have
    one bar per `depth_scales` (um at the subject per depth of field, heading)."""
    def numbers(scale):
        return _numbers_in(top * scale)

    bar_in: list[float] = []
    left_in: list[float] = []
    edge = ledge = 0.0
    if depth:
        # right: um (or mm) at the subject per lens's depth of field, the numbers right of each
        # bar (a circled letter over each bar, narrower than the numbers, needs no more room)
        for um, _ in depth_scales:
            bar_in.append(edge + (BAR_GAP_IN if bar_in else DEPTH_BAR_GAP_IN))
            edge = bar_in[-1] + BAR_TICK_IN + numbers(depth_bar(top, um)[0])
    elif groups is not None:
        # right: per magnification and pixel size, px left of the bar and um on the sensor right
        # of it, its heading (the magnification) centered over it, each side clear of the next
        for mag, pitch in groups:
            head = _width_pt(mag_label(mag), weight="bold") / 72
            bar_in.append(edge + BAR_GAP_IN + max(BAR_TICK_IN + numbers(mag / pitch), head / 2))
            edge = bar_in[-1] + max(BAR_TICK_IN + numbers(mag), head / 2)
    else:
        # right: um at the subject per magnification, the numbers right of each bar, and each
        # bar's heading (right-aligned with its numbers) clear of the one before
        for mag in mags:
            head = _width_pt(mag_label(mag), weight="bold") / 72
            gap = BAR_GAP_IN if not bar_in else max(
                BAR_GAP_IN, HEADING_GAP_IN + head - BAR_TICK_IN - numbers(1 / mag))
            bar_in.append(edge + gap)
            edge = bar_in[-1] + BAR_TICK_IN + numbers(1 / mag)
        # left: um on the graph's own axis, then beyond its numbers a px bar per pixel size,
        # numbers left of each
        ledge = BAR_TICK_IN + numbers(1.0)
        for scale in (1 / p for p in pitches):
            left_in.append(ledge + BAR_GAP_IN)
            ledge = left_in[-1] + BAR_TICK_IN + numbers(scale)
    return bar_in, left_in, edge, ledge


def subject_groups(profiles: list[Profile], mags: list[float]) -> list[tuple[float, float]]:
    """The right-hand scales of a width at the subject: (magnification, pixel um) for each of
    `mags` (magnifications as `_by_closeness` gives them) and each pixel size among the profiles
    whose magnification it stands for, smallest magnification first."""
    every = _by_closeness([p.optics.magnification for p in profiles])
    out = []
    for mag in mags:
        mine = [p.optics.pixel_um for p in profiles
                if max(r for r in every if r <= p.optics.magnification) == mag]
        out += [(mag, pitch) for pitch in _distinct(mine)]
    return out


def _figure(profiles: list[Profile], title: str = "",
            kinds: tuple[str, ...] = ("blur", "lateral_ca"), table: bool = False,
            warnings: list[str] = (), units: str = "sensor"):
    """Draw one page of the chart, the graphs `kinds` (none, one or two) stacked, and return the
    matplotlib figure. `units` is what blur and lateral CA read in on the left: "sensor" (um and
    px on the sensor, the same scale for every lens; um at the subject on the right, per
    magnification) or "subject" (um at the subject, the same scale for every lens, which a
    comparison of different magnifications may want; the sensor on the right).
    With `table` it is the first page: the summary table (`summary.table`) goes between the
    legend and the graphs, and the `warnings` (`page_warnings`) under it. They never make the
    graph smaller than it would be without them: where they would, the result is None (the
    first page then goes without its graph, `first_pages`)."""
    if units not in UNITS:
        raise ValueError(f"units must be one of {UNITS}, not {units!r}")
    sensor = units == "sensor"
    curves = [_Curves(p, sensor=sensor) for p in profiles]
    # A px scale bar per pixel size. Magnifications within MAG_MERGE of each other share a
    # scale (their average): 2X and 2.1X are both 2X.
    pitches = _distinct([c.p.optics.pixel_um for c in curves])
    # With several magnifications only the smallest and largest get scales (subject bars on the
    # right, subject rows below): enough to read any lens's between them, and they fit.
    every = _by_closeness([c.p.optics.magnification for c in curves])
    mags = [every[0], every[-1]] if len(every) > 2 else every
    groups = None if sensor else subject_groups(profiles, mags)

    tops = {}
    for kind in kinds:
        values = [0.0]
        for c in curves:
            d = c.data(kind)
            if d is not None:
                values += [float(d[1].max()) if len(d[1]) else 0.0,
                           float(d[3].max()) if len(d[3]) else 0.0,
                           d[4] if d[4] is not None else 0.0]
        if kind == "lateral_ca":
            values.append(MIN_CA_TOP * max(c.own_diffraction for c in curves))
        tops[kind] = (100.0 if GRAPHS[kind][1] == FRACTION else
                      max(nice_top(max(values)), MIN_DEPTH_TOP) if GRAPHS[kind][1] == DEPTH
                      else nice_top(max(values)))
    # The axial graphs' right-hand scales: one depth of field at the subject (lambda / NA^2), per
    # NA of the lenses with focus data (the smallest and largest, of several), with the first
    # lens at that NA (whose circled letter heads the bar when there are several)
    by_na: dict[float, tuple[float, int]] = {}
    for i, c in enumerate(curves):
        if c.dof_subject_um:
            by_na.setdefault(round(c.p.optics.na, 4), (c.dof_subject_um, i))
    nas = sorted(by_na.items())
    nas = [nas[0], nas[-1]] if len(nas) > 2 else nas
    depth_scales = [scale for _, scale in nas]               # (um per depth of field, lens)
    layout = {k: ([], [], 0.0, 0.0) if GRAPHS[k][1] == FRACTION else
              _bars(GRAPHS[k][1] == DEPTH, tops[k], mags, pitches, depth_scales, groups)
              for k in kinds}

    W, H = PAGE
    # The words centered under the bars (Sensor and the width, or Subject) and each bar's heading
    # (its magnification) are wider than the bars' numbers, so they set the margin too.
    widths = widths_text([c.p for c in curves], pitches)
    heads = max(_width_pt(mag_label(mag), weight="bold") for mag in mags) / 72
    right, left = 0.0, MARGINS["left"]
    for kind, (bar_in, left_in, edge, ledge) in layout.items():
        if GRAPHS[kind][1] == FRACTION:          # no scale beside it
            continue
        depth = GRAPHS[kind][1] == DEPTH
        if depth:                    # headings and "Subject" end with the last bar's numbers
            right = max(right, edge)
            continue
        if not sensor:          # the words Sensor and the width end with the last bar's numbers
            right = max(right, edge)
            continue
        words = _width_pt("Subject", weight="bold") / 72
        center = (bar_in[0] + bar_in[-1]) / 2
        right = max(right, edge, center + words / 2, bar_in[-1] + heads / 2)
        # the left bars' numbers, and the words Sensor and the width under them
        left = max(left, ledge + RIGHT_PAD_IN, left_in[-1] / 2 + max(
            _width_pt("Sensor", weight="bold"), _width_pt(f"({widths} wide)") * 0.9)
            / 72 / 2 + RIGHT_PAD_IN)
    m = dict(MARGINS, left=left, right=right + RIGHT_PAD_IN)
    width = W - m["left"] - m["right"]

    title_lines = _wrap(title, 58) if title else []
    lettered = len(curves) > 1               # a comparison: each lens has a letter
    # More than one entry: two columns, with smaller text and tighter lines.
    two_columns = len(curves) > TWO_COLUMN_LEGEND_FROM
    single = len(curves) == 1            # no line sample, just the lens's name over the page
    legend_w = W - MARGINS["left"] - RIGHT_PAD_IN - 0.3      # the page's width, not the graphs'
    pt, line_in, gap_in, col_in = ((LEGEND_SMALL_PT, 0.15, 0.03, legend_w / 2) if two_columns
                                   else (9, 0.19, 0.06, legend_w))
    text_in = SAMPLE_IN + 0.12 + (LETTER_IN if lettered else 0.0)   # the text starts here
    chars = int((col_in - text_in) / (pt * 0.0085))     # bold text, ~0.0085 in/pt/char
    legend = [(_wrap(legend_text(c.p), chars, "    "), []) for c in curves]
    per_column = -(-len(curves) // 2) if two_columns else len(curves)
    columns = [legend[i:i + per_column] for i in range(0, len(legend), per_column)]
    title_h = 0.24 * len(title_lines) + 0.12 if title else 0.0
    legend_h = max(sum(line_in * len(a) + (line_in - 0.02) * len(b) + gap_in for a, b in col)
                   for col in columns) + 0.04
    if single:
        legend_h = _heading_lines(legend_text(curves[0].p))[2] + 0.1
    heading, below = 0.3, 0.55         # above each graph; under each, for ticks and the label
    rows_in = 0.1 + SUBJECT_ROW_IN * len(mags) + SUBJECT_LABEL_IN   # the subject scales
    n = len(kinds)
    free = H - m["top"] - m["bottom"] - title_h - legend_h - n * heading - n * below - rows_in
    table_h = table_in = warnings_h = 0.0
    warning_lines = []
    if table:                        # the first page: the summary table over the graph
        from lenstuner import summary

        table_in = summary.table(None, profiles, 0.0)
        wchars = int((W - 2 * MARGINS["left"]) / (WARNING_PT * 0.0078))
        for text in warnings:
            warning_lines += _wrap(text, wchars, "    ")
        if warning_lines:
            warnings_h = WARNING_GAP_IN + WARNING_LINE_IN * len(warning_lines)
        table_h = table_in + SUMMARY_GAP_IN
        if n and warnings_h and free - table_h - warnings_h < min(PANEL_IN, free - table_h):
            return None              # the warnings would squeeze the graph
        table_h += warnings_h
    panel_h = max(1.5, min(PANEL_IN, (free - table_h) / n)) if n else 0.0
    # relative illumination: the light maps under it, all of them (smaller, the more there are)
    maps = _mapped(profiles) if "relative_illumination" in kinds else []
    if len(maps) > 2:
        panel_h = min(panel_h, LIGHT_PANEL_IN)

    fig = plt.figure(figsize=PAGE)

    def axes(top, sharex=None):
        return fig.add_axes((m["left"] / W, (top - panel_h) / H, width / W, panel_h / H),
                            sharex=sharex)

    y = H - m["top"]
    if title:
        fig.text(m["left"] / W, y / H, "\n".join(title_lines), fontsize=13, fontweight="bold",
                 ha="left", va="top")
        y -= title_h
    y_top = y
    if single:
        page_heading(fig, legend_text(curves[0].p), H - y)
        columns = []
    for col, entries in enumerate(columns):
        x0 = MARGINS["left"] + col * col_in
        text_x = x0 + text_in
        y = y_top
        for j, (lines, under) in enumerate(entries):
            i = col * per_column + j
            color = COLORS[i % len(COLORS)]
            xs = [x0, x0 + SAMPLE_IN / 2, x0 + SAMPLE_IN]
            fig.add_artist(Line2D([x / W for x in xs], [(y - line_in / 2) / H] * 3,
                                  transform=fig.transFigure, color=color, lw=1.8,
                                  ls=LINE_STYLES[i % len(LINE_STYLES)],
                                  marker=MARKERS[i % len(MARKERS)], ms=4, markevery=[1]))
            if lettered:
                circled(fig, x0 + SAMPLE_IN + 0.12 + LETTER_IN / 2 - 0.03, H - y + line_in / 2,
                        series_letter(i), color, pt - 1.5)
            fig.text(text_x / W, y / H, "\n".join(lines), fontsize=pt, color=color,
                     fontweight="bold", va="top")
            y -= line_in * len(lines)
            if under:
                fig.text(text_x / W, y / H, "\n".join(under), fontsize=pt - 1, color=color,
                         va="top")
                y -= (line_in - 0.02) * len(under)
            y -= gap_in
    y = y_top - legend_h
    if table:
        from lenstuner import summary

        summary.table(fig, profiles, H - y + 0.05)
        if warning_lines:
            fig.text(MARGINS["left"] / W, (y - 0.05 - table_in - WARNING_GAP_IN) / H,
                     "\n".join(warning_lines), fontsize=WARNING_PT, color=WARNING_COLOR,
                     ha="left", va="top", linespacing=WARNING_LINE_IN * 72 / WARNING_PT / 1.2)
        fig.summary_bottom_in = y - 0.05 - table_in - warnings_h   # for `_summary_box`
        y -= table_h
    y -= heading
    axs = []
    for _ in kinds:
        axs.append(axes(y, sharex=axs[0] if axs else None))
        y -= panel_h + below + heading

    end = max(c.mm_per_rho for c in curves)      # the image circle of the camera measured on
    for ax, kind in zip(axs, kinds, strict=True):
        name, kind_type, ref_label = GRAPHS[kind]
        ymax = tops[kind]
        missing = []
        refs = []
        for i, c in enumerate(curves):
            d = c.data(kind)
            if d is None:
                missing.append(series_letter(i) if lettered else legend_text(c.p))
                continue
            x, yv, dx, dy, ref = d
            color, style = COLORS[i % len(COLORS)], LINE_STYLES[i % len(LINE_STYLES)]
            z = 2 + 0.1 * i                # later curves on top: a dashed one over a solid one
            ax.plot(dx, dy, MARKERS[i % len(MARKERS)], color=color, ms=4, zorder=z)
            ax.plot(x, yv, color=color, lw=1.8, ls=style, zorder=z)
            if ref is not None:
                refs.append(ref)
        if refs and ref_label:
            # one line, the lowest (the lenses' own, in their colors, would crowd the graph),
            # dashed and named in a small legend rather than on the line
            ax.axhline(min(refs), color=REF_COLOR, lw=1.0, ls=REF_STYLE, zorder=1.8,
                       label=ref_label)
            ax.legend(loc="lower left", frameon=False, fontsize=LEGEND_SMALL_PT + 1)
        if missing:                        # a comparison where some lenses have no such data
            what = {"relative_illumination": "no flat field",
                    "blur": "blur not measured"}.get(kind, "no focus data")
            ax.text(0.01, 0.97, f"{what}: " + ", ".join(missing), transform=ax.transAxes,
                    ha="left", va="top", fontsize=SMALL_PT, color="0.4")
        ax.set_xlim(0, end)
        ax.set_xlabel("Image circle diameter, mm", fontsize=9, fontweight="bold")
        ax.set_ylim(0, ymax)
        if kind_type == DEPTH:       # each whole depth of field inside the graph, as its frame
            for level in range(1, math.ceil(ymax)):
                ax.axhline(level, color=ax.spines["top"].get_edgecolor(),
                           lw=ax.spines["top"].get_linewidth(), zorder=1.5)
        bar_in, left_in, _, _ = layout[kind]
        if kind_type == FRACTION:
            ax.set_ylabel("Illumination (%)", fontsize=9, fontweight="bold")
        elif kind_type == DEPTH:
            _depth_scales(ax, ymax, depth_scales, bar_in, width)
        elif not sensor:
            _subject_scales(ax, ymax, groups, bar_in, width, widths)
        else:
            # which lenses each px bar is for: the first of them (one circled letter fits)
            heads = [next(i for i, c in enumerate(curves)
                          if abs(c.p.optics.pixel_um / pitch - 1) < 0.01) for pitch in pitches]
            _sensor_scales(ax, ymax, mags, pitches, heads, bar_in, left_in, width, widths)
        ax.set_title(name, loc="left", fontweight="bold", fontsize=11, pad=6)
        ax.tick_params(labelsize=9)
        # over the graph's top right corner, clear of the curves, and in its image when the
        # graph is cropped out; a little in from the corner, where a right-hand scale's heading
        # (right-aligned with narrow numbers, as "5.3X" over 0 to 5) reaches over the graph
        ax.annotate(BRAND, xy=(1, 1), xycoords="axes fraction",
                    xytext=(-VERSION_INSET_PT, 3), textcoords="offset points", ha="right",
                    va="bottom",
                    fontsize=SMALL_PT, color="0.4", fontstyle="italic")
        ax.grid(alpha=0.3)
        ax.set_axisbelow(True)
        for lab, d, line in frame_marks(end):
            if line:
                ax.axvline(d, color="0.6", lw=0.8, ls=":")
            ax.text(d, ymax * 0.99, f" {lab}", rotation=90, ha="right", va="top",
                    fontsize=SMALL_PT, color="0.45")
    # The same widths on the subject: one horizontal scale per magnification under the graphs.
    last = axs[-1] if axs else None
    for k, mag in enumerate(mags if axs else []):
        row = fig.add_axes((m["left"] / W, (last.get_position().y0 * H - below - 0.07
                                            - SUBJECT_ROW_IN * k) / H, width / W, 1e-4))
        row.set_xlim(0, end / mag)
        row.yaxis.set_visible(False)
        for side in ("left", "right", "top"):
            row.spines[side].set_visible(False)
        row.patch.set_visible(False)
        row.tick_params(labelsize=9)
        row.annotate(mag_label(mag), xy=(0, 0), xycoords="axes fraction", xytext=(-8, 0),
                     textcoords="offset points", ha="right", va="center", fontsize=9,
                     fontweight="bold", color="0.25")
        if k == len(mags) - 1:             # the label once, under the lowest row
            row.set_xlabel(SUBJECT_MM, fontsize=9, fontweight="bold")
    # The image circle axis's first label, 0, starts at the graph's edge instead of centering on
    # it, clear of the sensor scales' unit labels (um) beside it.
    if axs:
        fig.canvas.draw()
        for ax in axs:
            labels = [t for t in ax.get_xticklabels() if t.get_text()]
            if labels:
                labels[0].set_horizontalalignment("left")
    if maps:
        lowest = fig.get_tightbbox(fig.canvas.get_renderer()).y0    # inches up from the bottom
        _light_maps(fig, maps, H - lowest + LIGHT_GAP_IN, m["left"], lettered)
        fig.light_split_in = lowest - LIGHT_GAP_IN / 2      # the graph above, the maps below
    return fig


def _bar(ax, ymax, scale, x, side):
    """A scale bar at `x` (axes units) beside `ax`: the same heights times `scale`, with its
    ticks and numbers on `side`."""
    bar = ax.twinx()
    bar.set_ylim(0, ymax * scale)
    for spine in bar.spines.values():
        spine.set_visible(False)
    bar.spines[side].set_visible(True)
    bar.spines[side].set_position(("axes", x))
    bar.yaxis.set_ticks_position(side)
    bar.tick_params(labelsize=9)
    return bar


def _unit(ax, ymax, scale, x, unit, dx):
    """`unit` under a bar's zero, centered on its 0 label, which is left (dx -1) or right (+1)."""
    zero = _width_pt(_tick_labels(ymax * scale)[0])      # the 0 label: 0, 0.0 or 0.00
    ax.annotate(unit, xy=(x, 0), xycoords=("axes fraction", "data"),
                xytext=(dx * (BAR_TICK_IN * 72 + zero / 2), -UNIT_DY_PT),
                textcoords="offset points", ha="center", va="top", fontsize=9)


def _heading(ax, x, text):
    """A bar's heading, above the graph."""
    ax.annotate(text, xy=(x, 1), xycoords="axes fraction", xytext=(0, 5),
                textcoords="offset points", ha="center", va="bottom", fontsize=9,
                fontweight="bold", color="0.25")


def _circled_heading(ax, x, lens):
    """A bar's heading: the circled letter of lens `lens` (its index), centered over `x` (axes
    units), where `_heading` puts its text."""
    fig = ax.get_figure()
    W, H = fig.get_size_inches()
    box = ax.get_position()
    pt = LEGEND_LETTER_PT
    y = (1 - box.y1) * H - (5 / 72 + CIRCLE_PER_PT * pt / 72)  # its bottom 5 pt over the graph
    circled(fig, (box.x0 + x * box.width) * W, y, series_letter(lens),
            COLORS[lens % len(COLORS)], pt)


def _under(ax, x, lines):
    """Words centered at `x` (axes units) under a graph's bars: a bold one, then small ones."""
    dy = SENSOR_DY_PT
    for k, text in enumerate(lines):
        ax.annotate(text, xy=(x, 0), xycoords=("axes fraction", "data"), xytext=(0, -dy),
                    textcoords="offset points", ha="center", va="top",
                    fontsize=9 if k == 0 else SMALL_PT, color="0.25" if k == 0 else "0.4",
                    fontweight="bold" if k == 0 else "normal")
        dy += 11


def _right_words(ax, ymax, scales, xs, under, margin):
    """Headings (each bar's magnification) and the words under a set of right-hand bars whose
    numbers sit right of the bar: each heading right-aligned with the end of its bar's numbers,
    and the words under them with the page's right margin (`margin`, axes units), rather than
    centered on the bar, so they keep clear of the graph and of the image-circle axis's last
    number. `scales`: (scale, heading) per bar."""
    ends = []
    for (scale, head), x in zip(scales, xs, strict=True):
        end = BAR_TICK_IN * 72 + _numbers_in(ymax * scale) * 72
        if head:
            ax.annotate(head, xy=(x, 1), xycoords="axes fraction", xytext=(end, 5),
                        textcoords="offset points", ha="right", va="bottom", fontsize=9,
                        fontweight="bold", color="0.25")
        ends.append((x, end))
    dy = SENSOR_DY_PT
    for k, text in enumerate(under):
        ax.annotate(text, xy=(margin, 0), xycoords=("axes fraction", "data"), xytext=(0, -dy),
                    textcoords="offset points", ha="right", va="top",
                    fontsize=9 if k == 0 else SMALL_PT, color="0.25" if k == 0 else "0.4",
                    fontweight="bold" if k == 0 else "normal")
        dy += 11


def _depth_scales(ax, ymax, depth_scales, bar_in, width):
    """The axial graphs (astigmatism, axial CA, field curvature): a fraction of the depth of
    field on the left, the answer to how fine a focus step must be, and on the right the same as
    a depth at the subject (the thickness of a hair, say), one bar per NA, as the lateral graphs'
    subject bars; when there are several, each headed by the circled letter of the first lens at
    its NA, as the px bars. In um, or in mm where a bar's numbers would run to thousands (a
    camera lens's depth of field: `depth_bar`)."""
    xs = [1 + b / width for b in bar_in]
    scales = [depth_bar(ymax, um) for um, _ in depth_scales]
    for (scale, unit), (_, lens), x in zip(scales, depth_scales, xs, strict=True):
        _bar(ax, ymax, scale, x, "right")
        _unit(ax, ymax, scale, x, unit, 1)
        if len(depth_scales) > 1:
            _circled_heading(ax, x, lens)
    end = 1 + (bar_in[-1] + BAR_TICK_IN + _numbers_in(ymax * scales[-1][0])) / width
    _right_words(ax, ymax, [(scale, "") for scale, _ in scales], xs, ["Subject"], end)
    ax.set_ylabel("Fraction of Depth of Field", fontsize=9, fontweight="bold")


def _subject_scales(ax, ymax, groups, bar_in, width, widths):
    """Heights in um at the subject, on the graph's own axis. On the right, one bar per
    (magnification, pixel size), `groups`, gives them on the sensor: px left of the bar and um
    right of it, headed by its magnification, with "Sensor" and the image width under them."""
    xs = [1 + b / width for b in bar_in]
    for (mag, pitch), x in zip(groups, xs, strict=True):
        _bar(ax, ymax, mag, x, "right")
        _unit(ax, ymax, mag, x, "μm", 1)
        _bar(ax, ymax, mag / pitch, x, "left")
        _unit(ax, ymax, mag / pitch, x, "px", -1)
        _heading(ax, x, mag_label(mag))
    mag = groups[-1][0]
    _right_words(ax, ymax, [(mag, "") for _ in groups], xs, ["Sensor", f"({widths} wide)"],
                 1 + (bar_in[-1] + BAR_TICK_IN + _numbers_in(ymax * mag)) / width)
    ax.set_ylabel("Subject μm", fontsize=9, fontweight="bold")


def _sensor_scales(ax, ymax, mags, pitches, heads, bar_in, left_in, width, widths):
    """Heights on the sensor: um on the graph's own axis, then px on a bar per pixel size beyond
    its numbers (headed, when there are several, by the circled letter of the first lens each
    is for: `heads`, their indices), with "Sensor" and the image width under them. On the right,
    one bar per magnification gives them in um at the subject, with "Subject" under them."""
    xs = [1 + b / width for b in bar_in]
    for mag, x in zip(mags, xs, strict=True):
        _bar(ax, ymax, 1 / mag, x, "right")
        _unit(ax, ymax, 1 / mag, x, "μm", 1)
    _right_words(ax, ymax, [(1 / mag, mag_label(mag)) for mag in mags], xs, ["Subject"],
                 1 + (bar_in[-1] + BAR_TICK_IN + _numbers_in(ymax / mags[-1])) / width)
    _unit(ax, ymax, 1.0, 0.0, "μm", -1)          # um on the graph's own axis
    for k, pitch in enumerate(pitches):
        x = -left_in[k] / width
        _bar(ax, ymax, 1 / pitch, x, "left")
        _unit(ax, ymax, 1 / pitch, x, "px", -1)
        if len(pitches) > 1:                        # which lenses each px bar is for
            _circled_heading(ax, x, heads[k])
    _under(ax, -left_in[-1] / 2 / width, ["Sensor", f"({widths} wide)"])


def _write_jpeg(fig, path: Path, box: Bbox | None = None) -> None:
    """The figure (or `box` of it, as `write_image`) as a JPEG no larger than JPEG_MAX_PX on its
    longest side and JPEG_MAX_BYTES."""
    crop = dict(bbox_inches="tight", pad_inches=PAD_IN) if box is None else \
        dict(bbox_inches=box.padded(PAD_IN))
    box = box or fig.get_tightbbox(fig.canvas.get_renderer())
    longest = max(box.width, box.height) + 2 * PAD_IN
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=JPEG_MAX_PX / longest, **crop)
    img = Image.open(buf).convert("RGB")
    while True:
        if max(img.size) > JPEG_MAX_PX:
            k = JPEG_MAX_PX / max(img.size)
            img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
        for quality in range(92, 40, -4):
            out = io.BytesIO()
            img.save(out, "JPEG", quality=quality, optimize=True)
            if out.tell() <= JPEG_MAX_BYTES:
                path.write_bytes(out.getvalue())
                return
        img = img.resize((round(img.width * 0.9), round(img.height * 0.9)), Image.LANCZOS)


SUMMARY_IMAGE = "summary"     # the first page's table as an image: <name>.summary.png


def _summary_box(fig) -> Bbox | None:
    """Where the title, legend, summary table and warnings are on the first page `fig` (inches
    from the bottom left), for an image of them without the graph under; None if `fig` has no
    table. They are the figure's own texts and marks above the table's bottom."""
    bottom = getattr(fig, "summary_bottom_in", None)
    if bottom is None:
        return None
    renderer = fig.canvas.get_renderer()
    boxes = []
    for a in fig.get_children():
        if a is fig.patch or isinstance(a, Axes):
            continue
        try:
            box = a.get_window_extent(renderer)
        except (AttributeError, TypeError):
            continue
        box = Bbox(box.get_points() / fig.dpi)
        if box.width > 0 and box.height > 0 and box.y0 >= bottom - 0.02:
            boxes.append(box)
    return Bbox.union(boxes) if boxes else None


def write_image(fig, folder: Path, name: str, box: Bbox | None = None) -> list[Path]:
    """One graph as `<name>.png` (cropped to its content, or to `box`, inches from the bottom
    left) and `<name>.jpg` (for posting) in `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    png, jpg = folder / f"{name}.png", folder / f"{name}.jpg"
    crop = dict(bbox_inches="tight", pad_inches=PAD_IN) if box is None else \
        dict(bbox_inches=box.padded(PAD_IN))
    fig.savefig(png, dpi=PNG_DPI, **crop)
    _write_jpeg(fig, jpg, box)
    return [png, jpg]


def draw(profiles: list[Profile], path: str | Path, title: str = "", pages=(), images=(),
         image_pages=(), notes: str = "", plots=(), units: str = "sensor") -> list[Path]:
    """Write the chart for `profiles`: `<path>.pdf`, the summary first (`summary.py`, with the
    user's `notes` at its top) with the blur graph under it, then the other graphs flowed two to
    a page (`page_figures`), and each graph on its own
    as a PNG and a JPG in a `charts` folder beside it, named
    `<name>.<graph>`, the name being the PDF's without a trailing ".chart". A `path` that ends
    in .pdf, .png or .jpg is trimmed first. `pages` are more figures
    (letter pages) for the end of the PDF, such as the edge map, and `images` (name, figure)
    more graphs for the charts folder; only a chart of one lens takes them. `image_pages` are
    images (such as each lens's edge map in a comparison) for the end of the PDF, one per page.
    `plots` (name, figure; `plot.py`) are a comparison's measure-against-parameter graphs: each
    goes in the charts folder as `<name>.<plot name>` and in the PDF, two to a page where they
    fit, on the first pages after the summary page. The summary table, with the title and legend
    over it, is also an image of its own: `<name>.summary`. `units` as for `_figure`. Returns
    the files written."""
    if (pages or images) and len(profiles) != 1:
        raise ValueError("extra pages go only with a chart of one lens")
    base = Path(path)
    if base.suffix.lower() in EXTENSIONS:
        base = base.with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    pdf = base.with_name(f"{base.name}.pdf")
    stem = base.name[:-len(".chart")] if base.name.endswith(".chart") else base.name
    folder = base.parent / CHARTS_FOLDER
    written, plot_images = [], []
    for name, f in plots:                  # the graphs' own files, and their pages' images
        files = write_image(f, folder, f"{stem}.{name}")
        plot_images.append(files[0])
        written += files
        plt.close(f)
    figs = page_figures(profiles, title, notes, _image_pages(plot_images), units)
    extra = [_image_page(Path(i)) for i in image_pages]
    with PdfPages(pdf) as doc:
        for f in [*figs, *pages, *extra]:
            doc.savefig(f)
    box = _summary_box(figs[0])               # the table on the first page, for posting
    table_files = write_image(figs[0], folder, f"{stem}.{SUMMARY_IMAGE}", box) if box else []
    for f in [*figs, *extra]:
        plt.close(f)
    written = [pdf, *written]
    for kind in graphs(profiles):
        f = _figure(profiles, title, (kind,), units=units)
        split = getattr(f, "light_split_in", None)
        if split is None:
            written += write_image(f, folder, f"{stem}.{kind}")
        else:            # relative illumination: the graph, and the light maps under it, apart
            box = f.get_tightbbox(f.canvas.get_renderer())
            written += write_image(f, folder, f"{stem}.{kind}",
                                   Bbox([[box.x0, split], [box.x1, box.y1]]))
            written += write_image(f, folder, f"{stem}.{LIGHT_MAPS_IMAGE}",
                                   Bbox([[box.x0, box.y0], [box.x1, split]]))
        plt.close(f)
    for name, f in images:
        written += write_image(f, folder, f"{stem}.{name}")
    return written + table_files


EDGE_IMAGE = "edges"      # the edge map's image in a lens's charts folder: <name>.edges.png


def lens_images(profile_path: str | Path) -> list[Path]:
    """A lens's map image, written by -measure in the charts folder beside its profile
    (`charts/<name>.edges.png` for `<name>.profile.json`), if it is there."""
    p = Path(profile_path)
    name = p.name[:-len(".profile.json")] if p.name.endswith(".profile.json") else p.stem
    image = p.parent / CHARTS_FOLDER / f"{name}.{EDGE_IMAGE}.png"
    return [image] if image.is_file() else []


IMAGE_GAP_IN = 0.3           # between images stacked on a page


def _image_pages(paths: list[Path], per_page: int = 2) -> list:
    """Letter pages of images as `_image_page` makes them, but up to `per_page` stacked on a page
    where they fit (each as wide as the margins allow, or the page's height permits)."""
    W, H = PAGE
    side = MARGINS["left"] * 0.6
    width = W - 2 * side
    room = H - MARGINS["top"] - MARGINS["bottom"]
    pages: list[list] = []
    used = 0.0
    for path in paths:
        img = np.asarray(Image.open(path).convert("RGB"))
        height = min(width * img.shape[0] / img.shape[1], room)
        need = height + (IMAGE_GAP_IN if pages and pages[-1] else 0.0)
        if not pages or len(pages[-1]) >= per_page or used + need > room:
            pages.append([])
            used, need = 0.0, height
        pages[-1].append((img, height))
        used += need
    figs = []
    for page in pages:
        fig = plt.figure(figsize=PAGE)
        y = H - MARGINS["top"]
        for img, height in page:
            w = height * img.shape[1] / img.shape[0]
            ax = fig.add_axes(((W - w) / 2 / W, (y - height) / H, w / W, height / H))
            ax.imshow(img, interpolation="none")
            ax.set_axis_off()
            y -= height + IMAGE_GAP_IN
        figs.append(fig)
    return figs


def _image_page(path: Path):
    """A letter page with an image on it, as large as the margins allow, at the top."""
    img = np.asarray(Image.open(path).convert("RGB"))
    W, H = PAGE
    side = MARGINS["left"] * 0.6
    width = W - 2 * side
    height = min(width * img.shape[0] / img.shape[1], H - MARGINS["top"] - MARGINS["bottom"])
    width = height * img.shape[1] / img.shape[0]
    fig = plt.figure(figsize=PAGE)
    ax = fig.add_axes(((W - width) / 2 / W, (H - MARGINS["top"] - height) / H, width / W,
                       height / H))
    ax.imshow(img, interpolation="none")
    ax.set_axis_off()
    return fig
