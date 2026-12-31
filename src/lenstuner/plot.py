"""One measure of a comparison's lenses plotted against one parameter of each (`-plot=`).

`-plot=center_blur:f_number` draws each profile's center blur against its f-number: one point
per profile, a curve through them in order of the parameter, or with `smooth` a polynomial fitted
to them, the points left as dots. The measures are results from the
profile (`METRICS`); the parameters are lenstuner.cfg's settings (`PARAMS`), as given or, where a
setting wasn't given, as worked out from the others (the magnification measured, an f-number from
the NA and magnification), so any of them can be plotted whichever way the lens was described.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, NullFormatter

from lenstuner import chart, settings, summary
from lenstuner.profile import Profile

SMOOTH_LABEL = "Smoothed"      # the legend's name for the fitted line
SMOOTH_SAMPLES = 200           # points the fitted line is drawn through
TICK_STEPS = [1, 2, 5, 10]     # a linear setting's ticks are these apart, times ten to a power


class PlotError(ValueError):
    """A -plot request that can't be drawn; the message says why."""


def _center_blur(p: Profile) -> float | None:
    return summary.center_blur(p)


def _edge_blur(p: Profile) -> float | None:
    """The blur at the edge of the measured field, um at the subject."""
    if p.mtf50 is None:
        return None
    return (float(chart.blur_curve(p)(p.mtf50.rho_max)) * chart.BLUR_PER_SIGMA
            * p.optics.subject_um_per_px)


def _lateral_ca(p: Profile) -> float | None:
    ca = summary.lateral_ca(p)
    return None if ca is None else ca[0]


def _magnification(p: Profile) -> float | None:
    return float((p.measured or {}).get("magnification", p.optics.magnification))


def _distortion(p: Profile) -> float | None:
    d = (p.measured or {}).get("distortion_at_corner")
    return None if d is None else 100 * d * summary.FIELD ** 2


def _na(p: Profile) -> float | None:
    """The NA measured from the edges' blur growth (None where it couldn't be, and the one
    given was used)."""
    return float(p.optics.na) if (p.measured or {}).get("na_from") == "edges" else None


def _na_percent(p: Profile) -> float | None:
    """The measured NA as a share of the nominal one (% ; None if either is missing)."""
    na, nominal = _na(p), p.optics.given_na
    return None if na is None or not nominal else 100 * na / nominal


def _depth(kind: str, edge: bool):
    """A focus graph's value (um at the subject) at the center, or where its curve ends."""
    def read(p: Profile) -> float | None:
        c = chart._Curves(p)
        d = c.data(kind)
        if d is None or not c.dof_subject_um:
            return None
        x, y = d[0], d[1]
        v = y[int(np.argmax(x))] if edge else np.interp(0.0, x, y)
        return float(v) * c.dof_subject_um
    return read


WIDTH, DEPTH, PLAIN = "width", "depth", "plain"     # how a measure's vertical scales read
#: Each measure: its short name, its axis label when it has one scale, how to read it from a
#: profile (None: this profile hasn't it; widths and depths in um at the subject), its kind
#: (a width has the Blur graph's scales: the sensor's, px and um, on the left and the subject's on
#: the right, or with `units` "subject" the other way round; a depth the focus graphs': depths of
#: field on the left, the subject's um on the right; where the lenses don't share one, a single
#: scale at the subject), and whether its axis starts at zero.
METRICS: dict[str, tuple[str, str, Callable, str, bool]] = {
    "center_blur": ("Center Blur", "Center blur, subject µm", _center_blur, WIDTH, True),
    "edge_blur": ("Edge Blur", "Edge blur, subject µm", _edge_blur, WIDTH, True),
    "lateral_ca": ("Lateral CA", "Lateral CA at 0.7 field, subject µm", _lateral_ca, WIDTH,
                   True),
    "axial_ca": ("Axial CA", "Axial CA at the center, subject µm", _depth("axial_ca", False),
                 DEPTH, True),
    "field_curvature": ("Field Curvature", "Field curvature at the edge, subject µm",
                        _depth("field_curvature", True), DEPTH, True),
    "astigmatism": ("Astigmatism", "Astigmatism at the edge, subject µm",
                    _depth("astigmatism", True), DEPTH, True),
    "magnification": ("Magnification", "Measured magnification", _magnification, PLAIN, False),
    "distortion": ("Distortion", "Distortion at 0.7 field, %", _distortion, PLAIN, False),
    "na": ("Measured NA", "Measured NA", _na, PLAIN, True),
    "na_percent": ("Measured NA", "Measured NA, % of nominal", _na_percent, PLAIN, True),
}
#: A line drawn beside a measure's curve where there is something to compare it with (the blur
#: has the Diffraction Limit): its legend entry, and its value for a profile.
REFERENCES: dict[str, tuple[str, Callable]] = {
    "na": ("Nominal NA", lambda p: p.optics.given_na),
    "na_percent": ("Nominal", lambda p: 100.0),
}
BLUR_METRICS = ("center_blur", "edge_blur")      # drawn with the Diffraction Limit beside them


def _setting(p: Profile, key: str) -> float | None:
    v = (p.settings or {}).get(key)
    return None if v is None else float(v)


def _f_number(p: Profile) -> float | None:
    given = _setting(p, "f_number")
    if given is not None:
        return given
    o = p.optics
    m, na = o.nominal_magnification, o.nominal_na
    return m / (2 * na * (1 + m))


def _working_f_number(p: Profile) -> float | None:
    given = _setting(p, "working_f_number")
    if given is not None:
        return given
    o = p.optics
    return o.nominal_magnification / (2 * o.nominal_na)


def _step_um(p: Profile) -> float | None:
    given = _setting(p, "step_um")
    return given if given is not None else (p.focus or {}).get("step_um")


#: Each parameter (a lenstuner.cfg key): its axis label, how to read or work it out of a profile,
#: whether it is a ratio (a log axis, ticks at the lenses' own values), and how a tick reads.
PARAMS: dict[str, tuple[str, Callable, bool, str]] = {
    "f_number": ("f-number", _f_number, True, "f/{:g}"),
    "working_f_number": ("Working f-number", _working_f_number, True, "f/{:g}"),
    "magnification": ("Magnification", lambda p: p.optics.nominal_magnification, True, "{:g}X"),
    "na": ("NA", lambda p: p.optics.nominal_na, True, "{:.3g}"),
    "pixel_pitch_um": ("Pixel pitch, µm", lambda p: p.optics.pixel_um, False, "{:g}"),
    "step_um": ("Focus step, µm", _step_um, False, "{:g}"),
    "wavelength_nm": ("Wavelength, nm", lambda p: p.optics.wavelength_um * 1000, False, "{:g}"),
    "grid_square_mm": ("Grid square, mm", lambda p: _setting(p, "grid_square_mm"), False, "{:g}"),
}


def parse(text: str) -> list[tuple[str, str]]:
    """`-plot`'s value: measure:parameter pairs, comma separated, as (measure, parameter)."""
    out = []
    for item in (t.strip() for t in text.split(",")):
        metric, colon, param = item.partition(":")
        if not colon or not metric or not param:
            raise PlotError(f"-plot wants measure:parameter, such as center_blur:f_number, "
                            f"not {item!r}")
        if metric not in METRICS:
            raise PlotError(f"-plot: {metric!r} is not a measure; they are "
                            f"{', '.join(METRICS)}")
        if not settings.PARAM_NAME.fullmatch(param):
            raise PlotError(f"-plot: {param!r} isn't a setting's or a [params] name (letters, "
                            "digits and underscores)")
        if (metric, param) not in out:
            out.append((metric, param))
    return out


def _setting_spec(param: str, profiles: list[Profile]):
    """The setting `param`'s (axis label, how to read it, log axis?, tick format): one of
    PARAMS, or an entry of the lenstuner.cfg's [params] in any of the `profiles`, which has the
    label it was given there, else its name as words, and a linear axis."""
    if param in PARAMS:
        return PARAMS[param]
    mine = [(p.settings or {}).get(settings.PARAMS, {}).get(param) for p in profiles]
    mine = [m for m in mine if m]
    if not mine:
        found = sorted({n for p in profiles for n in (p.settings or {}).get(settings.PARAMS, {})})
        raise PlotError(f"-plot: {param!r} is not a setting, nor in the [params] of any of the "
                        f"profiles. The settings are {', '.join(PARAMS)}"
                        + (f"; their [params] are {', '.join(found)}" if found else ""))
    label = next((m["label"] for m in mine if m.get("label")), param.replace("_", " ").capitalize())

    def read(p: Profile) -> float | None:
        entry = ((p.settings or {}).get(settings.PARAMS) or {}).get(param)
        return None if entry is None else float(entry["value"])

    return label, read, False, "{:g}"


def image_name(metric: str, param: str) -> str:
    """The graph's name in the charts folder: `<chart>.<this>`."""
    return f"{metric}_vs_{param}"


def figure(profiles: list[Profile], metric: str, param: str, title: str = "", smooth: int = 0,
           units: str = "sensor"):
    """The plot of `metric` against `param` over `profiles`, a letter page as the graphs are,
    with the graphs' own scales for what it measures: a width (blur, lateral CA) in um on the
    sensor, as the Blur graph, with px beside it and um at the subject on bars on the right, one
    per magnification (with `units` "subject", um at the subject, with the sensor's px and um on
    the right, as the Blur graph's then); a depth (the focus measures) in depths of field with
    um at the subject on the right, one bar per NA, as the focus graphs; anything else one
    scale. The points are
    joined by straight lines, or with `smooth` (a degree, 1 or more) left as dots under a
    polynomial of that degree fitted to them by least squares (in the logarithm of the setting
    where its scale is logarithmic)."""
    short, ylabel, read_y, kind, from_zero = METRICS[metric]
    xlabel, read_x, log, tick = _setting_spec(param, profiles)
    points = []
    for p in profiles:
        x, y = read_x(p), read_y(p)
        if x is not None and y is not None and np.isfinite(x) and np.isfinite(y):
            points.append((float(x), float(y), p))
    if len(points) < 2:
        raise PlotError(f"{short} versus {xlabel.lower()} needs at least two profiles with "
                        f"both; {len(points)} of {len(profiles)} have")
    settings = len({x for x, _, _ in points})
    if smooth and settings <= smooth:
        raise PlotError(f"{short} versus {xlabel.lower()}: smooth = {smooth} needs at least "
                        f"{smooth + 1} different values of the setting; there are {settings}")
    points.sort(key=lambda t: t[0])
    xs = np.array([t[0] for t in points])
    subject = np.array([t[1] for t in points])
    lenses = [t[2] for t in points]
    mags = [p.optics.magnification for p in lenses]
    reference = []
    ref_label = chart.DIFFRACTION_LABEL
    pitches: list[float] = []
    depth_scales: list[tuple[float, str]] = []         # um per depth of field, and its heading
    sensor = units == "sensor"
    groups = None
    if kind == WIDTH:
        ys = subject * np.array(mags) if sensor else subject    # um on the sensor, or subject
        reference = [chart._Curves(p, sensor=sensor).diffraction for p in lenses] \
            if metric in BLUR_METRICS else []
        pitches = [min(p.optics.pixel_um for p in lenses)]
        every = chart._by_closeness(mags)
        bar_mags = [every[0], every[-1]] if len(every) > 2 else every
        groups = None if sensor else chart.subject_groups(lenses, bar_mags)
    elif kind == DEPTH:
        dofs = [chart._Curves(p).dof_subject_um for p in lenses]
        if not all(dofs):
            raise PlotError(f"{short} versus {xlabel.lower()}: a profile has no focus data")
        ys = subject / np.array(dofs)                  # depths of field
        by_na: dict[float, tuple[float, str]] = {}
        for x, d, p in zip(xs, dofs, lenses, strict=True):
            by_na.setdefault(round(p.optics.na, 4), (d, tick.format(x)))
        nas = [v for _, v in sorted(by_na.items())]
        depth_scales = [nas[0], nas[-1]] if len(nas) > 2 else nas
    else:
        ys = subject
        if metric in REFERENCES:
            ref_label, read_ref = REFERENCES[metric]
            reference = [read_ref(p) for p in lenses]
            if any(r is None for r in reference):
                reference = []
    curve = _smooth_line(xs, ys, smooth, log) if smooth else None
    highest = max(float(ys.max()), float(curve[1].max()) if curve else 0.0)
    W, H = chart.PAGE
    title_lines = chart._wrap(title, 58) if title else []
    title_h = 0.24 * len(title_lines) + 0.12 if title else 0.0
    if reference:                      # the reference line (the nominal NA, say) inside too
        top = chart.nice_top(max(highest, max(reference)))
    elif kind == DEPTH:
        top = max(chart.nice_top(highest), chart.MIN_DEPTH_TOP)
    else:
        top = chart.nice_top(highest)
    # room for the scale bars, as the graphs lay them out
    left, right = chart.MARGINS["left"], 0.5
    bar_in = left_in = []
    if kind == WIDTH and not sensor:   # the words Sensor and the width end with the bars
        widths = chart.widths_text(lenses, [g[1] for g in groups])
        bar_in, _, edge, _ = chart._bars(False, top, bar_mags, pitches, groups=groups)
        right = edge + chart.RIGHT_PAD_IN
    elif kind == WIDTH:
        widths = chart.widths_text(lenses, pitches)
        bar_in, left_in, edge, ledge = chart._bars(False, top, bar_mags, pitches)
        words = chart._width_pt("Subject", weight="bold") / 72
        heads = max(chart._width_pt(chart.mag_label(m), weight="bold") for m in bar_mags) / 72
        right = max(edge, (bar_in[0] + bar_in[-1]) / 2 + words / 2,
                    bar_in[-1] + heads / 2) + chart.RIGHT_PAD_IN
        left = max(left, ledge + chart.RIGHT_PAD_IN, left_in[-1] / 2 + max(
            chart._width_pt("Sensor", weight="bold"), chart._width_pt(f"({widths} wide)") * 0.9)
            / 72 / 2 + chart.RIGHT_PAD_IN)
    elif kind == DEPTH:
        bar_in, _, edge, _ = chart._bars(True, top, [], [], depth_scales)
        right = edge + chart.RIGHT_PAD_IN
    panel_h, heading = 1.25 * chart.PANEL_IN, 0.3
    fig = plt.figure(figsize=chart.PAGE)
    y_top = H - chart.MARGINS["top"]
    if title:
        fig.text(chart.MARGINS["left"] / W, y_top / H, "\n".join(title_lines), fontsize=13,
                 fontweight="bold", ha="left", va="top")
    y_top -= title_h + heading
    width_in = W - left - right
    ax = fig.add_axes((left / W, (y_top - panel_h) / H, width_in / W, panel_h / H))
    color = chart.COLORS[0]
    if curve:
        ax.plot(xs, ys, color=color, linestyle="none", marker="o", markersize=6, zorder=3,
                label=short)
        ax.plot(*curve, color=color, linewidth=2, zorder=3, label=SMOOTH_LABEL)
    else:
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6, zorder=3,
                label=short)
    if reference:                               # beside the Diffraction Limit, as the graphs
        ax.plot(xs, reference, color="0.35", linewidth=1, linestyle=(0, (4, 3)), zorder=2,
                label=ref_label)
    if reference or curve:
        ax.legend(loc="lower right", frameon=False, fontsize=chart.LEGEND_SMALL_PT + 1)
    if log:
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([tick.format(v) for v in xs])
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:                              # ticks 1, 2 or 5 apart (times ten to a power), not 2.5
        ax.xaxis.set_major_locator(MaxNLocator(steps=TICK_STEPS))
    ax.margins(x=0.08)
    if kind in (WIDTH, DEPTH) or from_zero:
        ax.set_ylim(0, top)
    else:
        ax.margins(y=0.15)
    if kind == DEPTH:                  # each whole depth of field inside the graph, as its frame
        for level in range(1, math.ceil(top)):
            ax.axhline(level, color=ax.spines["top"].get_edgecolor(),
                       lw=ax.spines["top"].get_linewidth(), zorder=1.5)
    ax.set_title(f"{short} versus {xlabel.lower()}", loc="left", fontweight="bold",
                 fontsize=11, pad=6)
    ax.set_xlabel(xlabel, fontsize=9, fontweight="bold")
    ax.tick_params(labelsize=9)
    if kind == WIDTH and not sensor:
        chart._subject_scales(ax, top, groups, bar_in, width_in, widths)
    elif kind == WIDTH:
        chart._sensor_scales(ax, top, bar_mags, pitches, [0] * len(pitches), bar_in, left_in,
                             width_in, widths)
    elif kind == DEPTH:
        _depth_scales(ax, top, depth_scales, bar_in, width_in)
    else:
        ax.set_ylabel(ylabel, fontsize=9, fontweight="bold")
    ax.annotate(chart.BRAND, xy=(1, 1), xycoords="axes fraction",
                xytext=(-chart.VERSION_INSET_PT, 3), textcoords="offset points", ha="right",
                va="bottom", fontsize=chart.SMALL_PT, color="0.4", fontstyle="italic")
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)
    return fig


def _smooth_line(xs: np.ndarray, ys: np.ndarray, degree: int, log: bool
                 ) -> tuple[np.ndarray, np.ndarray]:
    """The polynomial of `degree` fitted to the points by least squares, sampled across them;
    in the logarithm of x where the axis is logarithmic."""
    u = np.log(xs) if log else xs
    fit = np.polynomial.Polynomial.fit(u, ys, degree)
    grid = np.linspace(u.min(), u.max(), SMOOTH_SAMPLES)
    return (np.exp(grid) if log else grid), fit(grid)


def _depth_scales(ax, top, depth_scales, bar_in, width_in) -> None:
    """The focus graphs' scales (`chart._depth_scales`): depths of field on the left, and on the
    right um (or mm) at the subject, a bar per NA, each headed by the setting of the first lens
    at it."""
    xs = [1 + b / width_in for b in bar_in]
    scales = [chart.depth_bar(top, um) for um, _ in depth_scales]
    for (scale, unit), x in zip(scales, xs, strict=True):
        chart._bar(ax, top, scale, x, "right")
        chart._unit(ax, top, scale, x, unit, 1)
    end = 1 + (bar_in[-1] + chart.BAR_TICK_IN + chart._numbers_in(top * scales[-1][0])) / width_in
    heads = [head if len(depth_scales) > 1 else "" for _, head in depth_scales]
    chart._right_words(ax, top, [(scale, h) for (scale, _), h in zip(scales, heads, strict=True)],
                       xs, ["Subject"], end)
    ax.set_ylabel("Fraction of Depth of Field", fontsize=9, fontweight="bold")
