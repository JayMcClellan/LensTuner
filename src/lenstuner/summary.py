"""The summary: the chart's first page holds the legend, then this table, then the blur graph,
then the user's note.

The table has one column per lens (headed by its letter, with more than one): the magnification
and NA as measured, each as a percentage of the nominal one, and under the NA the working
f-number and depth of field that follow from it; the distortion at 0.7 field; the blur at the
center, measured from
the edges nearest it; and the lateral CA at 0.7 field, against the blur there. It shows what the
graphs don't, or not at a glance. The note (a .txt or .md file: what the experiment was, how it
was set up) goes under the blur graph and runs on to pages of its own if it is long; the other
graphs follow, and the lenses' maps (with what each was measured from) come last.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from lenstuner import chart
from lenstuner.profile import Profile

NOTES_SUFFIXES = (".txt", ".md")
MAX_NOTES_BYTES = 20_000
NOTE_PT = 9.5
NOTE_LINE_IN = 0.18
CELL_PT = 9.5
DETAIL_PT = 8
LINE_IN = 0.16             # a line of the table
ROW_GAP_IN = 0.1           # between its rows
LABEL_IN = 1.75            # the row names' column
FIELD = 0.7                # distortion and lateral CA are given at this share of the
#                            half-diagonal: well inside what is measured (the corner isn't)
DISTORTION_ROW = "Distortion, 0.7 field %"
CA_ROW = "Lateral CA, Subject µm"
BLUR_ROW = "Center Blur, Subject µm"   # and under it, in the camera's own pixels
NA_ROW = "NA"
# under a row's name: what its numbers (and the small ones under them, line for line) mean
ROW_NOTES = {"Magnification": "% of nominal",
             NA_ROW: "% of nominal\nWorking f-number\nDepth of field",
             DISTORTION_ROW: "+ = pincushion", BLUR_ROW: "% of nominal\nPixels",
             CA_ROW: "0.7 field; % of blur"}
LETTER_PT = 10             # a column's heading: its lens's letter, in a circle
LETTER_IN = 0.26           # ... and the inches it takes
MAX_COLUMN_IN = 1.5        # a lens's column at most
DIGIT_EM = 0.64            # a digit's width, in its type size (the sans's figures)
COLUMN_FILL = 0.88         # the widest number takes at most this share of its column: smaller
#                            type, with many lenses, keeps the columns apart
NOTE_GAP_IN = 0.35         # between the blur graph and the note under it


class SummaryError(ValueError):
    pass


NOTES_NAMES = ("notes.md", "notes.txt")


def find_notes(folder: str | Path) -> str:
    """The note in `folder` (notes.md or notes.txt), or "" without one. Both is an error: which
    one was meant?"""
    found = [Path(folder) / n for n in NOTES_NAMES if (Path(folder) / n).is_file()]
    if len(found) > 1:
        raise SummaryError(f"{folder}: both notes.md and notes.txt are here; keep one")
    return read_notes(found[0]) if found else ""


def read_notes(path: str | Path) -> str:
    """The user's note for the summary: a .txt or .md file, UTF-8."""
    p = Path(path)
    if p.suffix.lower() not in NOTES_SUFFIXES:
        raise SummaryError(f"{p}: the notes must be a .txt or .md file")
    if not p.is_file():
        raise SummaryError(f"{p}: file not found")
    if p.stat().st_size > MAX_NOTES_BYTES:
        raise SummaryError(f"{p}: the notes are over {MAX_NOTES_BYTES // 1000} KB; the summary "
                           "has room for a short note")
    try:
        return p.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise SummaryError(f"{p}: the notes must be plain text (UTF-8)") from None


def _plain(text: str) -> str:
    """Markdown's inline marks taken off: **bold**, *italic*, `code`, [link](url)."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return re.sub(r"(\*\*|__|\*|`)", "", text)


def note_lines(text: str, chars: int) -> list[tuple[str, bool, str]]:
    """The note as lines to set: (text, bold, indent). Plain text and simple Markdown: # headings
    in bold, - or * bullets, blank lines between paragraphs, the rest wrapped."""
    out: list[tuple[str, bool, str]] = []
    para: list[str] = []

    def flush():
        if para:
            for line in textwrap.wrap(_plain(" ".join(para)), chars) or [""]:
                out.append((line, False, ""))
            para.clear()

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            flush()
            if out and out[-1][0]:
                out.append(("", False, ""))
            continue
        heading = re.match(r"#{1,6}\s+(.*)", line)
        bullet = re.match(r"[-*+]\s+(.*)", line)
        if heading:
            flush()
            out.append((_plain(heading.group(1)), True, ""))
        elif bullet:
            flush()
            wrapped = textwrap.wrap(_plain(bullet.group(1)), chars - 3) or [""]
            out.append(("•  " + wrapped[0], False, ""))
            out += [(w, False, "    ") for w in wrapped[1:]]
        else:
            para.append(line)
    flush()
    while out and not out[-1][0]:
        out.pop()
    return out


def center_blur(p: Profile) -> float | None:
    """The blur at the frame's center, um at the subject: the Blur graph's curve there, the
    smooth fit through every dot (the center's own, measured in a disc around it, among them),
    which a noisy dot moves less than it moves itself. One point, so it compares between
    frames of any size. None where the blur wasn't measured."""
    if p.mtf50 is None:
        return None
    return float(chart.worst_case_blur(p)(0.0)) * chart.BLUR_PER_SIGMA * p.optics.subject_um_per_px


def lateral_ca(p: Profile) -> tuple[float, float | None] | None:
    """The color images' separation at FIELD, the furthest-apart pair of the three
    (`chart.furthest_apart`, as the Lateral CA graph draws it), and the blur there (as the Blur
    graph does; None where the blur wasn't measured, or doesn't reach FIELD), both um at the
    subject: a fringe much smaller than the blur doesn't show. None for a monochrome profile, or
    one whose CA doesn't reach FIELD."""
    if p.monochrome:
        return None
    c = chart._Curves(p, sensor=False)
    at = FIELD * c.mm_per_rho
    if not len(c.ca_x) or at > c.ca_x[-1]:
        return None
    blur = (float(np.interp(at, c.blur_x, c.blur_y))
            if p.mtf50 is not None and at <= c.blur_x[-1] else None)
    return float(np.interp(at, c.ca_x, c.ca_y)), blur


def _fmt(v: float, digits: int = 3) -> str:
    """`v` to `digits` significant figures, trailing zeros kept so a column reads alike (3.60
    beside 3.57); a whole number too large for them is just rounded (1375, not 1.38e+03)."""
    if abs(v) >= 10 ** digits:
        return f"{v:.0f}"
    return f"{v:#.{digits}g}".rstrip(".")


def depth_text(um: float, micron: str = "µm") -> str:
    """A depth at the subject to 3 significant figures, with its unit: um (`micron`, as written),
    or mm from chart.DEPTH_MM_FROM_UM, as the focus graphs' bars read."""
    if um >= chart.DEPTH_MM_FROM_UM:
        return f"{_fmt(um / 1000)} mm"
    return f"{_fmt(um)} {micron}"


def rows(p: Profile) -> list[tuple[str, str, str]]:
    """The lens's rows: (name, value, detail under it, or ""). The center blur's detail is in
    the pixels it was measured in (the lens's own camera's)."""
    m = p.measured or {}
    o = p.optics
    out = []
    mag = m.get("magnification", o.magnification)
    measured_mag = m.get("magnification_from") == "checkerboard"
    given = m.get("magnification_given")
    if not measured_mag:
        detail = "nominal"
    else:
        detail = f"{100 * mag / given:.1f}%" if given else ""     # of the nominal
    out.append(("Magnification", _fmt(mag, 4), detail))
    # Distortion as lens designs give it, at 0.7 field (70% of the half-diagonal: well inside
    # what a checkerboard covers, where the corner is an extrapolation): the radius imaged
    # against the ideal one, - barrel, + pincushion. The checkerboard's fit is r (1 + d r^2).
    d = m.get("distortion_at_corner")
    if d is not None:
        v = 100 * d * FIELD ** 2
        # two decimals: setups of the same lenses scatter in the third
        text = "0.00" if abs(v) < 0.005 else ("+" if v > 0 else "−") + f"{abs(v):.2f}"
        out.append((DISTORTION_ROW, text, ""))
    # The working NA, which every result is worked out at: measured (with its share of the
    # nominal one, where one was given), else as given, and the rows at it say so.
    nominal = m.get("na_given") or o.given_na
    measured = m.get("na_from") == "edges"
    na = m.get("na", o.na) if measured else o.na
    # Under it, in small type, what follows from it: the working f-number and the depth of
    # field, worked out from the NA rather than measured on their own.
    share = (f"{100 * na / nominal:.0f}%" if nominal else "") if measured else "nominal"
    dof = o.wavelength_um / na ** 2
    out.append((NA_ROW, _fmt(na), f"{share}\n{mag / (2 * na):.1f}\n{depth_text(dof)}"))
    if p.monochrome:
        out.append(("Color", "monochrome", ""))
    blur = center_blur(p)
    if blur is not None:
        px = blur / p.optics.subject_um_per_px
        # "% of nominal": against the Blur graph's Diffraction Limit line, a perfect lens at the
        # nominal NA (the blur the lens's maker promises, as the other rows' nominal values)
        limit = chart._Curves(p, sensor=False).diffraction
        out.append((BLUR_ROW, f"{blur:.2f}", f"{100 * blur / limit:.0f}%\n{_fmt(px)}"))
    ca = lateral_ca(p)
    if ca is not None:
        out.append((CA_ROW, _fmt(ca[0], 2), f"{100 * ca[0] / ca[1]:.0f}%" if ca[1] else ""))
    return out


def figure(profiles: list[Profile], title: str = "", notes: str = ""):
    """The chart's first page for `profiles` (`chart.first_pages`): the legend, the table, the
    blur graph, and as much of the note as fits under it."""
    return chart.first_pages(profiles, title, notes=notes)[0]


def table(fig, profiles: list[Profile], top_in: float) -> float:
    """Set the table on `fig` from `top_in` (inches from the top of the page) down, and return the
    inches it takes. With `fig` None nothing is drawn: only the height is worked out. With more
    than one lens the columns are headed by each lens's letter in a circle, as in the legend
    above them."""
    W, H = chart.PAGE
    left = chart.MARGINS["left"]
    y = top_in

    def put(x_in, y_in, text, **kw):
        if fig is not None:
            fig.text(x_in / W, 1 - y_in / H, text, va="top", **kw)

    rows_of = [rows(p) for p in profiles]
    names = []                                    # every row, in order
    for tb in rows_of:
        for n, _, _ in tb:
            if n not in names:
                names.append(n)
    cols = len(profiles)
    width = min((W - 2 * left - LABEL_IN) / cols, MAX_COLUMN_IN)
    # the numbers' type: as large as lets the widest fit its column
    longest = max((len(v) for tb in rows_of for _, v, _ in tb), default=1)
    cell_pt = min(CELL_PT, COLUMN_FILL * width * 72 / (longest * DIGIT_EM))
    detail_pt = DETAIL_PT * cell_pt / CELL_PT
    chars = max(int(width / (cell_pt * 0.0085)), 8)

    def center(i):
        return left + LABEL_IN + (i + 0.5) * width

    if cols > 1:                                  # each lens's letter, as in the legend
        if fig is not None:
            for i in range(cols):
                chart.circled(fig, center(i), y + LETTER_IN / 2, chart.series_letter(i),
                              chart.COLORS[i % len(chart.COLORS)], LETTER_PT)
        y += LETTER_IN + 0.06
    if fig is not None:
        fig.add_artist(plt.Line2D([left / W, (W - left) / W], [1 - (y - 0.02) / H] * 2,
                                  color="0.75", lw=0.6))
        # the version over the rule's left end, where the table's image (`chart.draw`), which can
        # travel without the graphs, still has it: it says whether results are comparable
        fig.text((left + 0.05) / W, 1 - (y - 0.02 - 0.06) / H, chart.BRAND, ha="left",
                 va="bottom", fontsize=chart.SMALL_PT, color="0.4", fontstyle="italic")
    y += 0.06
    for n in names:
        put(left + 0.05, y, n, fontsize=CELL_PT)
        lines_used = 1
        note = ROW_NOTES.get(n)
        if note:                     # what the row's numbers mean, under its name, line by line
            for k, text in enumerate(note.split("\n")):
                put(left + 0.05, y + LINE_IN * (k + 1), text, fontsize=DETAIL_PT, color="0.4")
            lines_used = 1 + len(note.split("\n"))
        for i, tb in enumerate(rows_of):
            value, detail = next(((v, d) for nn, v, d in tb if nn == n),
                                 ("", ""))       # a lens without this row: left blank
            put(center(i), y, value, ha="center", fontsize=cell_pt)
            if detail:               # each line level with its note's line (a long one wraps)
                lines = [w for line in detail.split("\n") for w in
                         textwrap.wrap(line, int(chars * 1.15), break_long_words=False) or [""]]
                for k, text in enumerate(lines):
                    put(center(i), y + LINE_IN * (k + 1), text, ha="center",
                        fontsize=detail_pt, color="0.4")
                lines_used = max(lines_used, 1 + len(lines))
        y += LINE_IN * lines_used + ROW_GAP_IN
    return y - top_in


def note_pages(fig, notes: str, top_in: float) -> list:
    """Set the user's note on `fig` from `top_in` (inches from the top) down, and what doesn't fit
    on pages of its own after it, which are returned."""
    W, H = chart.PAGE
    left, top, bottom = chart.MARGINS["left"], chart.MARGINS["top"], chart.MARGINS["bottom"]
    lines = note_lines(notes, int((W - 2 * left) / (NOTE_PT * 0.0085)))
    pages, y = [], top_in
    for text, bold, indent in lines:
        if y + NOTE_LINE_IN > H - bottom:        # on to a page of its own
            if not text:
                continue                          # no blank line at the top of a page
            fig = plt.figure(figsize=chart.PAGE)
            pages.append(fig)
            y = top
        fig.text(left / W, 1 - y / H, indent + text, va="top", fontsize=NOTE_PT,
                 fontweight="bold" if bold else "normal")
        y += NOTE_LINE_IN
    return pages
