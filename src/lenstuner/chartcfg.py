"""A chart's settings: `chart.cfg` in the chart's folder.

`lenstuner -chart` with file names makes the chart and writes a `chart.cfg` beside it that says
how: the profiles (in order), the title, the units, the plots. `labels` there, added by hand,
names the profiles in the chart instead of the names they were measured with. `lenstuner -chart
<folder>` (or `lenstuner -chart` in the folder) then makes the chart again from it, so a
comparison can be made again, with the profiles measured afresh, without knowing the command that
made it. A chart made from the command line rewrites the file. One chart to a folder.

The lines are TOML, as in `lenstuner.cfg`. The profiles are written relative to the folder (with
forward slashes) where they can be, and may be given either way.
"""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

FILE = "chart.cfg"
MAX_TEXT = 200                     # longest title, plot list or name, characters
MAX_PROFILES = 100
MAX_SMOOTH = 6                     # highest degree of the plots' smooth line
KEYS = ("profiles", "labels", "title", "units", "plot", "smooth", "brand", "output")
UNITS = ("sensor", "subject")      # what the blur and lateral CA graphs' main axis reads in


class ChartConfigError(ValueError):
    """The chart's settings are missing or wrong; the message says which and how."""


@dataclass
class ChartConfig:
    folder: Path                   # the chart's folder
    profiles: list[Path]           # in the order given
    output: Path                   # the chart's path without its extension
    title: str = ""
    plot: str = ""
    brand: str = ""
    smooth: int = 0                # the plots' smooth line: its degree (0: none)
    labels: list[str] | None = None    # the profiles' names in the chart, in order (None: theirs)
    units: str = "sensor"          # the widths' main axis: on the sensor, or at the subject


def _text(path: Path, key: str, value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ChartConfigError(f"{path}: {key} must be some text in quotes")
    if len(value) > MAX_TEXT or any(ord(ch) < 32 for ch in value):
        raise ChartConfigError(f"{path}: {key} must be one line of at most {MAX_TEXT} characters")
    return value.strip()


def load(folder: str | Path) -> ChartConfig:
    """The chart settings in `folder`'s chart.cfg, checked."""
    folder = Path(folder).resolve()
    path = folder / FILE
    if not path.is_file():
        raise ChartConfigError(f"{folder}: no {FILE} here. It is written when a chart is made "
                               "with `lenstuner -chart ... a.profile.json b.profile.json`")
    try:
        with open(path, "rb") as f:
            d = tomllib.load(f)
    except OSError as e:
        raise ChartConfigError(f"{path}: can't read it ({e.strerror or e})") from None
    except tomllib.TOMLDecodeError as e:
        raise ChartConfigError(f"{path}: {e}") from None
    for key in d:
        if key not in KEYS:
            raise ChartConfigError(f"{path}: {key} isn't a chart setting (they are: "
                                   f"{', '.join(KEYS)})")
    names = d.get("profiles")
    if not isinstance(names, list) or not names:
        raise ChartConfigError(f"{path}: profiles is missing: a list of the .profile.json files, "
                               'in the order to show them, such as profiles = ["a.profile.json"]')
    if len(names) > MAX_PROFILES:
        raise ChartConfigError(f"{path}: profiles has {len(names)} files; at most {MAX_PROFILES}")
    profiles = []
    for n in names:
        if not isinstance(n, str) or not n.strip():
            raise ChartConfigError(f"{path}: profiles must be a list of file names in quotes")
        p = Path(n)
        p = p if p.is_absolute() else (folder / p).resolve()
        if not p.is_file():
            raise ChartConfigError(f"{path}: {n}: file not found")
        profiles.append(p)
    labels = d.get("labels")
    if labels is not None:
        if (not isinstance(labels, list) or len(labels) != len(profiles)
                or not all(isinstance(s, str) for s in labels)):
            raise ChartConfigError(f"{path}: labels must be a list of names in quotes, one for "
                                   f"each of the {len(profiles)} profiles in the same order, "
                                   'such as labels = ["compressed", "uncompressed"]')
        labels = [_text(path, "each label", s) for s in labels]
    out = {k: _text(path, k, d[k]) for k in ("title", "plot", "brand", "output") if k in d}
    if "output" in out and (Path(out["output"]).name != out["output"]
                            or Path(out["output"]).suffix.lower() in (".pdf", ".png", ".jpg")):
        raise ChartConfigError(f"{path}: output is the chart's name, with no folder or extension "
                               f"(by default, the folder's name), not {out['output']!r}")
    if "plot" in out:
        from lenstuner import plot
        try:
            plot.parse(out["plot"])
        except plot.PlotError as e:
            raise ChartConfigError(f"{path}: {e}") from e
    smooth = d.get("smooth", 0)
    if "smooth" in d:
        if not isinstance(smooth, int) or isinstance(smooth, bool) \
                or not 1 <= smooth <= MAX_SMOOTH:
            raise ChartConfigError(f"{path}: smooth is the degree of the smooth line through the "
                                   f"plots' points, a whole number from 1 to {MAX_SMOOTH} (3 for "
                                   f"a cubic), not {smooth!r}")
        if "plot" not in out:
            raise ChartConfigError(f"{path}: smooth is for the plots, but there is no plot")
    units = d.get("units", "sensor")
    if units not in UNITS:
        raise ChartConfigError(f'{path}: units must be "sensor" (blur and lateral CA in um on the '
                               'sensor, the default) or "subject" (in um at the subject), not '
                               f"{units!r}")
    return ChartConfig(folder, profiles, folder / out.get("output", folder.name),
                       out.get("title", ""), out.get("plot", ""), out.get("brand", ""), smooth,
                       labels, units)


def _quote(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)          # a TOML basic string too


def _relative(profile: Path, folder: Path) -> str:
    """The profile's path from `folder` with forward slashes, else (another drive) in full."""
    try:
        return Path(os.path.relpath(profile, folder)).as_posix()
    except ValueError:
        return Path(profile).resolve().as_posix()


def text(profiles: list[Path], output: str | Path, title: str = "", plot: str = "",
         brand: str = "", smooth: int = 0, units: str = "sensor") -> str:
    """The chart.cfg for a chart made at `output` (its path, with or without an extension) from
    `profiles`."""
    base = Path(output).resolve()
    if base.suffix.lower() in (".pdf", ".png", ".jpg", ".jpeg"):
        base = base.with_suffix("")
    folder = base.parent
    lines = ["# How this chart was made. Run `lenstuner -chart` in this folder to make it again",
             "# (with the profiles as they are now). Edit the lines to change it. A chart made",
             "# from the command line, with file names, writes this file again.",
             "", "# The profiles, in the order shown: first the one the others are compared with",
             "profiles = ["]
    lines += [f"    {_quote(_relative(Path(p).resolve(), folder))}," for p in profiles]
    lines.append("]")
    lines += ["", "# Names to show for the profiles instead of their own, one each, in order:",
              '# labels = ["...", "..."]']
    if title:
        lines += ["", "# The title over the chart", f"title = {_quote(title)}"]
    if units != "sensor":
        lines += ["", "# Blur and lateral CA in um at the subject on the main (left) axis, as",
                  "# -units=subject, rather than on the sensor", f"units = {_quote(units)}"]
    if plot:
        lines += ["", "# Graphs of a result against a setting, as -plot=measure:setting,...",
                  f"plot = {_quote(plot)}"]
    if smooth:
        lines += ["", "# The plots' points joined by a smooth line: a polynomial of this degree",
                  "# fitted to them (3: a cubic), as -smooth=degree", f"smooth = {smooth}"]
    if brand:
        lines += ["", f"brand = {_quote(brand)}"]
    if base.name != folder.name:
        lines += ["", "# The chart's file name, without its extension (default: the folder's name)",
                  f"output = {_quote(base.name)}"]
    return "\n".join(lines) + "\n"


def write(profiles: list[Path], output: str | Path, title: str = "", plot: str = "",
          brand: str = "", smooth: int = 0, units: str = "sensor") -> Path:
    """Write the chart.cfg beside a chart made at `output`; returns its path."""
    base = Path(output).resolve()
    if base.suffix.lower() in (".pdf", ".png", ".jpg", ".jpeg"):
        base = base.with_suffix("")
    path = base.parent / FILE
    path.write_text(text(profiles, output, title, plot, brand, smooth, units), encoding="utf-8")
    return path
