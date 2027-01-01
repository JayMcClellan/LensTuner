"""Command line.

`lenstuner` alone measures the focus series in the current folder as its lenstuner.cfg says
(`settings.py`); `lenstuner <folder>` (or its lenstuner.cfg) measures that folder. Without a
lenstuner.cfg it makes one from the series' stack.cfg files and measures, or without those, writes
a template to fill in and stops.

Otherwise one action with `-key` or `-key=value` options and bare file paths: -correct[=light|ca|
blur] or -chart. Anything wrong stops with a short message and a usage line.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lenstuner.chartcfg import MAX_SMOOTH

ACTIONS = ("correct", "chart")
CORRECT_MODES = ("light", "ca", "blur")
MAX_TEXT = 200                  # longest -title, characters

USAGE = {
    "measure": "lenstuner [folder]   (measures the focus series in the folder, default here, "
               "as its lenstuner.cfg says)",
    "correct": "lenstuner -correct[=light|ca|blur] -profile=lens.profile.json [-strength=1.5] "
               "[-iterations=3] [-sensor=35.64] [-output=out.tif] image.tif   "
               "(or a folder of images, with -output=folder)",
    "chart": "lenstuner -chart [-output=compare] [-title=\"A title\"] [-units=subject] "
             "[-plot=center_blur:f_number,...] [-smooth=3] a.profile.json b.profile.json ...   "
             "(it writes a chart.cfg beside the chart; lenstuner -chart [folder] makes the "
             "chart again from the folder's chart.cfg)",
}


class UsageError(ValueError):
    """The command line is wrong; the message says how."""

    def __init__(self, message: str, action: str | None = None):
        super().__init__(message)
        self.action = action


@dataclass
class Command:
    action: str
    mode: str | None = None                 # -correct only: None (all), 'light', 'ca' or 'blur'
    options: dict[str, float | str] = field(default_factory=dict)
    inputs: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _Opt:
    kind: type = str
    lo: float = 0.0
    hi: float = 0.0
    lo_open: bool = True        # True: the value must be more than lo; False: at least lo
    required: bool = False


# Allowed options for each action.
_OPTIONS = {
    "correct": {
        "profile": _Opt(required=True),
        "strength": _Opt(float, 0.0, 4.0, lo_open=False),
        "iterations": _Opt(int, 1, 100, lo_open=False),
        "sensor": _Opt(float, 0.0, 200.0),
        "output": _Opt(),
    },
    "chart": {"output": _Opt(), "title": _Opt(str, hi=MAX_TEXT), "units": _Opt(),
              "plot": _Opt(str, hi=MAX_TEXT),
              "smooth": _Opt(int, 1, MAX_SMOOTH, lo_open=False),
              "brand": _Opt(str, hi=MAX_TEXT)},     # not in USAGE: replaces "LensTuner <version>"
}
_INPUTS = {          # (minimum, maximum) number of bare file paths, and what they are
    "correct": (1, 1, "an image to correct (.tif, .png or .exr), or a folder of images"),
    "chart": (1, 10**6, "one or more .profile.json files, or a folder with a chart.cfg"),
}


def _value(action: str, key: str, spec: _Opt, text: str):
    if spec.kind is str:
        if not text:
            raise UsageError(f"-{key}= needs a value", action)
        if spec.hi and len(text) > spec.hi:
            raise UsageError(f"-{key} is {len(text)} characters long; at most {spec.hi:g}", action)
        if any(ord(ch) < 32 for ch in text):
            raise UsageError(f"-{key} can't contain control characters or line breaks", action)
        return text
    try:
        v = int(text) if spec.kind is int else float(text)
    except ValueError:
        what = "a whole number" if spec.kind is int else "a number"
        raise UsageError(f"-{key} must be {what}, not {text!r}", action) from None
    if v != v or v in (float("inf"), float("-inf")):
        raise UsageError(f"-{key} must be a finite number, not {text!r}", action)
    if (v <= spec.lo if spec.lo_open else v < spec.lo) or v > spec.hi:
        low = f"more than {spec.lo:g}" if spec.lo_open else f"at least {spec.lo:g}"
        raise UsageError(f"-{key} must be {low} and at most {spec.hi:g}, not {text}", action)
    return v


def parse(argv: list[str]) -> Command:
    """Parse and validate the arguments (without the program name)."""
    action = mode = None
    raw: dict[str, str] = {}
    inputs: list[str] = []
    for tok in argv:
        if not tok.startswith("-") or tok == "-":
            inputs.append(tok)
            continue
        key, eq, val = tok[1:].partition("=")
        if not key or (eq and not val and key not in ACTIONS):
            raise UsageError(f"can't understand {tok!r}; options look like -key or -key=value")
        if key in ACTIONS:
            if action:
                raise UsageError(f"only one action at a time, but got -{action} and -{key}")
            action = key
            if key == "correct" and eq:
                if val not in CORRECT_MODES:
                    raise UsageError(f"-correct= must be light, ca or blur, not {val!r}", key)
                mode = val
            elif eq:
                raise UsageError(f"-{key} doesn't take a value", key)
        else:
            if key in raw:
                raise UsageError(f"-{key} is given twice", action)
            raw[key] = val
    if action is None:
        raise UsageError("choose an action: -correct or -chart (or give just a folder to "
                         "measure)")
    allowed = _OPTIONS[action]
    options: dict[str, float | str] = {}
    for key, text in raw.items():
        if key not in allowed:
            raise UsageError(f"-{key} is not an option of -{action}", action)
        if not text:
            raise UsageError(f"-{key} needs a value, as -{key}=value", action)
        options[key] = _value(action, key, allowed[key], text)
    for key, spec in allowed.items():
        if spec.required and key not in options:
            raise UsageError(f"-{action} needs -{key}=value", action)
    if action == "chart" and (not inputs or (len(inputs) == 1 and Path(inputs[0]).is_dir())):
        if options:                         # the chart.cfg in the folder says how, not the line
            raise UsageError("a chart made again from a folder's chart.cfg takes no options: "
                             "edit the chart.cfg", action)
        return Command(action, None, {}, inputs)
    lo, hi, what = _INPUTS[action]
    if not lo <= len(inputs) <= hi:
        raise UsageError(f"-{action} needs {what}"
                         + (f", but got {len(inputs)}" if inputs else ""), action)
    for path in [*inputs, *([options["profile"]] if "profile" in options else [])]:
        if not Path(path).is_file() and not (action == "correct" and Path(path).is_dir()
                                             and path == inputs[0]):
            raise UsageError(f"{path}: file not found", action)
    if action == "chart" and "output" in options:
        suffix = Path(str(options["output"])).suffix.lower()
        if suffix and suffix not in (".pdf", ".png", ".jpg", ".jpeg"):
            raise UsageError("-output is the name of the chart (with or without .pdf, .png or "
                             f".jpg; all three are written), not {options['output']!r}", action)
    if action == "chart" and options.get("units", "sensor") not in ("sensor", "subject"):
        raise UsageError(f"-units must be sensor or subject, not {options['units']!r}", action)
    cmd = Command(action, mode, options, inputs)
    if action == "chart" and "smooth" in options and "plot" not in options:
        raise UsageError("-smooth is for the plots: give -plot=measure:setting too", action)
    if action == "chart" and "plot" in options:
        from lenstuner import plot
        try:
            plot.parse(str(options["plot"]))
        except plot.PlotError as e:
            raise UsageError(str(e), action) from e
    if action == "correct":
        _correction_plan(cmd)               # a folder's problems are found before any work
    return cmd


def _correction_plan(cmd: Command) -> list[tuple[Path, Path]]:
    """The (image, corrected file) pairs for `-correct`, none of which may exist yet. For a
    folder of images (not its subfolders), -output is the folder for the results, which keep the
    images' names. A file type that can't be written is written as TIFF."""
    from lenstuner import io

    def name(path: Path) -> str:
        return path.stem + (path.suffix if io.writable(path) else ".tif")

    src = Path(cmd.inputs[0])
    output = cmd.options.get("output")
    if src.is_file() and not (output and Path(output).is_dir()):
        suffix = cmd.mode or "corrected"
        result = Path(output) if output else src.with_name(f"{src.stem}.{suffix}"
                                                           f"{name(src)[len(src.stem):]}")
        if result.exists():
            raise UsageError(f"{result} already exists; delete it or give another -output",
                             "correct")
        return [(src, result)]
    if not output:
        raise UsageError("a folder of images needs -output=folder, for the corrected images",
                         "correct")
    out = Path(output)
    images = [src] if src.is_file() else sorted(p for p in src.iterdir() if io.readable(p))
    if not images:
        raise UsageError(f"{src}: no images in it to correct", "correct")
    if out.exists() and not out.is_dir():
        raise UsageError(f"-output={out} is a file; a folder is needed", "correct")
    if src.is_dir() and out.resolve() == src.resolve():
        raise UsageError("-output must be another folder than the images' own", "correct")
    plan = [(p, out / name(p)) for p in images]
    seen: dict[str, Path] = {}
    for p, o in plan:
        if (first := seen.setdefault(str(o).lower(), p)) is not p:
            raise UsageError(f"{first.name} and {p.name} would both be written as {o.name}",
                             "correct")
    existing = [o for _, o in plan if o.exists()]
    if existing:
        raise UsageError(f"{len(existing)} of the corrected files already exist (such as "
                         f"{existing[0]}); delete them or give an empty folder", "correct")
    return plan


def _usage(action: str | None) -> str:
    return "\n".join(["usage:"] + [f"  {USAGE[a]}" for a in ([action] if action else USAGE)])


def _measure(where: Path) -> int:
    """Measure the folder `where` (or the folder of the lenstuner.cfg `where`) as its
    lenstuner.cfg says; without one, make it from the series' stack.cfg files and go on, or
    without those, write the template and stop."""
    from lenstuner import settings

    if where.is_file():
        if where.name != settings.FILE:
            print(f"lenstuner: the settings file is called {settings.FILE}, not {where.name}",
                  file=sys.stderr)
            return 1
        where = where.parent
    if not where.is_dir():
        print(f"lenstuner: {where}: folder not found", file=sys.stderr)
        return 1
    if not (where / settings.FILE).is_file():
        if not settings.find_series(where):
            print(f"lenstuner: nothing to measure in {where.resolve()}: no {settings.FILE}, and "
                  f"no focus series (folders of frames named {settings.TARGET}1, "
                  f"{settings.TARGET}2, ...)\n"
                  f"{_usage(None)}", file=sys.stderr)
            return 1
        path = settings.write_from_stacks(where)
        if path is not None:
            print(f"There was no {settings.FILE} here, so LensTuner made one from the focus "
                  f"series' {settings.STACK_FILE} files: {path.resolve()}")
            _measure_with(settings.load(where))
            return 0
        path = settings.write_template(where)
        print(f"There was no {settings.FILE} here, so LensTuner wrote one: {path.resolve()}\n"
              "Fill in the values marked REQUIRED and run lenstuner again.")
        return 1
    _measure_with(settings.load(where))
    return 0


def _measure_with(s) -> None:
    import matplotlib.pyplot as plt

    from lenstuner import chart, measure, profile, summary

    notes = summary.find_notes(s.folder)                # checked before the long part

    paths = s.inputs
    base = s.folder / s.folder.name
    print(f"measuring {len(paths)} input{'s' if len(paths) != 1 else ''} in {s.folder}")
    res = measure.measure(paths, s.magnification, s.pixel_um, s.nominal_na, base.name, s.name,
                          s.step_um, wavelength_um=s.wavelength_um,
                          grid_square_mm=s.grid_square_mm, light=s.light)
    prof = res.profile
    prof.settings = s.given
    profile.save(prof, f"{base}.profile.json")
    _print_measured(prof.measured)
    # The chart's graphs flow over the PDF's pages; then the edge map (both maps, under the
    # lens's name), also an image in the charts folder, which comparisons reuse.
    edges = measure.edge_figure(res, chart.legend_text(prof))
    pages = [(chart.EDGE_IMAGE, edges)]
    chart.draw([prof], f"{base}.chart", "", pages=[f for _, f in pages], images=pages,
               notes=notes)
    for _, f in pages:
        plt.close(f)
    print(f"  {sum(r.edges for r in res.reports)} edge points from {res.sources}")
    _print_summary(prof)
    if res.field_curvature is not None:
        fc = res.field_curvature
        circle = 2 * prof.half_diagonal_px * prof.optics.pixel_um / 1000
        red, blue = fc.color
        color = ("" if prof.monochrome else
                  f"; axial color at the center: red {red:+.2f} um, blue {blue:+.2f} um from "
                  "green")
        print(f"  field curvature {fc.curves[1, -1]:+.1f} um at {fc.rho[-1] * circle:.0f} mm "
              f"image circle{color} ({fc.samples} samples from {fc.series} series)")
    for note in res.notes:
        print(f"note: {note}")
    for warning in res.warnings:
        print(f"warning: {warning}")
    print(f"wrote {base}.profile.json, {base}.chart.pdf and the graphs in "
          f"{base.parent / chart.CHARTS_FOLDER}")


def _print_measured(m: dict) -> None:
    """The magnification and NA, as measured and as given."""
    if m["magnification_from"] == "checkerboard":
        given = f" ({m['magnification_given']:g} given)" if "magnification_given" in m else ""
        d = m.get("distortion_at_corner")
        dist = (f"distortion at the corner {100 * d:+.2f}%" if d is not None else
                "too few of its lines to measure the distortion")
        print(f"  magnification {m['magnification']:.4g} at the center, from the checkerboard"
              f"{given}; {dist}")
    else:
        print(f"  magnification {m['magnification']:.4g} (given)")
    from lenstuner.summary import depth_text

    working = (f"working f/{m['working_f_number']:.1f}, depth of field "
               f"{depth_text(m['depth_of_field_um'], 'um')}")
    if m["na_from"] == "edges":
        nominal = (f"{m['na_given']:.3g} nominal; " if "na_given" in m else "")
        share = (f" ({100 * m['na'] / m['na_given']:.0f}% of nominal)" if "na_given" in m
                 else "")
        print(f"  NA {nominal}measured {m['na']:.3g} from the edges' blur growth{share}: "
              f"{working}")
    else:
        print(f"  NA {m['na']:.3g} nominal (couldn't be measured): {working}")


def _print_ca(models) -> None:
    for ch, m in models.items():
        print(f"  {ch}: centering off by {np.hypot(m.tx, m.ty):.2f} px; "
              f"shift at the corner {m.radial(1.0):+.2f} px")


def _print_summary(prof) -> None:
    from lenstuner import chart

    if not prof.monochrome:
        _print_ca(prof.lateral_ca)
    field = prof.mtf50
    if field is None:                             # not measured: a warning says so
        return
    curve = chart.blur_curve(prof)           # the chart's curve
    center, edge = float(curve(0.0)), float(curve(field.rho_max))
    to_um = chart.BLUR_PER_SIGMA * prof.optics.subject_um_per_px
    m = prof.measured or {}
    dot = (f" (its own dot {m['center_blur_um']:.2f} um, from the edges within "
           f"{m['center_blur_radius_mm']:.1f} mm of it on the sensor)"
           if "center_blur_um" in m else "")
    print(f"  blur at the center {to_um * center:.2f} um{dot}, at the edge {to_um * edge:.2f} um "
          f"(diffraction alone: {to_um * field.diffraction_sigma_px:.2f} um)")
    if chart._Curves(prof).below_diffraction:          # as the chart's blur graph shows it
        print("warning: the blur reads sharper than the predicted diffraction limit")


def _correct(cmd: Command) -> int:
    from lenstuner import io, profile

    prof = profile.load(str(cmd.options["profile"]))
    plan = _correction_plan(cmd)
    failed = 0
    for i, (path, out) in enumerate(plan, 1):
        if len(plan) > 1:
            print(f"[{i}/{len(plan)}] {path.name}")
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            _correct_image(cmd, prof, path, out)
        except io.ImageError as e:
            if len(plan) == 1:
                raise
            failed += 1
            print(f"lenstuner: {e}", file=sys.stderr)
    if failed:
        print(f"lenstuner: {failed} of {len(plan)} images could not be corrected", file=sys.stderr)
    return 1 if failed else 0


def _correct_image(cmd: Command, prof, path: Path, out: Path) -> None:
    from lenstuner import blur, brightness, ca, deconv, io, profile

    planes, kind = io.read_rgb(path)
    h, w = planes[0].shape
    measured = (prof.width, prof.height)
    sensor = cmd.options.get("sensor")
    prof = prof.for_image(w, h, None if sensor is None else float(sensor))
    if (w, h) != measured:
        print(f"the profile was measured on a {measured[0]} x {measured[1]} px image; working it "
              f"out for this {w} x {h} px image (sensor width {prof.optics.sensor_mm:g} mm)")
    note = prof.coverage_note()
    if note:
        print(f"warning: {note}")
    if cmd.mode in (None, "light"):
        light = brightness.measured(prof.brightness)
        if light:
            print("evening out the light falloff...")
            gain = brightness.gain(light, w, h, prof.optics.pixel_um)
            planes = [p * gain for p in planes]
        elif cmd.mode == "light":
            raise profile.ProfileError("this profile has no light falloff measured from a flat "
                                       "field (a light folder)")
        else:
            print("this profile has no light falloff measured from a flat field; the light is "
                  "left as it is")
    if cmd.mode in (None, "ca"):
        if prof.monochrome:
            print("this profile was measured in monochrome: no color fringes to correct")
        else:
            print("correcting color fringes...")
            planes = ca.apply_ca(planes, prof.lateral_ca)
    if cmd.mode in (None, "blur"):
        field = prof.blur
        if field is None:
            print(f"warning: this profile has no blur measured; sharpening assumes diffraction "
                  f"only, at its NA {prof.optics.na:.3g}")
            field = blur.diffraction_only(prof.optics)
        print("sharpening...")
        strength = float(cmd.options.get("strength", deconv.STRENGTH))
        iterations = int(cmd.options.get("iterations", deconv.ITERATIONS))
        planes = deconv.deconvolve(
            planes, field, strength, iterations,
            report=lambda i, change: print(f"  iteration {i}: estimate changed by {change:.4f}"))
    if not io.writable(path):                  # a camera's JPEG or HEIC: written as 16-bit TIFF
        kind = "uint16"
    note = io.write_rgb(out, planes, kind, source=path)
    if note:
        print(f"note: {note}")
    print(f"wrote {out}")


def _chart(cmd: Command) -> None:
    from lenstuner import chart, chartcfg, profile, summary

    again = not cmd.inputs or Path(cmd.inputs[0]).is_dir()     # from a folder's chart.cfg
    if again:
        cfg = chartcfg.load(cmd.inputs[0] if cmd.inputs else Path.cwd())
        paths, out, title, plot_option, brand, smooth = (cfg.profiles, str(cfg.output),
                                                         cfg.title, cfg.plot, cfg.brand,
                                                         cfg.smooth)
        labels, units = cfg.labels, cfg.units
    else:
        paths = [Path(p) for p in cmd.inputs]
        out = cmd.options.get("output") or "compare"
        title = str(cmd.options.get("title", ""))
        plot_option = str(cmd.options.get("plot", ""))
        brand = str(cmd.options.get("brand", ""))
        smooth = int(cmd.options.get("smooth", 0))
        labels, units = None, str(cmd.options.get("units", "sensor"))
    if brand:
        chart.BRAND = brand
    notes = summary.find_notes(Path(out).parent)        # notes.md or notes.txt beside the chart
    profiles = [profile.load(p) for p in paths]
    for p, label in zip(profiles, labels or [], strict=False):     # chart.cfg's names for them
        p.label = label
    plots = []
    if plot_option:
        from lenstuner import plot
        plots = [(plot.image_name(m, x), plot.figure(profiles, m, x, title, smooth, units))
                 for m, x in plot.parse(plot_option)]
    files = chart.draw(profiles, out, title,
                       image_pages=[i for p in paths for i in chart.lens_images(p)],
                       notes=notes, plots=plots, units=units)
    maps = sum(len(chart.lens_images(p)) for p in paths)
    print(f"wrote {files[0]}" + (f" (with {maps} map page{'s' if maps != 1 else ''})"
                                 if maps else "")
          + f" and its {(len(files) - 1) // 2} graphs (PNG and JPG) in "
          f"{files[0].parent / chart.CHARTS_FOLDER}")
    if not again:
        cfg_path = chartcfg.write(paths, out, title, plot_option, brand, smooth, units)
        print(f"wrote {cfg_path}: run lenstuner -chart in that folder to make the chart again")


def main(argv: list[str] | None = None) -> int:
    from lenstuner.chartcfg import ChartConfigError
    from lenstuner.io import ImageError
    from lenstuner.measure import MeasureError
    from lenstuner.plot import PlotError
    from lenstuner.profile import ProfileError
    from lenstuner.settings import SettingsError
    from lenstuner.summary import SummaryError

    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("-h", "-help", "--help"):
        print(_usage(None))
        return 0
    try:
        if not argv or (len(argv) == 1 and not argv[0].startswith("-")):
            return _measure(Path(argv[0]) if argv else Path.cwd())
        try:
            cmd = parse(argv)
        except UsageError as e:
            print(f"lenstuner: {e}\n{_usage(e.action)}", file=sys.stderr)
            return 2
        return {"correct": _correct, "chart": _chart}[cmd.action](cmd) or 0
    except (ImageError, ProfileError, MeasureError, SettingsError, SummaryError, PlotError,
            ChartConfigError) as e:
        print(f"lenstuner: {e}", file=sys.stderr)
        return 1
    return 0
