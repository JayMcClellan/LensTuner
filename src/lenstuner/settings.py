"""The measurement's settings: `lenstuner.cfg` in the folder being measured.

Running `lenstuner` in a folder reads its lenstuner.cfg and measures every folder in it named
target1, target2, ... (any name starting with "target"): each holds a focus series, or a single
image if it holds one frame. (A set laid out before, with the frames in target1/frames, is read
too.) Without one, LensTuner writes a commented template there to fill in, and
stops. The series of one measurement are pooled, so they share all the settings.

A `light` folder (its frames, in light/frames or in it directly) holds a flat field: frames of an
even, out-of-focus white. The light falloff is measured from it (and only from it), and it is
never a focus series.

Without a lenstuner.cfg, a `stack.cfg` in each series' folder (TOML, as capture software may write
beside the frames) can stand in: the settings in them, which must agree, make the lenstuner.cfg.
"""

from __future__ import annotations

import json
import math
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

FILE = "lenstuner.cfg"         # its lines are TOML: key = value, text in quotes, # comments
STACK_FILE = "stack.cfg"       # a series' own settings, beside its frames (see from_stacks)
TARGET = "target"            # a focus series is a folder named target1, target2, ... holding
#                              its frames
FRAMES = "frames"            # ... or, laid out before, a folder of this name in it (target1/frames)
LIGHT = "light"              # a flat field's folder: the light falloff is measured from it
WAVELENGTH_NM = 550.0        # green
MAX_TEXT = 200               # longest name, characters


class SettingsError(ValueError):
    """The settings are missing or wrong; the message says which and how."""


@dataclass(frozen=True)
class _Number:
    lo: float
    hi: float
    lo_open: bool = True     # True: more than lo; False: at least lo
    signed: bool = False     # True: either sign, its size in the range


#: Every setting, with its allowed range. The groups below say which go together.
NUMBERS = {
    "pixel_pitch_um": _Number(0.0, 100.0),
    # + when camera and target move apart from one frame to the next, - when they move closer;
    # up to 1 m: a camera lens's depth of field is large
    "step_um": _Number(0.0, 1e6, signed=True),
    "wavelength_nm": _Number(100.0, 2000.0, lo_open=False),
    "magnification": _Number(0.0, 200.0),
    "grid_square_mm": _Number(0.0, 1000.0),  # up to 1 m: a board for a wide-angle lens far off
    "na": _Number(0.0, 1.5),
    "f_number": _Number(0.0, 1000.0),
    "working_f_number": _Number(0.0, 1000.0),
}
TEXTS = ("name",)
PARAMS = "params"            # the optional table of the user's own numbers, for -plot
KEYS = (*TEXTS, *NUMBERS, PARAMS)
MAX_PARAMS = 20
PARAM_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
SCALE = ("magnification", "grid_square_mm")               # one or both (then it's nominal)
APERTURE = ("na", "f_number", "working_f_number")         # exactly one: the nominal value


@dataclass
class Settings:
    folder: Path                       # the folder measured: the profile and chart go here
    name: str                          # the lens, as the charts label it
    pixel_um: float
    wavelength_um: float
    magnification: float | None       # nominal, as given
    grid_square_mm: float | None       # the checkerboard's square: the magnification measured
    na: float | None                   # nominal, as given (or from the f-number and magnification
    #                                    given); None: not given (the series measure it), or an
    #                                    f-number without a magnification (`na_at`)
    inputs: list[Path]                 # focus series (folders of frames) and single images
    step_um: float | None              # the focus step between frames, + camera and target moving
    #                                    apart, - closer together (None: single images, or a
    #                                    series whose steps are unknown)
    given: dict = field(default_factory=dict)   # the settings as read, for the profile's record
    light: list[Path] = field(default_factory=list)    # the flat field's frames, if any
    aperture: tuple[str, float] | None = None   # the aperture setting given: (key, value)

    @property
    def nominal_na(self):
        """The nominal NA for `measure.measure`: as given or worked out (`na`), else, for an
        f-number given without the magnification, a function giving it at the magnification the
        checkerboard measures; None if no aperture was given."""
        if self.na is not None or self.aperture is None:
            return self.na
        return lambda mag: aperture_na(self.folder / FILE, *self.aperture, mag)


def aperture_na(path: Path, key: str, value: float, mag: float) -> float:
    """The NA an aperture setting (`key` = `value`, one of APERTURE) gives at magnification
    `mag`, checked."""
    na = {"na": lambda v: v,
          "working_f_number": lambda v: mag / (2 * v),
          "f_number": lambda v: mag / (2 * v * (1 + mag))}[key](value)
    if not 0 < na <= NUMBERS["na"].hi:
        raise SettingsError(f"{path}: {key} = {value:g} at magnification {mag:.4g} makes the NA "
                            f"{na:.3g}, which can't be right")
    return na


def natural_key(path: Path) -> list:
    """Sort key putting target2 before target10."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.as_posix())]


def find_series(folder: Path) -> list[Path]:
    """The focus series in `folder`, in natural order: each folder one level down whose name
    starts with "target" (target1, target2, ...), the folder holding its frames; or, laid out
    before, its frames folder (target1/frames) when it holds no images of its own."""
    if not Path(folder).is_dir():
        return []
    found = []
    for p in Path(folder).iterdir():
        if p.is_dir() and p.name.lower().startswith(TARGET):
            older = p / FRAMES
            found.append(older if older.is_dir() and not _frames(p) else p)
    return sorted(found, key=natural_key)


def find_light(folder: Path) -> list[Path]:
    """The flat field's frames in `folder`: the images in light/frames, or else in light itself;
    none without a light folder."""
    from lenstuner.measure import MeasureError, frames_of

    light = Path(folder) / LIGHT
    for where in (light / FRAMES, light):
        if where.is_dir():
            try:
                return frames_of(where)
            except MeasureError:                      # no images there (a raw clip, say)
                continue
    return []


def _read(path: Path) -> dict:
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except OSError as e:
        raise SettingsError(f"{path}: can't read it ({e.strerror or e})") from None
    except tomllib.TOMLDecodeError as e:
        raise SettingsError(f"{path}: {e}") from None


def _params(path: Path, table) -> dict:
    """The [params] table: each entry a name (letters, digits and underscores, not a setting's)
    and a number, or a table with the number as `value` and optionally a `label` for the axis of
    a plot of it. Returned as {name: {"value": number, "label": text}} (no label: none)."""
    if not isinstance(table, dict):
        raise SettingsError(f"{path}: params must be a table: a [params] section of lines such "
                            "as infinity_mm = 75")
    if len(table) > MAX_PARAMS:
        raise SettingsError(f"{path}: [params] has {len(table)} entries; at most {MAX_PARAMS}")
    out = {}
    for name, entry in table.items():
        if not PARAM_NAME.fullmatch(name):
            raise SettingsError(f"{path}: [params] {name!r} must be letters, digits and "
                                "underscores, starting with a letter")
        if name in KEYS:
            raise SettingsError(f"{path}: [params] {name} is already a setting's name")
        label = None
        if isinstance(entry, dict):
            extra = sorted(set(entry) - {"value", "label"})
            if extra or "value" not in entry:
                raise SettingsError(f"{path}: [params] {name} is written {{ value = 75, "
                                    'label = "Infinity space, mm" }}: it needs value, and may '
                                    f"have label, not {', '.join(extra) or 'anything else'}")
            entry, label = entry["value"], entry.get("label")
        if isinstance(entry, bool) or not isinstance(entry, (int, float)) \
                or not math.isfinite(entry) or abs(entry) > 1e12:
            raise SettingsError(f"{path}: [params] {name} must be a number, not {entry!r}")
        out[name] = {"value": float(entry)}
        if label is not None:
            if not isinstance(label, str) or not label.strip() or len(label) > MAX_TEXT \
                    or any(ord(ch) < 32 for ch in label):
                raise SettingsError(f"{path}: [params] {name}'s label must be one line of text "
                                    f"of at most {MAX_TEXT} characters")
            out[name]["label"] = label.strip()
    return out


def _check(path: Path, d: dict, allowed: tuple[str, ...] = KEYS) -> dict:
    """The settings in `d` (read from `path`), each checked; anything unknown is an error."""
    out = {}
    for key, value in d.items():
        if key not in allowed:
            if isinstance(value, dict):
                raise SettingsError(f"{path}: [{key}] isn't a LensTuner section; the settings "
                                    "are plain lines such as magnification = 10")
            known = ", ".join(allowed)
            raise SettingsError(f"{path}: {key} isn't a LensTuner setting (they are: {known})")
        if key == PARAMS:
            out[key] = _params(path, value)
        elif key in NUMBERS:
            spec = NUMBERS[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SettingsError(f"{path}: {key} must be a number, not {value!r}")
            v = float(value)
            if not math.isfinite(v):
                raise SettingsError(f"{path}: {key} must be a finite number")
            size = abs(v) if spec.signed else v
            if (size <= spec.lo if spec.lo_open else size < spec.lo) or size > spec.hi:
                low = f"more than {spec.lo:g}" if spec.lo_open else f"at least {spec.lo:g}"
                sign = " in size (+ or -)" if spec.signed else ""
                raise SettingsError(f"{path}: {key} must be {low} and at most {spec.hi:g}"
                                    f"{sign}, not {value}")
            out[key] = v
        else:
            if not isinstance(value, str) or not value.strip():
                raise SettingsError(f"{path}: {key} must be some text in quotes")
            if len(value) > MAX_TEXT or any(ord(ch) < 32 for ch in value):
                raise SettingsError(f"{path}: {key} must be one line of at most {MAX_TEXT} "
                                    "characters")
            out[key] = value.strip()
    return out


def load(folder: str | Path) -> Settings:
    """The settings in `folder`'s lenstuner.cfg, checked, with the inputs found."""
    folder = Path(folder).resolve()
    path = folder / FILE
    if not path.is_file():
        raise SettingsError(f"{folder}: no {FILE} here")
    d = _check(path, _read(path))
    for key in ("pixel_pitch_um",):
        if key not in d:
            raise SettingsError(f"{path}: {key} is missing (the sensor's pixel pitch, um)")
    if not any(k in d for k in SCALE):
        raise SettingsError(f"{path}: the scale: give magnification or grid_square_mm (or both)")
    mag = d.get("magnification")
    given = [k for k in APERTURE if k in d]
    if len(given) > 1:
        raise SettingsError(f"{path}: give one of {' or '.join(APERTURE)}, not "
                            f"{' and '.join(given)}")
    # The NA: as given, or from an f-number at the magnification, the one given or else (worked
    # out when the checkerboard has measured it) the one measured
    aperture = (given[0], d[given[0]]) if given else None
    na = None
    if aperture and (aperture[0] == "na" or mag is not None):
        na = aperture_na(path, *aperture, mag)
    inputs = find_series(folder)
    if not inputs:
        raise SettingsError(f"{folder}: nothing to measure here: no focus series (folders of "
                            f"frames named {TARGET}1, {TARGET}2, ...)")
    series = any(_frames(p) != 1 for p in inputs)
    step = d.get("step_um")
    if aperture is None and (not series or step is None):
        raise SettingsError(f"{path}: the aperture is missing: give na (or f_number or "
                            "working_f_number). It is measured from focus series with their "
                            "step_um, and there are only single images, or no step, here")
    return Settings(folder, d.get("name", folder.name), d["pixel_pitch_um"],
                    d.get("wavelength_nm", WAVELENGTH_NM) / 1000, mag, d.get("grid_square_mm"),
                    na, inputs, step, d, find_light(folder), aperture)


def _frames(folder: Path) -> int:
    """How many frames a series' folder holds (0 if none)."""
    from lenstuner.measure import MeasureError, frames_of

    try:
        return len(frames_of(folder))
    except MeasureError:
        return 0


TEMPLATE = """\
# LensTuner settings for the focus series in this folder.
# Fill in the values marked REQUIRED (remove the # in front of each line you use), then run
# lenstuner here again.
{found}
# The lens, as the charts label it (default: this folder's name)
# name = "10x/0.28 + 200 mm tube lens"     # or "100 mm macro, 1:1, f/8", "24 mm, f/5.6", ...

# REQUIRED: the sensor's pixel pitch, um, for the images as saved (after any scaling or binning)
# pixel_pitch_um = 4.35

# The focus movement between frames, um: positive when the camera and target move apart from
# one frame to the next, negative when they move closer together. Needed for the NA and the
# focus graphs (axial CA, astigmatism, field curvature). Without it (a series whose steps are
# unknown or uneven, such as turning a lens's focus ring) each edge is measured at its sharpest
# frame, as in a single stacked image; the aperture is then REQUIRED, as for single images
# step_um = 1.75

# The light's wavelength, nm (550 is green)
# wavelength_nm = 550

# REQUIRED, one or both. Every result uses the magnification measured from a checkerboard where
# there is one, else the one given; given, it also labels the lens:
# magnification = 10       # the nominal magnification (a camera lens: its reproduction ratio,
#                          # 1 at 1:1; about focal length / distance to the target, far off)
# grid_square_mm = 1       # checkerboard target square size, mm (the magnification is measured)

# The aperture, as published (one of these). Optional with focus series, which measure the
# working NA that every result uses; given, it labels the lens and draws the chart's diffraction
# limit. Required when there are only single images, and then the working NA:
# na = 0.28                # numerical aperture
# f_number = 5.6           # a camera lens's f-number, at the magnification given or else
#                          # measured (its pupil magnification taken as 1: matters close up)
# working_f_number = 18    # the working f-number, magnification included

# Your own numbers for plotting results against (lenstuner -chart -plot=center_blur:infinity_mm).
# This section goes last. A name is letters, digits and underscores; a number alone, or with a
# label for the plot's axis:
# [params]
# infinity_mm = 75
# tube_offset = {{ value = 12, label = "Tube offset, mm" }}
"""


def template(folder: Path) -> str:
    found = find_series(folder)
    if found:
        names = ", ".join(p.relative_to(folder).as_posix() for p in found[:6])
        more = f" and {len(found) - 6} more" if len(found) > 6 else ""
        note = f"#\n# Found {len(found)} focus series here: {names}{more}.\n"
    else:
        note = ""
    return TEMPLATE.format(found=note)


def write_template(folder: Path) -> Path:
    path = Path(folder) / FILE
    path.write_text(template(Path(folder)), encoding="utf-8")
    return path


def _toml(value) -> str:
    """value as TOML: text, a number, true/false, or an inline table or list of them."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)      # a JSON string is a TOML basic string
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{k} = {_toml(v)}" for k, v in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(_toml(v) for v in value) + "]"
    return json.dumps(str(value))


def _stack_file(series: Path) -> Path:
    """Where a series' stack.cfg is: in its folder (target1, not target1/frames)."""
    folder = series.parent if series.name == FRAMES else series
    return folder / STACK_FILE


def from_stacks(folder: Path) -> str | None:
    """The text of a lenstuner.cfg made from the stack.cfg in each series' folder, or None when
    none has one. Only their settings (and [params]) are used; anything else in them is left out,
    and named in a comment. Raises SettingsError if only some series have one, or if they differ
    in any setting."""
    folder = Path(folder)
    files = [_stack_file(p) for p in find_series(folder)]
    have = [f for f in files if f.is_file()]
    if not have:
        return None

    def name(f):
        return f.parent.relative_to(folder).as_posix()

    if len(have) < len(files):
        missing = ", ".join(name(f) for f in files if not f.is_file())
        raise SettingsError(f"{folder}: no {FILE}, and only some focus series have a "
                            f"{STACK_FILE} ({missing} doesn't): give each one, or write the "
                            f"{FILE}")
    read = [(f, _read(f)) for f in have]
    keys = [k for k in dict.fromkeys(k for _, d in read for k in d) if k in KEYS]
    ignored = [k for k in dict.fromkeys(k for _, d in read for k in d) if k not in KEYS]
    merged = {}
    for key in keys:
        values = [(f, d.get(key)) for f, d in read]
        if any(v != values[0][1] for _, v in values):
            said = "; ".join(f"{name(f)}: {'none' if v is None else _toml(v)}" for f, v in values)
            raise SettingsError(f"{folder}: the focus series' {STACK_FILE} files differ in "
                                f"{key} ({said}): make them agree, or write the {FILE}")
        merged[key] = values[0][1]

    lines = [f"# LensTuner settings, made from the {STACK_FILE} in "
             f"{', '.join(name(f) for f in have)}."]
    if ignored:
        lines.append(f"# Left out, as they aren't LensTuner settings: {', '.join(ignored)}.")
    table = merged.pop(PARAMS, None) if isinstance(merged.get(PARAMS), dict) else None
    lines += [f"{k} = {_toml(v)}" for k, v in merged.items()]   # a bad params, for load to refuse
    if table is not None:
        lines += ["", f"[{PARAMS}]"] + [f"{k} = {_toml(v)}" for k, v in table.items()]
    return "\n".join(lines) + "\n"


def write_from_stacks(folder: Path) -> Path | None:
    """Writes the lenstuner.cfg that from_stacks makes, if it makes one; returns its path."""
    text = from_stacks(folder)
    if text is None:
        return None
    path = Path(folder) / FILE
    path.write_text(text, encoding="utf-8")
    return path
