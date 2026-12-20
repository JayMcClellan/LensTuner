"""The lens profile (`lenstuner-profile/2`, JSON): lateral CA models, the blur field and the
numbers the chart needs.

On disk everything is in real units on the sensor: shifts and blur widths in um, radii in mm, as
polynomials in rho = r / radius_mm, where radius_mm is the half-diagonal of the measured frame.
That makes a profile usable on any image from the same lens, at any resolution, crop or sensor
width.

In memory a `Profile` is that profile worked out for one image: coefficients in px, as a function
of rho = r / half-diagonal of that image. `Profile.for_image` re-expresses it for another image.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lenstuner import __version__

FORMAT = "lenstuner-profile/2"
MAX_SIGMA_FACTOR = 5.0   # X: correction never assumes more blur than X times diffraction (at the
#                          working NA)


class ProfileError(ValueError):
    """The profile file is missing, malformed or doesn't fit the image."""


@dataclass(frozen=True)
class Optics:
    """The optics a profile was measured with. Every result is worked out at the working
    magnification and NA (measured where they can be, else as given); the nominal ones (as given,
    else the working ones) only label the lens and draw the chart's diffraction line."""

    magnification: float               # the working magnification: measured, or as given
    sensor_mm: float
    pixel_um: float
    na: float                          # the working NA: measured, or as given
    wavelength_um: float = 0.55
    given_na: float | None = None              # as given (the nominal one), if given
    given_magnification: float | None = None   # ... and the magnification

    @property
    def subject_um_per_px(self) -> float:
        return self.pixel_um / self.magnification

    @property
    def nominal_na(self) -> float:
        """The NA the lens is labeled with and the chart's diffraction line is drawn at: as
        given, else the working one."""
        return self.given_na or self.na

    @property
    def nominal_magnification(self) -> float:
        """The magnification the lens is labeled with: as given, else the working one."""
        return self.given_magnification or self.magnification


@dataclass(frozen=True)
class CaModel:
    """Channel C is sampled at x + s(x) to line it up with green, where
    s = (k1 + k3 rho^2) u + (tx, ty) and u is the position from the center over the
    half-diagonal."""

    k1: float = 0.0
    k3: float = 0.0
    tx: float = 0.0
    ty: float = 0.0

    def shift(self, ux, uy):
        f = self.k1 + self.k3 * (ux * ux + uy * uy)
        return f * ux + self.tx, f * uy + self.ty

    def radial(self, rho):
        """Radial shift in px at rho (offsets excluded)."""
        return self.k1 * rho + self.k3 * rho**3

    def as_array(self) -> np.ndarray:
        return np.array([self.k1, self.k3, self.tx, self.ty])


@dataclass(frozen=True)
class BlurField:
    """sigma^2 = a0 + b rho^2 + c rho^4 (px^2), radially and tangentially. The two share a0, so
    the blur is round at the center."""

    sigma2_radial_px2: tuple[float, float, float]
    sigma2_tangential_px2: tuple[float, float, float]
    rho_max: float
    target_stretch_px2: tuple[float, float]
    diffraction_sigma_px: float
    fit_ok: bool = True

    def sigmas_unclamped(self, rho) -> tuple[np.ndarray, np.ndarray]:
        """(radial, tangential) sigma in px. The model is held flat beyond rho_max."""
        q = np.minimum(np.asarray(rho, float), self.rho_max) ** 2
        sr = np.sqrt(np.maximum(_poly(self.sigma2_radial_px2, q), 0.0))
        st = np.sqrt(np.maximum(_poly(self.sigma2_tangential_px2, q), 0.0))
        return sr, st

    def sigmas(self, rho, limit: float = MAX_SIGMA_FACTOR) -> tuple[np.ndarray, np.ndarray]:
        """The same, held between diffraction and `limit` times diffraction (for correction)."""
        sd = self.diffraction_sigma_px
        sr, st = self.sigmas_unclamped(rho)
        return np.clip(sr, sd, limit * sd), np.clip(st, sd, limit * sd)


def _poly(c, q):
    return c[0] + q * (c[1] + q * c[2])


@dataclass
class Profile:
    name: str
    width: int
    height: int
    optics: Optics
    lateral_ca: dict[str, CaModel]
    #: the core of the blur, which the sharpening undoes; None: too few edges to measure it
    blur: BlurField | None
    #: blur by the MTF50 rule, the whole system: what the chart shows; None: too few clean edge
    #: profiles to measure it
    mtf50: BlurField | None
    chart_bins: list[tuple[float, float, float]] = field(default_factory=list)   # rho, sigma R, T
    label: str = ""            # what the user called it (-name); the chart's legend uses it
    ca_bins: list[tuple[float, float, float]] = field(default_factory=list)   # rho, R, B px
    #: Best focus across the frame (field curvature, axial CA, astigmatism), as stored: radii in
    #: mm on the sensor, depths in um at the subject. Only from focus series with their step; see
    #: curvature.py. It doesn't change with the image size, so it is kept as it is.
    focus: dict | None = None
    #: Brightness across the frame, relative to its brightest: radii in mm on the sensor; see
    #: brightness.py. Kept as it is, as the focus section.
    brightness: dict | None = None
    #: The settings it was measured with (lenstuner.cfg's values), for the record.
    settings: dict | None = None
    #: The magnification and NA as measured (and given), and what follows from them: see
    #: measure.py. The lens section holds the ones used.
    measured: dict | None = None
    #: Measured from monochrome images (R, G and B equal): there is no color to measure, so no
    #: chromatic aberration is reported (lateral_ca is kept, as zero, for software reading it).
    monochrome: bool = False
    #: How far out the lateral CA was measured, a share of the half-diagonal: its graph stops
    #: there. 0: not known (an older profile), the MTF50's reach then.
    ca_rho_max: float = 0.0
    #: What the measurement warned of that matters to reading its results (the chart's first
    #: page shows them): an NA or magnification that couldn't be measured, blur that couldn't be.
    warnings: list[str] = field(default_factory=list)

    @property
    def ca_reach(self) -> float:
        """How far out the lateral CA was measured (share of the half-diagonal)."""
        if self.ca_rho_max > 0:
            return self.ca_rho_max
        for b in (self.mtf50, self.blur):
            if b is not None and b.rho_max > 0:
                return b.rho_max
        return 1.0

    @property
    def half_diagonal_px(self) -> float:
        return float(np.hypot((self.width - 1) / 2, (self.height - 1) / 2))

    def to_dict(self) -> dict:
        """The profile in real units on the sensor (um, mm), as stored."""
        o = self.optics
        p = o.pixel_um
        radius = self.half_diagonal_px * p / 1000

        def blur_dict(b: BlurField) -> dict:
            return {
                "sigma2_radial_um2": [v * p * p for v in b.sigma2_radial_px2],
                "sigma2_tangential_um2": [v * p * p for v in b.sigma2_tangential_px2],
                "max_radius_mm": b.rho_max * radius,
                "target_stretch_um2": [v * p * p for v in b.target_stretch_px2],
                "diffraction_sigma_um": b.diffraction_sigma_px * p,
                "fit_ok": b.fit_ok,
            }

        return {
            "format": FORMAT,
            "made_by": f"LensTuner {__version__}",
            "name": self.name,
            **({"label": self.label} if self.label else {}),
            **({"monochrome": True} if self.monochrome else {}),
            "lens": {"magnification": o.magnification, "na": o.na,
                     "wavelength_um": o.wavelength_um,
                     **({"nominal_magnification": o.given_magnification}
                        if o.given_magnification else {}),
                     **({"nominal_na": o.given_na} if o.given_na else {})},
            "measured_on": {"sensor_mm": o.sensor_mm, "pixel_um": o.pixel_um,
                            "width_px": self.width, "height_px": self.height},
            **({"settings": self.settings} if self.settings else {}),
            **({"measured": self.measured} if self.measured else {}),
            "radius_mm": radius,
            "lateral_ca": {
                ch: {"k1_um": m.k1 * p, "k3_um": m.k3 * p, "tx_um": m.tx * p, "ty_um": m.ty * p}
                for ch, m in self.lateral_ca.items()
            },
            **({"blur": blur_dict(self.blur)} if self.blur is not None else {}),
            **({"mtf50": blur_dict(self.mtf50)} if self.mtf50 is not None else {}),
            "chart": {"blur_bins": [[r * radius, sr * p, st * p]
                                    for r, sr, st in self.chart_bins],
                      "ca_bins": [[r * radius, sr * p, sb * p] for r, sr, sb in self.ca_bins],
                      **({"ca_max_radius_mm": self.ca_rho_max * radius}
                         if self.ca_rho_max > 0 else {})},
            **({"warnings": list(self.warnings)} if self.warnings else {}),
            **({"focus": self.focus} if self.focus else {}),
            **({"brightness": self.brightness} if self.brightness else {}),
        }

    @classmethod
    def from_dict(cls, d: dict) -> Profile:
        try:
            if d.get("format") != FORMAT:
                raise ProfileError(f"not a {FORMAT} profile (format is {d.get('format')!r})")
            m = d["measured_on"]
            return cls._from_real_units(d, int(m["width_px"]), int(m["height_px"]),
                                        float(m["sensor_mm"]))
        except ProfileError:
            raise
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            raise ProfileError(
                f"the profile is damaged or incomplete ({type(e).__name__}: {e})") from e

    @classmethod
    def _from_real_units(cls, d: dict, width: int, height: int, sensor_mm: float) -> Profile:
        """Work the stored profile out for an image `width` x `height` px that spans `sensor_mm`
        of the sensor's width, centered on the optical axis."""
        if width < 2 or height < 2 or not sensor_mm > 0:
            raise ProfileError("the image size and sensor width must be positive")
        o, ca = d["lens"], d["lateral_ca"]
        p = sensor_mm * 1000 / width                       # um per px on the sensor
        half = float(np.hypot((width - 1) / 2, (height - 1) / 2)) * p / 1000     # mm
        lam = half / float(d["radius_mm"])                  # this image's rho against the stored
        q2, q4 = lam**2 / p**2, lam**4 / p**2

        def scaled(c):
            return (float(c[0]) / p**2, float(c[1]) * q2, float(c[2]) * q4)

        def field_of(b: dict | None) -> BlurField | None:
            # absent, or (in an older profile) diffraction only, kept with fit_ok false
            if not b or not b.get("fit_ok", True):
                return None
            return BlurField(
                scaled(b["sigma2_radial_um2"]),
                scaled(b["sigma2_tangential_um2"]),
                float(b["max_radius_mm"]) / half,
                tuple(float(v) / p**2 for v in b["target_stretch_um2"]),
                float(b["diffraction_sigma_um"]) / p,
                bool(b.get("fit_ok", True)),
            )

        # the nominal values as given; older profiles kept them as lens.published_na and
        # measured.magnification_given
        given_na = o.get("nominal_na") or o.get("published_na")
        given_mag = (o.get("nominal_magnification")
                     or (d.get("measured") or {}).get("magnification_given"))
        return cls(
            name=str(d["name"]),
            label=str(d.get("label", "")),
            width=width,
            height=height,
            optics=Optics(float(o["magnification"]), sensor_mm, p, float(o["na"]),
                          float(o.get("wavelength_um", 0.55)),
                          float(given_na) if given_na else None,
                          float(given_mag) if given_mag else None),
            lateral_ca={ch: CaModel(float(c["k1_um"]) * lam / p, float(c["k3_um"]) * lam**3 / p,
                                    float(c["tx_um"]) / p, float(c["ty_um"]) / p)
                        for ch, c in ca.items()},
            blur=field_of(d.get("blur")),
            mtf50=field_of(d.get("mtf50")),
            chart_bins=[(float(r) / half, float(sr) / p, float(st) / p)
                        for r, sr, st in d["chart"]["blur_bins"]],
            ca_bins=[(float(r) / half, float(sr) / p, float(sb) / p)
                     for r, sr, sb in d["chart"]["ca_bins"]],
            focus=d.get("focus") or None,
            brightness=d.get("brightness") or None,
            settings=d.get("settings") or None,
            measured=d.get("measured") or None,
            monochrome=bool(d.get("monochrome", False)),
            ca_rho_max=float(d["chart"].get("ca_max_radius_mm", 0.0)) / half,
            warnings=[str(w) for w in d.get("warnings", [])],
        )

    def for_image(self, width: int, height: int, sensor_mm: float | None = None) -> Profile:
        """This profile worked out for another image from the same lens: `width` x `height` px,
        spanning `sensor_mm` of the sensor's width (default: what was measured), centered on the
        optical axis. A different resolution, a crop or a taller frame all just work."""
        return self._from_real_units(self.to_dict(), width, height,
                                     self.optics.sensor_mm if sensor_mm is None else sensor_mm)

    def coverage_note(self) -> str | None:
        """A plain-language warning when this image reaches past what was measured."""
        if self.blur is None:
            return None
        r = self.blur.rho_max
        if r >= 0.9:
            return None
        mm = r * self.half_diagonal_px * self.optics.pixel_um / 1000
        return (f"the profile was measured out to {mm:.1f} mm from the center of the sensor, but "
                f"this image reaches {self.half_diagonal_px * self.optics.pixel_um / 1000:.1f} "
                "mm; beyond that the blur is held at its outermost measured value")


def save(profile: Profile, path: str | Path) -> None:
    Path(path).write_text(json.dumps(profile.to_dict(), indent=2) + "\n", encoding="utf-8")


def load(path: str | Path) -> Profile:
    path = Path(path)
    if not path.is_file():
        raise ProfileError(f"{path}: file not found")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ProfileError(f"{path}: can't read this profile ({e})") from e
    try:
        return Profile.from_dict(data)
    except ProfileError as e:
        raise ProfileError(f"{path}: {e}") from e
