import json

import pytest

from lenstuner import profile as pf

PITCH = 35.64e3 / 8192


def _profile():
    return pf.Profile(
        "stack", 8192, 4320, pf.Optics(10, 35.64, PITCH, 0.28),
        {"R": pf.CaModel(-1.37, -0.343, -0.095, -0.055),
         "B": pf.CaModel(0.361, 0.946, 0.149, 0.32)},
        pf.BlurField((2.53, 1.2, 8.0), (2.53, 0.5, 2.0), 0.97, (0.1, -0.2), 0.95),
        pf.BlurField((3.9, 1.5, 9.0), (3.9, 0.7, 2.5), 0.97, (0.1, -0.2), 1.05),
        [(0.1, 1.6, 1.6), (0.9, 3.0, 2.0)],
        ca_bins=[(0.2, -0.3, 0.1), (0.8, -1.0, 0.6)],
    )


def _flat(d):
    """Every number in a profile dictionary, in order, with the strings left out."""
    if isinstance(d, dict):
        return [v for k in d for v in _flat(d[k])]
    if isinstance(d, list):
        return [v for x in d for v in _flat(x)]
    return [float(d)] if isinstance(d, (int, float)) and not isinstance(d, bool) else []


def _same(a, b):
    assert _flat(a.to_dict()) == pytest.approx(_flat(b.to_dict()), rel=1e-9, abs=1e-12)


def _shift_um(p, x_mm, y_mm, ch="R"):
    """The CA shift in um on the sensor at a position in mm from the center, from a px profile."""
    half = p.half_diagonal_px
    ux, uy = x_mm * 1000 / p.optics.pixel_um / half, y_mm * 1000 / p.optics.pixel_um / half
    sx, sy = p.lateral_ca[ch].shift(ux, uy)
    return sx * p.optics.pixel_um, sy * p.optics.pixel_um


def _sigma_um(p, r_mm, tangential=False):
    rho = r_mm * 1000 / p.optics.pixel_um / p.half_diagonal_px
    sr, st = p.blur.sigmas_unclamped(rho)
    return (st if tangential else sr) * p.optics.pixel_um


def test_round_trip(tmp_path):
    p = _profile()
    pf.save(p, tmp_path / "a.profile.json")
    _same(pf.load(tmp_path / "a.profile.json"), p)


def test_the_file_is_in_real_units_on_the_sensor(tmp_path):
    p = _profile()
    d = p.to_dict()
    assert d["format"] == "lenstuner-profile/2" and d["made_by"].startswith("LensTuner ")
    assert d["measured_on"] == {"sensor_mm": 35.64, "pixel_um": 35.64e3 / 8192, "width_px": 8192,
                                "height_px": 4320}
    assert d["radius_mm"] == pytest.approx(p.half_diagonal_px * PITCH / 1000)
    assert d["lateral_ca"]["R"]["k1_um"] == pytest.approx(-1.37 * PITCH)
    assert d["blur"]["sigma2_radial_um2"][0] == pytest.approx(2.53 * PITCH**2)
    assert d["blur"]["max_radius_mm"] == pytest.approx(0.97 * d["radius_mm"])
    assert d["blur"]["diffraction_sigma_um"] == pytest.approx(0.95 * PITCH)
    assert d["chart"]["blur_bins"][0] == pytest.approx([0.1 * d["radius_mm"], 1.6 * PITCH,
                                                        1.6 * PITCH])
    assert d["chart"]["ca_bins"][1] == pytest.approx([0.8 * d["radius_mm"], -1.0 * PITCH,
                                                      0.6 * PITCH])
    rest = {k: v for k, v in d.items() if k != "measured_on"}    # the pitch is the sensor's
    assert "pixel" not in json.dumps(rest)


@pytest.mark.parametrize("w,h,sensor", [
    (4096, 2160, None),             # half the resolution, same sensor width
    (8192, 3840, None),             # a centered crop of the height
    (8192, 5248, None),             # a taller frame
    (2048, 1080, 35.64),            # a smaller image
    (6000, 4000, 36.0),             # another sensor altogether
])
def test_a_profile_means_the_same_thing_on_any_image(w, h, sensor):
    p = _profile()
    q = p.for_image(w, h, sensor)
    assert (q.width, q.height) == (w, h)
    assert q.optics.pixel_um == pytest.approx((sensor or 35.64) * 1000 / w)
    for ch in "RB":
        for x, y in ((0.0, 0.0), (5.0, 2.0), (-9.0, 3.5), (12.0, -6.0)):
            assert _shift_um(q, x, y, ch) == pytest.approx(_shift_um(p, x, y, ch), abs=1e-9)
    for r in (0.0, 3.0, 8.0, 15.0):
        for t in (False, True):
            assert _sigma_um(q, r, t) == pytest.approx(_sigma_um(p, r, t), rel=1e-9)
    # going back gives the original, and the measured limit is a place on the sensor
    _same(q.for_image(8192, 4320, 35.64), p)
    r_max_mm = lambda x: x.blur.rho_max * x.half_diagonal_px * x.optics.pixel_um  # noqa: E731
    assert r_max_mm(q) == pytest.approx(r_max_mm(p))


def test_halving_the_resolution_halves_pixel_shifts_and_quarters_variances():
    q = _profile().for_image(4096, 2160)
    p = _profile()
    assert q.lateral_ca["B"].k1 == pytest.approx(p.lateral_ca["B"].k1 / 2, rel=1e-3)
    assert q.blur.sigma2_radial_px2[0] == pytest.approx(p.blur.sigma2_radial_px2[0] / 4, rel=1e-3)
    assert q.blur.diffraction_sigma_px == pytest.approx(0.95 / 2, rel=1e-3)


def test_an_image_past_the_measured_area_gets_a_note():
    p = _profile()
    assert p.coverage_note() is None
    taller = p.for_image(8192, 6000)
    assert "held at its outermost measured value" in taller.coverage_note()


def test_sigma_bounds_and_flat_beyond_rho_max():
    b = _profile().blur
    r_in, t_in = b.sigmas_unclamped(0.97)
    r_out, t_out = b.sigmas_unclamped(1.2)
    assert (r_in, t_in) == (r_out, t_out)
    low = pf.BlurField((0.1, 0, 0), (0.1, 0, 0), 1.0, (0, 0), 0.95)
    assert low.sigmas(0.0)[0] == pytest.approx(0.95)
    high = pf.BlurField((900.0, 0, 0), (900.0, 0, 0), 1.0, (0, 0), 0.95)
    assert high.sigmas(0.0)[0] == pytest.approx(5 * 0.95)


def test_shift_matches_model():
    m = pf.CaModel(k1=-1.0, k3=0.5, tx=0.1, ty=-0.2)
    sx, sy = m.shift(0.6, 0.8)          # rho = 1
    assert (sx, sy) == pytest.approx((-0.5 * 0.6 + 0.1, -0.5 * 0.8 - 0.2))


def test_bad_files(tmp_path):
    with pytest.raises(pf.ProfileError, match="not found"):
        pf.load(tmp_path / "none.json")
    (tmp_path / "a.json").write_text("{oops", encoding="utf-8")
    with pytest.raises(pf.ProfileError, match="can't read"):
        pf.load(tmp_path / "a.json")
    d = _profile().to_dict()
    d["format"] = "other-profile/1"
    (tmp_path / "b.json").write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(pf.ProfileError, match="not a lenstuner-profile/2"):
        pf.load(tmp_path / "b.json")
    del d["lateral_ca"]
    d["format"] = pf.FORMAT
    (tmp_path / "c.json").write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(pf.ProfileError, match="damaged or incomplete"):
        pf.load(tmp_path / "c.json")


def test_blur_sections_warnings_and_the_cas_reach_round_trip():
    """The blur sections are each optional (not measured: absent); an older profile's
    diffraction-only one (fit_ok false) reads as absent. The warnings and how far out the
    lateral CA was measured are kept."""
    p = _profile()
    p.mtf50, p.ca_rho_max, p.warnings = None, 0.8, ["the NA couldn't be measured"]
    d = p.to_dict()
    assert "mtf50" not in d and "blur" in d and d["warnings"] == p.warnings
    back = pf.Profile.from_dict(d)
    assert back.mtf50 is None and back.blur is not None
    assert back.ca_rho_max == pytest.approx(0.8) and back.warnings == p.warnings
    d["blur"]["fit_ok"] = False
    assert pf.Profile.from_dict(d).blur is None
    old = _profile().to_dict()
    old["chart"].pop("ca_max_radius_mm", None)                # as an older profile has it
    assert pf.Profile.from_dict(old).ca_reach == pytest.approx(old["mtf50"]["max_radius_mm"]
                                                               / old["radius_mm"])


def test_the_nominal_values_label_the_lens_and_the_working_ones_are_used():
    """Every result is at the working magnification and NA (measured); the nominal ones (as
    given, else the working ones) only label the lens and draw the diffraction line. Both are
    kept, and a profile that kept the given ones under their old names still reads."""
    o = pf.Optics(10.2, 35.64, 4.35, 0.26, 0.55, 0.28, 10.0)
    assert (o.nominal_na, o.nominal_magnification) == (0.28, 10.0)
    bare = pf.Optics(10.2, 35.64, 4.35, 0.26)
    assert (bare.nominal_na, bare.nominal_magnification) == (0.26, 10.2)
    assert o.subject_um_per_px == pytest.approx(4.35 / 10.2)
    p = _profile()
    p.optics = o
    d = p.to_dict()
    assert (d["lens"]["nominal_na"], d["lens"]["nominal_magnification"]) == (0.28, 10.0)
    back = pf.Profile.from_dict(d)
    assert (back.optics.na, back.optics.given_na, back.optics.magnification,
            back.optics.given_magnification) == (0.26, 0.28, 10.2, 10.0)
    old = p.to_dict()
    old["lens"]["published_na"] = old["lens"].pop("nominal_na")
    del old["lens"]["nominal_magnification"]
    old["measured"] = {"magnification": 10.2, "magnification_given": 10.0}
    back = pf.Profile.from_dict(old)
    assert (back.optics.given_na, back.optics.given_magnification) == (0.28, 10.0)
