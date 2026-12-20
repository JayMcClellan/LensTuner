"""The summary page: the user's note and the table of lenses."""

import dataclasses

import matplotlib.pyplot as plt
import pytest

from lenstuner import chart, summary
from lenstuner import profile as pf


def _profile(measured=None, settings=None):
    blur = pf.BlurField((4.0, 1.0, 0.5), (4.0, 2.0, 1.0), 0.95, (0.0, 0.0), 1.0)
    p = pf.Profile("p", 800, 600, pf.Optics(10, 35.64, 35.64e3 / 800, 0.28),
                   {"R": pf.CaModel(), "B": pf.CaModel()}, blur, blur,
                   [(0.1, 2.0, 2.0), (0.5, 2.3, 2.4), (0.8, 2.9, 3.1)], label="Lens A")
    p.measured, p.settings = measured, settings
    return p


def test_the_note_is_set_from_text_or_simple_markdown():
    text = ("# Grid test\n\nTwo **objectives**, one `board`,\nlit from behind "
            "([diffuser](http://x)).\n\n- six positions\n- half a depth per step\n\n\n")
    lines = summary.note_lines(text, 40)
    assert lines[0] == ("Grid test", True, "")
    assert lines[1] == ("", False, "")
    assert lines[2][0] == "Two objectives, one board, lit from"         # marks off, wrapped
    assert ("•  six positions", False, "") in lines
    assert lines[-1][0] != ""


def test_the_notes_are_found_beside_the_chart(tmp_path):
    assert summary.find_notes(tmp_path) == ""
    (tmp_path / "notes.md").write_text("# Hello\n", encoding="utf-8")
    assert summary.find_notes(tmp_path) == "# Hello\n"
    (tmp_path / "notes.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(summary.SummaryError, match="both notes.md and notes.txt"):
        summary.find_notes(tmp_path)
    (tmp_path / "notes.txt").write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(summary.SummaryError, match="plain text"):
        summary.read_notes(tmp_path / "notes.txt")


def test_the_rows_say_what_was_measured_against_the_nominal():
    m = {"magnification": 10.56, "magnification_from": "checkerboard",
         "magnification_given": 10.57, "distortion_at_corner": 0.02,
         "na": 0.262, "na_from": "edges", "na_given": 0.28,
         "working_f_number": 20.15, "depth_of_field_um": 8.01,
         "center_blur_um": 2.345, "center_blur_radius_mm": 0.8,
         "capture": {"series": 6, "images": 0, "frames": 168, "edges": 61234}}
    p = _profile(m, {"step_um": 3.508})
    rows = {n: (v, d) for n, v, d in summary.rows(p)}
    assert rows["Magnification"] == ("10.56", "99.9%")          # of the nominal
    assert rows[summary.DISTORTION_ROW] == ("+0.98", "")        # at 0.7 field: 2% x 0.49
    # the NA, and under it its share of nominal, then the working f-number and depth of field
    # that follow from it (lambda / NA^2 = 0.55 / 0.262^2)
    assert rows[summary.NA_ROW] == ("0.262", "94%\n20.2\n8.01 µm")
    blur, detail = rows[summary.BLUR_ROW]
    # the Blur graph's curve at the center (not the center's own dot, 2.345)
    curve = float(chart._Curves(p, sensor=False).blur_y[0])
    assert float(blur) == pytest.approx(curve, abs=0.005) and blur != "2.35"
    share, px = detail.split("\n")
    # of nominal: of a perfect lens at the nominal NA, 0.62 lambda / NA
    assert float(share.rstrip("%")) == pytest.approx(100 * curve / (0.62 * 0.55 / 0.28), rel=0.01)
    # and in pixels: on the sensor, um at the subject over um per px there
    assert float(px) == pytest.approx(curve / p.optics.subject_um_per_px, rel=0.01)
    assert rows[summary.CA_ROW] == ("0.0", "0%")               # no CA: none against the blur
    # what the summary no longer shows: in the lens's name, the capture, or the last pages
    for gone in ("Working f-number", "Depth of field, µm", "Focus step", "Sharp field*",
                 "Measured from", "Edges measured"):
        assert gone not in rows
    # a profile from before anything was measured: what it was given, and at the nominal NA
    old = {n: (v, d) for n, v, d in summary.rows(_profile())}
    assert old["Magnification"] == ("10.00", "nominal")
    assert old[summary.NA_ROW] == ("0.280", "nominal\n17.9\n7.02 µm")
    assert summary.DISTORTION_ROW not in old and summary.BLUR_ROW in old   # the curve's


def test_a_large_depth_of_field_reads_in_mm():
    """A camera lens's depth of field runs to mm and more: from 1000 um it reads in mm."""
    assert summary.depth_text(7.02) == "7.02 µm"
    assert summary.depth_text(563.0) == "563 µm"
    assert summary.depth_text(999.0, "um") == "999 um"
    assert summary.depth_text(1000.0) == "1.00 mm"
    assert summary.depth_text(179448.0) == "179 mm"
    assert summary.depth_text(2.5e6) == "2500 mm"


def test_numbers_keep_their_trailing_zeros():
    got = [summary._fmt(v) for v in (3.6, 3.57, 124, 0.07, 1375.4)]
    assert got == ["3.60", "3.57", "124", "0.0700", "1375"]
    assert summary._fmt(20.3, 4) == "20.30"


def test_distortion_is_signed_with_two_decimals():
    def distortion(d):
        p = _profile({"magnification": 10, "magnification_from": "checkerboard",
                      "distortion_at_corner": d})
        return dict((n, v) for n, v, _ in summary.rows(p))[summary.DISTORTION_ROW]
    assert distortion(-0.007) == "−0.34" and distortion(0.0265) == "+1.30"
    assert distortion(0.0002) == "+0.01" and distortion(0.0) == "0.00"


def test_a_monochrome_lens_has_no_lateral_ca_row():
    p = _profile()
    p.monochrome = True
    rows = {n: v for n, v, _ in summary.rows(p)}
    assert rows["Color"] == "monochrome" and summary.CA_ROW not in rows


def test_without_measured_blur_there_is_no_blur_row_and_the_ca_has_no_share():
    p = _profile()
    p.mtf50, p.blur = None, None
    p.lateral_ca = {"R": pf.CaModel(1.0, 0.0, 0.0, 0.0), "B": pf.CaModel(-1.0, 0.0, 0.0, 0.0)}
    rows = {n: (v, d) for n, v, d in summary.rows(p)}
    assert summary.BLUR_ROW not in rows and rows[summary.CA_ROW][1] == ""


def test_the_blur_in_pixels_is_in_each_cameras_own():
    """Two cameras, one with pixels twice as large and half as many, and the same blur in pixels
    on each: twice the blur at the subject, the same pixels (each in the pixels it was measured
    in, not scaled to the wider frame), and the row's note says only that they are pixels."""
    small, large = _profile(), _profile()
    large.width, large.height = 400, 300
    large.optics = dataclasses.replace(large.optics, pixel_um=2 * large.optics.pixel_um)

    def row(p):
        value, detail = dict((n, (v, d)) for n, v, d in summary.rows(p))[summary.BLUR_ROW]
        return float(value), float(detail.split("\n")[1])
    assert row(large)[0] == pytest.approx(2 * row(small)[0], rel=0.01)
    assert row(large)[1] == pytest.approx(row(small)[1], rel=0.01)
    fig = summary.figure([small, large])
    texts = [t.get_text() for t in fig.texts]
    plt.close(fig)
    assert "Pixels" in texts and not any("wide)" in t for t in texts)


def test_many_lenses_get_smaller_numbers_that_keep_their_columns_apart():
    def sizes(n):
        fig = summary.figure([_profile()] * n)
        pts = {t.get_fontsize() for t in fig.texts if t.get_text() == "10.00"}
        plt.close(fig)
        return pts
    assert sizes(3) == {summary.CELL_PT}
    (small,) = sizes(12)
    assert small < summary.CELL_PT


def test_the_center_blur_is_the_curves_not_the_center_dots():
    """A center dot far off the curve (noise) moves the curve only as one dot among the rest:
    the table gives the curve at the center, with or without the dot stored."""
    with_dot = dict((n, v) for n, v, _ in summary.rows(_profile({"center_blur_um": 9.9})))
    without = dict((n, v) for n, v, _ in summary.rows(_profile()))
    assert with_dot[summary.BLUR_ROW] == without[summary.BLUR_ROW] != "9.90"


@pytest.mark.parametrize("n", [1, 3])
def test_the_first_page_has_the_table_for_one_lens_or_several(n):
    fig = summary.figure([_profile()] * n, "Title", "# Note\nSome words.")
    texts = [t.get_text() for t in fig.texts]
    assert fig.get_size_inches().tolist() == [8.5, 11.0]
    assert "Magnification" in texts and "% of nominal" in texts and "Some words." in texts
    # with several lenses the columns are headed by their letters, drawn in circles
    from matplotlib.patches import Circle
    circles = [a for a in fig.artists if isinstance(a, Circle)]
    assert len(circles) == (0 if n == 1 else 2 * n)          # in the legend and over the table
    plt.close(fig)


def test_a_long_note_runs_on_to_pages_of_its_own():
    from lenstuner import chart

    long = "\n\n".join(f"Paragraph {i}: " + "words " * 60 for i in range(30))
    pages = chart.first_pages([_profile()], "Title", notes=long)
    assert len(pages) >= 2
    first = [t.get_text() for t in pages[0].texts]
    assert any(t.startswith("Paragraph 0:") for t in first)
    assert any(t.get_text().startswith("Paragraph 29:") for f in pages[1:] for t in f.texts)
    assert len(chart.first_pages([_profile()], "Title", notes="A short note.")) == 1
    for f in pages:
        plt.close(f)
