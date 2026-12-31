import dataclasses
import math

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.patches import Circle
from matplotlib.text import Text
from PIL import Image
from pypdf import PdfReader

from lenstuner import __version__, chart, mtf
from lenstuner import profile as pf
from lenstuner.cli import UsageError, main, parse

PITCH = 35.64e3 / 8192


def _profile(name="stack", label="", mag=10.0, fit_ok=True, sharp=False):
    sigma = 0.1 if sharp else 2.53
    return pf.Profile(
        name, 8192, 4320, pf.Optics(mag, 35.64, PITCH, 0.28),
        {"R": pf.CaModel(-1.37, -0.343, -0.095, -0.055),
         "B": pf.CaModel(0.361, 0.946, 0.149, 0.32)},
        pf.BlurField((sigma, 1.2, 8.0), (sigma, 0.5, 2.0), 0.97, (0.0, 0.0), 0.95, fit_ok),
        pf.BlurField((sigma, 1.2, 8.0), (sigma, 0.5, 2.0), 0.97, (0.0, 0.0), 0.95, fit_ok),
        [(0.1, 0.1)] if sharp else [(0.1, 1.6), (0.5, 2.0), (0.9, 3.0)],
        label, [(0.2, -0.5, 0.1), (0.8, -1.2, 0.6)])


DOF = 0.55 / 0.28 ** 2      # um: the test lens's depth of field at its nominal NA


def _texts(fig):
    return [t.get_text() for t in fig.findobj(Text) if t.get_text()]


def test_legend_names_the_lens():
    assert chart.legend_text(_profile()) == "stack: 10x / 0.28"
    assert chart.legend_text(_profile(label="Mitutoyo, TTL200")) == "Mitutoyo, TTL200"


def test_the_chart_says_what_it_should_and_nothing_more():
    fig = chart._figure([_profile("a"), _profile(label="My lens")])
    texts = _texts(fig)
    text = "\n".join(texts)
    plt.close(fig)
    for wanted in ("a: 10x / 0.28", "My lens", "Full Frame", "Micro 4/3", "APS-C",
                   "Diffraction Limit", "Subject", "Sensor"):
        assert wanted in text
    for gone in ("sensor pixels", "Assumes a flat target", "centering", "axis ends", "Lens summary",
                 "Smaller is sharper", "1. ", " vs ", "Pixel size", "Image:"):
        assert gone not in text
    assert text.count("Image circle diameter") == 2            # under each graph
    assert "Blur" in text and "Lateral Chromatic Aberration" in text
    assert "worse direction" not in text
    for per_graph in ("Subject", "10X", "px", "Sensor", "(8192 wide)"):
        assert texts.count(per_graph) == 2 + (per_graph == "10X")   # each graph stands alone
    assert texts.count("μm") == 4              # on the sensor (left) and the subject (right)
    assert text.count(f"LensTuner {__version__}") == 2   # inside each graph
    assert text.count("Micro 4/3") == text.count("Full Frame") == 2    # each graph stands alone


def test_scale_bars_run_left_to_right_by_magnification_whatever_the_input_order():
    for order in ([20.0, 10.0, 5.0], [5.0, 20.0, 10.0]):
        fig = chart._figure([_profile(f"l{m:g}", mag=m) for m in order])
        blur_ax, _ = _graphs(fig)
        at = {t.get_text(): t.xy[0] for t in blur_ax.texts if t.get_text().endswith("X")}
        plt.close(fig)
        # more than two magnifications: scales for the smallest and largest only
        assert set(at) == {"5X", "20X"} and 1 < at["5X"] < at["20X"]
    fig = chart._figure([_profile("a", mag=10.0), _profile("b", mag=5.0)])
    blur_ax, _ = _graphs(fig)
    at = {t.get_text(): t.xy[0] for t in blur_ax.texts if t.get_text().endswith("X")}
    rows = [ax for ax in fig.axes if ax.get_position().height < 1e-3]
    plt.close(fig)
    assert 1 < at["5X"] < at["10X"] and len(rows) == 2


def test_with_many_magnifications_the_subject_rows_are_the_extremes_and_the_legend_spans_the_page():
    fig = chart._figure([_profile(f"lens {m:g}", mag=m) for m in (2.0, 5.0, 10.0, 20.0)])
    rows = [ax for ax in fig.axes if ax.get_position().height < 1e-3]
    texts = [tx for tx in fig.texts if tx.get_text().startswith("lens ")]
    graph = _graphs(fig)[0].get_position()
    plt.close(fig)
    assert len(rows) == 2
    # the legend's second column starts past the middle of the graphs: it uses the page width
    assert max(tx.get_position()[0] for tx in texts) > (graph.x0 + graph.x1) / 2


@pytest.mark.parametrize("end,expected", [
    (15.9, []),                                              # 1-inch: no marks at all
    (19.9, [("Micro 4/3", 19.9, False)]),                    # a bit under: named, at the edge
    (21.6, [("Micro 4/3", 21.6, False)]),                    # exactly: the edge is the mark
    (28.2, [("Micro 4/3", 21.6, True), ("APS-C", 28.2, False)]),
    (31.1, [("Micro 4/3", 21.6, True), ("APS-C", 28.3, True)]),    # Super 35: APS-C's own line
    (40.3, [("Micro 4/3", 21.6, True), ("APS-C", 28.3, True), ("Full Frame", 40.3, False)]),
    (43.3, [("Micro 4/3", 21.6, True), ("APS-C", 28.3, True), ("Full Frame", 43.3, False)]),
    (55.0, [("Micro 4/3", 21.6, True), ("APS-C", 28.3, True), ("Full Frame", 43.3, True)]),
])
def test_familiar_sizes_are_marked_only_where_they_are_near_or_inside(end, expected):
    assert chart.frame_marks(end) == expected


@pytest.mark.parametrize("width,height,sensor_mm", [(5760, 4320, 17.3), (6000, 4000, 23.5),
                                                    (8192, 6144, 44.0)])
def test_the_axis_ends_at_the_cameras_image_circle(width, height, sensor_mm):
    p = pf.Profile("c", width, height, pf.Optics(10, sensor_mm, sensor_mm * 1000 / width, 0.28),
                   {"R": pf.CaModel(), "B": pf.CaModel()},
                   pf.BlurField((2.5, 1.2, 8.0), (2.5, 0.5, 2.0), 0.95, (0.0, 0.0), 0.95),
                   pf.BlurField((2.5, 1.2, 8.0), (2.5, 0.5, 2.0), 0.95, (0.0, 0.0), 0.95),
                   [(0.1, 1.6), (0.9, 3.0)], "c", [(0.5, -0.5, 0.2)])
    fig = chart._figure([p])
    blur_ax, ca_ax = _graphs(fig)
    limits = [ax.get_xlim() for ax in (blur_ax, ca_ax)]
    plt.close(fig)
    diagonal = (sensor_mm * 1000 / width) * (width**2 + height**2) ** 0.5 / 1000
    assert limits == [(0, pytest.approx(diagonal, rel=1e-3))] * 2


def test_the_axis_of_several_cameras_ends_at_the_largest():
    small = _profile("s")
    large = pf.Profile("l", 8192, 6144, pf.Optics(10, 44.0, 44e3 / 8192, 0.28),
                       small.lateral_ca, small.blur, small.mtf50, small.chart_bins, "l",
                       small.ca_bins)
    fig = chart._figure([small, large])
    blur_ax, _ = _graphs(fig)
    end = blur_ax.get_xlim()[1]
    plt.close(fig)
    assert end == pytest.approx(chart._Curves(large).mm_per_rho)


def test_the_credit_is_italic_over_each_graphs_top_right_corner():
    fig = chart._figure([_profile()])
    credit = [t for t in fig.findobj(Text) if t.get_text() == f"LensTuner {__version__}"]
    plt.close(fig)
    assert len(credit) == 2 and all(
        t.get_fontstyle() == "italic" and t.xy == (1, 1) and t.get_va() == "bottom"
        and t.get_ha() == "right" for t in credit)          # above the frame, clear of the curves


def test_the_blur_graph_has_one_dashed_diffraction_line_named_in_a_legend():
    """One line, the lowest, whatever the lenses: thin, dashed and gray, named "Diffraction
    Limit" in a small legend at the lower left, not on the line. The lateral CA graph has none:
    its sensor px scale says what matters. (On the sensor, as here, two magnifications of one NA
    give two lines; at the subject they are one.)"""
    fig = chart._figure([_profile("a"), _profile("b", mag=20.0)])
    blur, ca = _graphs(fig)

    def flat_lines(ax):
        return [ln for ln in ax.lines if len(ln.get_xdata()) == 2
                and ln.get_ydata()[0] == ln.get_ydata()[1]]

    lines = flat_lines(blur)
    expected = min(chart._Curves(p, sensor=True).diffraction
                   for p in (_profile("a"), _profile("b", mag=20.0)))
    assert len(lines) == 1 and lines[0].get_ydata()[0] == pytest.approx(expected)
    assert lines[0].get_color() == chart.REF_COLOR and lines[0].get_linestyle() == "--"
    assert [t.get_text() for t in blur.get_legend().get_texts()] == ["Diffraction Limit"]
    assert not flat_lines(ca) and ca.get_legend() is None
    plt.close(fig)


def test_the_legend_sits_between_the_title_and_the_graphs():
    fig = chart._figure([_profile("a"), _profile("b"), _profile("c")], "My title")
    y = {t.get_text(): t.get_position()[1] for t in fig.texts}
    graphs = sorted(ax.get_position().y1 for ax in fig.axes)
    plt.close(fig)
    assert y["My title"] > y["a: 10x / 0.28"] > y["b: 10x / 0.28"] > max(graphs)


def test_the_legend_has_two_half_width_columns_unless_there_is_one_entry():
    def where(n):
        fig = chart._figure([_profile(f"lens{i}") for i in range(n)])
        pos = {t.get_text(): t.get_position() for t in fig.texts if t.get_text().startswith("lens")}
        plt.close(fig)
        return pos

    two = where(2)
    assert two["lens0: 10x / 0.28"][1] == two["lens1: 10x / 0.28"][1]       # side by side
    assert two["lens1: 10x / 0.28"][0] > two["lens0: 10x / 0.28"][0] + 0.3  # half a page across
    five = where(5)
    assert five["lens2: 10x / 0.28"][0] == five["lens0: 10x / 0.28"][0]      # first column: 3
    assert five["lens3: 10x / 0.28"][0] == two["lens1: 10x / 0.28"][0]       # second: the rest


def test_without_a_title_there_is_just_the_legend():
    fig = chart._figure([_profile("a")])
    text = _texts(fig)
    plt.close(fig)
    assert "a: 10x / 0.28" in text and not any(t.startswith("a: 10x / 0.28 vs") for t in text)
    assert not any(t.isupper() and len(t) > 20 for t in text)


def test_a_given_title_is_shown_and_each_magnification_gets_its_own_scale_bar():
    fig = chart._figure([_profile("a"), _profile("b", mag=20.0), _profile("c")], "My title")
    texts = _texts(fig)
    bars = [ax for ax in fig.axes if ax.get_ylabel() == "" and ax.spines["left"].get_visible()]
    plt.close(fig)
    assert "My title" in texts
    assert texts.count("10X") == texts.count("20X") == 3       # a bar on each graph, a row below
    assert texts.count("px") == 2 and texts.count("μm") == 6   # px left, um on each axis and bar
    assert len(bars) == 4
    assert texts.count("Sensor") == 2 and texts.count("(8192 wide)") == 2


def _style(line):
    """The line's dash pattern (matplotlib reports every custom one as just '--')."""
    return line._unscaled_dash_pattern


def _graphs(fig):
    blur_ax, ca_ax = [ax for ax in fig.axes
                      if ax.get_title(loc="left").startswith(("Blur", "Lateral Chromatic"))]
    return blur_ax, ca_ax


def test_curves_have_different_line_styles_that_repeat_after_four():
    fig = chart._figure([_profile(f"lens {i}") for i in range(5)])
    _, ca_ax = _graphs(fig)
    styles = [_style(ln) for ln in ca_ax.lines if len(ln.get_xdata()) > 10]
    zorders = [ln.get_zorder() for ln in ca_ax.lines if len(ln.get_xdata()) > 10]
    plt.close(fig)
    assert len(set(styles[:4])) == 4 and styles[4] == styles[0]
    assert styles[0] == (0, None)                              # the first is solid
    assert zorders == sorted(zorders) and len(set(zorders)) == 5   # later ones on top


def test_the_ca_curve_stops_where_the_blur_data_stop():
    c = chart._Curves(_profile())
    assert c.ca_x[-1] == pytest.approx(c.blur_x[-1]) == pytest.approx(0.97 * c.mm_per_rho)


def test_the_ca_graph_has_a_dot_per_ring_like_the_blur_graph():
    fig = chart._figure([_profile()])
    _, ca_ax = _graphs(fig)
    dots = [ln for ln in ca_ax.lines if ln.get_linestyle() == "None"]
    plt.close(fig)
    assert len(dots) == 1 and len(dots[0].get_xdata()) == 2
    assert dots[0].get_ydata()[0] == pytest.approx(
        abs(-0.5 - 0.1) * PITCH, rel=1e-6)                      # |R - B| px on the sensor


@pytest.mark.parametrize("red,blue,expected", [
    (0.3, 0.3, 0.3),          # shifted alike: both off green, though R - B is 0
    (0.3, 0.1, 0.3),          # same side: red is furthest from green
    (-0.5, 0.1, 0.6),         # either side: red against blue
    (0.0, 0.0, 0.0),
])
def test_lateral_ca_is_the_furthest_apart_pair_of_colors(red, blue, expected):
    p = _profile()
    p.lateral_ca = {"R": pf.CaModel(red, 0.0, 0.0, 0.0), "B": pf.CaModel(blue, 0.0, 0.0, 0.0)}
    p.ca_bins = [(0.5, red, blue)]
    c = chart._Curves(p, sensor=False)
    assert c.ca_y[-1] == pytest.approx(expected * c.ca_x[-1] / c.mm_per_rho * c.um)   # at rho
    assert c.ca_dots_y[0] == pytest.approx(expected * c.um)


def test_dot_shapes_and_the_legend_samples_follow_the_same_styles():
    fig = chart._figure([_profile(f"lens {i}") for i in range(3)])
    blur_ax, _ = _graphs(fig)
    markers = [ln.get_marker() for ln in blur_ax.lines if ln.get_linestyle() == "None"]
    samples = [(_style(a), a.get_marker()) for a in fig.artists
               if getattr(a, "get_marker", None)]
    curve_styles = [_style(ln) for ln in blur_ax.lines
                    if len(ln.get_xdata()) > 10 and ln.get_linestyle() != "None"]
    plt.close(fig)
    assert markers == ["o", "s", "^"]
    assert [s for s, _ in samples] == curve_styles[:3] and [m for _, m in samples] == markers


NA_WARNING = "the NA couldn't be measured (too soft); the one given is used"


def test_the_first_page_warns_of_what_matters_once_per_warning():
    """What a measurement warned of and what its blur graph shows: each once, headed in a
    comparison by the letters of the lenses it is about."""
    a, b, sharp = _profile("a"), _profile("b"), _profile("sharp", sharp=True)
    b.warnings = [NA_WARNING]
    assert chart.page_warnings([a, b]) == [
        "Warning (B): The NA couldn't be measured (too soft); the one given is used"]
    a.warnings = [NA_WARNING]
    assert chart.page_warnings([a, b]) == [
        "Warning (A, B): The NA couldn't be measured (too soft); the one given is used"]
    assert chart.page_warnings([sharp]) == [
        "Warning: The blur reads sharper than the predicted diffraction limit"]


def test_the_warnings_go_under_the_table_above_the_blur_graph():
    """On the first page, between the table and the blur graph; not in the legend, nor on the
    other pages."""
    a, b = _profile("a"), _profile("b")
    b.warnings = [NA_WARNING]
    figs = chart.page_figures([a, b])
    first = figs[0]
    warning = next(t for t in first.findobj(Text) if t.get_text().startswith("Warning (B)"))
    blur_ax, = [ax for ax in first.axes if ax.get_title(loc="left") == "Blur"] or first.axes[:1]
    top_of_graph = blur_ax.get_position().y1
    assert warning.get_position()[1] > top_of_graph
    assert all("Warning" not in t for f in figs[1:] for t in _texts(f))
    for f in figs:
        plt.close(f)


def test_warnings_that_would_squeeze_the_blur_graph_move_it_to_the_next_page():
    many = [_profile(f"lens {i}") for i in range(4)]
    for i, p in enumerate(many):
        p.warnings = [f"warning number {i} {k}: " + "a long explanation " * 6 for k in range(3)]
    figs = chart.first_pages(many)
    assert len(figs) == 2
    assert not figs[0].axes and any("Warning (A)" in t for t in _texts(figs[0]))
    assert figs[1].axes                                  # the blur graph, on a page of its own
    one = chart.first_pages([_profile()])
    assert len(one) == 1 and one[0].axes
    for f in [*figs, *one]:
        plt.close(f)


def test_without_measured_blur_there_is_no_blur_graph(tmp_path):
    """A profile whose blur couldn't be measured has no blur graph, no blur image and no blur
    row; its lateral CA is still drawn, as far as its own edges reach."""
    p = _profile()
    p.mtf50, p.blur, p.chart_bins, p.ca_rho_max = None, None, [], 0.9
    files = chart.draw([p], tmp_path / "out")
    names = [f.name for f in files]
    assert "out.blur.png" not in names and "out.lateral_ca.png" in names
    c = chart._Curves(p)
    assert c.data("blur") is None and c.ca_x[-1] == pytest.approx(0.9 * c.mm_per_rho)


def test_draw_writes_a_letter_pdf_and_each_graph_as_a_png_and_a_forum_sized_jpeg(tmp_path):
    files = chart.draw([_profile("a"), _profile("b")], tmp_path / "out")
    assert [f.relative_to(tmp_path).as_posix() for f in files] == [
        "out.pdf", "charts/out.blur.png", "charts/out.blur.jpg", "charts/out.lateral_ca.png",
        "charts/out.lateral_ca.jpg", "charts/out.summary.png", "charts/out.summary.jpg"]
    pdf = PdfReader(files[0])
    assert len(pdf.pages) == 2                  # the summary and blur, then lateral CA
    page = pdf.pages[0].mediabox
    assert (float(page.width), float(page.height)) == (612.0, 792.0)
    png = Image.open(files[1])
    assert png.width <= 1750 and png.height < 1300             # one graph, cropped to it
    jpg = Image.open(files[2])
    assert 1000 <= max(jpg.size) <= 1024 and jpg.format == "JPEG"     # no resolution wasted
    assert files[2].stat().st_size <= 300_000


def _margins(img):
    """Whitespace left on each side of an image, as a fraction of its size."""
    from PIL import ImageChops

    box = ImageChops.difference(img.convert("RGB"), Image.new("RGB", img.size, "white")).getbbox()
    return (box[0] / img.width, box[1] / img.height, 1 - box[2] / img.width,
            1 - box[3] / img.height)


def test_the_png_and_jpeg_are_cropped_to_the_chart_with_a_thin_margin(tmp_path):
    files = chart.draw([_profile("a"), _profile("b")], tmp_path / "c")
    for f in files[1:]:
        small = ".summary." in f.name                  # a smaller image: the same pad is more of it
        assert max(_margins(Image.open(f))) < (0.06 if small else 0.04)


def test_the_chart_is_compact(tmp_path):
    fig = chart._figure([_profile("a"), _profile("b")])
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    plt.close(fig)
    assert box.height < 8.6                                    # inches; was 11 on a full page


def test_draw_trims_a_known_extension_but_not_other_dots(tmp_path):
    chart.draw([_profile()], tmp_path / "x.png")
    chart.draw([_profile()], tmp_path / "y.chart")
    assert (tmp_path / "x.pdf").is_file() and (tmp_path / "charts" / "x.blur.jpg").is_file()
    # the images are named after the lens, without the PDF's ".chart"
    assert (tmp_path / "y.chart.pdf").is_file() and (tmp_path / "charts" / "y.blur.jpg").is_file()


def test_many_curves_with_long_names_still_fit_the_page(tmp_path):
    many = [_profile(f"lens {i}", label="A very long name for a lens " * 6) for i in range(7)]
    fig = chart._figure(many)
    heights = [ax.get_position().height for ax in fig.axes if ax.get_position().height > 1e-3]
    plt.close(fig)
    assert min(heights) > 0.08                                  # the graphs keep a usable size
    files = chart.draw(many, tmp_path / "many")
    assert files[2].stat().st_size <= 300_000 and max(Image.open(files[2]).size) <= 1024


def test_name_and_title_options(tmp_path):
    p = tmp_path / "a.profile.json"
    pf.save(_profile(), p)
    c = parse(["-chart", "-title=Two lenses, one chart", str(p)])
    assert c.options["title"] == "Two lenses, one chart"
    for args, message in (
            (["-chart", "-title=" + "x" * 201, str(p)], "at most 200"),
            (["-chart", "-title=a\nb", str(p)], "control characters"),
            (["-chart", "-title=", str(p)], "can't understand"),
            (["-chart", "-name=x", str(p)], "-name is not an option of -chart"),
            (["-chart", "-output=out.svg", str(p)], "name of the chart")):
        with pytest.raises(UsageError, match=message):
            parse(args)


def test_chart_command_writes_all_three_files(tmp_path, capsys):
    a, b = tmp_path / "a.profile.json", tmp_path / "b.profile.json"
    pf.save(_profile("a"), a)
    pf.save(_profile("b", label="Second"), b)
    assert main(["-chart", f"-output={tmp_path / 'cmp.pdf'}", "-title=Hello", str(a), str(b)]) == 0
    assert "cmp.pdf" in capsys.readouterr().out
    assert (tmp_path / "cmp.pdf").is_file()
    assert all((tmp_path / "charts" / f"cmp.lateral_ca.{e}").is_file() for e in ("png", "jpg"))
    assert pf.load(b).label == "Second"


def test_the_summary_table_is_an_image_of_its_own_without_the_graph_under_it(tmp_path):
    a, b = tmp_path / "a.profile.json", tmp_path / "b.profile.json"
    pf.save(_profile("a"), a)
    pf.save(_profile("b", label="Second"), b)
    assert main(["-chart", f"-output={tmp_path / 'cmp'}", "-title=Hello", str(a), str(b)]) == 0
    charts = tmp_path / "charts"
    png, jpg = charts / "cmp.summary.png", charts / "cmp.summary.jpg"
    assert png.is_file() and jpg.is_file()
    with Image.open(png) as table, Image.open(charts / "cmp.blur.png") as graph:
        assert table.height < table.width * 0.9            # the table, not the page
        assert table.height < graph.height * 1.5
    pages = chart.page_figures([pf.load(a), pf.load(b)], "Hello")
    version = [t for t in pages[0].texts if t.get_text() == chart.BRAND]
    assert len(version) == 1                   # over the table's rule, so it is in the image
    assert version[0].get_position()[1] * pages[0].get_figheight() > pages[0].summary_bottom_in
    box = chart._summary_box(pages[0])
    assert box is not None and box.y1 > pages[0].get_figheight() - 1.0   # from the title down
    assert box.y0 > pages[0].get_figheight() * 0.3                      # and not to the page's foot
    for f in pages:
        plt.close(f)


def test_one_subject_scale_in_mm_per_magnification_under_both_graphs():
    fig = chart._figure([_profile("a", mag=10.0), _profile("b", mag=20.0), _profile("c", mag=10.0)])
    blur_ax, ca_ax = _graphs(fig)
    rows = [ax for ax in fig.axes if ax.get_position().height < 1e-3]
    texts = [t.get_text() for ax in rows for t in ax.texts]
    labels = [ax.get_xlabel() for ax in rows]
    plt.close(fig)
    assert sorted(texts) == ["10X", "20X"]
    assert labels == ["", "Subject mm"]                 # under the lowest row only
    assert len(rows) == 2
    assert all(ax.get_position().y1 < ca_ax.get_position().y0 for ax in rows)


def test_the_sensor_is_on_the_left_and_the_subject_on_the_right():
    profiles = [_profile("a"), _profile("b", mag=20.0)]
    sensor = chart._figure(profiles)
    nb, nc = _graphs(sensor)
    texts = _texts(sensor)
    left = [ax for ax in sensor.axes if ax.spines["left"].get_visible()
            and ax.spines["left"].get_position()[0] == "axes"]
    right = [ax for ax in sensor.axes if ax.spines["right"].get_visible() and len(ax.lines) == 0
             and ax.get_title(loc="left") == ""]
    plt.close(sensor)
    assert len(left) == 2                  # px on each graph, beyond its own um axis
    for px, graph in zip(left, (nb, nc), strict=True):
        assert px.get_ylim()[1] == pytest.approx(graph.get_ylim()[1] / PITCH)
    assert len(right) == 4                 # 10X and 20X on each graph
    assert texts.count("Sensor") == 2 and texts.count("Subject") == 2
    assert texts.count("px") == 2 and texts.count("μm") == 6
    assert not nb.get_ylabel() and nb.get_yticklabels()             # um on the graph's edge


def test_with_units_subject_the_subject_is_on_the_left_and_the_sensor_on_the_right():
    profiles = [_profile("a"), _profile("b", mag=20.0)]
    sensor, subject = chart._figure(profiles), chart._figure(profiles, units="subject")
    (sb, sc), (ub, uc) = _graphs(sensor), _graphs(subject)
    texts = _texts(subject)
    right = [ax for ax in subject.axes if len(ax.lines) == 0 and ax.get_title(loc="left") == ""
             and ax.get_position().height > 1e-3]
    for s_ax, u_ax in ((sb, ub), (sc, uc)):     # the same curves, the sensor's um over M
        for k, p in enumerate(profiles):
            assert u_ax.lines[2 * k + 1].get_ydata() == pytest.approx(
                s_ax.lines[2 * k + 1].get_ydata() / p.optics.magnification)
    plt.close(sensor)
    plt.close(subject)
    assert ub.get_ylabel() == "Subject μm" and uc.get_ylabel() == "Subject μm"
    assert len(right) == 8                 # 10X and 20X on each graph, a px and a um bar each
    assert texts.count("10X") == 3 and texts.count("20X") == 3     # each graph, and its row
    assert texts.count("Sensor") == 2 and "Subject" not in texts
    assert texts.count("px") == 4 and texts.count("μm") == 4
    with pytest.raises(ValueError, match="units"):
        chart._figure(profiles, units="lens")


def test_the_units_option_of_a_chart(tmp_path):
    p = tmp_path / "a.profile.json"
    pf.save(_profile(), p)
    with pytest.raises(UsageError, match="-units must be sensor or subject, not 'lens'"):
        parse(["-chart", "-units=lens", str(p)])
    assert main(["-chart", "-units=subject", f"-output={tmp_path / 's'}", str(p)]) == 0
    assert (tmp_path / "charts" / "s.blur.png").is_file()
    assert 'units = "subject"' in (tmp_path / "chart.cfg").read_text(encoding="utf-8")


def test_extra_pages_only_with_one_lens(tmp_path):
    extra = plt.figure(figsize=chart.PAGE)
    with pytest.raises(ValueError, match="one lens"):
        chart.draw([_profile("a"), _profile("b")], tmp_path / "cmp", pages=[extra])
    chart.draw([_profile("a")], tmp_path / "one", pages=[extra])
    plt.close(extra)
    assert len(PdfReader(tmp_path / "one.pdf").pages) == 3


def test_one_lens_has_its_name_centered_over_the_page_without_a_line_sample():
    from matplotlib.lines import Line2D

    one = chart._figure([_profile("a", label="Solo lens")])
    names = [t for t in one.texts if t.get_text() == "Solo lens"]
    samples = [a for a in one.artists if isinstance(a, Line2D)]
    plt.close(one)
    assert len(names) == 1 and names[0].get_ha() == "center"
    assert names[0].get_fontsize() == chart.HEADING_PT and not samples
    two = chart._figure([_profile("a"), _profile("b")])
    assert len([a for a in two.artists if isinstance(a, Line2D)]) == 2
    plt.close(two)


def _focus(astigmatism=True, scale=1.0):
    """A profile focus section: green curving away, red and blue on either side of it."""
    r = [0.0, 5.0, 10.0, 15.0, 20.0]
    green = [0.0, -1.0, -3.0, -6.0, -10.0]
    f = {"depth_of_field_um": 7.0, "series": 3, "samples": 9000, "radius_mm": r,
         "red_um": [g + 1.0 for g in green], "green_um": green,
         "blue_um": [g - 0.5 * scale for g in green],
         "rings": [[2.5, 0.8, -0.3, -0.7], [12.5, -3.4, -4.5, -5.1]]}
    if astigmatism:
        f.update(tangential_um=[0.0, -0.5, -1.0, -2.0, -3.0],
                 sagittal_um=[0.0, -1.5, -4.0, -8.0, -14.0],
                 astigmatism_rings=[[2.5, -0.1, -0.4], [12.5, -1.6, -6.0]])
    return f


def _with_focus(name="stack", label="", **kw):
    p = _profile(name, label)
    p.focus = _focus(**kw)
    return p


def test_the_graphs_flow_two_to_a_page_and_leave_out_what_no_lens_has():
    # the blur is on the first page, under the summary; the two CA graphs share the next
    assert chart.page_graphs([_profile()]) == [("lateral_ca",)]
    # without relative illumination the rest close up
    assert chart.page_graphs([_with_focus()]) == [("lateral_ca", "axial_ca"),
                                                  ("astigmatism", "field_curvature")]
    no_astig = chart.page_graphs([_with_focus(astigmatism=False)])
    assert no_astig == [("lateral_ca", "axial_ca"), ("field_curvature",)]
    # a comparison draws a graph when any lens has it
    assert chart.graphs([_profile("a"), _with_focus("b")]) == [
        k for k in chart.GRAPH_ORDER if k != "relative_illumination"]
    # relative illumination, from a flat field, has a page of its own (with the light maps),
    # the first after the summary
    lit = _with_focus()
    lit.brightness = _lit()
    assert chart.page_graphs([lit]) == [("relative_illumination",), ("lateral_ca", "axial_ca"),
                                        ("astigmatism", "field_curvature")]
    # an older profile's light, read off the target, isn't drawn
    lit.brightness = {"radius_mm": [2.0, 10.0, 18.0], "relative": [1.0, 0.9, 0.5]}
    assert "relative_illumination" not in chart.graphs([lit])


def test_the_focus_graphs_are_sizes_in_depths_of_field_so_smaller_is_better():
    c = chart._Curves(_with_focus())      # depth of field 7.015 um at the subject (NA 0.28)
    x, y, dx, dy, ref = c.data("field_curvature")
    assert list(dx) == [5.0, 25.0]                          # image circle mm
    assert list(dy) == pytest.approx([0.3 / DOF, 4.5 / DOF])    # |green|, in depths of field
    assert ref is None and y[0] == 0.0                     # nothing at the center, no line
    assert x[-1] == pytest.approx(35.0)                    # half a ring past the last one
    x, y, dx, dy, _ = c.data("axial_ca")
    assert list(dy) == pytest.approx([1.5 / DOF, 1.7 / DOF])    # the furthest-apart colors
    # fitted to the rings' own values, so with two rings it passes through both
    assert np.interp(dx, x, y) == pytest.approx([1.5 / 7, 1.7 / 7], abs=0.002)
    _, y, _, dy, _ = c.data("astigmatism")
    assert list(dy) == pytest.approx([0.3 / DOF, 4.4 / DOF]) and y[0] == 0.0
    # the same on the sensor; the right-hand scale is one depth of field at the subject
    on_sensor = chart._Curves(_with_focus(), sensor=True)
    assert list(on_sensor.data("field_curvature")[3]) == pytest.approx([0.3 / DOF, 4.5 / DOF])
    assert c.dof_subject_um == pytest.approx(DOF)
    assert chart._Curves(_profile()).data("axial_ca") is None
    # from the nominal NA, not what the focus section stored (a measured NA's, before)
    stored = _with_focus()
    stored.focus["depth_of_field_um"] = 9.0
    assert chart._Curves(stored).dof_subject_um == pytest.approx(DOF)




def test_the_axial_graphs_mark_each_whole_depth_of_field_not_the_focus_step():
    """The step measured with needn't be the one captured with: no step line. A graph taller
    than one depth of field draws each whole one inside it like its frame."""
    p = _with_focus(scale=3.0)                          # taller than a depth of field
    p.focus["step_um"] = 1.75
    for kind in ("astigmatism", "axial_ca", "field_curvature"):
        assert chart._Curves(p).data(kind)[4] is None
    fig = chart._figure([p], kinds=("field_curvature",))
    ax = fig.axes[0]
    top = ax.get_ylim()[1]
    levels = sorted(ln.get_ydata()[0] for ln in ax.lines if len(ln.get_xdata()) == 2
                    and ln.get_ydata()[0] == ln.get_ydata()[1] and ln.get_ydata()[0] > 0)
    dark = all(ln.get_color() == ax.spines["top"].get_edgecolor() for ln in ax.lines
               if len(ln.get_xdata()) == 2 and ln.get_ydata()[0] in levels)
    texts = _texts(fig)
    plt.close(fig)
    assert top > 1 and levels and levels == list(range(1, math.ceil(top))) and dark
    assert "Focus Step" not in texts

def test_the_astigmatism_curve_is_the_fit_held_where_it_would_turn_back_down():
    radius = np.linspace(0, 20, 41)                        # mm on the sensor
    t_s = -(0.02 * radius**2 - 6e-5 * radius**4)           # turns back down past 13 mm
    dots_x = np.array([8.0, 16.0, 24.0, 32.0])             # image circle diameters
    x, y = chart._rising_line(radius, t_s, dots_x)
    assert y[0] == 0.0 and np.all(np.diff(y) >= 0)
    assert x[-1] == pytest.approx(36.0)                    # half a ring past the last dot
    early = x < 20
    assert y[early] == pytest.approx(np.abs(np.interp(x[early] / 2, radius, t_s)))  # the fit
    assert y[-1] == pytest.approx(np.abs(t_s).max(), rel=0.01)       # held at its highest
    assert chart._rising_line(radius, t_s, np.zeros(0)) is None      # no dots, no curve

def test_a_lens_without_focus_data_is_named_in_the_focus_graphs():
    fig = chart._figure([_profile("a", label="Plain"), _with_focus("b", label="Focused")],
                        kinds=("astigmatism", "axial_ca"))
    titles = [a.get_title(loc="left") for a in fig.axes if a.get_title(loc="left")]
    texts = _texts(fig)
    plt.close(fig)
    assert titles == ["Astigmatism", "Axial Chromatic Aberration"]
    assert texts.count("no focus data: A") == 2          # a comparison: by its letter
    assert {"Subject", "Fraction of Depth of Field"} <= set(texts)
    assert "N.A." not in texts and "0.28" not in texts      # one NA: its bar has no heading


def test_one_lens_with_focus_data_gets_four_pdf_pages_with_the_edge_map(tmp_path):
    extra = plt.figure(figsize=chart.PAGE)
    files = chart.draw([_with_focus()], tmp_path / "lens.chart", pages=[extra],
                       images=[(chart.EDGE_IMAGE, extra)])
    plt.close(extra)
    # the summary and blur, the two CA, astigmatism and field curvature, the extra page
    assert len(PdfReader(files[0]).pages) == 4
    names = {f.name for f in files[1:]}
    kinds = [k for k in chart.GRAPH_ORDER if k != "relative_illumination"]
    images = (*kinds, chart.EDGE_IMAGE, chart.SUMMARY_IMAGE)
    assert {f"lens.{k}.{e}" for k in images for e in ("png", "jpg")} == names


def test_a_comparison_gets_each_lens_map_images_as_pages(tmp_path):
    from pypdf import PdfReader

    paths = []
    for name in ("a", "b", "none"):
        p = tmp_path / f"{name}.profile.json"
        pf.save(_profile(name), p)
        paths.append(p)
    (tmp_path / "charts").mkdir()
    for name in ("a", "b"):                       # what -measure leaves beside each profile
        Image.new("RGB", (800, 1000), "white").save(tmp_path / "charts" / f"{name}.edges.png")
    images = [chart.lens_images(p) for p in paths]
    assert [[i.name for i in x] for x in images] == [["a.edges.png"], ["b.edges.png"], []]
    files = chart.draw([pf.load(p) for p in paths], tmp_path / "cmp",
                       image_pages=[i for x in images for i in x])
    assert len(PdfReader(files[0]).pages) == 4      # summary and blur, lateral CA, the maps


def test_focus_graphs_read_in_depths_of_field():
    fig = chart._figure([_with_focus()], kinds=("field_curvature",))
    texts = _texts(fig)
    fig.canvas.draw()
    lo, hi = fig.axes[0].get_ylim()
    right = [a for a in fig.axes[1:] if a.spines["right"].get_visible()
             and a.get_ylim() == pytest.approx((DOF * lo, DOF * hi))]   # um per depth of field
    plt.close(fig)
    assert "Fraction of Depth of Field" in texts and len(right) == 1
    assert "Subject" in texts and "N.A." not in texts and "0.28" not in texts


def test_a_camera_lens_depth_bar_reads_in_mm():
    """A camera lens's depth of field runs to mm and more: where a depth bar's numbers would
    reach 1000 um, it reads in mm (the 7 um of a 10x objective stays in um)."""
    assert chart.depth_bar(1.0, 7.015) == (7.015, "μm")
    assert chart.depth_bar(2.0, 563.0) == (pytest.approx(0.563), "mm")    # numbers to 1126 um
    p = _with_focus()
    p.optics = dataclasses.replace(p.optics, na=0.0018)        # a 24 mm lens at f/5.6, far off
    fig = chart._figure([p], kinds=("field_curvature",))
    texts = _texts(fig)
    fig.canvas.draw()
    lo, hi = fig.axes[0].get_ylim()
    dof_mm = 0.55 / 0.0018 ** 2 / 1000
    right = [a for a in fig.axes[1:] if a.spines["right"].get_visible()
             and a.get_ylim() == pytest.approx((dof_mm * lo, dof_mm * hi))]
    plt.close(fig)
    assert len(right) == 1 and "mm" in texts and "μm" not in texts


def _lit(relative=(1.0, 0.95, 0.6, 0.0), center=(0.3, -0.2)):
    """A brightness section as from a flat field: rings, a map (a 4 x 6 grid) and its center."""
    return {"radius_mm": [2.0, 8.0, 14.0, 18.0], "relative": list(relative),
            "from": "flat field", "frames": 1, "center_mm": list(center),
            "map": [[0.5, 0.8, 0.9, 0.9, 0.8, 0.5], [0.8, 1.0, 1.0, 1.0, 1.0, 0.8],
                    [0.8, 1.0, 1.0, 1.0, 1.0, 0.8], [0.5, 0.8, 0.9, 0.9, 0.8, 0.5]]}


def test_relative_illumination_is_the_light_drawn_through_its_rings():
    from lenstuner import brightness

    p = _profile()
    p.brightness = _lit()
    x, y, dx, dy, ref = chart._Curves(p).data("relative_illumination")
    _, peak = brightness.curve(p.brightness)
    assert list(dx) == [4.0, 16.0, 28.0, 36.0]
    # % of the curve's peak, which is 100 at the center
    assert list(dy) == pytest.approx([100.0 / peak * v for v in (1.0, 0.95, 0.6, 0.0)])
    assert ref is None and np.interp(dx, x, y) == pytest.approx(dy, abs=3.0)    # near the dots
    assert y[0] == pytest.approx(100.0) and 0 <= y.min() and y.max() <= 100 + 1e-9
    fig = chart._figure([p], kinds=("relative_illumination",))
    lo, hi = fig.axes[0].get_ylim()
    texts = _texts(fig)
    plt.close(fig)
    assert (lo, hi) == (0.0, 100.0) and "Illumination (%)" in texts
    assert "Relative Illumination" in texts


def _images(fig):
    return [a for a in fig.axes if a.get_images()]


def test_the_light_maps_go_under_the_relative_illumination():
    """One map per lens under the graph, all on one color scale from 0 to 100 % (no color
    bar), with where the light is centered over each; a comparison's are lettered and small, all
    of them on the page."""
    from matplotlib.patches import Circle

    p = _profile()
    p.brightness = _lit()
    fig = chart._figure([p], kinds=("relative_illumination",))
    maps = _images(fig)
    assert len(maps) == 1 and chart.LIGHT_TITLE in _texts(fig)
    assert maps[0].get_images()[0].get_clim() == (0, 100)
    assert not any(a.get_label() == "<colorbar>" for a in fig.axes)
    half = np.hypot(p.width / 2, p.height / 2) * p.optics.pixel_um / 1000
    assert f"X: {100 * 0.3 / half:+.1f}% Y: {100 * -0.2 / half:+.1f}%" in _texts(fig)
    assert maps[0].get_xticks().size > 0                    # large: the sensor mm along it
    plt.close(fig)
    many = []
    for k in range(10):
        q = _profile(f"lens {k}")
        q.brightness = _lit()
        many.append(q)
    fig = chart._figure(many, kinds=("relative_illumination",))
    maps = _images(fig)
    letters = [a for a in fig.artists if isinstance(a, Circle)]
    assert len(maps) == 10 and maps[0].get_xticks().size == 0                     # small
    assert len(letters) == 20                                # the legend's, and the maps'
    plt.close(fig)
    pages = chart.page_figures(many, "Title")
    assert len(pages) == 3      # summary and blur, relative illumination, lateral CA
    for f in pages:
        plt.close(f)


def test_the_light_contours_reach_the_frames_edge_unbent():
    """Every 10 %, drawn on the map smoothed, the map first carried on past the frame's edge with
    its slope (`_continued`): light falling evenly across the frame gives straight contours all
    the way to the edge, where a map mirrored at the edge would bend them square to it."""
    yy, xx = np.mgrid[0:24, 0:36]
    plane = 95 - 1.5 * xx - 0.8 * yy                            # % : 95 down to 24
    k = chart.LIGHT_CONTOUR_PAD
    assert chart._continued(plane, k)[k:-k, k:-k] == pytest.approx(plane)
    assert chart._continued(plane, k)[0, 0] == pytest.approx(95 + 1.5 * k + 0.8 * k)
    p = _profile()
    p.brightness = {**_lit(), "map": (plane / 100).round(4).tolist()}
    fig = chart._figure([p], kinds=("relative_illumination",))
    ax = _images(fig)[0]
    paths = [path for c in ax.collections for path in c.get_paths() if len(path.vertices)]
    plt.close(fig)
    assert len(paths) == 7                                       # 30 % to 90 %
    hw = p.width / 2 * p.optics.pixel_um / 1000
    hh = p.height / 2 * p.optics.pixel_um / 1000
    for path in paths:
        v = path.vertices
        line = np.polyfit(v[:, 0], v[:, 1], 1)                   # straight, end to end
        assert np.abs(np.polyval(line, v[:, 0]) - v[:, 1]).max() < 1e-3 * hw
        # and out to the frame's edge (past it, cropped by the frame)
        assert (np.abs(v[:, 0]).max() >= hw) or (np.abs(v[:, 1]).max() >= hh)


def test_the_relative_illumination_page_is_two_images_in_the_charts_folder(tmp_path):
    p = _profile()
    p.brightness = _lit()
    files = [f.name for f in chart.draw([p], tmp_path / "out")]
    assert {"out.relative_illumination.png", "out.light_maps.png",
            "out.relative_illumination.jpg", "out.light_maps.jpg"} <= set(files)
    graph = Image.open(tmp_path / "charts" / "out.relative_illumination.png")
    maps = Image.open(tmp_path / "charts" / "out.light_maps.png")
    assert graph.height > maps.height / 2 and maps.height > 0


def test_a_circled_letter_stays_with_its_entry_when_the_page_is_cropped():
    """Placed on the figure's fraction, so a crop (`bbox_inches`) moves it with everything
    else: in an image cropped from the page, the letter's circle is where it was on the page."""
    import io

    from matplotlib.transforms import Bbox

    fig = plt.figure(figsize=chart.PAGE)
    chart.circled(fig, 2.0, 1.0, "A", "red", 10)          # 2 in from the left, 1 in down
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches=Bbox([[1.0, 8.0], [5.0, 11.0]]))
    plt.close(fig)
    img = np.asarray(Image.open(buf).convert("RGB")).astype(int)
    red = (img[..., 0] > 200) & (img[..., 1] < 100) & (img[..., 2] < 100)
    ys, xs = np.nonzero(red)
    # the crop starts 1 in from the page's left and its top is the page's: 1 in across, 1 down
    assert xs.mean() == pytest.approx(100, abs=3) and ys.mean() == pytest.approx(100, abs=3)


def test_the_blur_curve_never_falls_toward_the_edge():
    p = _profile()
    s = 1 / (chart.BLUR_PER_SIGMA * p.optics.subject_um_per_px)       # um at the subject -> px
    p.chart_bins = [(r, b * s) for r, b in ((0.07, 0.99), (0.18, 1.05), (0.31, 1.16),
                                                   (0.40, 1.27), (0.52, 1.62), (0.75, 1.70))]
    y = chart.blur_curve(p)(np.linspace(0, 0.9, 50))
    assert np.all(np.diff(y) >= -1e-12)
    assert y[-1] * chart.BLUR_PER_SIGMA * p.optics.subject_um_per_px > 1.7    # not below the dots


def test_a_field_flat_in_the_middle_and_steep_at_the_edge_is_followed_at_the_center_too():
    """A field that stays flat through the middle and then rises to three times its center blur
    at the edge (as a full-frame sensor sees an objective made for a smaller field): the curve
    follows every dot, the center's included, rather than letting the blurry edge's dots pull
    it under the center and over the middle."""
    p = _profile()
    rho = np.array([0.02, 0.08, 0.2, 0.32, 0.45, 0.58, 0.7, 0.82, 0.95])
    sigma = 2.0 * np.sqrt(1 + 9 * rho**6)              # px: flat, then 3x at the edge
    p.chart_bins = list(zip(rho, sigma, strict=True))
    fit = chart.blur_curve(p)(rho)
    assert np.allclose(fit, sigma, rtol=0.01)
    y = chart.blur_curve(p)(np.linspace(0, 1, 50))
    assert np.all(np.diff(y) >= -1e-12)                # never falls, nor below the center


def test_small_values_are_drawn_small():
    """Values well under what the lens can resolve are mostly noise, and filling a graph they
    look severe: the focus graphs reach at least one depth of field, and the lateral CA graph at
    least the diffraction limit (though it draws no line there)."""
    p = _with_focus(scale=0.01)                          # focus differences ~ 0.01 DOF
    p.focus.update(tangential_um=[0.0] * 5, sagittal_um=[0.0, -0.01, -0.02, -0.03, -0.04],
                   astigmatism_rings=[[2.5, 0.0, -0.01], [12.5, 0.0, -0.03]],
                   red_um=p.focus["green_um"], blue_um=p.focus["green_um"])
    p.lateral_ca = {"R": pf.CaModel(0.001, 0.0, 0.0, 0.0), "B": pf.CaModel(-0.001, 0.0, 0.0, 0.0)}
    p.ca_bins = [(0.2, 0.0, 0.0), (0.8, 0.001, -0.001)]
    fig = chart._figure([p], kinds=("lateral_ca", "astigmatism", "axial_ca"))
    tops = [a.get_ylim()[1] for a in fig.axes[:3]]
    plt.close(fig)
    diffraction = chart._Curves(p, sensor=True).diffraction          # the sensor's, as drawn
    assert chart._Curves(p, sensor=True).data("lateral_ca")[4] is None        # but no line
    assert tops[0] == pytest.approx(chart.nice_top(chart.MIN_CA_TOP * diffraction))
    assert tops[1] == pytest.approx(chart.MIN_DEPTH_TOP) and tops[2] == pytest.approx(1.0)


def test_magnifications_within_ten_percent_share_a_scale():
    assert [chart.mag_label(m) for m in (2.0, 2.116, 5.314, 10.57, 21.23, 100.0)] == [
        "2X", "2.1X", "5.3X", "11X", "21X", "100X"]
    fig = chart._figure([_profile("a", mag=2.116), _profile("b", mag=2.115)])
    texts = _texts(fig)
    plt.close(fig)
    assert texts.count("2.1X") == 3 and "2.12X" not in texts      # one bar per graph, one row
    assert chart._by_closeness([2.0, 2.1, 2.3, 5.0, 5.3, 10.0]) == pytest.approx(
        [2.0, 2.3, 5.0, 10.0])      # each joins the group's smallest within 10 %
    fig = chart._figure([_profile("a", mag=2.0), _profile("b", mag=2.1)])
    texts = _texts(fig)
    plt.close(fig)
    assert "2X" in texts and "2.1X" not in texts


def test_the_axial_scales_are_one_per_na_the_extremes_of_several():
    lenses = [_with_focus("a"), _with_focus("b"), _with_focus("c")]
    for p, na in zip(lenses, (0.055, 0.14, 0.42), strict=True):
        p.optics = dataclasses.replace(p.optics, na=na)
        p.focus["depth_of_field_um"] = 0.55 / na ** 2
    fig = chart._figure(lenses, kinds=("field_curvature",))
    fig.canvas.draw()
    lo, hi = fig.axes[0].get_ylim()
    bars = sorted(round(a.get_ylim()[1] / hi, 3) for a in fig.axes[1:]
                  if a.spines["right"].get_visible())          # um per depth of field each
    circles = [a for a in fig.artists if isinstance(a, Circle)]
    texts = _texts(fig)
    plt.close(fig)
    assert bars == sorted(round(0.55 / na ** 2, 3) for na in (0.055, 0.42))   # not 0.14's
    # each headed by its lens's circled letter (A and C), beside the legend's three
    assert len(circles) == len(lenses) + 2 and "N.A." not in texts


def test_the_results_are_at_the_working_lens_and_the_nominal_one_labels_it():
    """Two captures of one lens (nominal 20x, NA 0.28) whose magnifications measured 1.6 %
    apart, the same blur on the sensor, and one working NA 0.26: at the subject each is drawn at
    its own (working) magnification, and the depth of field is at the working NA. The nominal
    values only label the lens and draw the diffraction line, at NA 0.28 (on the sensor at each
    one's magnification, 1.7 % apart, so drawn once)."""
    curves = {}
    for mag in (19.96, 20.30):
        p = _profile(mag=mag)
        p.optics = dataclasses.replace(p.optics, na=0.26, given_na=0.28, given_magnification=20.0)
        p.focus = {"depth_of_field_um": 1.0, "radius_mm": [0.0, 10.0], "green_um": [0.0, 1.0]}
        for sensor in (True, False):
            c = chart._Curves(p, sensor=sensor)
            curves.setdefault(sensor, []).append(c)
        nominal = dataclasses.replace(p.optics, na=0.28)
        assert curves[False][-1].diffraction == pytest.approx(
            chart.BLUR_PER_SIGMA * mtf.diffraction_sigma_px(nominal) * p.optics.subject_um_per_px)
        assert curves[False][-1].own_diffraction == pytest.approx(
            curves[False][-1].diffraction * 0.28 / 0.26)
        assert curves[False][-1].dof_subject_um == pytest.approx(0.55 / 0.26 ** 2)
    sensor, subject = curves[True], curves[False]
    assert sensor[0].blur_y == pytest.approx(sensor[1].blur_y, rel=1e-9)
    assert subject[0].blur_y == pytest.approx(subject[1].blur_y * 20.30 / 19.96, rel=1e-9)
    assert subject[0].diffraction == pytest.approx(subject[1].diffraction, rel=1e-9)
    assert sensor[1].diffraction == pytest.approx(sensor[0].diffraction * 20.30 / 19.96)
    assert chart.legend_text(p) == "stack: 20x / 0.28"
    fig = chart._figure([c.p for c in sensor])
    blur_ax, _ = _graphs(fig)
    flat = [ln for ln in blur_ax.lines if len(ln.get_xdata()) == 2
            and ln.get_ydata()[0] == ln.get_ydata()[1]]
    plt.close(fig)
    assert len(flat) == 1


def test_the_image_widths_under_the_px_bars_follow_the_bars_left_to_right():
    """The px bars run outward from the graph in order of pixel size, so the leftmost belongs to
    the largest pixels: the widths read in that order."""
    small, large = _profile("a"), _profile("b")
    small.width, large.width = 5792, 8192
    small.optics = dataclasses.replace(small.optics, pixel_um=3.0)
    large.optics = dataclasses.replace(large.optics, pixel_um=4.35)
    assert chart.widths_text([small, large], [3.0, 4.35]) == "8192 / 5792"
    assert chart.widths_text([small], [3.0]) == "5792"
    fig = chart._figure([small, large], kinds=("blur",))
    text = " ".join(t.get_text() for t in fig.findobj(Text))
    plt.close(fig)
    assert "(8192 / 5792 wide)" in text


@pytest.mark.parametrize("share,warns", [(1.10, False), (0.98, False), (0.90, True)])
def test_the_diffraction_warning_is_what_the_blur_graph_shows(share, warns):
    """It warns when the graph's curve is well under its Diffraction Limit line (more than a
    few percent, the measurement's own uncertainty): not for a single low dot, nor against the
    limit at another NA than the line's."""
    p = _profile()
    line = chart._Curves(p).diffraction                        # the line, um at the subject
    to_px = 1 / (chart.BLUR_PER_SIGMA * p.optics.subject_um_per_px)
    sigma = share * line * to_px                               # flat, at this share of it
    flat = pf.BlurField((sigma ** 2, 0.0, 0.0), (sigma ** 2, 0.0, 0.0), 0.97, (0.0, 0.0),
                        p.mtf50.diffraction_sigma_px)
    dots = [(r, sigma) for r in (0.1, 0.5, 0.9)]        # the curve is fitted to the dots
    p = dataclasses.replace(p, mtf50=flat, chart_bins=dots)
    c = chart._Curves(p)
    assert c.below_diffraction == warns
