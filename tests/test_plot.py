import dataclasses

import matplotlib
import numpy as np
import pytest
from test_chart import _profile, _with_focus

from lenstuner import plot
from lenstuner.cli import UsageError, main, parse

matplotlib.use("Agg")


def _lens(f_number, mag=5.0):
    p = _profile(f"f{f_number:g}", mag=mag)
    p.settings = {"f_number": f_number}
    return p


def test_parse_takes_pairs_and_names_the_valid_ones_in_its_errors():
    assert plot.parse("center_blur:f_number, lateral_ca:magnification") == [
        ("center_blur", "f_number"), ("lateral_ca", "magnification")]
    assert plot.parse("na:na,na:na") == [("na", "na")]            # once
    for bad, words in (("center_blur", "measure:parameter"), ("blur:f_number", "not a measure"),
                       ("center_blur:f stop", "letters, digits and underscores")):
        with pytest.raises(plot.PlotError, match=words):
            plot.parse(bad)


def test_every_setting_can_be_plotted_as_given_or_worked_out():
    given = _lens(8.0)
    assert plot.PARAMS["f_number"][1](given) == 8.0
    # only the NA and magnification given: the f-number follows from them
    by_na = _profile("n", mag=5.0)
    by_na.optics = dataclasses.replace(by_na.optics, given_na=5 / (2 * 8 * 6),
                                       given_magnification=5.0)
    assert plot.PARAMS["f_number"][1](by_na) == pytest.approx(8.0)
    assert plot.PARAMS["working_f_number"][1](by_na) == pytest.approx(48.0)
    # magnification not given: the measured (working) one
    assert plot.PARAMS["magnification"][1](_profile("m", mag=4.77)) == pytest.approx(4.77)
    assert plot.PARAMS["grid_square_mm"][1](given) is None          # not given: nothing to plot


def test_a_plot_draws_its_points_in_order_and_needs_two_profiles():
    lenses = [_lens(11.0), _lens(4.0), _lens(8.0)]
    fig = plot.figure(lenses, "center_blur", "f_number", "A title")
    ax = fig.axes[0]
    line = ax.lines[0]
    assert list(line.get_xdata()) == [4.0, 8.0, 11.0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["f/4", "f/8", "f/11"]
    assert "A title" in [t.get_text() for t in fig.texts]
    matplotlib.pyplot.close(fig)
    with pytest.raises(plot.PlotError, match="at least two"):
        plot.figure([_lens(4.0)], "center_blur", "f_number")
    with pytest.raises(plot.PlotError, match="at least two"):
        plot.figure(lenses, "center_blur", "grid_square_mm")


def test_a_smoothed_plot_leaves_the_points_as_dots_under_a_fitted_polynomial():
    """With smooth = degree, the points are drawn as dots and the line is the polynomial of that
    degree fitted to them, across the points."""
    fs = np.array([3.0, 4.0, 6.0, 8.0, 10.0])
    mags = 2.0 + (fs - 6.0) ** 2 / 4                       # a parabola in the setting
    lenses = [_lens(f, mag=m) for f, m in zip(fs, mags, strict=True)]
    fig = plot.figure(lenses, "magnification", "f_number", smooth=2)
    ax = fig.axes[0]
    dots, line = ax.lines[0], ax.lines[1]
    assert np.allclose(dots.get_ydata(), mags)
    # the f-number's axis is logarithmic, so the fit is in its logarithm: near, not through
    assert np.interp(6.0, line.get_xdata(), line.get_ydata()) == pytest.approx(2.0, abs=0.3)
    assert dots.get_linestyle() == "None" and dots.get_marker() == "o"
    assert line.get_marker() in ("None", "", None) and len(line.get_xdata()) == plot.SMOOTH_SAMPLES
    assert line.get_xdata()[0] == pytest.approx(3.0) and line.get_xdata()[-1] == pytest.approx(10.0)
    assert plot.SMOOTH_LABEL in [t.get_text() for t in ax.get_legend().get_texts()]
    matplotlib.pyplot.close(fig)
    # on a logarithmic axis the fit is in the logarithm: a straight line there stays straight
    xs, ys = plot._smooth_line(np.array([2.0, 4.0, 8.0]), np.array([1.0, 2.0, 3.0]), 1, True)
    assert np.allclose(ys, 1.0 + np.log2(xs / 2.0))
    with pytest.raises(plot.PlotError, match="smooth = 3 needs at least 4 different values"):
        plot.figure(lenses[:3], "center_blur", "f_number", smooth=3)
    # four profiles, but only two settings, two runs at each: too few for a cubic
    twice = [_lens(f, mag=m) for f in (4.0, 8.0) for m in (2.0, 2.1)]
    with pytest.raises(plot.PlotError, match="there are 2"):
        plot.figure(twice, "magnification", "f_number", smooth=3)


def test_the_chart_command_checks_its_plot_option(tmp_path):
    (tmp_path / "a.profile.json").write_bytes(b"x")
    assert main(["-chart", "-plot=center_blur", str(tmp_path / "a.profile.json")]) == 2
    with pytest.raises(UsageError, match="letters, digits and underscores"):
        parse(["-chart", "-plot=center_blur:f-stop", str(tmp_path / "a.profile.json")])
    assert parse(["-chart", "-plot=center_blur:f_number",
                  str(tmp_path / "a.profile.json")]).options["plot"] == "center_blur:f_number"
    assert parse(["-chart", "-plot=center_blur:f_number", "-smooth=3",
                  str(tmp_path / "a.profile.json")]).options["smooth"] == 3
    for bad, words in (("-smooth=0", "at least 1"), ("-smooth=7", "at most 6"),
                       ("-smooth=2.5", "whole number")):
        with pytest.raises(UsageError, match=words):
            parse(["-chart", "-plot=center_blur:f_number", bad, str(tmp_path / "a.profile.json")])
    with pytest.raises(UsageError, match="give -plot"):
        parse(["-chart", "-smooth=3", str(tmp_path / "a.profile.json")])


def test_the_plots_follow_the_first_page_and_come_before_the_other_graphs():
    from lenstuner import chart

    lenses = [_lens(4.0), _lens(8.0)]
    first = len(chart.first_pages(lenses))
    marks = [matplotlib.pyplot.figure(), matplotlib.pyplot.figure()]
    pages = chart.page_figures(lenses, after_first=marks)
    assert pages[first:first + 2] == marks
    assert len(pages) == len(chart.page_figures(lenses)) + 2
    for f in pages:
        matplotlib.pyplot.close(f)


def _texts(fig):
    return {t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text()}


def test_a_width_has_the_blur_graphs_scales():
    lenses = [_lens(4.0), _lens(8.0), _lens(11.0)]
    fig = plot.figure(lenses, "center_blur", "f_number")
    assert len(fig.axes) == 3               # the graph, its px bar and the subject's bar
    assert {"px", "Sensor", "Subject", "(8192 wide)"} <= _texts(fig)
    # the sensor's um are the subject's times the magnification
    assert fig.axes[0].lines[0].get_ydata()[0] == pytest.approx(
        plot._center_blur(lenses[0]) * lenses[0].optics.magnification)
    matplotlib.pyplot.close(fig)
    # lenses of other magnifications: a subject bar for each, headed by its magnification
    fig = plot.figure([_lens(4.0, mag=5.0), _lens(8.0, mag=10.0)], "lateral_ca", "f_number")
    assert {"5X", "10X"} <= _texts(fig)
    matplotlib.pyplot.close(fig)
    # at the subject: the measure as it is, with the sensor's px and um on the right
    fig = plot.figure(lenses, "center_blur", "f_number", units="subject")
    assert fig.axes[0].lines[0].get_ydata()[0] == pytest.approx(plot._center_blur(lenses[0]))
    assert fig.axes[0].get_ylabel() == "Subject μm"
    assert {"px", "Sensor", "(8192 wide)", "5X"} <= _texts(fig) and "Subject" not in _texts(fig)
    matplotlib.pyplot.close(fig)
    # nothing to pair a magnification with: one scale
    fig = plot.figure(lenses, "magnification", "f_number")
    assert len(fig.axes) == 1 and fig.axes[0].get_ylabel() == "Measured magnification"
    matplotlib.pyplot.close(fig)


def test_the_focus_measures_are_there_to_plot():
    assert {"axial_ca", "field_curvature", "astigmatism"} <= set(plot.METRICS)
    assert plot.parse("axial_ca:f_number") == [("axial_ca", "f_number")]


def test_a_depth_has_the_focus_graphs_scales_a_bar_per_na_headed_by_its_setting():
    lenses = []
    for f_number, na in ((4.0, 0.14), (8.0, 0.07), (11.0, 0.05)):
        p = _with_focus(f"f{f_number:g}")
        p.optics = dataclasses.replace(p.optics, na=na)
        p.settings = {"f_number": f_number}
        lenses.append(p)
    fig = plot.figure(lenses, "axial_ca", "f_number")
    texts = _texts(fig)
    assert {"Fraction of Depth of Field", "Subject", "f/4", "f/11"} <= texts   # the extremes
    assert "f/8" in texts                           # ... and the axis's own tick
    assert len(fig.axes) == 3                       # the graph and a bar for each end NA
    top = fig.axes[0].get_ylim()[1]
    assert len([ln for ln in fig.axes[0].lines if len(ln.get_xdata()) == 2]) == int(top - 1e-9)
    matplotlib.pyplot.close(fig)


def test_the_plots_go_two_to_a_page_where_they_fit(tmp_path):
    import numpy as np
    from PIL import Image

    from lenstuner import chart

    paths = []
    for i, shape in enumerate([(540, 1024), (540, 1024), (540, 1024), (1500, 1024)]):
        paths.append(tmp_path / f"p{i}.png")
        Image.fromarray(np.full((*shape, 3), 200, np.uint8)).save(paths[-1])
    pages = chart._image_pages(paths)
    assert len(pages) == 3          # two together, one alone, and one too tall to share
    assert [len(f.axes) for f in pages] == [2, 1, 1]
    for f in pages:
        matplotlib.pyplot.close(f)


def test_a_params_entry_of_the_profiles_can_be_plotted():
    lenses = []
    for mm, label in ((75.0, "Infinity space, mm"), (100.0, None), (50.0, None)):
        p = _lens(8.0)
        p.settings = {"f_number": 8.0, "params": {"infinity_mm": {"value": mm, **(
            {"label": label} if label else {})}}}
        lenses.append(p)
    fig = plot.figure(lenses, "center_blur", "infinity_mm")
    ax = fig.axes[0]
    assert list(ax.lines[0].get_xdata()) == [50.0, 75.0, 100.0]            # in order, linear
    assert ax.get_xlabel() == "Infinity space, mm"                         # the label it was given
    assert ax.get_xscale() == "linear"
    matplotlib.pyplot.close(fig)
    lenses[0].settings["params"]["infinity_mm"].pop("label")
    lenses[1].settings["params"]["infinity_mm"].pop("label", None)
    fig = plot.figure(lenses, "center_blur", "infinity_mm")                # none given: its name
    assert fig.axes[0].get_xlabel() == "Infinity mm"
    matplotlib.pyplot.close(fig)


def test_a_linear_settings_ticks_are_1_2_or_5_apart():
    """A sweep from 29 to 48 gets ticks a round step apart (not 2.5, whose labels such as 27.5
    crowd the scale's units in the corner)."""
    lenses = []
    for mm in range(29, 49):
        p = _lens(8.0)
        p.settings = {"f_number": 8.0, "params": {"extension": {"value": float(mm)}}}
        lenses.append(p)
    fig = plot.figure(lenses, "center_blur", "extension")
    ticks = fig.axes[0].get_xticks()
    gap = float(np.diff(ticks)[0])
    assert gap / 10 ** np.floor(np.log10(gap)) in (1, 2, 5)
    matplotlib.pyplot.close(fig)


def test_an_unknown_setting_names_the_ones_there_are():
    p, q = _lens(4.0), _lens(8.0)
    p.settings = {"f_number": 4.0, "params": {"infinity_mm": {"value": 75.0}}}
    with pytest.raises(plot.PlotError) as e:
        plot.figure([p, q], "center_blur", "tube_mm")
    text = str(e.value)
    assert "tube_mm" in text and "f_number" in text and "infinity_mm" in text


def _with_na(f_number, measured, nominal, edges=True):
    p = _lens(f_number)
    p.optics = dataclasses.replace(p.optics, na=measured, given_na=nominal)
    p.measured = {"na_from": "edges" if edges else "given", "na": measured}
    return p


def test_the_measured_na_is_plotted_against_the_nominal_one_where_it_was_measured():
    lenses = [_with_na(4.0, 0.0640, 0.0625), _with_na(8.0, 0.0300, 0.0312),
              _with_na(11.0, 0.0227, 0.0227, edges=False)]       # this one's NA was given
    fig = plot.figure(lenses, "na_percent", "f_number")
    ax = fig.axes[0]
    assert list(ax.lines[0].get_xdata()) == [4.0, 8.0]              # not where it wasn't measured
    assert list(ax.lines[0].get_ydata()) == pytest.approx([100 * 0.0640 / 0.0625,
                                                           100 * 0.0300 / 0.0312])
    assert list(ax.lines[1].get_ydata()) == [100.0, 100.0]          # the nominal, dashed
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Measured NA", "Nominal"]
    assert ax.get_ylim()[0] == 0 and ax.get_ylim()[1] > 102.4      # from zero, both inside
    matplotlib.pyplot.close(fig)
    fig = plot.figure(lenses, "na", "f_number")
    assert list(fig.axes[0].lines[1].get_ydata()) == [0.0625, 0.0312]
    assert fig.axes[0].get_ylim() == (0, 0.1)
    assert [t.get_text() for t in fig.axes[0].get_legend().get_texts()] == [
        "Measured NA", "Nominal NA"]
    matplotlib.pyplot.close(fig)
