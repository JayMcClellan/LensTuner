"""A chart's settings: `chart.cfg` beside the chart (`chartcfg.py`)."""

import pytest
from test_chart import _profile

from lenstuner import chartcfg
from lenstuner import profile as pf
from lenstuner.chartcfg import ChartConfigError
from lenstuner.cli import UsageError, main, parse


@pytest.fixture
def lenses(tmp_path):
    """Two profiles in folders of their own, and a folder for the chart."""
    paths = []
    for n in ("a", "b"):
        (tmp_path / n).mkdir()
        pf.save(_profile(n), tmp_path / n / f"{n}.profile.json")
        paths.append(tmp_path / n / f"{n}.profile.json")
    (tmp_path / "compare").mkdir()
    return paths, tmp_path / "compare"


def test_what_is_written_is_read_back(lenses):
    paths, folder = lenses
    chartcfg.write(paths, folder / "compare", "Lens A, then B", "center_blur:f_number,na:na",
                   "My brand")
    cfg = chartcfg.load(folder)
    assert cfg.profiles == [p.resolve() for p in paths]               # in order
    assert (cfg.title, cfg.plot, cfg.brand) == ("Lens A, then B", "center_blur:f_number,na:na",
                                                "My brand")
    assert cfg.output == folder.resolve() / "compare" and cfg.folder == folder.resolve()
    assert cfg.smooth == 0 and cfg.units == "sensor"
    assert "units" not in (folder / chartcfg.FILE).read_text(encoding="utf-8")    # the default
    chartcfg.write(paths, folder / "compare", plot="center_blur:f_number", smooth=3,
                   units="subject")
    cfg = chartcfg.load(folder)
    assert (cfg.smooth, cfg.units) == (3, "subject")


def test_the_profiles_are_written_relative_to_the_folder_and_the_name_only_when_it_differs(lenses):
    paths, folder = lenses
    text = chartcfg.text(paths, folder / "compare.pdf", "Quote \" and µ")
    assert '"../a/a.profile.json",' in text and '"../b/b.profile.json",' in text
    assert "output" not in text and "plot" not in text and "brand" not in text
    assert 'title = "Quote \\" and µ"' in text
    assert 'output = "other"' in chartcfg.text(paths, folder / "other")


def test_a_title_with_quotes_and_unicode_comes_back(lenses):
    paths, folder = lenses
    chartcfg.write(paths, folder / "compare", 'Quote " back\\slash µm')
    assert chartcfg.load(folder).title == 'Quote " back\\slash µm'


def test_profiles_may_be_given_in_full(lenses):
    paths, folder = lenses
    (folder / chartcfg.FILE).write_text(
        f'profiles = ["{paths[1].as_posix()}", "../a/a.profile.json"]\n', encoding="utf-8")
    assert chartcfg.load(folder).profiles == [paths[1].resolve(), paths[0].resolve()]


@pytest.mark.parametrize("text,message", [
    ('title = "x"\n', "profiles is missing"),
    ('profiles = []\n', "profiles is missing"),
    ('profiles = [3]\n', "list of file names"),
    ('profiles = ["../a/a.profile.json"]\ntitel = "x"\n', "titel isn't a chart setting"),
    ('profiles = ["../a/gone.profile.json"]\n', "gone.profile.json: file not found"),
    ('profiles = ["../a/a.profile.json"]\ntitle = 3\n', "title must be some text"),
    ('profiles = ["../a/a.profile.json"]\ntitle = ""\n', "title must be some text"),
    ('profiles = ["../a/a.profile.json"]\nplot = "center_blur"\n', "center_blur"),
    ('profiles = ["../a/a.profile.json"]\noutput = "x/y"\n', "no folder or extension"),
    ('profiles = ["../a/a.profile.json"]\noutput = "x.pdf"\n', "no folder or extension"),
    ('profiles = ["../a/a.profile.json"]\nplot = "na:na"\nsmooth = 0\n', "from 1 to 6"),
    ('profiles = ["../a/a.profile.json"]\nplot = "na:na"\nsmooth = 2.5\n', "whole number"),
    ('profiles = ["../a/a.profile.json"]\nplot = "na:na"\nsmooth = true\n', "whole number"),
    ('profiles = ["../a/a.profile.json"]\nsmooth = 3\n', "there is no plot"),
    ('profiles = ["../a/a.profile.json"]\nlabels = ["a", "b"]\n', "one for each of the 1"),
    ('profiles = ["../a/a.profile.json"]\nlabels = [3]\n', "list of names in quotes"),
    ('profiles = ["../a/a.profile.json"]\nlabels = "a"\n', "list of names in quotes"),
    ('profiles = ["../a/a.profile.json"]\nlabels = [""]\n', "each label must be some text"),
    ('profiles = ["../a/a.profile.json"]\nunits = "mm"\n', 'units must be "sensor"'),
    ('profiles = ["../a/a.profile.json"]\nunits = 1\n', 'units must be "sensor"'),
    ('profiles = [\n', "chart.cfg"),
])
def test_a_wrong_chart_cfg_is_refused_with_a_message(lenses, text, message):
    _, folder = lenses
    (folder / chartcfg.FILE).write_text(text, encoding="utf-8")
    with pytest.raises(ChartConfigError, match=message):
        chartcfg.load(folder)


def test_labels_name_the_profiles_in_the_chart_instead_of_their_own(lenses, monkeypatch):
    """chart.cfg's labels, one per profile in order, replace the names the profiles were measured
    with, wherever the chart names them; without labels the profiles keep their own."""
    from lenstuner import chart

    paths, folder = lenses
    shown = []
    monkeypatch.setattr(chart, "draw", lambda profiles, *a, **k: (
        shown.append([chart.legend_text(p) for p in profiles]) or [folder / "compare.pdf"]))
    chartcfg.write(paths, folder / "compare")
    assert main(["-chart", str(folder)]) == 0
    assert "compressed" not in shown[-1][0]                    # their own names
    text = (folder / chartcfg.FILE).read_text(encoding="utf-8")
    assert "# labels = " in text                               # the cfg says how
    (folder / chartcfg.FILE).write_text(text + 'labels = ["compressed", "uncompressed"]\n',
                                        encoding="utf-8")
    assert chartcfg.load(folder).labels == ["compressed", "uncompressed"]
    assert main(["-chart", str(folder)]) == 0
    assert shown[-1] == ["compressed", "uncompressed"]


def test_no_chart_cfg_says_where_it_comes_from(lenses):
    _, folder = lenses
    with pytest.raises(ChartConfigError, match="no chart.cfg here"):
        chartcfg.load(folder)


def test_a_chart_from_the_command_line_writes_its_cfg_and_the_cfg_makes_it_again(lenses, capsys):
    paths, folder = lenses
    assert main(["-chart", f"-output={folder / 'compare'}", "-title=Hello", *map(str, paths)]) == 0
    out = capsys.readouterr().out
    assert "compare.pdf" in out and "chart.cfg" in out
    assert chartcfg.load(folder).title == "Hello"
    (folder / "compare.pdf").unlink()
    for f in (folder / "charts").iterdir():
        f.unlink()
    assert main(["-chart", str(folder)]) == 0                  # from the folder alone
    assert (folder / "compare.pdf").is_file()
    assert (folder / "charts" / "compare.lateral_ca.png").is_file()
    assert "chart.cfg" not in capsys.readouterr().out          # a chart made again leaves it be


def test_lenstuner_chart_in_the_folder_uses_its_chart_cfg(lenses, monkeypatch):
    paths, folder = lenses
    chartcfg.write(paths, folder / "compare", "From the folder")
    monkeypatch.chdir(folder)
    assert main(["-chart"]) == 0
    assert (folder / "compare.pdf").is_file()


def test_the_chart_is_made_again_from_the_profiles_as_they_are_now(lenses):
    paths, folder = lenses
    chartcfg.write(paths, folder / "compare")
    pf.save(_profile("a", label="Renamed lens"), paths[0])
    assert main(["-chart", str(folder)]) == 0
    from pypdf import PdfReader
    text = "".join(p.extract_text() for p in PdfReader(folder / "compare.pdf").pages)
    assert "Renamed lens" in text


def test_a_command_line_chart_replaces_the_cfg(lenses):
    paths, folder = lenses
    for title in ("First", "Second"):
        assert main(["-chart", f"-output={folder / 'compare'}", f"-title={title}",
                     *map(str, paths)]) == 0
    assert chartcfg.load(folder).title == "Second"


def test_a_folder_and_options_together_are_refused(lenses):
    paths, folder = lenses
    chartcfg.write(paths, folder / "compare")
    with pytest.raises(UsageError, match="takes no options"):
        parse(["-chart", "-title=x", str(folder)])
    assert parse(["-chart", str(folder)]).inputs == [str(folder)]
    assert parse(["-chart"]).inputs == []


def test_a_missing_chart_cfg_is_a_message_not_a_traceback(lenses, capsys):
    _, folder = lenses
    assert main(["-chart", str(folder)]) == 1
    assert "no chart.cfg here" in capsys.readouterr().err
