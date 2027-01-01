"""lenstuner.cfg: the measurement's settings, read and checked, and the template written when
there are none."""

import tomllib

import pytest

from lenstuner import settings
from lenstuner.cli import main
from lenstuner.settings import SettingsError

GOOD = """
name = "Mitutoyo 10x/0.28 + TTL200"
pixel_pitch_um = 4.35
step_um = 1.75
magnification = 10
na = 0.28
"""


@pytest.fixture
def folder(tmp_path):
    """A measurement folder with three focus series (frames not needed to read the settings)."""
    for k in (1, 2, 10):
        (tmp_path / f"target{k}").mkdir(parents=True)
    return tmp_path


def write(folder, text, where=""):
    (folder / where / settings.FILE).write_text(text, encoding="utf-8")


def test_good_settings_are_read(folder):
    write(folder, GOOD)
    s = settings.load(folder)
    assert (s.name, s.pixel_um, s.magnification, s.na) == ("Mitutoyo 10x/0.28 + TTL200", 4.35,
                                                           10.0, 0.28)
    assert s.wavelength_um == pytest.approx(0.55)                # 550 nm unless given
    assert [p.name for p in s.inputs] == ["target1", "target2", "target10"]
    assert s.step_um == 1.75
    assert s.given["pixel_pitch_um"] == 4.35


def test_the_aperture_can_be_an_f_number(folder):
    write(folder, GOOD.replace("na = 0.28", "working_f_number = 20"))
    assert settings.load(folder).na == pytest.approx(10 / 40)
    write(folder, GOOD.replace("na = 0.28", "f_number = 4").replace("magnification = 10",
                                                                      "magnification = 1"))
    assert settings.load(folder).na == pytest.approx(1 / (2 * 4 * 2))     # 1:1, N_w = 8


def test_an_f_number_without_a_magnification_waits_for_the_checkerboard(folder):
    """An f-number needs the magnification for its NA: without one given, the NA is worked out
    at the one the checkerboard measures (a lens focused far off, whose magnification nobody
    knows)."""
    write(folder, GOOD.replace("magnification = 10\nna = 0.28",
                               "grid_square_mm = 50\nf_number = 5.6"))
    s = settings.load(folder)
    assert s.na is None and s.aperture == ("f_number", 5.6)
    assert s.nominal_na(0.02) == pytest.approx(0.02 / (2 * 5.6 * 1.02))
    write(folder, GOOD.replace("magnification = 10\nna = 0.28",
                               "grid_square_mm = 1\nworking_f_number = 20"))
    assert settings.load(folder).nominal_na(10) == pytest.approx(10 / 40)
    with pytest.raises(SettingsError, match="makes the NA"):
        settings.load(folder).nominal_na(100)                     # 100 / 40: no such NA
    write(folder, GOOD)                                           # an NA given is just that
    assert settings.load(folder).nominal_na == 0.28


def test_a_negative_step_runs_the_focus_back_toward_the_camera(folder):
    write(folder, GOOD.replace("step_um = 1.75", "step_um = -1.75"))
    assert settings.load(folder).step_um == -1.75


def test_a_grid_and_a_nominal_magnification_go_together(folder):
    write(folder, GOOD.replace("magnification = 10", "magnification = 10\ngrid_square_mm = 1"))
    s = settings.load(folder)
    assert (s.magnification, s.grid_square_mm) == (10.0, 1.0)
    write(folder, GOOD)
    assert settings.load(folder).grid_square_mm is None
    write(folder, GOOD.replace("magnification = 10", "grid_square_mm = 1"))     # measured only
    s = settings.load(folder)
    assert (s.magnification, s.grid_square_mm, s.na) == (None, 1.0, 0.28)


def test_the_aperture_is_optional_with_focus_series(folder):
    """Focus series measure the working NA; the aperture given only labels the lens."""
    write(folder, GOOD.replace("na = 0.28\n", ""))
    assert settings.load(folder).na is None


def test_single_images_alone_need_the_aperture(folder):
    """With only single images nothing measures the NA: the one given is the working NA."""
    for k in (1, 2, 10):
        (folder / f"target{k}" / "board.tif").write_bytes(b"x")
    write(folder, GOOD.replace("na = 0.28\n", ""))
    with pytest.raises(SettingsError, match="aperture is missing"):
        settings.load(folder)
    write(folder, GOOD)
    assert settings.load(folder).na == 0.28


def test_single_images_need_no_focus_step(folder):
    """A frames folder holding one image is a single image; when every one is, there is no focus
    step to give. Images beside lenstuner.cfg (a corrected stack, say) are not measured."""
    for k in (1, 2, 10):
        (folder / f"target{k}" / "board.tif").write_bytes(b"x")
    (folder / "stack.corrected.tif").write_bytes(b"x")
    (folder / "stack.tif").write_bytes(b"x")
    write(folder, GOOD.replace("step_um = 1.75\n", ""))
    s = settings.load(folder)
    assert [p.name for p in s.inputs] == ["target1", "target2", "target10"]
    assert s.step_um is None
    (folder / "target2" / "board2.tif").write_bytes(b"x")     # now a series
    s = settings.load(folder)                                  # a series: the step may be left out
    assert s.step_um is None
    write(folder, GOOD.replace("step_um = 1.75\n", "").replace("na = 0.28", "grid_square_mm = 1"))
    with pytest.raises(SettingsError, match="the aperture is missing"):
        settings.load(folder)                                  # then the NA can't be measured


def test_settings_beside_a_series_are_not_read(folder):
    """The settings are the folder's alone: a lenstuner.cfg beside a series' frames, even a
    wrong one, changes nothing."""
    write(folder, GOOD)
    write(folder, "step_um = 2.5\nmagnification = oops\n", "target2")
    assert settings.load(folder).step_um == 1.75


@pytest.mark.parametrize("change,message", [
    (("pixel_pitch_um = 4.35\n", ""), "pixel_pitch_um is missing"),
    (("magnification = 10\n", ""), "the scale: give magnification or grid_square_mm"),
    (("na = 0.28", "na = 0.28\nf_number = 4"), "give one of .*not na and f_number"),
    (("na = 0.28", "na = 2"), "na must be more than 0 and at most 1.5"),
    (("step_um = 1.75", "step_um = 0"), "step_um must be more than 0"),
    (("step_um = 1.75", "step_um = -2e6"), r"step_um must be .* in size \(\+ or -\)"),
    (("step_um = 1.75", 'step_um = "1.75"'), "step_um must be a number"),
    (("step_um = 1.75", "step_um = true"), "step_um must be a number"),
    (("step_um = 1.75", "step_um = nan"), "finite number"),
    (("step_um = 1.75", "step_um = 1.75\nwavelength_nm = 50"), "at least 100"),
    (("step_um = 1.75", "stepsize = 1.75"), "stepsize isn't a LensTuner setting"),
    (("na = 0.28", 'na = 0.28\ninputs = ["target1/frames"]'), "inputs isn't a LensTuner setting"),
    (("na = 0.28", "[aperture]\nna = 0.28"), r"\[aperture\] isn't a LensTuner section"),
    (('name = "Mitutoyo 10x/0.28 + TTL200"', "name = 10"), "name must be some text"),
    (("na = 0.28", "na = "), "lenstuner.cfg"),                   # not TOML at all
    (("na = 0.28", "working_f_number = 0.001"), "makes the NA"),
])
def test_bad_settings_say_what_is_wrong(folder, change, message):
    write(folder, GOOD.replace(*change))
    with pytest.raises(SettingsError, match=message):
        settings.load(folder)


def test_no_settings_writes_the_template(folder, capsys, monkeypatch):
    monkeypatch.chdir(folder)
    assert main([]) == 1
    out = capsys.readouterr().out
    assert "wrote one" in out and "REQUIRED" in out
    text = (folder / settings.FILE).read_text(encoding="utf-8")
    assert tomllib.loads(text) == {}                             # all of it comments, until filled
    assert "Found 3 focus series here: target1, target2, target10" in text
    for key in ("pixel_pitch_um", "step_um", "wavelength_nm", "magnification", "grid_square_mm",
                "na", "f_number", "working_f_number", "name"):
        assert f"# {key} = " in text
    assert "sidecar" not in text.lower() and "inputs" not in text
    # run again before filling it in: it says what's missing
    assert main([]) == 1
    assert "pixel_pitch_um is missing" in capsys.readouterr().err


def test_template_values_filled_in_are_good_settings(folder):
    lines = []
    for line in settings.template(folder).splitlines():
        for key in ("name", "pixel_pitch_um", "step_um", "magnification", "na"):
            if line.startswith(f"# {key} = "):
                line = line[2:]
        lines.append(line)
    write(folder, "\n".join(lines))
    s = settings.load(folder)
    assert (s.pixel_um, s.step_um, s.magnification, s.na) == (4.35, 1.75, 10.0, 0.28)


def test_nothing_to_measure_writes_nothing(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main([]) == 1
    assert "nothing to measure" in capsys.readouterr().err
    assert not (tmp_path / settings.FILE).exists()
    assert main([str(tmp_path / "gone")]) == 1
    assert "folder not found" in capsys.readouterr().err


def test_a_settings_file_can_be_named(folder, capsys):
    write(folder, GOOD.replace("pixel_pitch_um = 4.35\n", ""))
    assert main([str(folder / settings.FILE)]) == 1
    assert "pixel_pitch_um is missing" in capsys.readouterr().err
    (folder / "lenstuner.toml").write_bytes(b"x")         # the old name: not the settings
    assert main([str(folder / "lenstuner.toml")]) == 1
    assert "called lenstuner.cfg, not lenstuner.toml" in capsys.readouterr().err


def test_settings_under_the_old_name_are_ignored(folder, capsys):
    """A lenstuner.toml (the name before lenstuner.cfg) isn't read: the folder gets a template."""
    (folder / "lenstuner.toml").write_text(GOOD, encoding="utf-8")
    assert main([str(folder)]) == 1
    assert "wrote one" in capsys.readouterr().out and (folder / settings.FILE).is_file()


def test_a_light_folder_is_the_flat_field_not_a_series(folder):
    write(folder, GOOD)
    (folder / "light").mkdir()
    (folder / "light" / "clip.braw").write_bytes(b"x")       # not decoded yet: no flat field
    s = settings.load(folder)
    assert s.light == [] and len(s.inputs) == 3
    (folder / "light" / "frames").mkdir()
    (folder / "light" / "frames" / "000000.exr").write_bytes(b"x")
    s = settings.load(folder)
    assert [p.name for p in s.inputs] == ["target1", "target2", "target10"]
    assert [p.name for p in s.light] == ["000000.exr"]


def test_series_are_the_target_folders_or_their_frames_folders_as_laid_out_before(folder):
    """target1, target2, ... hold their frames; a set laid out before, with them in a frames
    folder (target1/frames), is read too, its strips kept where they were. Other folders, such
    as charts or light, are never a series."""
    from lenstuner import strips

    (folder / "target1" / "frames").mkdir()
    (folder / "target1" / "frames" / "000.tif").write_bytes(b"x")
    (folder / "target2" / "000.tif").write_bytes(b"x")
    (folder / "charts").mkdir()
    (folder / "charts" / "lens.blur.png").write_bytes(b"x")
    found = settings.find_series(folder)
    assert found == [folder / "target1" / "frames", folder / "target2", folder / "target10"]
    assert [strips.folder_for(p) for p in found[:2]] == [folder / "target1" / "strips",
                                                         folder / "target2" / "strips"]
    assert settings.find_series(folder / "missing") == []


def test_params_are_numbers_with_names_and_optional_labels(folder):
    write(folder, GOOD + '[params]\ninfinity_mm = 75\n'
          'tube_offset = { value = 12, label = "Tube offset, mm" }\n')
    s = settings.load(folder)
    assert s.given["params"] == {"infinity_mm": {"value": 75.0},
                                 "tube_offset": {"value": 12.0, "label": "Tube offset, mm"}}


@pytest.mark.parametrize("params,message", [
    ("1bad = 1", "must be letters, digits and underscores"),
    ("na = 1", "is already a setting's name"),
    ("x = true", "must be a number"),
    ('x = "75"', "must be a number"),
    ("x = nan", "must be a number"),
    ("x = { label = \"a\" }", "it needs value"),
    ("x = { value = 1, unit = \"mm\" }", "not unit"),
    ("x = { value = 1, label = 5 }", "label must be one line"),
])
def test_params_are_checked(folder, params, message):
    write(folder, GOOD + f"[params]\n{params}\n")
    with pytest.raises(SettingsError, match=message):
        settings.load(folder)


STACK = """# Stack settings, written 2027-01-01 17:18:22
name = "Mitutoyo 20x/0.42, +40 mm"
magnification = 20
na = 0.42
pixel_pitch_um = 4.51
axis = "Z"
start = -0.015
end = 0.015
step_um = 0.9375
frames = 33

grid_square_mm = 0.2
[params]
infinity_mm = 0.0
tube = { value = 40, label = "Tube offset, mm" }
"""


def stacks(folder, change=None, where="target2"):
    """A stack.cfg in each series' folder, the one in `where` changed by `change`."""
    for p in settings.find_series(folder):
        text = STACK.replace(*change) if change and p.name == where else STACK
        (p / settings.STACK_FILE).write_text(text, encoding="utf-8")


def test_stack_files_that_agree_make_the_settings(folder):
    """Without a lenstuner.cfg, the stack.cfg in each series' folder makes it: their settings
    and params, the rest (the capture's own notes) left out and named."""
    stacks(folder)
    path = settings.write_from_stacks(folder)
    text = path.read_text(encoding="utf-8")
    assert "made from the stack.cfg in target1, target2, target10" in text
    assert "Left out, as they aren't LensTuner settings: axis, start, end, frames" in text
    assert tomllib.loads(text) == {
        "name": "Mitutoyo 20x/0.42, +40 mm", "magnification": 20, "na": 0.42,
        "pixel_pitch_um": 4.51, "step_um": 0.9375, "grid_square_mm": 0.2,
        "params": {"infinity_mm": 0.0, "tube": {"value": 40, "label": "Tube offset, mm"}}}
    s = settings.load(folder)
    assert (s.name, s.pixel_um, s.step_um, s.magnification, s.grid_square_mm, s.na) == (
        "Mitutoyo 20x/0.42, +40 mm", 4.51, 0.9375, 20.0, 0.2, 0.42)


@pytest.mark.parametrize("change,message", [
    (("magnification = 20", "magnification = 24"),
     r"differ in magnification \(target1: 20; target2: 24; target10: 20\)"),
    (("step_um = 0.9375", "step_um = 0.625"), "differ in step_um"),
    (("grid_square_mm = 0.2\n", ""), r"differ in grid_square_mm \(target1: 0.2; target2: none"),
    (("infinity_mm = 0.0", "infinity_mm = 10.0"), "differ in params"),
])
def test_stack_files_that_differ_stop_with_what_differs(folder, change, message):
    stacks(folder, change)
    with pytest.raises(SettingsError, match=message):
        settings.write_from_stacks(folder)
    assert not (folder / settings.FILE).exists()


def test_the_capture_notes_may_differ(folder):
    stacks(folder, ("frames = 33", "frames = 31"))
    assert settings.write_from_stacks(folder) is not None


def test_every_series_needs_its_stack_file(folder):
    stacks(folder)
    (folder / "target10" / settings.STACK_FILE).unlink()
    with pytest.raises(SettingsError, match=r"only some focus series have a stack.cfg "
                                            r"\(target10 doesn't\)"):
        settings.write_from_stacks(folder)
    assert settings.from_stacks(folder / "target1") is None       # no series there: none


def test_a_stack_file_beside_old_frames_folders_counts(folder):
    (folder / "target1" / "frames").mkdir()
    (folder / "target1" / "frames" / "000.tif").write_bytes(b"x")
    stacks(folder)
    for p in ("target1", "target2", "target10"):
        (folder / p / "frames" / settings.STACK_FILE).unlink(missing_ok=True)
        (folder / p / settings.STACK_FILE).write_text(STACK, encoding="utf-8")
    assert settings.write_from_stacks(folder) is not None


def test_stack_files_are_used_and_the_measurement_goes_on(folder, capsys, monkeypatch):
    """lenstuner with stack.cfg files and no lenstuner.cfg writes it and measures: here the
    series have no frames, so measuring is what fails."""
    stacks(folder)
    monkeypatch.chdir(folder)
    assert main([]) == 1
    out = capsys.readouterr()
    assert "made one from the focus series' stack.cfg files" in out.out
    assert "REQUIRED" not in out.out and out.err
    assert settings.load(folder).step_um == 0.9375
