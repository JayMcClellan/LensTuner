import pytest

from lenstuner.cli import UsageError, main, parse


@pytest.fixture
def files(tmp_path):
    out = {}
    for n in ("stack.tif", "a.profile.json", "b.profile.json"):
        (tmp_path / n).write_bytes(b"x")
        out[n] = str(tmp_path / n)
    return out


def test_good_commands(files):
    prof = f"-profile={files['a.profile.json']}"
    assert parse(["-correct", prof, files["stack.tif"]]).mode is None
    c = parse(["-correct=ca", f"-profile={files['a.profile.json']}", "-strength=0",
               files["stack.tif"]])
    assert (c.mode, c.options["strength"]) == ("ca", 0.0)
    c = parse(["-correct", prof, "-iterations=3", files["stack.tif"]])
    assert c.options["iterations"] == 3
    assert parse(["-correct=light", prof, files["stack.tif"]]).mode == "light"
    assert len(parse(["-chart", files["a.profile.json"], files["b.profile.json"]]).inputs) == 2


@pytest.mark.parametrize("args,message", [
    ([], "choose an action"),
    (["-correct", "-chart"], "only one action"),
    (["-bogus"], "choose an action"),
    (["-target"], "choose an action"),
    (["-chart", "-bogus=1", "P"], "-bogus is not an option of -chart"),
    (["-chart", "-output", "P"], "-output needs a value"),
    (["-chart", "-output=", "P"], "can't understand"),
    (["-chart", "-output=a", "-output=b", "P"], "given twice"),
    (["-chart", "-=", "P"], "can't understand"),
    (["-chart=3", "P"], "doesn't take a value"),
    (["-measure", "S"], "choose an action"),
    (["-correct=sharp"], "must be light, ca or blur"),
    (["-correct", "S"], "needs -profile=value"),
    (["-correct", "-profile=P", "-strength=ten", "S"], "must be a number"),
    (["-correct", "-profile=P", "-strength=nan", "S"], "finite number"),
    (["-correct", "-profile=P", "-sensor=0", "S"], "more than 0"),
    (["-correct", "-profile=P", "S", "T"], "needs an image to correct"),
    (["-correct", "-profile=P", "-strength=-1", "S"], "at least 0"),
    (["-correct", "-profile=P", "-iterations=2.5", "S"], "must be a whole number"),
    (["-correct", "-profile=P", "-iterations=0", "S"], "at least 1"),
    (["-correct", "-profile=P", "-tv=0.002", "S"], "-tv is not an option of -correct"),
    (["-chart"], "needs one or more"),
    (["-chart", "-mag=3", "P"], "is not an option of -chart"),
])
def test_bad_commands(files, args, message):
    args = [files.get("stack.tif") if a == "S" else files.get("a.profile.json") if a == "P"
            else a.replace("-profile=P", f"-profile={files['a.profile.json']}") for a in args]
    with pytest.raises(UsageError, match=message):
        parse(args)


def test_missing_files(files, tmp_path):
    with pytest.raises(UsageError, match="file not found"):
        parse(["-chart", str(tmp_path / "gone.profile.json")])
    with pytest.raises(UsageError, match="file not found"):
        parse(["-correct", "-profile=" + str(tmp_path / "gone.json"), files["stack.tif"]])


def test_main_reports_errors(capsys):
    assert main(["-correct"]) == 2
    err = capsys.readouterr().err
    assert "lenstuner: -correct needs -profile=value" in err and "usage:" in err
    assert main(["-h"]) == 0 and "lenstuner [folder]" in capsys.readouterr().out


def test_correct_works_on_an_image_of_another_size(tmp_path, capsys):
    import numpy as np

    from lenstuner import io
    from lenstuner import profile as pf

    prof = pf.Profile("p", 800, 600, pf.Optics(10, 35.64, 35.64e3 / 800, 0.28),
                      {"R": pf.CaModel(-0.8, 0.0, 0.0, 0.0), "B": pf.CaModel(0.8, 0.0, 0.0, 0.0)},
                      pf.BlurField((2.0, 0.0, 0.0), (2.0, 0.0, 0.0), 0.95, (0.0, 0.0), 0.3),
                      pf.BlurField((2.0, 0.0, 0.0), (2.0, 0.0, 0.0), 0.95, (0.0, 0.0), 0.3), [])
    pf.save(prof, tmp_path / "p.profile.json")
    rng = np.random.default_rng(0)
    planes = [rng.uniform(0.2, 0.8, (150, 200)).astype(np.float32) for _ in range(3)]
    io.write_rgb(tmp_path / "small.tif", planes, "uint16")
    rc = main(["-correct=ca", f"-profile={tmp_path / 'p.profile.json'}",
               str(tmp_path / "small.tif")])
    out = capsys.readouterr().out
    assert rc == 0 and (tmp_path / "small.ca.tif").is_file()
    assert "measured on a 800 x 600 px image; working it out for this 200 x 150 px image" in out
    assert parse(["-correct", f"-profile={tmp_path / 'p.profile.json'}", "-sensor=17.8",
                  str(tmp_path / "small.tif")]).options["sensor"] == 17.8


def test_without_measured_blur_the_sharpening_assumes_diffraction(tmp_path, capsys):
    """A profile whose blur couldn't be measured sharpens with diffraction alone at its NA."""
    import numpy as np

    from lenstuner import io
    from lenstuner import profile as pf

    prof = pf.Profile("p", 200, 150, pf.Optics(10, 35.64, 35.64e3 / 200, 0.28),
                      {"R": pf.CaModel(), "B": pf.CaModel()}, None, None, [])
    pf.save(prof, tmp_path / "p.profile.json")
    assert "blur" not in pf.load(tmp_path / "p.profile.json").to_dict()
    rng = np.random.default_rng(0)
    planes = [rng.uniform(0.2, 0.8, (150, 200)).astype(np.float32) for _ in range(3)]
    io.write_rgb(tmp_path / "s.tif", planes, "uint16")
    assert main(["-correct=blur", "-iterations=1", f"-profile={tmp_path / 'p.profile.json'}",
                 str(tmp_path / "s.tif")]) == 0
    assert "no blur measured; sharpening assumes diffraction only, at its NA 0.28" in (
        capsys.readouterr().out)
    assert (tmp_path / "s.blur.tif").is_file()


def test_correct_evens_out_the_light_falloff(tmp_path, capsys):
    import numpy as np

    from lenstuner import io
    from lenstuner import profile as pf

    w, h = 200, 150
    blur = pf.BlurField((2.0, 0.0, 0.0), (2.0, 0.0, 0.0), 0.95, (0.0, 0.0), 0.3)
    prof = pf.Profile("p", w, h, pf.Optics(10, 35.64, 35.64e3 / w, 0.28),
                      {"R": pf.CaModel(), "B": pf.CaModel()}, blur, blur, [])
    half_mm = prof.half_diagonal_px * prof.optics.pixel_um / 1000
    r = np.linspace(0.05, 1.0, 12) * half_mm
    old = {"radius_mm": list(r), "relative": list(1 - 0.5 * (r / half_mm) ** 2)}
    prof.brightness = old                     # as an older profile read it off the target
    pf.save(prof, tmp_path / "old.profile.json")
    prof.brightness = {**old, "from": "flat field"}
    pf.save(prof, tmp_path / "p.profile.json")
    yy, xx = np.mgrid[0:h, 0:w]
    rho = np.hypot(xx - (w - 1) / 2, yy - (h - 1) / 2) / np.hypot((w - 1) / 2, (h - 1) / 2)
    flat = (0.6 * (1 - 0.5 * rho**2)).astype(np.float32)
    io.write_rgb(tmp_path / "dim.exr", [flat, flat, flat], "exr")
    assert main(["-correct=light", f"-profile={tmp_path / 'p.profile.json'}",
                 str(tmp_path / "dim.exr")]) == 0
    out, _ = io.read_rgb(tmp_path / "dim.light.exr")
    inner = rho < 0.95
    assert np.abs(out[1][inner] - 0.6).max() < 0.01                  # even across the frame
    # only a flat field's measurement is used
    (tmp_path / "dim.light.exr").unlink()           # a result is never overwritten
    assert main(["-correct=light", f"-profile={tmp_path / 'old.profile.json'}",
                 str(tmp_path / "dim.exr")]) != 0
    assert "measured from a flat field" in "".join(capsys.readouterr())
    # -correct alone does all three, the light first
    assert main(["-correct", f"-profile={tmp_path / 'p.profile.json'}", "-iterations=1",
                 str(tmp_path / "dim.exr")]) == 0
    text = capsys.readouterr().out
    assert text.index("light falloff") < text.index("color fringes") < text.index("sharpening")


def test_correct_works_in_linear_light_on_a_camera_jpeg(tmp_path):
    import numpy as np
    from PIL import Image

    from lenstuner import encoding, io
    from lenstuner import profile as pf

    w, h = 200, 150
    blur = pf.BlurField((2.0, 0.0, 0.0), (2.0, 0.0, 0.0), 0.95, (0.0, 0.0), 0.3)
    prof = pf.Profile("p", w, h, pf.Optics(10, 35.64, 35.64e3 / w, 0.28),
                      {"R": pf.CaModel(), "B": pf.CaModel()}, blur, blur, [])
    half_mm = prof.half_diagonal_px * prof.optics.pixel_um / 1000
    r = np.linspace(0.05, 1.0, 12) * half_mm
    prof.brightness = {"radius_mm": list(r), "relative": list(1 - 0.5 * (r / half_mm) ** 2),
                       "from": "flat field"}
    pf.save(prof, tmp_path / "p.profile.json")
    yy, xx = np.mgrid[0:h, 0:w]
    rho = np.hypot(xx - (w - 1) / 2, yy - (h - 1) / 2) / np.hypot((w - 1) / 2, (h - 1) / 2)
    light = 0.6 * (1 - 0.5 * rho**2)                     # linear light, falling off
    codes = encoding.Encoding("sRGB", "", (encoding.srgb,) * 3).encode([light] * 3, 256)
    Image.fromarray(np.stack(codes, -1)).save(tmp_path / "dim.jpg", quality=100, subsampling=0)
    assert main(["-correct=light", f"-profile={tmp_path / 'p.profile.json'}",
                 str(tmp_path / "dim.jpg")]) == 0
    out = tmp_path / "dim.light.tif"                    # a JPEG comes back as a 16-bit TIFF
    assert encoding.of(out).name == "sRGB curve"        # through the same curve, tagged
    planes, kind = io.read_rgb(out)
    assert kind == "uint16"
    # even in linear light, to 8-bit coding raised by the gain (up to 2x at the edge); the
    # gain applied to the stored values instead would be 0.4 out there
    err = np.abs(planes[1][rho < 0.95] - 0.6)
    assert np.median(err) < 0.005 and err.max() < 0.03


def _folder_of_images(tmp_path, names=("a.tif", "b.tif")):
    import numpy as np

    from lenstuner import io
    from lenstuner import profile as pf

    prof = pf.Profile("p", 800, 600, pf.Optics(10, 35.64, 35.64e3 / 800, 0.28),
                      {"R": pf.CaModel(-0.8, 0.0, 0.0, 0.0), "B": pf.CaModel(0.8, 0.0, 0.0, 0.0)},
                      pf.BlurField((2.0, 0.0, 0.0), (2.0, 0.0, 0.0), 0.95, (0.0, 0.0), 0.3),
                      pf.BlurField((2.0, 0.0, 0.0), (2.0, 0.0, 0.0), 0.95, (0.0, 0.0), 0.3), [])
    pf.save(prof, tmp_path / "p.profile.json")
    rng = np.random.default_rng(0)
    (tmp_path / "in").mkdir()
    for n in names:
        planes = [rng.uniform(0.2, 0.8, (60, 80)).astype(np.float32) for _ in range(3)]
        io.write_rgb(tmp_path / "in" / n, planes, "uint16")
    (tmp_path / "in" / "notes.txt").write_text("not an image")
    return f"-profile={tmp_path / 'p.profile.json'}"


def test_correct_a_folder_into_another_folder(tmp_path, capsys):
    prof = _folder_of_images(tmp_path)
    rc = main(["-correct=ca", prof, f"-output={tmp_path / 'out'}", str(tmp_path / "in")])
    out = capsys.readouterr().out
    assert rc == 0 and "[2/2] b.tif" in out
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["a.tif", "b.tif"]
    # the results are not overwritten by a second run, and nothing is started
    rc = main(["-correct=ca", prof, f"-output={tmp_path / 'out'}", str(tmp_path / "in")])
    assert rc == 2 and "2 of the corrected files already exist" in capsys.readouterr().err


def test_a_folder_stops_before_any_work_when_one_result_exists(tmp_path, capsys):
    prof = _folder_of_images(tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "b.tif").write_bytes(b"mine")
    rc = main(["-correct=ca", prof, f"-output={tmp_path / 'out'}", str(tmp_path / "in")])
    assert rc == 2 and "1 of the corrected files already exist" in capsys.readouterr().err
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["b.tif"]
    assert (tmp_path / "out" / "b.tif").read_bytes() == b"mine"


@pytest.mark.parametrize("extra, message", [
    ([], "needs -output=folder"),
    (["-output=IN"], "another folder than the images' own"),
])
def test_a_folder_needs_a_different_output_folder(tmp_path, capsys, extra, message):
    prof = _folder_of_images(tmp_path)
    args = [a.replace("IN", str(tmp_path / "in")) for a in extra]
    assert main(["-correct=ca", prof, *args, str(tmp_path / "in")]) == 2
    assert message in capsys.readouterr().err


def test_a_folder_without_images_is_an_error(tmp_path, capsys):
    prof = _folder_of_images(tmp_path, names=())
    assert main(["-correct=ca", prof, f"-output={tmp_path / 'out'}", str(tmp_path / "in")]) == 2
    assert "no images in it to correct" in capsys.readouterr().err


def test_a_bad_image_in_a_folder_is_reported_and_the_rest_done(tmp_path, capsys):
    prof = _folder_of_images(tmp_path)
    (tmp_path / "in" / "broken.tif").write_bytes(b"not a tiff")
    rc = main(["-correct=ca", prof, f"-output={tmp_path / 'out'}", str(tmp_path / "in")])
    err = capsys.readouterr().err
    assert rc == 1 and "1 of 3 images could not be corrected" in err
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["a.tif", "b.tif"]


def test_a_single_image_never_overwrites_a_file(tmp_path, capsys):
    prof = _folder_of_images(tmp_path)
    image = str(tmp_path / "in" / "a.tif")
    assert main(["-correct=ca", prof, image]) == 0
    assert main(["-correct=ca", prof, image]) == 2          # image.ca.tif exists now
    assert "a.ca.tif already exists" in capsys.readouterr().err
    (tmp_path / "mine.tif").write_bytes(b"mine")
    assert main(["-correct=ca", prof, f"-output={tmp_path / 'mine.tif'}", image]) == 2
    assert (tmp_path / "mine.tif").read_bytes() == b"mine"
