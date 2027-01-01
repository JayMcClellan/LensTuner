# LensTuner

> **BETA:** LensTuner is still in beta and has had limited testing. Please report problems as [issues on GitHub](https://github.com/JayMcClellan/LensTuner/issues).

LensTuner measures the performance of imaging systems using images of a test target. 
It generates PDF reports with charts, and can also compensate images for blur, lateral CA, and brightness falloff.
It is useful for comparing lenses and to see the effects of adjustments.

![Blur comparison](docs/images/2X_TTL200_vs_DCR150.blur.jpg)

## What it measures

- **Blur**: the smallest detail the system can resolve, across the image
- **Numerical Aperture**: based on how fast the blur changes with focal distance
- **Magnification**: measured from a checkerboard target of known size
- **Distortion**: barrel or pincushion, from a checkerboard of known size
- **Chromatic Aberration (CA)**: color shifts across the image (lateral) and along the optical axis
  (axial)
- **Relative Illumination**: brightness distribution across the image
- **Astigmatism**: differences in focal distance depending on edge direction
- **Field Curvature**: differences in focal distance across the image
- **Centering**: how well the optical system is centered

![Centering image](docs/images/centering.png)

## Quick start
See [How to use LensTuner](docs/how-to.md) if you want more detailed documentation.

**You need:** a focus rail or stage that moves the camera or target in fixed-size steps (or a
focus ring, with some results left out),
and a flat target with sharp edges in many directions. A chrome-on-glass checkerboard target
works well at high magnification; a laser-printed pattern can work at lower magnification.
Sharp text printed on plastic, while not ideal, can also work:

![Text target](docs/images/text1.jpg)

**1. Install.** LensTuner is installed with [uv](https://docs.astral.sh/uv/), which also provides
the Python it needs (3.11 or newer). If you don't have uv yet, install it first. On Windows, paste
this into PowerShell:

```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

(On Linux and macOS: `curl -LsSf https://astral.sh/uv/install.sh | sh`.) Then **close that window
and open a new one**, so that the new `uv` command is found. Then install LensTuner, which takes a
minute or two because it downloads its image-processing libraries:

```
uv tool install git+https://github.com/JayMcClellan/LensTuner
```

This adds a `lenstuner` command that works from any folder. (If uv is still not recognized in a
new window, restart Windows. `pipx install git+https://github.com/JayMcClellan/LensTuner` also
works, if you already use pipx.) To update to a newer version, add `--reinstall` to the command.
LensTuner is tested on Windows and Linux. macOS should work but is untested, and camera raw files
aren't read on Intel Macs (export TIFFs instead).

**2. Take images of the target.** Ideally, capture a series of images
while stepping about a quarter of the depth of field (DOF) per frame (finer for a very sharp lens
or a small aperture). Cover the entire focus range of the target, corners included (level the target to the
sensor so they come into focus together), plus about 2 more depths of field each way. Where the focus steps are unknown or uneven, such as turning a lens's focus ring,
leave the step out of the settings below (see the how-to). For more info about DOF, see:
https://zerenesystems.com/cms/stacker/docs/tables/macromicrodof.

![Checkerboard target image](docs/images/grid1.jpg)

A single well-focused image can be used when a focus series is not practical, but fewer results will be measured. 
To provide many edges when using a sparse target, or a small one that doesn't fill the frame,
capture multiple series (views) of the target, moving and turning it a little between them so the
series put edges over most of the frame. There is no need to align the target at any particular
angle or to avoid any angles. A rule of thumb for how many series to capture based on the number
of checkers or other features visible:

| Features across the frame | Series |
|---|---|
| 8 or more | 1-2 |
| 4–7 | 5 |
| 2–3 | 7 |
| fewer than 2 | 10 |

Save each image with no sharpening and no color-fringe correction 
(camera RAW or 16-bit TIFF is best). Put the images of each series in its own folder,
inside one folder for the lens:

```
my_10x_lens/target1/    (the frames of the first series)
my_10x_lens/target2/    (another series, with the target moved and turned)
my_10x_lens/target3/    (another series, with the target moved and turned)
my_10x_lens/light/      (optional, one or more images of evenly lit white)
```

**3. Measure.** With a command prompt in the lens's folder, run `lenstuner`. The first time, it writes a settings file,
`lenstuner.cfg`, and stops. Fill in the values marked REQUIRED in the config file, for example:

```toml
name = "10x/0.28 objective"
pixel_pitch_um = 4.35     # the sensor's pixel pitch
step_um = 3.5             # focus step between frames
magnification = 10        # nominal magnification
grid_square_mm = 1        # the checkerboard's square size
na = 0.28                 # nominal numerical aperture
```

and run `lenstuner` again.

If each series' folder holds a `stack.cfg` (the same kind of TOML file, as capture software may
write beside the frames), LensTuner makes `lenstuner.cfg` from them instead and goes on to measure.
It takes the settings above (and `[params]`) from them and leaves out anything else. The series
must agree on every setting; if they differ, LensTuner says where and stops.

**4. Read the results.** LensTuner writes, in the same folder:
- `my_10x_lens.profile.json`: the profile, for comparing lenses and correcting images
- `my_10x_lens.chart.pdf`: the report, with a summary table and the graphs
- `charts/`: each graph as a PNG, and a smaller JPG

**5. Compare results.** To generate a comparison report from multiple measured lens profiles, change to an empty directory and run:

```
lenstuner -chart -output=a_vs_b ../a.profile.json ../b.profile.json
```

`-output` names the output files, and is followed by any number of paths to measured profiles.
The command is saved in a `chart.cfg` beside the report; run `lenstuner -chart` in that folder to
make the report again.

**6. Correct images.** To process images to compensate for measured blur, lateral CA and light falloff, use the `-correct` argument:

```
lenstuner -correct -profile=my_10x_lens.profile.json image.tif
```

The original image file will not be modified; a corrected image file is written to the same folder.

## Documentation

- [How to use LensTuner](docs/how-to.md): choosing a target, capturing, every setting, and how to
  read each part of the report
- [Image correction](docs/image-correction.md): using a profile to correct your own images
- [DESIGN.md](DESIGN.md): the models and algorithms behind the measurements, and the profile format

LensTuner was developed using Claude Code.

## License

MIT. See [LICENSE](LICENSE).
