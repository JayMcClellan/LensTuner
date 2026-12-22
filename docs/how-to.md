# How to use LensTuner

This guide takes you from a target to a report you can read, step by step. The
[README](../README.md) has a shorter quick start. To correct images with a measured profile, see
[Image correction](image-correction.md).

1. [Choose a target](#1-choose-a-target)
2. [Capture focus series (or single images)](#2-capture-focus-series-or-single-images)
3. [Capture a light image (optional)](#3-capture-a-light-image-optional)
4. [Measure](#4-measure)
5. [Results](#5-results), with [how to read them](#interpreting-measurements)
6. [Comparison charts](#6-comparison-charts)

## 1. Choose a target
A target works best when it is flat, has edges in many directions over the whole image, features
several times wider than the blur, and edges that are sharp compared with the blur. Shape,
contrast, color and translucency don't matter. A chrome-on-glass checkerboard with even
backlighting works well. At low magnification, laser-printed patterns may be sufficient.

![Checkerboard](images/grid1.jpg)

**Feature Size** Typically a pattern with features about 60 to 500 pixels apart works well. With
relatively large features, multiple views (series) of the target are needed in order to get
sufficient edge coverage throughout the image.

If you don't have a checkerboard grid, may other types of targets can be used provided that
the have sharp edges. One should not draw *absolute* conclusions from a target with an
unknown amount of edge blur, but it's still useful for making *relative* comparisons
between optical setups. Edges need not be straight, only sharp. The following example
shows text that is printed on a smooth plastic card and it works reasonably well:

![Text image](images/text1.jpg)

Other types of patterns can work well too, as long as they have sharp edges and reasonably large features:

![Toner image](images/Toner20X.jpg)

## 2. Capture focus series (or single images)
Take a focus series of the target as you would for focus stacking, and save each frame with **no
sharpening and no CA correction**, preferably as raw or 16-bit TIFF, with file names that sort
in focus order. The focus can run either way: the sign of `step_um` says which (see step 4).

The focus should move in known, even steps, such as with a focus rail or stage. Where the steps
are unknown or uneven, such as turning a lens's focus ring, leave `step_um` out (see Unknown
Focus Steps below). Where the whole target is in focus at once, a single image can be used
instead (see Single Images below), but LensTuner will measure fewer results from it.

- **Camera Raw** A camera's raw files (DNG, CR2, CR3, NEF, ARW, RAF, ORF, RW2 etc.) can be
measured directly. Each frame is developed with a default demosaic, the camera's white balance
and sRGB primaries, in linear light. With raw and non-raw files in one folder, only the raw
files are used.
- **Other Image Formats** TIFF, EXR, PNG and JPEG. Images are measured in linear light, using the
tone curve from each file's metadata. Untagged JPEG files are taken as sRGB, and untagged TIFF
and PNG files as linear. `lenstuner` reports what it found. An sRGB TIFF stripped of its
color profile is read wrongly as linear, so its results come out too high.
- **Monochrome** One-channel images, or images whose R, G and B are alike, are measured
but without any Chromatic Aberration results.
- **Compression** Compressed image formats like JPEG will work, if stored at higher
quality levels, but Chromatic Aberration results may read lower than with uncompressed images.
- **Picture Style** Use the camera's flattest, least sharpened picture style. If any in-camera
sharpening is used, measurements will be less accurate and may show greatly reduced blur.
- **Exposure** Expose the target so that its light areas are bright, without saturating any part
of the image. When comparing optical setups, keep the exposure the same for each of them.
- **Step Size** About a quarter of the depth of field per frame, or finer for a very sharp lens or
a small aperture, so that each edge is in focus in at least three frames. The nominal depth of
field (DOF) is λ/NA², with λ typically 0.55 µm (green). For a camera lens, NA =
M ÷ (2 × f-number × (1 + M)) at magnification M. For example, a macro lens at 1:1 and f/8 has NA
0.031, a DOF of about 563 µm, and a step of about 140 µm. A smaller step than necessary will not
significantly change the results but will take longer to process. A step much larger than
DOF/2 loses edges, and reads the blur low. For more info about DOF, see:
https://zerenesystems.com/cms/stacker/docs/tables/macromicrodof
- **Focus Range** Every part of the target, corners and center, should come into focus within
the series, with at least 2 depths of field to spare beyond the first and last of them (8 steps
at DOF/4). If the target is tilted or the field is curved, the corners come into focus well
apart, and at a wide aperture that can be many depths of field: check the corners in live view,
and level the target to the sensor to keep the range short. LensTuner measures the NA from
how the edges blur over the spare frames, which needs a target with sharp edges, such as a
chrome checkerboard. Less sharp targets may give inaccurate NA results, but are still useful for
comparisons between different optical setups.
- **X-Y Alignment** LensTuner aligns frames to compensate for small X-Y shifts from one frame to the
next, but not rotation. It also compensates for apparent changes in magnification due to changing
the focus distance.

- **Video** Frames from video recorded while the focus moves can be used, provided that the
motion produces a constant, known step size per frame. Movement during each exposure adds
slightly to the measured blur.

Put each series' frames in a folder called `target1`, `target2` etc., one folder per series,
within one folder for a given lens measurement:

    C:/example/M_Plan_APO_10x/target1/
    C:/example/M_Plan_APO_10x/target2/
    C:/example/M_Plan_APO_10x/target3/

All of the series for a given lens measurement should use the same lens and camera settings, and
step size. Only the position of the target within the field of view should vary from one series
to the next.

**Single Images** A `targetN` folder holding one image is a single image, taken to be in focus
everywhere: a flat target square to a lens whose depth of field covers it. A focus-stacked
image can be used but it may distort the measurements, so a multi-image series is preferred.
Any part that isn't in focus reads as blur. Single images give blur and lateral CA, plus
magnification and distortion with a checkerboard, and relative illumination with a light image.
`step_um` isn't needed, but the aperture (`na`, `f_number` or `working_f_number`) is.

**Unknown Focus Steps** Leave `step_um` out of `lenstuner.cfg` for a series whose focus steps
aren't known, or aren't even: a lens's focus ring, a camera too large to move in small steps, or
a target that is tilted or hard to see the best focus of. LensTuner then finds each edge's focus
from its sharpness, frame by frame, and still follows the frames' shift and the lens's change of
magnification as the focus turns. The steps should all run one way (which way doesn't matter),
and be small enough that each edge is sharp in a few frames: a warning says when they aren't,
because the blur then reads low. As with single images, the aperture (`na`,
`f_number` or `working_f_number`) is required, because the NA can't be measured, and there are no
axial CA, astigmatism, field curvature or depth of field results. It is also an option for a
series whose step is known, if you want a simpler report. The command line says "no step given".

**Multiple Series** If the target's features are coarse, or it doesn't fill the frame, capture
several series, moving the target between them. LensTuner combines the edges of all the series as
if they came from one series of a finer target. With a target that doesn't fill the frame, the
field curvature may be less accurate. As a guide, by how many checkers (or other features) fit
across the frame's width:

| Features across the frame | Series |
|---|---|
| 8 or more | 1-2 (a second one, rotated, adds edge directions) |
| 4-7 | 5 |
| 2-3 | 7 |
| fewer than 2 | 10 |

For each series:
- Rotate the target to an angle at least 5° away from horizontal, vertical and 45°. For a first
series, about 30 to 40° (along the frame's diagonal) is best: toward the corners the edges then
face both along and across the radius, which is what measuring astigmatism there needs. Use
other angles for further series.
- Move it to a random position. Random moves fill the gaps between edges by themselves.

## 3. Capture a light image (optional)

Take one or more frames of an even white background, far out of focus and not
saturated. An evenly lit diffuser works well. Place the light image(s) in a folder called `light`:

    C:/example/M_Plan_APO_10x/light/

Here is an example showing severe vignetting. Make sure that the light level is low enough
that it does not saturate the camera in the brightest area:

![Vignetting](images/vignette.jpg)

LensTuner measures the light falloff over the whole frame, and generates a Relative Illumination
graph as well as a contour image showing how well it is centered.

## 4. Measure

Open a command window and change to the working directory for your lens measurement, e.g.
`C:/example/M_Plan_APO_10x`. In that directory you can simply run LensTuner without any
arguments:

```
lenstuner
```

The first time, LensTuner writes a settings file, `lenstuner.cfg`, and stops. Open it in a text
editor, fill in the values marked REQUIRED (removing the `#` in front of each line you use), and
run `lenstuner` again. From then on it measures. `lenstuner C:/example/M_Plan_APO_10x` does the
same from any directory.

**Settings examples** A microscope objective with a checkerboard target:

```toml
name = "10x/0.28 + 200 mm tube lens"   # a name displayed in the results
pixel_pitch_um = 4.35                  # the sensor's pixel pitch, µm
step_um = 3.5                          # focus movement between frames, µm
magnification = 10                     # nominal magnification (optional with grid_square_mm)
grid_square_mm = 1                     # the checkerboard's square size, mm
na = 0.28                              # nominal numerical aperture (optional)
```

A 100 mm macro lens at 1:1 and f/8:

```toml
name = "100 mm macro, 1:1, f/8"
pixel_pitch_um = 5.9
step_um = 280
magnification = 1
grid_square_mm = 1
f_number = 8
```

A wide-angle lens photographing a large printed checkerboard from a distance, with single images
(no `step_um`, and the aperture is required):

```toml
name = "24 mm, f/5.6"
pixel_pitch_um = 4.35
grid_square_mm = 50
f_number = 5.6
```

**Settings**

- `name` The lens's name in the charts and the profile. Without it, the folder's name is used.
- `pixel_pitch_um` The sensor's pixel pitch in µm, for the images as saved. If the camera bins or
scales on the sensor, give the pitch the image's pixels represent.
- `step_um` The focus movement from one frame to the next in µm, the same for every series.
Positive when the camera and target move apart from one frame to the next, negative when they
move closer together. Getting the sign wrong turns the field curvature, axial CA and
astigmatism upside down. Leave it out when every `targetN` folder holds a single image, or where
the steps are unknown or uneven (see Unknown Focus Steps).
- `magnification` The nominal magnification of the lens. When using a checkerboard target
and `grid_square_mm` is given, the actual magnification will be measured and the nominal
magnification is used for comparison.
- `grid_square_mm` The size of one checkerboard square in mm. LensTuner then measures the
magnification at the center of the image, and the distortion toward the corners, and uses the
measured magnification for all results. Give `magnification`, `grid_square_mm` or both.
Omit `grid_square_mm` for any other target.
- `na` The nominal numerical aperture. With `step_um` it is optional: LensTuner measures the
working NA from how fast the edges blur out of focus, and uses it for all results. The nominal
NA labels the lens, draws the blur graph's Diffraction Limit line, and is the reference for "%
of nominal". Without `step_um` (including with only single images), it is required and is the
working NA.
- `f_number` Instead of `na`, a camera lens's f-number. It is converted to an NA at the given
magnification, or else at the one measured from a checkerboard. The lens's pupil magnification is
taken as 1.
- `working_f_number` Instead of `na`, the effective f-number at the sensor, equivalent to
`f_number * (1 + magnification)`.
- `wavelength_nm` The light's wavelength in nm, used for calculations. The default is 550
(green).
- `[params]` Your own numbers, to plot results against in a comparison (see Comparison Charts),
such as the distance between objective and tube lens. A section at the end of the file, one line
per number, named with letters, digits and underscores: `infinity_mm = 75`. To name the plot's
axis, write the number with a label: `tube_offset = { value = 12, label = "Tube offset, mm" }`.
Without a label the axis shows the name as words.

Anything misspelled, missing or out of range stops LensTuner with a message naming the setting.

## 5. Results

LensTuner writes its results in the measurement folder, named after it (`M_Plan_APO_10x` here):

- `M_Plan_APO_10x.profile.json` The optic profile, used for image correction and comparison
charts. It also records the settings used.
- `M_Plan_APO_10x.chart.pdf` The report as a letter-size PDF.
- `charts/` Each graph of the report as a PNG, and also as a smaller JPG of at most 1024 px on a side and 300 KB.

It also prints the main results, with notes and warnings. For "The blur reads sharper than the
predicted diffraction limit", see [Blur below the diffraction limit](#blur-below-the-diffraction-limit).

LensTuner keeps the edge data it reads from each series in a `strips` folder in the series'
folder. Measuring the same series again reads those instead of the frames, and is faster.

To describe the experiment (the target, the lighting, what was tested), you may put a `notes.md` or
`notes.txt` beside `lenstuner.cfg`, in plain text or simple Markdown (`#` headings, `-` bullets).
It is printed under the Blur graph in the report.

### Interpreting Measurements
All measurements reported by LensTuner represent the entire imaging system, not just a lens in
isolation. The results may be affected by any or all components of the system, such as:

- Lighting
- The target
- The primary lens, and its adjustments (focus, aperture etc.)
- A secondary (tube) lens and its adjustments, if present
- Mechanical mounting, especially any misalignment
- Stray internal reflections such as within extension tubes
- The image sensor, and its color mosaic filter if present
- Electrical noise
- Software inside the camera for demosaic, unwanted sharpening etc.
- Image compression, if a compressed format is used
- Gamma curves or color space, if not correctly interpreted from metadata
- Dust or dirt anywhere in the system
- Vibration during image capture
- Past physical damage to any component
- Chance, when randomly positioning targets
- LensTuner's algorithms, which may rely on estimation and approximation

It's important to understand that factors like these may cause results to differ between systems,
even with a seemingly identical optical setup. Anything that differs between two experiments may
contribute to a difference in the results, so it's often helpful to change just one variable at a
time.

### Summary Page
The report's first page has the legend, a table of key results, warnings, and the Blur graph. The
table gives:

- **Magnification** As measured, with its percentage of nominal.
- **Distortion** At 70% of the way from the center to the corner, as a percentage: positive is
pincushion, negative is barrel.

- **Numerical Aperture** The working NA, with its percentage of nominal, and below it the working
f-number and depth of field computed from it.
- **Center Blur** In µm at the subject, where the Blur graph's curve starts. Below it, its
percentage of the nominal Diffraction Limit (100% would be a perfect lens at the nominal NA), and
the same blur in the camera's pixels. As a single point, it compares between sensors of any size.
- **Lateral Chromatic Aberration** At 0.7 field, in µm at the subject, with its percentage of the
blur there. A fringe much smaller than the blur doesn't show.

Under the table may appear warnings that change how the results read: an NA or
magnification that couldn't be measured (so the nominal one is used), blur that couldn't be
measured, too few samples for the focus graphs, and blur that reads more than 5% sharper than the
predicted diffraction limit (see [Blur below the diffraction limit](#blur-below-the-diffraction-limit)).

### Graphs
The horizontal scale of each graph represents an image circle diameter, with the center of the image
on the left and the far corners on the right of the graph. The vertical scales show µm on the sensor
for lateral measurements, or fraction of DOF for axial measurements. Other scales are provided where
applicable.

Each graph shows dots representing measurements at multiple image circle diameters, and a smooth
curve fitted through them. Smaller is better on all of the graphs except Relative Illumination. A
graph without data is left out.

**Blur** The width of the thinnest line the system can resolve at 50% contrast, at best focus. This
is also known as Resolving Power. A perfect lens gives 0.62 λ/NA, the Rayleigh resolution some
manufacturers quote, drawn as the Diffraction Limit line at the nominal NA. Each edge is measured in
luminance (combined red, green, blue) at best focus, from a smooth fit to where all the edges come
into focus, much as a focus stacker selects each area's sharpest frame. So it is a good estimate of
the smallest feature that will be visible with reasonable contrast in a focus-stacked image. The
graph shows the worse of the two edge directions (around the center and toward it).

![Blur graph](images/MT5X_TTL200.blur.jpg)

#### Blur below the diffraction limit
The Diffraction Limit line is the blur of a perfect lens with a round, unobstructed aperture of the
numerical aperture (NA) in use. Real lenses add their own flaws, so the measured blur normally sits
above the line. A reading below it doesn't mean the lens beats physics. It means one of the numbers
behind the line, or in the measurement, is probably off. A blur measurement is good to a few
percent at best, so LensTuner reports "The blur reads sharper than the predicted diffraction
limit" only when the Blur graph's curve falls more than 5% below the line. Some possible causes:

- **The aperture is larger than assumed.** Marked f-numbers are approximate, and a stop at a small
  aperture is a very small hole: a few percent error in its diameter is a few percent in the limit.
  A published NA may also be conservative.
- **Pupil magnification.** When an f-number is given, LensTuner converts it to an NA at the
  working magnification assuming the lens's pupil magnification is 1. A lens with a larger pupil
  magnification has a larger NA than that at high magnification. Giving `na` or
  `working_f_number` directly avoids the assumption.
- **A wrong `magnification` or `pixel_pitch_um`.** Blur at the subject scales directly with both,
  unless a checkerboard sets the magnification (`grid_square_mm`): then neither matters, only the
  square's size.
- **Light of shorter wavelength than assumed.** The limit uses `wavelength_nm` (550 by default);
  bluer light blurs less.
- **Sharpening or noise reduction** in the camera or software before the images were saved, or a
  contrast curve that isn't undone. Raw files and linear images avoid both.
- **Demosaicing.** A color camera's sensor sees one color per pixel, and the software that
  fills in the others can make edges a few percent steeper than the lens made them (in a
  simulation, a common gradient-corrected method by 5 %, others less, and simple ones blur
  instead). A monochrome camera avoids it.
- **Light that doesn't fill the lens.** A small or distant light behind a transparent target
  lights it from a narrow range of angles, which makes its edges sharper than an evenly lit
  lens would show them: by about 8 % when the light's cone is as wide as the lens's, and much
  more when narrower. A diffuser close behind the target, wide enough to fill a cone two or
  three times the lens's, makes it negligible.
- **Clipped whites.** A white cut off at the camera's top value makes edges steeper. LensTuner
  warns when many pixels of a series sit at the brightest value; use less light or a shorter
  exposure.
- **Measurement error.** A blur measurement is good to a few percent at best, and very soft edges
  are harder to measure than sharp ones. For this reason the line is best read as a guide. Results
  for different setups measured the same way compare more reliably than any one against the line.

**Relative Illumination** The brightness across the frame as a percentage of its brightest part,
from the light image. Where the light falls under a quarter of its brightest,
the image is too dark to measure, and the other results leave that part out.

![Relative Illumination graph](images/MT5X_TTL200.relative_illumination.jpg)

The light map below it shows the brightness over the frame, with contour lines
every 10%, the frame's center (gray crosshairs) and where the light is centered (a red +). A
decentered lens may be brighter on one side.

![Light map](images/MT5X_TTL200.light_maps.jpg)

**Lateral Chromatic Aberration** The largest displacement across the image between the red, green
and blue images, normally caused by a lens focusing different colors with different magnifications.
This can be mostly corrected in software (see [Image correction](image-correction.md)). Because this shows the maximum
absolute value of two different measurements, sharp kinks in the curve are normal.

![Lateral CA graph](images/MT5X_TTL200.lateral_ca.jpg)

**Axial Chromatic Aberration** The largest displacement in sharpest focus distance between the red,
green and blue image planes, normally caused by a lens focusing different colors at different
distances. This typically shows up as blur in the image, and color casts on out-of-focus areas.

![Axial CA graph](images/MT5X_TTL200.axial_ca.jpg)

**Astigmatism** How far apart best focus is for edges running around the center (tangential) versus edges
pointing toward it (sagittal). Where it is large, no single focus is sharp for both. Focus stacking may
partly mitigate this effect.

![Astigmatism graph](images/MT5X_TTL200.astigmatism.jpg)

**Field Curvature** How much the best focus distance varies across the image. Focus stacking
often eliminates this effect.

![Field Curvature graph](images/MT5X_TTL200.field_curvature.jpg)

**Edge Map** The last page. The top half, "Blur and Centering", is the blur smoothed over the frame.
The colors run from the lens's diffraction limit (dark) to twice that, or to the map's own
extremes where they lie outside it, so a lens with the same blur everywhere looks it. A white
circle marks the sweet spot (the sharp region), with a red + at its center. Decentering is
given at the top right as a share of the half-diagonal. A sweet spot well off the frame's center
(the gray crosshairs) may mean a decentered lens, but where the blur hardly varies across the
frame, it means little.

The bottom half shows every edge, colored by its own blur on the same scale as the map. If it shows substantial areas of the image without edges, then it may be helpful
to capture one or more additional series with the target edges covering the gaps.

![Edge map](images/MT5X_TTL200.edges.jpg)

## 6. Comparison Charts

LensTuner can generate charts that compare measurements from two or more optical setups. First
run LensTuner on each setup individually as described above, to generate a profile for each one.
Then run it again with the `-chart` option:

```
lenstuner -chart -output=a_vs_b [-title="Lens A vs Lens B"] a.profile.json b.profile.json
```

It's preferable to run this command in an empty directory, with relative paths to any number of lens
profiles (12 or fewer is recommended). This generates a report comparing the lens profiles, written
as `a_vs_b.pdf` (using the name given by the `-output` parameter), with each graph also as a PNG
and a JPG in `charts` beside it (`a_vs_b.blur.png` and so on). The summary table from the
first page, with the title and legend over it, is there too as `a_vs_b.summary.png` and `.jpg`,
for posting.

It also writes a `chart.cfg` beside the report that records how the chart was made: the profiles
in order, the title and the plots. To make the chart again, say after measuring one of the lenses
again, or to change the title, edit `chart.cfg` if you like and run, in that folder:

```
lenstuner -chart
```

(or `lenstuner -chart folder` from elsewhere). The `chart.cfg` is the only record, so give each
comparison a folder of its own. A chart made again from the command line, with file names,
replaces it.

The comparison table and charts are the same as for a single-lens report, except that in some cases
they may have multiple vertical scales e.g. when comparing lenses with different
magnifications.

![Blur comparison](images/2X_TTL200_vs_DCR150.blur.jpg)

**Plotting a measure versus a setting.** Add `-plot=measure:setting` to graph one result versus
one of the lenses' settings across profiles, such as center blur versus f-number:

```
lenstuner -chart -output=f_stops -plot=center_blur:f_number a.profile.json b.profile.json ...
```

You may give several plots separated by commas. Each produces a graph such as this:

![Center blur versus f-number](images/center_blur_vs_f_number.jpg)

*The graph above shows measured center blur vs f-number, using 6 profiles captured at different
aperture settings. The measured blur is below the predicted diffraction limit at small
apertures (see [Blur below the diffraction limit](#blur-below-the-diffraction-limit)).*

The measures are `center_blur`, `edge_blur`, `lateral_ca`, `axial_ca`, `field_curvature`,
`astigmatism`, `magnification`, `distortion`, `na` and `na_percent`.

The settings are `f_number`, `working_f_number`, `magnification`, `na`, `pixel_pitch_um`,
`step_um`, `wavelength_nm` and `grid_square_mm`. A setting not given in `lenstuner.cfg` is
computed if possible, e.g. an f-number from the NA and magnification. You can also plot against
a number of your own from the `[params]` section of `lenstuner.cfg` (see
[Measure](#4-measure)), such as `infinity_mm`:

```
lenstuner -chart -output=infinity -plot=lateral_ca:infinity_mm a.profile.json b.profile.json
```

## Next

[Image correction](image-correction.md) uses the profile this measurement writes to compensate for blur,
lateral chromatic aberration and light falloff in your images.
