# LensTuner design

LensTuner measures a lens, from a microscope objective or a macro lens to an ordinary camera
lens, from focus series (or, where the depth of field covers the target, single images) of a
target with sharp edges (a chrome-on-glass checkerboard, a printed pattern, a blade): blur,
light falloff, lateral and axial chromatic aberration, astigmatism and field curvature. It
writes a profile and a chart, and corrects images, stacked or not, with the profile.

## Workflow
1. A focus series of the target is captured: frames at evenly spaced focus (see Image I/O for
   the formats), one folder per series, in focus order (the sign of `step_um` gives its
   direction). The target may be moved between series. A single image, in focus everywhere, can stand
   in for a series, with fewer results.
2. `lenstuner` in the folder holding the series (`target1`, `target2`, ...), or
   `lenstuner <folder>`, measures them together as the folder's `lenstuner.cfg` says, and writes
   `<folder name>.profile.json` and the chart (`<folder name>.chart.pdf`, and each graph as a PNG
   and a JPG in `charts`). See Measurement settings, Several series and Focus series.
3. `lenstuner -correct[=light|ca|blur] -profile=lens.profile.json [-strength=1.5] [-iterations=3] [-sensor=35.64] [-output=out.tif] image.tif`
   corrects a stacked image, or with a folder of images and `-output=folder`, every image in it
   (results keep their names; it stops before starting if any result file exists). `-correct` alone does all three in that order (the light falloff,
   then CA, then deconvolution); `=light`, `=ca` or `=blur` does one.
4. `lenstuner -chart [-output=compare] [-title=...] [-units=subject] [-plot=measure:setting,...] [-smooth=3] a.profile.json b.profile.json ...`
   compares lenses on one chart; `-units=subject` puts blur and lateral CA in µm at the subject
   on the main axis rather than on the sensor (see Chart). `-plot=measure:setting` (`plot.py`) adds a graph of one result
   (center blur, edge blur, lateral CA, axial CA, field curvature, astigmatism,
   magnification, distortion, the measured NA, alone against the nominal or as its share) versus one setting of
   each profile (the `lenstuner.cfg` keys, as given or worked out from the others: the f-number
   from the NA and magnification, the magnification as measured): a point per profile in order of
   the setting, the Blur graph's scales for a width and the focus graphs' for a depth (the same
   functions draw them), one scale for anything else, a log axis for ratios, the Diffraction
   Limit beside a blur and the nominal NA beside the measured one. Sizes and the NA read from
   zero, so a few percent's scatter looks like what it is; the magnification and distortion
   span their points. A `[params]` table in `lenstuner.cfg` (`settings._params`: names of
   letters, digits and underscores, a number or `{ value, label }`) adds the user's own settings,
   kept in the profile with the others, with a linear axis labeled as given (else the name as
   words). `-smooth=degree` (1 to 6) leaves the points as dots under a polynomial of that degree
   fitted to them by least squares (`plot._smooth_line`, in the logarithm of a log axis's setting),
   instead of straight lines joining them; it needs more distinct settings than its degree. Each
   is a graph in `charts` and, two to a page where they fit, in the PDF on the pages after the
   summary page.
   The first page's title, legend, summary table and warnings are also an image of their own,
   `<name>.summary.png` and `.jpg` in `charts` (`chart._summary_box`: the page's own texts and
   marks down to the table's bottom, without the graph under it), for posting.
   A chart made from file names also writes `chart.cfg` beside it (`chartcfg.py`): TOML with the
   profiles (relative to the folder, in order), `title`, `units` (when not "sensor"), `plot`,
   `smooth`, `brand` and, when it
   differs from the folder's name, `output`, with a commented `labels` line to show how. `labels`,
   added by hand, is a name per profile in order, which replaces the profile's own (`label`, its
   `lenstuner.cfg` name) wherever the chart names it, for this chart alone (`cli._chart`), so a
   comparison can say just what differs. `lenstuner -chart` in that folder, or `lenstuner -chart
   <folder>`, makes the chart again from it, reading the profiles as they are; it takes no
   options (edit the file). A chart from file names replaces the file; one chart to a folder.

**Command line:**
- No arguments, or one folder (or its `lenstuner.cfg`): measure (`settings.py`). (`-chart`
  alone, or with a folder: make the chart again from `chart.cfg`.)
- Otherwise exactly one action, `-correct` or `-chart`, with options as `-key` or `-key=value`
  and inputs as bare file paths.
- Unknown keys, malformed `-key=value`, wrong value types, out-of-range values, missing required
  keys and missing files each stop with a clear message and a short usage line.
- A small hand-written parser. argparse doesn't handle this style cleanly.

**Measurement settings** (`settings.py`). A measurement's settings live in `lenstuner.cfg` in
the folder measured, not on the command line, so they stay with the data and are easy to edit.
Its lines are TOML (`key = value`, text in quotes, `#` comments), read with `tomllib`, because it
reads like plain settings; the file is named `.cfg`, which tells a user what it is. No setting is read from EXIF or from
other files beside the frames, except a `stack.cfg` standing in for a missing `lenstuner.cfg`
(a file's metadata only says how to read its values, see Image I/O).
- Without the file, a `stack.cfg` in every series' folder (TOML, as capture software may write)
  makes it (`settings.from_stacks`): their LensTuner settings and `[params]`, which must be the
  same in all of them, anything else left out and named in a comment; then the measurement goes
  on. A series without one, or a setting that differs, stops with the reason and writes nothing.
- Without either, LensTuner writes a commented template there (all of it comments, naming the
  series and images it found) and stops; the user fills in the REQUIRED values.
- Plain keys, no sections. Required: `pixel_pitch_um` (for the images as saved, after any binning
  or scaling), `step_um` (focus movement per frame, + when camera and target move apart from
  one frame to the next, - when they move closer; only the focus heights take its sign) when
  there are series, and `magnification`
  and/or `grid_square_mm` (a checkerboard's square size, mm: the magnification is then measured,
  and one given is the nominal one). The nominal aperture, one of `na`, `f_number`
  (NA = m / (2 N (1 + m)), pupil magnification taken as 1; at
  `magnification`, or without it at the checkerboard's, so worked out once that is measured) or
  `working_f_number` (NA = m / (2 N_w)), is optional with focus series, which measure the NA,
  and required when there are only single images. Optional: `name` (the legend's),
  `wavelength_nm` (550).
- What is measured is found, not listed: every folder in the measured folder whose name starts
  with `target` (`target1`, `target2`, ...), in natural order: a focus series each, or a single
  image if it holds one frame. A set laid out before, with the frames in `target1/frames`, is
  read too (`settings.find_series`), and its strips stay where they were.
  The series of one measurement are pooled, so they share all the settings. `step_um` isn't
  needed when every one is a single image, and a series may leave it out too (steps unknown or
  uneven): focus is followed by frame, not by distance (the focus surface too), with the
  alignment's scale free, and with no NA from the blur growth and no focus graphs (a command
  line note; a warning in the report when the edges are in focus for under a frame, which reads
  the blur low). Neither single images nor such series can measure the NA, so they need it
  given.
- Every value is checked (type, range, one of each group, unknown keys); an error names the file
  and the setting. The profile records the settings it was measured with (`settings`).
- The sensor width the profile stores (`measured_on.sensor_mm`, the default for `-correct`) is
  the pitch × the image width; the pitch is stored beside it.
- A series' strips are kept beside it and reused for the same frames and sites (see Focus
  series); the settings (pitch, magnification, NA) only enter the analysis, which is redone each
  time.

Other constants are fixed in code:

| Constant | Value |
|---|---|
| λ | 0.55 µm unless `wavelength_nm` is given |
| Blur and focus | from gray: R, G, B by luminance weights 0.2126, 0.7152, 0.0722 |
| Transfer function | read from each file's metadata and undone (see Image I/O) |
| Color space | whatever the camera stored (not used) |
| Fit band | gradient-ratio scales 1 px and 3 px |

## Principles
- **Smooth corrections only.** Every correction is a smooth function of position, with no tiles,
  nodes or seams.
- **Low-order physical models**, fitted to the whole image.
- **Tolerate the target.** The method must not depend on the pattern's shape, contrast, gray level,
  translucency or lighting, only on edges being locally sharp.
- **Measure each edge at its own focus.** Every edge is measured in the frames themselves, at
  the focus where it is sharpest (see Focus series), so no stacker's choices (halos, a compromise
  focus between edges of different directions) come into the measurement, and nothing blends or
  resamples the frames.
- **Libraries.** Prefer OpenCV; numpy, scipy and numba are fine. matplotlib draws the chart.
- **Plain language** in everything user-facing. Readers are not optics experts.
- **Independent of any one camera, lens or rail.** Cameras differ in color filter layout
  (Bayer and others) and in how much processing happens in camera; lenses run from wide-angle
  camera lenses at a fraction of 1x to microscope objectives at 20x and more, on any tube lens
  or none. Where a model has a real limit (one distortion term, CA in r and r³), its section
  below says so.

## Image I/O
- **Formats.** TIFF and PNG (`cv2.imread(IMREAD_UNCHANGED)`, integers scaled to 0–1, BGR
  swapped to RGB), EXR (the `OpenEXR` package, since the OpenCV pip wheel has no EXR codec;
  channels `"RGB"` or separate `R`, `G`, `B`), JPEG, HEIC (`pillow-heif`, optional) and camera
  raw files (`raw.py`, through `rawpy`, a dependency except on Intel Macs, which have no
  ready-made build: LibRaw's default demosaic, the camera's white balance, sRGB primaries,
  16 bits, no tone curve). A folder holding raw files and JPEGs (a camera
  saving both) gives the raw files alone. One-channel images read as three equal planes.
- **Linear light** (`encoding.py`). Each file's tone curve is found in its metadata (an ICC
  profile's curves, HEIC's color tags, PNG's sRGB or gamma chunk, a JPEG's EXIF color space) and
  undone as it is read; untagged JPEG and HEIC are taken as sRGB, untagged TIFF and PNG as
  linear. Only the tone curve is undone; the color space is left as stored and doesn't matter:
  gray is only used in ratios, and corrections act on each channel as stored.
- **Orientation.** Frames are read as the sensor stores them, never turned by the orientation a
  camera recorded (pointing straight down, it can't tell which way is up).
- **Clipped whites** (`measure.clipped`). A white cut off at the top of the range makes edges
  steeper and reads as less blur. Per series, the middle frame is read, and a color with at least
  0.5 % of its pixels at its own brightest value is warned about: natural values don't pile up
  exactly at the top unless they are cut. Otherwise, a frame with 0.5 % of its pixels within 10 %
  of the top it can hold is warned about as close to clipping (`measure.near_top`): for raw files
  the sensor's white level, from the raw data against each color's black level (`raw.near_top`;
  developing rescales an image whose brightest value is near the white level up to the top), and
  for 8 and 16-bit images the format's top, in linear light. Float images (EXR, float TIFF) have
  no fixed top, so only clipping can be told there.
- **Monochrome.** Images whose R, G and B are alike (within 1 % of their brightest) are measured
  without chromatic aberration (`measure.monochrome`): the profile is marked monochrome.
- **Output.** TIFF and PNG keep the input's pixel type (8- or 16-bit integer, or float32 where
  supported). EXR is written as half float and keeps the source's header attributes (color space
  and so on). JPEG, HEIC and camera raw inputs are written as 16-bit TIFF. Integer output is
  encoded through the input's tone curve and carries its ICC profile where available.


## Several series (`measure.py`)
A measurement takes any number of series and single images of the same optics, and **pools their
edges**: every fit below runs once, on the evidence of all of them together, as if they were one
photo of a finer but irregular target. It is not an average of per-series results. One series is
a pool of one, so there is a single code path.
- **Why.** A target is often too coarse for the lens (big checkers at high magnification) or
  doesn't fill the frame, and the right target isn't always to hand. Capturing several series,
  with the target moved between them, is easy, and a single placement of a coarse target gives a
  poorly constrained fit.
- **Inputs.** A `target` folder is one focus series: its images, in name order, are the frames.
  A folder holding one image is a single image, a series of one frame, laid out the same way.
  LensTuner's own outputs (`*.chart.*`, `*.corrected.*`, `*.light.*`, `*.ca.*`, `*.blur.*`,
  `*.edges.*`) are skipped, and nothing outside the `target` folders is measured. A series needs at least 3 frames. All frames and images must be the same size. The
  profile and chart go in the measured folder under its name. Messages name each input by its
  path from the folder that holds them all.
- **Running.** Each series is measured from its strips (see Focus series), every series' frames
  read in one pool of processes, as many at once as memory and cores allow. A single image is a
  series of one frame, measured the same way at its one focus. What a series keeps is a record of
  a few hundred bytes per edge at its focus.
- **The strips are kept** in the series' folder (`target1/strips/`), and measuring again reads them
  instead of the frames (see Focus series), so changes to the analysis (the filters, every fit
  and chart) apply to past measurements quickly, without reading any frame again.
- **Light first.** The light falloff comes from a flat field, if there is one (see Light
  falloff). Where it falls under a quarter of the brightest (`brightness.LIT`), the image is too
  dark to measure anything else: edges and focus samples beyond that radius are left out of
  every other measure, and a note says so.
- **Lateral CA:** every edge where both colors' edges were found, into one fit
  (`ca.fit_edge_shifts`).
- **Core blur:** every edge's gray σ² at focus into one field fit (`blur.fit_edges`).
- **MTF50:** every series' clean, centered gray edge profiles go into the same (ring, direction)
  groups, with one ring layout from the pooled radii (`mtf.fit_profiles`). The clean-profile
  contrast threshold stays per series, since lighting can change between them.
- **Focus:** each series' per-color focus samples, with `step_um`, into one fit
  (`curvature.fit`).
- **Center blur** (`mtf.fit_profiles`): the center measured as the rings are, in a disc, as
  the Blur graph's first dot. The summary table's blur and the console's "blur at the center"
  are the curve through all the dots at the center (`summary.center_blur`), which a noisy
  center dot moves less than it moves itself; the console gives the dot beside it. It starts with the 100 clean
  profiles nearest the center (as many as a chart dot needs) and grows by a quarter until it
  gives a dot, as a ring's: all its edges, whichever way they face (`mtf.ring_dots`). The rings
  start where the disc ends, those it covers giving way, and a
  leftover under half a ring wide joins the next, so its dot doesn't crowd the center's; no
  profile counts twice.
  Small on a fine target, wider on a coarse one, where it is a little less local but still a
  measurement. Its dot is the Blur graph's first, at its profiles' mean radius, fitted with
  the rest. One point, unlike an average over the frame, so it compares between sensors of any
  size. Stored in `measured` as `center_blur_um` (at the subject) and `center_blur_radius_mm`
  (the disc, on the sensor).
- **Edge map** (the last page of the chart PDF, and `<name>.edges` in `charts`: both maps under
  the lens's name, as one image; a comparison places that image as a page per lens): the blur
  over the frame, and below it the pooled edge points for the core blur, each at its place in
  the frame (mm on the sensor from the center, up and right positive) and colored by its own
  blur.
  - **The map** is the blur graph's own measure, 1/(2·MTF50) of all edges whichever way they
    face, from the same clean edge profiles, pooled by place instead of by ring
    (`mtf.local_blur`). On a grid of cells (two of the map's own wide), each cell's profiles are
    averaged with a Gaussian 1/24 of the diagonal long over its neighbors, apart for edges
    facing along the radius and across it; the two kinds' average profiles are averaged with
    equal weight (a kind only where it has enough profiles near), as a ring's direction groups
    are, and the MTF50 σ² is read off that, less the profiles' mean defocus. Interpolated to the
    map's grid, it is shown as 2.67 σ, with
    a color bar from the map's lowest blur (or the diffraction limit at the nominal NA, if
    lower) to its highest (or 1.5 times that limit, if higher: `measure.EDGE_MAP_TOP`), so a
    lens that is the same everywhere looks it. It is blank where fewer than 100 profiles lie within
    a smoothing length, and outside the convex hull of the edge points: the map interpolates
    between the target's edges but never beyond the outermost of them (past a vignette's edge,
    say), where it would only repeat their blur. The field model is radially symmetric; the map
    is not, so it shows a lens that is sharper on one side. A local average is only as good as
    its worst few profiles, which a ring's thousands dilute: strips leave out any profile with a
    sample beyond 1.5 of its rise (`strips.MAX_LEVEL`).
  - **Coverage** (`measure._coverage`): where the map is blank over more than a tenth of the
    frame (`MAX_BLANK_SHARE`), or a corner has fewer than 100 edges beyond 0.8 of the
    half-diagonal, the measurement warns: the share, the bare corners, and to capture more series
    with the target moved so its edges cover them. The map is computed once, in the
    measurement, so the warning and the map agree; it is a profile warning (on the chart's first
    page), and the edge map page shows it under the maps, which shrink a little to make room.
  - **The edge points** are colored by each edge's core σ² scaled by the profile's (MTF50 σ /
    core σ)² at its radius and direction, on the map's colors, so an edge that reads sharper or
    softer than its neighbors (dust, a scratch) stands out. One edge has no MTF50 of its own,
    so these colors have no scale bar: they compare edges, and the numbers are the map's. Its title counts the edge points and what they came from ("from 6 series",
    "from 2 images").
- **The sweet spot** (`measure.sweet_spot`, on the smoothed map): the cells sharper than 30 % of
  the way from the map's sharpest (its 2nd percentile, so one noisy cell doesn't set it) to its
  blur well out in the field (its 90th, from well covered field rather than the sparse corners):
  about where the map turns from purple to teal. Of the connected parts under that, the one with
  the most below it (each cell counted by how far under it is), so a stray low cell doesn't take
  it; its centroid, cells weighted the same way, is the center, drawn with a white + and given at
  the top right of the map, on its title's line (same size, not bold), as a share of the
  half-diagonal so X and Y read alike; a white circle of the region's area shows its size. The
  map's title is "Blur and Centering"; the frame's center is where the thin gray crosshairs on
  it cross (the edge-pixel map has none). This is the decentering measure. Every map gets one (a map with no spread at
  all has none). No contour has to be round, so a lopsided sweet spot, or one cut by the frame
  (where a badly decentered lens has it), still has a center; cut by the frame, its centroid
  understates how far out it is, but points the right way, and adjusting closes in on it.
  The threshold is a share of the map's own range, as the eye reads it: between 20 and 30 % of
  that range the centers hardly move. Blank cells inside the edges (a stretch of edges that
  don't measure) are filled for finding it from a smoothing three times as wide
  (`measure._gaps_filled`), so a gap doesn't pull the center; the map drawn keeps them blank.
- **Coverage and range warnings.** An uneven pool leaves gaps; the corners matter most, since
  the blur grows fastest there. A corner with fewer than 100 edges beyond ρ = 0.8, or blank areas
  on the edge map over a tenth of the frame, give the coverage warning (see Edge map). Where the
  light falls off past a lit circle (see Light falloff), only the lit part counts: blank areas
  past it, where no capture can put edges, are left out, and a corner is the outer fifth of the
  lit circle (`measure._blank_share`, `_notes`). Edges sharpest at an end frame that the range
  warning doesn't mention get a console note (`measure._at_ends`).
  Each series' range past its nearest and farthest edges is measured at both ends, in depths of
  field (of its measured NA): from the 2nd and 98th percentiles of its edges' focus
  (`strips._spare_range`, `SeriesResult.spare_dof`). The docs advise 2 (`measure.SPARE_DOF`):
  what the NA's line spread reaches either side of the central edges' focus
  (`aperture.REACH_DOF`), and more than each edge's parabola through focus needs (2 focus widths,
  `FOCUS_REACH_W`, about 0.8 depth of field). The range warning (`measure._short_range`) is
  given under 1 at an end (`MIN_SPARE_DOF`), and under 2 when the shortfall cost something: the
  NA couldn't be measured, or more than 2 % of the series' strong edges were sharpest in its
  first or last frame (left out, and said in the warning). The NA pools every series and needs
  only a few frames past focus on each side, so 1 depth of field is usually enough for it; under
  1 the NA and the focus graphs often fail. The
  warning says how many more steps reach 2 at each end short of it, the ends named by distance
  from the sign of `step_um`. It reaches the chart's first page.
- **The pool is uneven.** Areas covered by several placements count more, so a corner seen by one
  placement only is measured from that placement alone. That is still better than any one series,
  but a lens whose corners differ (tilt, decentering) gets their average weighted by coverage.

## Focus series (`strips.py`, `align.py`)
A series is read in two passes. The first reads every frame once and keeps small summaries: where
the sharp edges are, how sharp, and how each frame moved. From them each series chooses its
**sites**: points along its edges, each near its own focus. The second reads only the frames
those sites need and keeps a short **strip** of pixels across the edge at each site, in each
frame within its reach of focus. Everything else is measured from the strips: each edge in the
frames themselves, at its own best focus. Nothing blends the frames in focus or resamples them,
and measuring again works from the kept strips, not the frames.

Every size across an edge is in the **blur scale b**, the edges' own typical width at focus, and
every reach in focus in the **focus width W**, how far either side of focus their σ² doubles.
Both are measured in pass 1, so nothing depends on the NA given: a lens whose blur spans many
pixels, one that out-resolves the sensor, a step much finer than the depth of field, all fall out
of the same rules.

**Pass 1** (`pass1`), each frame in a process of its own:
- **Gray** (R, G and B by the luminance weights) from the frame as stored, and a pyramid of it at
  1, 1/2, 1/4 and 1/8 size.
- **Edge points** at each level (`edge_widths`): ridge pixels of the fine gradient, and at each
  the blur from the gradient at two scales (see Blur), in compiled loops (`kernels.py`). The
  ridge floor is 2 × the frame's noise (the robust spread of what a 1 px blur takes away) or
  0.1 × the 99.9th percentile of the fine gradient, whichever is higher: a frame mostly out of
  focus has soft gradients everywhere.
- **Kept per level:** per 16 px cell, its strongest edge's strength and the median σ² of its
  strong points (at least half that strength, a clean step); and the strong points themselves
  (place, normal, strength, σ²).
- **Comparisons.** Each frame is compared with the frames 1, 2 and 4 before it (`align.motion`,
  below), at full and at quarter size, on bands made as it was read (deleted once compared); the
  plausible ones are kept.
- **Kept** in `strips/pass1/` in the series' folder, with `pass1.json` written last (so a run
  cut short leaves none), reused when it matches: the frames' names and sizes (and their tone
  curve, if not linear) and pass 1's own settings.

**The survey** (`survey`), from pass 1's files alone:
- **A sharpness table:** per cell, per frame, its narrowest strong σ² (frames merged in groups
  past 256, so the table stays small however long the series).
  A cell's σ² in a frame counts only where its edge there is at least 0.3 (`FRAME_EDGE_REL`) of
  its strongest in any frame: far from a cell's focus a frame has only noise, whose ridges are
  narrow and faint, and a series that runs on far past focus (the usual stack settings) has
  many such frames; without the rule they would set b, W and the rough focus.
- **The working level** is the finest whose strong cells' narrowest σ is at most 4 px: a lens
  whose blur spans many pixels is worked on a smaller copy of each frame, where its edges are a
  few pixels wide. b is their median narrowest σ there.
- **Each cell's rough focus** is its narrowest frame, refined by a parabola through its
  neighbors; W is the strong cells' median half-width through focus (where σ² first rises past
  twice its least, or its least + 1 px² for the sharpest). A depth of field is about 2.4 W.
- **The motion** of every frame (below), from the comparisons at quarter size when the working
  level is a quarter or smaller, at full size otherwise.

**Sites** (`candidates`, `plan_sites`): each usable cell's strong edge points in the frame
nearest its rough focus, put into the reference frame, one per 2 px of the working level (the
strongest), at most 100 000. They come in an order that takes every cell's strongest first, then
every cell's second, and so on, so any number from the start is spread as evenly as the cells
allow. A measurement shares 100 000 sites among its series by their candidates and each takes
that many from the start of its own order: a series' strips depend on it alone, and are reused in
any measurement it is part of. Each site's frames are those within 3 W of its rough focus, on one
grid of frames for the series (a stride, so no site has more than 24).

**Pass 2** (`pass2`) reads only the frames some site needs (a series that runs on far past focus
reads none of the rest), in parallel, and keeps each site's strip in each of its frames: the
pixels nearest its normal line out to ±20 b, three across, as they are (`kernels.band_sample`;
nothing is interpolated: each pixel's distance from the edge is known from the site's place and
the frame's motion). Three across: stepping one pixel at a time along the line's major axis, the
pixel nearest the line in that column (or row) and the one either side of it in the same column
(or row). The three are not averaged: every measurement below (the edge fit, the line spread, the
MTF profile) takes each of the strip's pixels as a sample at its own distance along the normal, so
a strip is about three samples per pixel of distance, and on a slanted edge the side pixels fall
at other distances, between the middle ones'. Kept as one file (`strips.npy`, half floats) with
`strips.json` written last, reused when the frames and sites match.

**Each edge at its own focus** (`analyze`), from the strips alone:
- **An edge in each strip and color** (`kernels.strip_fits`): a blurred step lo + (hi − lo)
  Φ((d − c)/s) fitted to its pixels by their distance d along the normal, over |d − c| up to 4 s
  (at least 2.5 b); a fit whose residual is over 0.2 of its step isn't used. Gray's σ² is the
  colors' by their share of gray's step.
- **Its focus**, per color and for gray (`kernels.focus_fits`): the parabola σ² = σ0² + g (z − v)²
  through its strips within 2 W of its narrowest, each weighted 1/σ⁴ (a width is known to a share
  of itself; and well off focus a thin stroke's fitted width balloons, faster than any parabola,
  which with equal weights would pull the vertex down, below zero on text). v is the focus, σ0²
  the blur there and g how fast it grows. An edge narrowest in the series' first or last frame, or
  whose vertex lies outside its strips, has no focus; the share of strong edges like that is
  reported (a note above 2 %).
- **Strong and a step.** An edge's strength at its narrowest must be at least 0.1 × the 99.9th
  percentile of the series', and gray's rise across it at least 0.2 × the 90th percentile of the
  series' (the rule `mtf.clean` applies to the profiles): flat areas' noise is no step.
- **The NA** is measured from the line spreads next (see Magnification and NA); the depth of
  field it gives sets the off-focus gate.
- **Off focus.** Something that isn't the target's surface (dust, a reflection, the faint ring
  beside a defocused edge) can still be found sharpest in a frame away from the surface. So each
  edge's focus is compared with its area's: per area of 1/16 of the frame diagonal, the median
  focus of the edges in it and the 8 areas around it, weighted by their strength squared, so the
  strongest edges decide. An edge more than one depth of field from it is left out, without a
  note: some dust is always there. Astigmatism can bring
  edges facing different ways to focus depths of field apart in the outer field, and an area's
  median follows whichever kind is stronger there, so first each edge's focus is taken less what
  its direction adds: the astigmatism terms of one robust fit to the series' edges, a plane, ρ²,
  ρ⁴, and cos 2a and sin 2a each times ρ² and ρ⁴ (a the angle of the edge normal to the radius;
  `curvature.smooth_focus`). Edges are then compared as if all faced one way. Dust and the faint
  ring beside an edge are still far from where an edge of their direction comes to focus.
- **Core blur:** each edge's fitted σ0² at focus, at full size. The fitted widths through
  focus find the edge's best focus; the width at focus goes into the core blur field used for
  correction. It is not the blur plotted on the chart, which comes from the edge profiles below.
  Only from a clean step: an edge whose fit at focus leaves more than 0.05 of its step (long
  tails, coma, a neighbor in the window) gives no core blur, profile or color shift, though its
  focus still counts. That limit, and the flatness limit `mtf.clean` puts on each profile (0.04
  of its step), are for sharp edges, whose best tenth fit within about 0.02 (`SHARP_RMS`). A
  series whose best tenth fits worse (heavy diffraction at small apertures, or noise) has both
  limits multiplied by that fit over 0.02 (`strips.fit_relax`), so its softer edges still count;
  sharp series are unchanged. The same goes for the limit on a strip's per-color edge fit (0.2),
  per color: red's fits are the worst in dim light, and a gray strip needs all three colors.
- **Lateral CA:** red's and blue's fitted centers less green's, in the strip nearest gray's
  focus, where each color's fit is good.
- **Edge profile for MTF50:** the sampled brightness across an edge, not an MTF curve. Many
  profiles are pooled to measure MTF50 and the blur plotted on the chart. In the strip nearest
  the series' focus surface (below), each color's pixels are binned by their distance from that color's own center
  (so lateral CA, which is easily corrected, doesn't count), scaled 0 to 1 between its own
  levels, times its share of gray's rise, and averaged in 193 bins out to ±24 px (0.25 px
  apart), or for soft edges out to ±10 × their blur scale b, as far as the lens's slowly falling
  tails matter (`mtf.grid`; one window for a whole measurement, set by its softest series;
  `kernels.strip_profiles`). The colors are kept apart: a strip has about one pixel of each
  color per bin, and the bins a color leaves empty are filled once many profiles are pooled
  (`mtf.fit_profiles`), where the three are added. A profile with any sample beyond 1.5 of its
  rise isn't clean: its levels nearly met, and scaling between them blew it up. Each carries the
  blur it has from its strip's frame being up to half a frame from the surface, r (z − k)², r the
  series' median growth of σ² per frame², which the MTF50 fit takes off.
- **The focus surface** (`_focus_surface`): a tilted plane plus ρ² and ρ⁴ about the frame's
  center, fitted to the valid edges' gray focus and again without those over 3 robust sigmas
  from it; five terms, so it is stiff. A target is flat or nearly, so the edges' own focus
  differs from it only by noise, the lens's field curvature (which the surface follows) and
  its astigmatism (the surface lies between the two foci). The blur profiles are taken on it,
  as a stack takes each place from one depth: an edge at its own focus would leave out the
  blur astigmatism gives across it, and noise in its own focus would take it a little off
  the true one. Every edge at a place then reads the same blur spot along its own normal,
  which is what the field model's radial and tangential split assumes. An edge whose strips
  don't reach the surface gives no profile. The console says how far the edges' own focus
  scatters about it. (The core blur, the lateral CA and the focus samples stay at each
  edge's own focus.)
- **Each color's focus** is its own parabola's v, at the same edge as gray's, so what is common to
  the three (tilt, focus travel, the target's shape) cancels in axial color. The focus samples
  for the field curvature leave out sites within 8 b of an edge at more than 30° to theirs: at a
  checkerboard's corner a strip crosses both edges, and its focus is neither's.
- **A single image** is a series of one frame: every site's one strip gives its edge, blur,
  color and profile, with nothing taken back to focus and no focus samples.
- **Not corrected:** continuous capture (video while the focus moves) smears each frame over the
  focus it traveled during the exposure. That adds a little to the blur and is left in.

**Memory and processes.** Passes 1 and 2 read frames in processes of their own, as many at once as
cores and the free memory (less 1 GB for everything else) allow, about 48 and 24 bytes per pixel
of a frame in flight; one pool serves every series of a measurement. Each process writes its own
files, so the result is the same however many run. Each runs numpy's linear algebra on one
thread: it sets aside memory for every thread it may use, over half a gigabyte a process on a
large processor, and nothing here needs it. The processes are started fresh (`spawn`) on every
platform: a forked child of a process whose OpenMP threads (OpenCV, the compiled loops) are
running can hang, as it does on Linux.

**Lining up** (`align.py`). A frame's motion is a shift and a scale about the frame's center (a
stage drifts; a stage moved by hand jumps; a lens that isn't telecentric changes its scale with
focus); no turn: nothing in a focus series turns the image short of a twisted stage, and fitting
one only adds noise.
- **A comparison** (`align.motion`) is Lucas–Kanade on gray halved and band-passed (3 to 9
  halved px: coarse, where reading between pixels and a central-difference gradient are nearly
  exact; finer, they bias the motion by a few hundredths of a px), from a start by phase
  correlation at an eighth of the size (for a jump), at the strongest 5 % of gradient pixels (at
  most 400 000) of **both** frames, each read at its own pixels and in the other frame where the
  motion puts it. Points of one frame alone, read half the motion each way, would sit to one
  side of their edges after a jump, where the change of focus between the frames reads as
  motion; and with both frames' points the smoothing of interpolation pulls both ways alike.
- **False matches.** A comparison moving the frame more than 3 % of its width, scaling it by more
  than 3 % (one that pins the scale down, below; the scale line sets the others'), or leaving more
  than 0.6 of it unexplained (true matches leave under 0.45) is a false match and left out
  (`align.plausible`): a grid can match itself a square away. Only comparisons no more than a
  depth of field apart are used (`align.gaps`: 1 and 2 at a DOF/2 step; frames further apart in
  focus look too different to match).
- **The reference** is the frame at the median rough focus of the strong cells (the survey, above):
  the middle of where the target is in focus.
- **The scale** is a straight line across the frames (`align.scale_slope`): breathing is in
  proportion to the defocus. Its slope is the median rate from the comparisons whose frames are
  both within two depths of field of the reference (or two frames, if more), where most of the
  target is sharp: further out a steep target's sharp band sweeping across the frame reads as a
  scale many times the lens's own. Only comparisons that pin the scale down count
  (`align.scale_info`: at least 0.1 of what they say about the scale is beyond what a shift says;
  a full checkerboard 0.15–0.5, a lone corner under 0.05, since scaling about a corner leaves both
  its edges in place, so the fit is free to explain the corner blurring with a scale); with none,
  no scale change. Each comparison is put on that
  line (`align.on_scale_line`), its shift moved to the best one at the line's scale (from the
  fit's normal equations), and left out if that moves the frame more than 3 %.
  Without a `step_um` (focus steps unknown or uneven, such as a focus ring's) the scale isn't a
  line over the frames: a comparison that pins it down keeps its own (`free` in
  `align.on_scale_line`), the path then solves each frame's scale, and nothing is held to a line.
- **The path** (`align.path`) is the motion of every frame that best agrees with the
  comparisons, by least squares reweighed six times (a comparison more than 2.5 typical misfits
  off the path is weighed down in proportion), so one false match that slips through moves it
  little. A frame no comparison reaches takes the motion of the nearest one that is. The largest
  motion is reported (the scale's included, at the frame's corners); the change of scale is not.
  On synthetic series the path is right to about 0.03 px over the whole frame, at most 0.06, with
  or without a jump of 9 px, and the change of scale it finds is 10–15 % short of the true one.

## Magnification and NA (`grid.py`, `aperture.py`)
**Magnification**, when the checkerboard's square size is given. In each series the edges at
focus fall on two families of parallel lines one square apart: sorted by their normal's direction
(the board's angle, the mean of 4× the edge angles), each family's points grouped into lines by
their distance along the normal, a parabola fitted along each line (distortion bends it), and
neighboring lines' spacing taken at the frame's center. Pooled over the series, the spacings
are fitted as s0 (1 + 3 d r²) in their midpoint's distance r from the center (a share of the
half-diagonal): s0 is the square at the center, so M = s0 × pitch / square, and d the distortion
at the corner as usually given (r imaged at r (1 + d r²)). A spacing over 1.5 × the median is
a line with no edges between two, and left out. Without a magnification given, a first one comes
from one frame's edge pixels (`measure._magnification_from`), to start from.

**NA**, from how fast edges blur with focus. The second-moment law: a beam's variance across its
axis is exactly a parabola in focus, whatever its aberrations or diffraction, its curvature the
spread of the light's directions through the pupil; pixel size, the frames' smear in focus and
axial color only add constants. So each sharp edge near the center (within half the
half-diagonal, at least a quarter as strong as the strongest) gives its line spread's variance in
each of its strips (gray's slope, binned every half px over the strip, ±20 b), the median at each
offset from its focus fitted with a + b k + c k²
over 2 depths of field either side (the NA being measured sets them, so it is iterated), and c,
for an evenly lit pupil with rays at their true angles, is (−1 − ln(1 − NA²)/NA²)/2 per µm² of
focus (NA²/4 for a small NA). An unevenly lit pupil (light that doesn't fill the aperture, a
tube lens that clips it) reads as the evenly lit NA with the same spread: the working NA, which
is what sets the depth of field. Each series' fit sets its own depth of field for its gates
(the off-focus test); the set's NA is the series' NAs' median,
weighted by their edges at focus, with the measured magnification. It needs the series to reach
about 2 depths of field past the center's focus either side, and edges that are sharp at
focus: an edge whose line spread at focus is over 8 u² (u = λ / (2 NA), in px, from the NA
being measured; text printed on paper, about 19 u²; a chrome board's edges 1 to 7, the dust and
texture beside them 25 and more) has tails past the window, which cuts more of its growth the
wider it is, so each such edge is left out, and a series whose central edges are mostly soft
isn't used for the NA (a note says the target is too soft). The window cuts a perfect lens's
long diffraction tails, so it reads less than the true growth: 0.932 of it through ±7.5 λ/NA
(`WINDOW_SHARE`), from a wave-optics simulation of an evenly lit circular pupil with the exact
defocus phase (0.932 ± 0.003 from NA 0.055 to 0.6). The strips' window is in b, not in λ/NA, so
its share depends on the lens: from 3 to 12 λ/NA the NA it reads runs from 0.936 to 1.014 of the
true one (`WINDOW_READ`, the same simulation, within 0.012 from NA 0.14 to 0.42), which the fit
takes out at the window it had; a test reruns both. The working NA often reads a little
under the published one, from the lens system itself (a light that doesn't fill the aperture, a
tube lens that clips it), not from the measurement.

**Used: the working values for every result, the nominal ones for labels.** The working
magnification is the one measured from a checkerboard, else the one given; the working NA the
one measured from the focus series, else the one given; without either the measurement stops
and says why (`Optics.magnification`, `Optics.na`, stored as `lens.magnification` and
`lens.na`). Every result is worked out at them: every conversion between the sensor and the
subject, the depth of field (the focus graphs' unit and the right-hand scales they head, the
focus fit's thresholds), the working f-number, and the diffraction limit wherever a result is
checked or held against it (the MTF fit's floor at the center, the "sharper than the predicted diffraction limit"
check, the correction's limits, the lateral CA graph's least height). The nominal values (as
given, else the working ones: `Optics.nominal_magnification` and `Optics.nominal_na`, stored as
`lens.nominal_magnification` and `lens.nominal_na` when given) only label the lens (the legend),
draw the blur graph's diffraction line, and are what the summary and the console give the
measured values as a percentage of. The profile's `measured` section keeps the values with the
ones given, how each was found, the working f-number, the depth of field, the distortion, the
center blur and the capture (series, frames, edges).

## Field curvature (`curvature.py`)
Where each color comes into best focus across the frame: the field curvature, the axial color
(longitudinal CA) on top of it, and the astigmatism (where edges facing different ways focus),
from the focus samples of every series, with `step_um`.

**Fit.** A sample is used where its focus is measured reliably in all three colors: the parabola
through focus found it (strips on both sides of it, narrowest in neither end frame; see Focus
series) and its standard error is at most 0.25 of a depth of field (`MAX_FOCUS_ERROR_DOF`).
Where in the series it lands doesn't decide: a rule by place, such as leaving out samples within
a few frames of either end, leaves out a tilted target's corners, more of one kind of edge than
the other where astigmatism splits them, and on a short series nearly everything. Frames taken
while a rail gets up to speed read too deep, so they are best left out of the series. Samples are also left out when focused more than
one depth of field from their series' smooth focus for an edge of their direction (a plane plus
ρ², ρ⁴, and cos 2a and sin 2a each times ρ² and ρ⁴, fitted robustly to all of them;
`curvature.smooth_focus`): dust or debris on a target sits at another height,
comes into focus frames away from the surface around it, and would pass for an edge of the
lens. Without the direction terms, astigmatism over two depths of field would put a whole kind
of edge more than one from the focus between the kinds, and leave it out. Heights are frames ×
step, in µm at the subject; with frames running away from the lens, negative is the subject
closer to the lens.
- **Astigmatism**, from green: edges whose normal runs along the radius run around the center
  and are sharp at the tangential focus T; those square to it point at the center and are sharp
  at the sagittal focus S. An edge at angle φ to the radius is sharp at cos²φ·T + sin²φ·S (its
  blur along its normal is that blend of the two), which is M + (A/2)·cos 2φ with M = (T + S)/2
  and A = T − S. One robust fit over every edge, each counting by how much its direction tells
  the two apart: M and A each b ρ² + c ρ⁴, zero at the center. Taken up alongside, and not
  reported: a plane per series (1, u, v: the target's tilt, a rolling shutter's lag during the
  focus travel); focus that varies around the field the same way in every series, which no tilt
  plane takes up ((u, v)·ρ², u² − v², 2uv, and those two times ρ²); and sin 2φ·(b ρ² + c ρ⁴),
  astigmatism whose axes aren't along and across the radius, which a centered lens doesn't have
  (whether what it finds is the lens or the measurement isn't known yet). A saddle (u² − v²)
  and the field curvature can't be told apart where a frame wider than tall has its outer
  field only at the sides, so M comes from the same fit without the saddle's two terms; A goes
  with cos 2φ, so a saddle can't pass for it, and its fit has all of them. Astigmatism keeps its
  sign and doesn't fall toward the corners; where noisy edges would have b ρ² + c ρ⁴ bend back, the
  fit is repeated without the ρ⁴ term of A. The fit uses all
  edges together, without rings or pairs, and needs at least 50 edges clearly of each kind
  (cos² or sin² of φ at least 0.75).
- **Astigmatism dots** check the curve and don't make it: per ring (8 rings out to the 98th
  percentile of the samples' ρ), a robust fit of M + (A/2)·cos 2φ to what each curve's fit
  leaves of green (A from the one, M from the other). A ring is kept with at least 10 edges clearly of each kind and its T − S
  known to 0.05 of a depth of field (its standard error from the fit); the others get no dot,
  so the graph shows astigmatism where it can be measured. Dots that wander off the curve
  point to a measurement that isn't steady.
- **Field curvature** = (T + S)/2: the focus that is best for edges of every direction, whatever
  mix of directions the target has; its dots are the mean of each ring's T and S. With too few
  edges of either kind, green over all the samples instead: a plane per series plus b ρ² + c ρ⁴
  shared by all, dots the ring medians.
- **Axial color:** red − green and blue − green at the same sample, each fitted as
  a + b ρ² + c ρ⁴ and added to the field curvature. Tilt, focus travel and the target's own shape
  are common to the three channels and cancel exactly, so the axial color is the cleanest number
  here. Dots: each ring's median difference added to its field curvature dot.

**In the profile** (`focus`, optional): the curves on a radius grid in mm on the sensor, depths
in µm at the subject (red, green, blue, tangential, sagittal), the ring dots, the focus step
(`step_um`, its size), the depth of field, and the number of series and samples. It doesn't scale with the
image size, so it is stored as it is. **On the chart** (see Chart) every lens gets one curve per
graph, a size: Astigmatism |tangential − sagittal|, Axial CA the furthest-apart pair of the three
colors, Field Curvature |green|. They read as a fraction of the lens's depth of field (λ/NA²): that answers how fine a focus step must be, and compares magnifications directly (at the
subject a 2x's depths dwarf a 20x's; on the sensor, where depth scales by M², less so, but NA
still differs). The right-hand scale is the same as a depth at the subject: one depth of field
there is λ/NA², in µm, which relates to the thickness of the subject's features. The graphs
reach at least one depth of field (`chart.MIN_DEPTH_TOP`), however small the values: well under
one is mostly noise, which drawn large looks like shape.

## Lateral CA
**Model.** For each channel C in {R, B} against G, sample C at x + s(x), where

    s = (k1 + k3·ρ²)·u + (tx, ty)

- u is the position relative to the image center divided by the half-diagonal R, and ρ = |u|.
- k1, k3, tx and ty are in px; k1 and k3 are the shift at ρ = 1.
- That's 4 numbers per channel. A cubic radial term is needed: scale-only, scale + offset and
  affine models leave much larger errors at the corners. The offsets are real centering error.

**Fit: from where the colors' edges sit** (`ca.fit_edge_shifts`). At an edge with unit
normal n only the part of s along n can be seen: the channel's edge sits n·s further along the
normal than green's. That is linear in (k1, k3, tx, ty): n·s = k1 (n·u) + k3 ρ² (n·u) + tx nx +
ty ny. One robust linear least squares (Huber, 8 passes) over every edge with both colors'
edges (see Focus series), all series together. The edges are measured in gray's sharpest
frame, where red and blue are a little out of focus (axial CA); a symmetric blur doesn't move an
edge's center. The fit leaves 0.03 px or less when re-run on its own correction.

**CA correction is best effort.** After demosaicing, the channels are already mixed, so no warp
aligns them exactly, and the measured shift can depend somewhat on the frequency band.

**Correction.**
- **G is never touched.** Only R and B are resampled, with `cv2.remap(INTER_LANCZOS4,
  BORDER_REPLICATE)`. Where a plane shrinks, the edge pixels are replicated, so the image keeps its
  overall magnification.
- **Lanczos**, because bicubic resampling loses measurable sharpness.
- **After stacking.** Correcting once after stacking is sharper, and resamples one image instead of every frame. Experiments have shown similar results to
correcting every frame before stacking.

**Reporting.**
- The furthest-apart pair of the three colors' radial shifts (`chart.furthest_apart`): with
  R = k1R·ρ + k3R·ρ³ and B likewise, shifts from green, max(|R|, |B|, |R − B|) px, converted to µm
  at the subject (× pixel pitch / magnification), drawn as a curve. |R − B| alone would read red
  and blue shifted alike, both off green, as none. Axial CA takes the furthest-apart pair the
  same way.
- Dots per ring (`ca.ring_shifts`): each channel's shift less the model's centering offset, fitted
  as a radial shift times n·û (û the unit radius) over that ring's edges alone (at least 100), so
  the dots show how far the smooth model is from the data; a dot is the same furthest-apart pair
  of its ring's R and B. The rings run out to the CA's own reach, the 99.5th percentile of its
  edges' radii (`Profile.ca_rho_max`, stored as `chart.ca_max_radius_mm`), whether or not the
  blur was measured.
- There is no "after correction" curve: it would only show what can't be measured.
- The offsets are reported separately as a centering number.

## Blur: reporting and correction

**System blur.** Blur is everything that blurs the image at best focus: optics, glare, dirt,
sensor and demosaic. The target's own softness adds to it. It is the blur of a gray subject
in a focus stack: each edge is measured in gray (the brightness) at the focus where gray is
sharpest there, as a stacker picks the sharpest focus pixel by pixel. Red and blue come to focus
a little apart (axial CA), so at that focus they are a little soft, and that counts, as it does
in a stack. Lateral CA doesn't: each color's edge is lined up before they are added, as a
correction would. Astigmatism mostly doesn't either, as an edge gets the focus where it is
sharpest, as in a stack; its cost to fine features, which mix directions, is the Astigmatism
graph. The chart reports blur from MTF50 of pooled edge profiles; sharpening uses a separate
core blur field from the fitted edge widths. Both are described below.

**Finding edges: gradient ratio at two Gaussian scales**, evaluated at every edge pixel, in
pass 1 (`strips.edge_widths`): which pixels are edges, how sharp each is, and so the sharpness
table, the working level, b and W (see Focus series). Prior art: Zhuo & Sim 2011 (defocus map
from a single image); van Zwanenberg et al. (natural-scene SFR). For a blurred step whose blur
along the edge normal is σ:

    |∇(I*G_a)| / |∇(I*G_b)| = sqrt(σ² + b²) / sqrt(σ² + a²)

- Contrast, shape, gray level and lighting all cancel.
- a = 1 and b = 3 px. Each effective variance gets +1/3 px² for the central-difference stencil.

**Edge pixels** (`kernels.ridges`, `kernels.widths`; `blur.ridges` for one frame's
checkerboard):
1. Gradient magnitude at scale a; normal direction from scale b.
2. Keep only ridge maxima along the normal (`cv2.remap` of the magnitude at ±n).
3. Keep pixels above 0.3 × the 31 px local maximum (`cv2.dilate`), above 8 × the image's
   gradient MAD, and above 0.1 × the 99.9th percentile of the gradient (both statistics from
   every 4th pixel each way). The last one is for targets with large flat squares (a
   checkerboard): there the MAD is just noise, and faint features in the flat areas (dust,
   seams) would give "edges" with random normals that pull the fit's blur down.
4. Peak values from a log-parabola through the samples at −n, 0, +n (exact for a Gaussian profile).
   Scale b is sampled at the same sub-pixel point.
5. Keep σ² in (−1, 100).
6. **Step check.** Repeat the ratio at a middle scale (2 px) and compare the width from scales
   (1, 2) with the width from (2, 3). A blurred step gives the same width from any pair; a speck
   or thin line does not, and reads too sharp. Keep an edge only if the two agree within 35 %.

In pass 1 the floor of step 3 also comes from the frame's noise (see Focus series).

**Core blur.** Each edge's σ² is that of the blurred step fitted to its strip at its focus (see
Focus series): the step's core, out to 4 σ either side. The core blur field is fitted to them.

**Field model**, linear in its parameters. Each edge gives:

    σn² = σr²(ρ)·cos²φ + σt²(ρ)·sin²φ + t1·(nx² − ny²) + t2·2·nx·ny

- φ is the angle between the edge normal and the radial direction.
- σr² = a0 + br·ρ² + cr·ρ⁴ and σt² = a0 + bt·ρ² + ct·ρ⁴. The two share a0, so the kernel is round
  at the center.
- t1 and t2 form a constant, trace-free **target stretch**: elongated printed dots and
  directional toner spray. It is fitted and then dropped. Only the stretch can be separated from
  lens blur, not any isotropic softness of the target.
- Fitted by robust linear least squares (Huber IRLS, 8 passes).

**Bounds**, from the NA:
- Diffraction σ_d ≈ 0.21·λ/NA at the subject, converted to px as × mag / pixel pitch.
- **Correction** clamps σr and σt to [σ_d, X·σ_d] with X = 5. The model is held flat beyond the
  largest radius that had edge data, and σ_d is at the working NA. If the fit fails (too few
  edges), the profile has no `blur` section and correction assumes diffraction only at the
  working NA (`blur.diffraction_only`), and warns.
- **Reporting** is unclamped:
  - values above X·σ_d are flagged as beyond the correction limit;
  - values below σ_d trigger a warning, which usually means wrong NA, magnification or pixel pitch.

**Reported blur (MTF50, `mtf.py`).** Blur = 1 / (2·MTF50), in µm at the subject (MTF50 in cycles
per µm at the subject): the width of the thinnest line the system shows at 50 % contrast. It is a
plain unit conversion of the standard MTF50 (MTFMapper reports it; blur µm = 500 ÷ (lp/mm at the
sensor × magnification)), exact for any blur shape. Its other readings: for a Gaussian blur it is
2.67σ with σ = sqrt(ln 2 / 2) / (π f50), 4 % above the edge's 10–90 % rise (2.56σ); for an ideal
lens it is 0.62 λ/NA, the Rayleigh figure most manufacturers quote (some catalogs instead give
the cutoff period λ/(2NA), where contrast reaches zero, which is 19 % lower). The field model
works in σ throughout; only the display factor is 2.67. It is the whole-system MTF50, the
target's own softness included, so compare setups measured on the same kind of target. The chart
shows the blur of all edges, whichever way they face.
- **How, for any target.** Every edge gives a profile of gray across its edge from its
  strip at focus, 48 px wide or ±10 b for soft edges (raw pixels in 193 bins, each color centered on its own edge, see Focus
  series), so a rough or curved edge does not smear. Profiles whose contrast is under 0.2 × the
  90th percentile, whose step fits worse than 4 % of its contrast, or with a sample beyond 1.5 of
  their rise are dropped (`mtf.clean`). A window narrower than the tails reads the blur too
  low (an ideal lens's edge of 17 px blur, 10 % low in ±24 px), which is why it scales.
  The profiles are averaged by (radius ring, angle of the edge normal from the radius: 8 × 4
  groups), and the MTF50 of each average is read off (Tukey-windowed LSF, finite-difference
  response undone), divided by the window's gain (below); each group's σ² less its profiles'
  mean `defocus2`. Aligning on each edge's own center is what lets curved and ragged edges, such
  as dots, work.
- **The window's gain** (`mtf.window_gain`). Even scaled, a profile is only so long and the LSF's
  outer half is tapered, so the slowly falling tails of diffraction are partly cut: that raises
  the middle frequencies, and an ideal lens's edge reads 0.7 % (λ/NA of 2 px) to 4 % (12 px
  and more) sharp. The gain is that overreading, from an ideal lens's edge at the working NA
  over a square pixel, read through the same window and sampling; every group's MTF50 is
  divided by it. Every lens has at least diffraction's tails, so it never makes a blur read
  soft; an aberrated lens's heavier tails (0.15–0.3 wave of spherical aberration, 0.2 wave of
  astigmatism, in a wave-optics simulation) still read 0.2–1.5 % sharp.
- **Field.** The groups are records (ρ, cos² of the angle to the radius, σ², count). The model is
  the usual σ² = a0 + bρ² + cρ⁴, radial and tangential sharing a0, with no target-stretch term:
  whatever the target does to the blur is part of the measurement. The radial-minus-tangential
  coefficients are held towards zero (ridge, a twentieth of the data's own curvature), so where
  the edge directions cannot reliably distinguish radial from tangential blur, the fit does not
  produce an exaggerated split. For example, a checkerboard aligned with the image has both
  edge directions at 45° to the radius along the diagonals through the center. The field model
  keeps radial and tangential apart for the edge map's edge colors and as a fallback; the
  chart's dots and curve don't come from it.
- **Dots** (`mtf.ring_dots`): per ring, the profiles of each of the four direction groups (by
  the angle to the radius) are averaged, and the groups with at least 20 profiles averaged with
  equal weight, so an uneven mix of directions doesn't lean the dot toward one; the MTF50 of
  that, divided by the window's gain, less the groups' mean defocus². A ring needs 100
  profiles. A checkerboard's two edge families balance anyway, so its dot is the average of
  radial and tangential blur at any angle of the board, and every ring with edges gets one: no
  direction is needed. Their mean MTF's 50 % point lies between the two directions' blur, near
  their root-mean-square.
- **Diffraction line.** The σ whose MTF50 equals that of an ideal circular lens of this NA
  (MTF 0.5 at 0.405 of the cutoff 2·NA/λ). Shown as blur it is 0.62 λ/NA.
- **Two measures.** The core σ (each edge's fitted step) sees the core of the blur, narrower than
  MTF50 on the same lens (more so where the target is soft), and little of the target's faint edge
  fringe or the blur's far tails. The profile keeps it as `blur`, which is what `-correct` undoes;
  `mtf50` is for reporting.

## Light falloff (`brightness.py`)
How the light falls off toward the edge of the frame: the lens's vignetting and the evenness of
the light together, from a flat field: frames of an even white, far out of focus, in the measured
folder's `light/frames` or `light` (`settings.find_light`; never a focus series), at the target
frames' size. The target's own images don't measure it: their bright areas, picked out between
the target's features, read the light falloff high, most at the corner, where it falls fastest.
Stored as the profile's optional `brightness` section (`from: "flat field"`): ring radii in mm
on the sensor, values relative to the peak of the curve through them, with the curve, a map and
the light's center.
- **The flat field** (`flat_frame`, `flat_field`): each frame's gray (the mean of R, G, B) 16
  times smaller (INTER_AREA), a 5 px median of that (dust on the sensor, hot pixels), scaled to
  its own median (exposures can differ); the frames' mean.
- **Rings:** 24 of equal area about the frame's center, each its median.
- **The curve** (`curve`): a cubic smoothing spline through the rings in r², not r (a lens's
  light, cos⁴ and the vignetting of its stops, is smooth in r², which leaves the curve flat at
  the center; and the rings, of equal area, are even in it): B-splines on 12 even intervals of
  r², least squares, with a penalty SMOOTH = 1.5 (times the rings per interval) on the second
  differences of their weights. A hard vignette, falling from 90 % to nothing over the outer half
  of the rings, is still followed. The rings are scaled so the curve's peak is 1: the brightest
  ring alone isn't the reference (it may sit a percent or two under or over). The curve is
  stored sampled out to the corner (65 points), which the chart draws and the correction applies.
- **The map:** the light over the frame, 64 cells across, which the chart draws under the
  Relative Illumination graph (`charts/<name>.light_maps.png`), with contours every 10 %, the
  frame's center and the light's.
- **The light's center** (`light_center`): the center of a light round about it, a polynomial
  of 5 terms in the squared distance from it, fitted to the map where it is at LIT or more
  (variable projection: least squares over the center, the polynomial solved linearly at each).
  A tilt in the white's own lighting is indistinguishable from an offset, so it reads as one.
- **Too dark to measure** (`lit_radius`): where the curve first falls under LIT = 0.25 of its
  peak, see Several series.
- **Correction** (`-correct=light`, and first in `-correct`): every channel times
  1 / relative(r), relative(r) the curve, as on the chart, held at the outermost ring beyond it
  and never under LIT, so the gain stops at 4: that dark, the image holds mostly noise. One gain
  for all three channels, so color is kept. A profile whose light wasn't measured from a flat
  field leaves the light as it is.

## Deconvolution (`deconv.py`)
- **Kernel.** Every pixel has its own elliptical Gaussian with its long axis radial:
  K(i, j) = exp(−½(a·i² + 2b·i·j + c·j²)), from σr²(ρ) and σt²(ρ) of the profile's core blur,
  held between σ_d and X·σ_d. The radius is clamped to the largest measured radius.
- **Support and taper.** Support radius R = min(32, ceil(4·σmax)). A smoothstep taper on d² runs
  from min(3·σmax, 0.75·R)² to R². Edges use BORDER_REFLECT_101.
- **Normalization.** 1/Σ of the unrotated kernel, tabulated at 256 points linear in ρ² and
  linearly interpolated.
- **Operators.** Forward: (Hx)(p) = Σ_k K_p(k)·x(p+k). Exact adjoint: (H'y)(q) = Σ_k K_{q+k}(k)·y(q+k),
  where each tap uses its source pixel's kernel and normalization.
- **Richardson-Lucy on luma** (mean of R, G, B, clamped ≥ 0). Start from est = obs, then 3
  iterations (`-iterations`) of: est ← est · H'(obs / H·est). Division by 0 gives 0.
- **Gain applied to all three channels**, which keeps the hue:
  - gain = clamp((sharp + floor) / (plain + floor), 1/limit, limit);
  - C *= clamp(1 + amount·(gain − 1), 1/limit, limit);
  - floor = 0.015, limit = 2.0.
- **amount(ρ)** = strength · σrms(ρ) / σrms(0), with σrms = sqrt((σr² + σt²) / 2). `-strength`
  defaults to 1.5.
- **Implementation.** numba `@njit(parallel=True)` per-pixel loops.

## Profile (`lenstuner-profile/3`, JSON)
Everything is in real units on the sensor: shifts and blur widths in µm, radii in mm. A profile
belongs to a lens, not to an image size.
```json
{
  "format": "lenstuner-profile/3",
  "made_by": "LensTuner 0.9.0",
  "name": "the output's name",
  "lens": {"magnification": 10.08, "na": 0.266, "wavelength_um": 0.55,
           "nominal_magnification": 10, "nominal_na": 0.28},
  "measured_on": {"sensor_mm": 35.64, "width_px": 8192, "height_px": 5248},
  "radius_mm": 21.16,
  "lateral_ca": {
    "R": {"k1_um": -5.63, "k3_um": -1.20, "tx_um": -0.41, "ty_um": -0.28},
    "B": {"k1_um": 2.45, "k3_um": 4.19, "tx_um": 0.62, "ty_um": 1.29}
  },
  "blur": {
    "sigma2_radial_um2": [47.9, 22.7, 151.4],
    "sigma2_tangential_um2": [47.9, 9.5, 37.9],
    "max_radius_mm": 20.1,
    "target_stretch_um2": [0.0, 0.0],
    "diffraction_sigma_um": 4.13,
    "fit_ok": true
  },
  "mtf50": {"...": "the same keys as blur, by the MTF50 rule; this is what the chart plots"},
  "chart": {"blur_bins": [[2.1, 7.0], ["..."]],
            "ca_bins": [[2.1, -0.4, 0.2], ["..."]], "ca_max_radius_mm": 20.3},
  "warnings": ["the NA couldn't be measured (...)"]
}
```
- **Lens.** `magnification` and `na` are the working ones, which every result is worked out at
  (measured, else as given); `nominal_magnification` and `nominal_na` are the ones given, kept
  only when given, which label the lens and draw the diffraction line. A profile that has them as
  `lens.published_na` and `measured.magnification_given`, as older ones do, reads the same.
  `diffraction_sigma_um` in each blur section is at the working NA, as the correction's limits.
- **Chart bins.** `blur_bins` is (radius mm, σ µm), by the MTF50 rule, of all edges in each ring;
  `ca_bins` is (radius mm, R shift µm, B shift µm), the radial shift against green. Both use the
  same eight rings between 0 and the outermost edges (`blur.ring_edges`).
- **Optional sections.** `focus` (see Field curvature) and `brightness` (see Light falloff), in mm
  on the sensor and µm at the subject; neither scales with the image size, so each is stored and
  read as it is. `blur` and `mtf50` are each written only when measured (`fit_ok` is then always
  true; an older profile's diffraction-only section, with `fit_ok` false, reads as absent):
  without `blur` the correction assumes diffraction alone at the working NA, and without `mtf50`
  the chart has no blur graph or map. `warnings`: what the measurement warned of that matters to
  reading it (the chart's first page shows them). `chart.ca_max_radius_mm`: how far out the
  lateral CA was measured (older profiles: the MTF50's reach).
- **Basis.** ρ = r / `radius_mm`, with r the distance from the image center on the sensor and
  `radius_mm` the half-diagonal of the measured frame, which keeps the polynomials well
  conditioned. CA shift = (k1 + k3 ρ²)·u + t with u = position / `radius_mm` (vector, so
  |u| = ρ).
- **Image-plane units, not subject units.** The values are on the sensor; divide by the
  magnification for µm at the subject (the chart does). `measured_on` is provenance and the default
  sensor width for `correct`.
- **In memory** a `Profile` is the same profile worked out in px for one image (coefficients in px,
  ρ against that image's half-diagonal). `Profile.for_image(width, height, sensor_mm=None)`
  re-expresses it for another image: pixel pitch p = sensor_mm·1000 / width; with λ = (this image's
  half-diagonal in mm) / `radius_mm`: k1_px = k1·λ/p, k3_px = k3·λ³/p, t_px = t/p,
  σ²_px = [a0, b·λ², c·λ⁴]/p², ρ_max = `max_radius_mm` / this half-diagonal, σ_d,px = σ_d/p. Round
  trips are exact.
- **Beyond the measurement.** A frame that reaches past `max_radius_mm` is allowed (the blur is
  held at its outermost value) and `correct` warns. The CA polynomial is extrapolated.
- **Limits of the real-unit idea.** The measured blur includes the sensor's own pixel aperture,
  demosaicing, so it is exact only for the camera it was measured
  with; for another pitch the optics part carries over and the sensor part does not. The image is
  assumed centered on the optical axis.

## Chart (`chart.py`)
- **Summary** (`summary.py`), the first page: the title, the user's note (`notes.md` or
  `notes.txt` in the measured folder, or for `-chart` the chart's folder; plain text or simple
  Markdown: `#` headings bold, `-` bullets, the rest wrapped; cut at about 3.6 in), then a table
  with one column per lens: magnification (and its share of nominal when measured from a
  checkerboard), distortion at 0.7 field when measured, the working NA (its share of nominal
  when measured, else "nominal") with the working f-number and depth of field under it in
  small type, line for line with their names under the row's (they follow from the NA, so
  they aren't rows of their own), the blur at the center (under it, "% of nominal": its share of the Blur graph's
  Diffraction Limit line, a perfect lens at the nominal NA; then the same in the pixels it was
  measured in, each lens its own camera's; see
  Center blur), and lateral CA at 0.7 field as a share of blur when available. It also marks a
  monochrome profile. Rows for measurements that aren't available are omitted. The same table is
  used for one lens, without its column heading (the title names it).
- **Warnings** (`page_warnings`), under the table and above the blur graph, in dark red: what
  matters to reading the results, and only that. The measurement's (the profile's `warnings`):
  the NA or the magnification couldn't be measured (the one given is used), the blur's core or
  its MTF50 couldn't be measured, too few focus samples. (How far the edges reach isn't one:
  the graphs stop where the data do.) And the blur graph's
  own: blur sharper than diffraction at the working NA, or beyond what the correction undoes.
  Each is given once, in a comparison headed by the letters of the lenses it is about. They
  never make the blur graph smaller: where they would, it goes on the next page. Everything else
  the measurement notes (per-series shares of edges left out, a corner short of edges, light too
  dim to measure) is only printed.
- **Pages.** Blur is on the first page, under the summary (where some lens has it measured); then Relative Illumination on a page
  of its own, with the light maps under it; then Lateral CA and Axial CA, Astigmatism and Field
  Curvature, two to a page. A graph no lens has data for is left out and the rest close up
  (single images: Blur, Relative Illumination with a flat field, and Lateral CA). In a
  comparison, a graph some lenses lack names them ("no focus data: ...", "no flat field: ...",
  "blur not measured: ..."). After them, for one lens
  from a measurement, the edge map; for a comparison from -chart, each lens's edge map, one page per
  lens: the image a measurement left in the charts folder beside its profile (`charts/<name>.edges.png`),
  placed on the page, since a profile doesn't carry the edges. With more than two magnifications
  only the smallest and largest get scale bars and subject rows (enough to read any lens between
  them, and they fit), and the legend spans the page, not just the graphs.
- **Relative Illumination** shows the light, 100 × relative %, the standard measure, so
  unlike every other graph larger is better: the rings as dots and the curve through them
  (`brightness.curve`, 100 at its peak), on a 0 to 100 axis captioned "Illumination (%)", with
  no other scale.
- **Page.** From the top: the optional title, the legend, then one or two stacked graphs with the
  same x axis (each shows its own ticks and the "Image circle diameter, mm" label). It is compact: each
  graph is 2.7 in high (less only if a long legend needs the room). With two or more lenses the
  legend is in two half-width columns, filled down the left one first, in smaller type with
  tighter lines. A single lens has no line sample: its name is centered over the page in 12 pt
  bold (a size above the graph titles), and heads the pages after the chart in the same way
  (`page_heading`). There is little space around the legend and
  between the graphs. The left margin grows with the number of scale bars (below). The PDF page
  is letter size (8.5 x 11 in, 0.55 in top margin) with the chart at the top.
- **Outputs.** `<name>.pdf`, and in a `charts` folder beside it each graph on its own with the
  legend, as `<stem>.<graph>.png` (200 dpi) and `.jpg`, the stem being the PDF's name without a
  trailing ".chart" (graphs: blur, relative_illumination, lateral_ca, axial_ca, astigmatism,
  field_curvature, and for a measurement's edges, the edge map). The PNG and JPEG are cropped to the graph with 0.12 in of
  white around it, so no resolution goes to margins. The JPEG is scaled to at most 1024 px on its longest side (the dpi is chosen from the
  cropped size, so it uses nearly all 1024) and saved at the highest quality that keeps it under
  300 KB, the limits for posting on a forum. `-output` may end in .pdf, .png or .jpg, which is
  trimmed; any other extension is an error.
- **Graphs.** Blur (all edges, whichever way they face), Lateral CA (the furthest-apart pair of colors), Relative
  Illumination, and from focus data Astigmatism, Axial CA and Field Curvature (see Field curvature), all
  sizes, all
  against image-circle diameter in mm, which is 2·ρ·half-diagonal·pixel pitch / 1000 on the sensor. The x axis ends at
  the image circle of the camera measured on (the largest, if cameras are mixed), not at a fixed
  size. Only three familiar sizes are ever marked, on both graphs so each stands alone: Micro 4/3
  (21.6 mm), APS-C (28.3 mm) and Full Frame (43.3 mm), by `frame_marks`. A familiar size smaller
  than the axis end is a labeled dotted line at its nominal diagonal. If the axis end is within
  1% of one (or one is within 10% beyond it), its label goes at the right edge, with no line. So
  a Super 35 camera (31.1 mm) shows Micro 4/3 and an APS-C line near its right edge, a full-frame
  camera shows the other two lines and "Full Frame" at the edge, and a sensor well below Micro 4/3
  shows no marks at all; a larger sensor shows all three lines and its curves are not cut off.
- **Reference lines.** One, the lowest (the lenses' own would crowd a comparison): thin, dashed
  and gray, named in a small legend at the lower left (where blur curves rarely go) rather than on the
  line.
  Blur: the diffraction limit at the lens's nominal NA (labeled "Diffraction Limit"; the NA is
  implied, not shown), on the sensor at the working magnification, as the data are. Everything else, in every graph and the edge map, is at the
  working magnification and NA: the sensor-to-subject conversions, the subject scales and the
  magnifications heading them, the focus graphs' depth of field and the NA heading its scale.
  The "sharper than the predicted diffraction limit" check compares each lens's blur with the limit at its working
  NA (lateral CA well under it is minor; that graph reaches at least that high,
  `chart.MIN_CA_TOP`). The axial graphs don't draw the focus step
  of the series measured (`step_um`, in the profile): the step a user captures with needn't be
  the same. Instead each whole depth of field inside the graph
  (1, and 2, 3... on a tall one) is a line drawn as the graph's frame, so one depth of field
  always stands out; a graph reaching exactly 1 has it as its top.
- **Focus graphs' curves** are fitted to their own ring dots, as the blur curve is (terms ρ², ρ⁴,
  the ρ⁴ from four rings; with a constant for axial CA, through zero for field curvature, which
  is nothing at the center), from the center to half a ring past the last.
  Astigmatism's curve is the profile's own |T − S|, one fit over every edge (see Field
  curvature), not one through its dots, to half a ring past the last dot, and held at its
  highest beyond its peak: it never falls, as astigmatism doesn't get better toward the
  corners.
  The spread of three separately fitted color curves exaggerates and kinks where they cross.
- **Axial graphs' axes** (Astigmatism, Axial CA, Field Curvature): "Fraction
  of Depth of Field" on the left; on the right, the depth at the subject, one bar per NA (one
  depth of field there is λ/NA²; the smallest and largest NA, of several), 0.15 in from the
  graph (its numbers face out, away from it), headed, when there are several, by the circled
  letter of the first lens at its NA (as the px bars), "μm" under its zero and "Subject" under them all, as the lateral graphs' subject bars.
  Depth at the subject relates to the thickness of hairs and the like; a focus distance on the
  sensor (× M²) would mean little.
- **Y axes: the sensor on the left, the subject on the right** (Blur, Lateral CA). This compares
  lenses by what they do to the image rather than to the subject (a 2x and a 20x differ tenfold
  at the subject), and the sensor's scale is the same for every lens. The data are in µm on the
  sensor. On the left, bars set out from the graph like the right-hand ones: µm, then px (÷ pixel
  pitch), one px bar per pixel size, headed, when there are several, by the circled letter of the
  first lens it is for; the graph's own axis carries no numbers, so its unit doesn't meet the
  image-circle axis's 0. "Sensor" in bold (with "(8192 wide)" in small type) runs up the left
  edge. Gridlines follow the left axis. On the right, one **scale bar** per magnification gives µm
  at the subject (÷ magnification), headed by its magnification ("10X"), in increasing order
  from left to right (never the order of the inputs), with "Subject" under them. Magnifications
  within 10 % of the smallest of a group share their scales (`chart.MAG_MERGE`: 2X and 2.1X
  are both 2X, the scale of the smallest); of several, only the smallest and largest get
  scales. Under both graphs, one horizontal **subject scale** per magnification (in mm, headed by
  its magnification at the left end, "Subject mm" once, at the right of the lowest, level with
  the numbers) gives the image circle's size at the subject: the x axis divided by the
  magnification.
- **`units = "subject"`** (`-units=subject`, a comparison's chart only) turns Blur and Lateral CA,
  and the plots of a width, the other way round, for comparing setups whose magnification
  differs where the subject is what matters (a tube lens's extension sweep): µm at the subject on
  the graph's own axis, labeled "Subject μm", the same scale for every lens. On the right, one bar
  per magnification and pixel size gives them on the sensor (× magnification), px left of it and
  µm right of it, headed by its magnification, with "Sensor" and the image width under them
  (`chart._subject_scales`). The diffraction line and the subject rows under the graphs are as
  before.
- **Series.** Blur: one measure for curve and dots, the blur of all edges whichever way they
  face (`mtf.ring_dots`: natural subjects have detail in every direction, so that is how sharp
  an area looks; the difference between directions is the Astigmatism graph's). The curve is a
  smooth fit to the dots (σ² in 1, ρ², ρ⁴ from four dots and ρ⁶ from five, none of them
  negative, so the curve never falls toward the edge nor below the center; `chart.blur_curve`),
  from the center (the first dot is the center's own disc, see Center blur), so the dots'
  scatter about it shows how noisy the data are. Each dot counts by its error relative to its
  own σ², as a ring's measurement has: with equal errors in σ², a field that rises steeply (to
  several times the center's blur, as a large sensor sees an objective made for a smaller
  field) lets its blurry outer dots decide, and the curve passes under the center's dots and
  over the middle's. The ρ⁶ term lets such a field stay flat through the middle and still rise
  at the edge; a flat field fits as before. The
  printed "blur at the center" and "at the edge" are the curve's (the center's own dot is
  printed beside the first).
  Plus a thin solid diffraction line per lens, labeled once ("Diffraction Limit", see Reference
  lines).
  CA: the same eight rings as dots, plus the model curve, as a magnitude from 0. A ring's dot is
  the model's shift there plus the radial shift that ring's own residual still asks for
  (`ca.ring_shifts`), so the dots show how far the smooth model is from the data, and how
  scattered the data are, out to the outermost ring. The CA curve stops where its own data stop
  (the outermost ring), so it does not claim anything past the data. Axes are data-scaled and
  rounded up by `nice_top`: 1 µm steps above 1 µm, otherwise 0.1 µm.
- **Black and white.** Lens i gets line style `LINE_STYLES[i % 4]` (solid, dashed, dotted,
  dash-dot) and dot shape `MARKERS[i % 4]` (circle, square, triangle, diamond), also on its
  diffraction line, and a sample of both beside its legend entry. Curves are drawn in order with
  rising z-order, so the solid one is at the back and a dashed one on top of it still shows. Past
  four lenses the styles repeat and color has to do the work.
- **Legend.** One line per lens, colored, with a line/dot sample in front, no numbers: the
  `name` setting when measuring (stored as the profile's optional `label`), else
  `<profile name>: <mag>x / <NA>`, the nominal ones (as given, else the working ones). No
  warnings (they are on the first page, under the table) and no footnote; the headings name the
  graphs.
- **Headings and credit.** Each graph has its own heading. At the upper right of each graph, a
  gray italic "LensTuner <version>" credit stays with the graph if it is cropped out, and says
  which version made it. The small labels inside the graphs
  (credit, sensor names, "Diffraction Limit") are 8 pt, the smallest that reads in the 1024 px
  JPEG. The profile file records the same version as `made_by`.
- **Title.** `-chart -title` only; without it there is no title, just the legend. `name` and
  `-title` are at most 200 characters, with no line breaks.

## Targets
What a target needs:
- edges at many orientations over the whole field;
- features at least 6–8 blur widths across;
- edges sharp compared with the blur;
- flat, so that every part of it comes into focus inside the series. A less-flat target will work but will increase reported field curvature.

Shape, contrast, color and translucency don't matter. A chrome-on-glass checkerboard, a printed
pattern on a slide or a backlit blade all work; a coarse one needs several series, with the
target moved between them.
