# Image correction

LensTuner can process images to compensate for blur, light falloff, and lateral chromatic aberration
based on a lens profile measured as described in the [how-to](how-to.md).

```
lenstuner -correct -profile=10x.profile.json image.tif
```
It evens out the light falloff first, then corrects lateral CA, then sharpens. Use `-correct=light`,
`-correct=ca` or `-correct=blur` for just one.

By default the image is taken to span the same sensor width as the measured frames; if it
covers a different width (a cropped sensor mode, another camera), give it with `-sensor=35.64`
(mm). If the image reaches further from the center than the measurement did, you get a warning.

The light falloff correction brightens each part of the image by as much light as it lost, the
same for all three colors, up to four times where the light fell under a quarter (darker than
that, the image holds mostly noise). It needs a profile measured with a light image.

The lateral chromatic aberration correction keeps the green image plane unchanged, and warps
the red and blue planes to cancel out the measured chromatic aberration. If either plane must
shrink in size, pixels are duplicated along the edge.

Blur correction performs a deconvolution that sharpens the image according to the shape of
the blur estimated at every image location. Usually the corners have higher blur, and get
sharpened more so that the overall sharpness is relatively consistent.

Sharpening settings (the defaults are a reasonable start):
- `-strength=1.5`: how much of the measured blur to undo (0 to 4).
- `-iterations=3`: how many sharpening passes.

The output is `image.corrected.tif` (or `image.light.tif` and so on for one step, or
`-output=out.tif`). TIFF and PNG keep the input's pixel type (8- or 16-bit integer, or float32 where
supported); EXR is written as half float and keeps its color-space tags. JPEG and camera raw inputs
are written as 16-bit TIFF.

The correction is worked in linear light: a gamma-encoded image is
decoded as it is read. Integer TIFF and PNG output is encoded through the source's tone curve
and carries its ICC profile where available; floating-point TIFF and EXR output stays linear.

**A folder of images.** Give a folder instead of an image to correct every image in it (not in
its subfolders), and `-output` is then the folder for the results:

```
lenstuner -correct -profile=10x.profile.json -output=beetle5_corrected beetle5
```

The corrected images keep their names (`beetle5/01338.tif` becomes
`beetle5_corrected/01338.tif`; a JPEG or camera raw file becomes `01338.tif`), and the folder is
created if needed. The profile is adjusted to each image's size, so one folder may mix sizes. A
`-sensor` width applies to every image in the folder. An image that can't be read is reported and
the others are still corrected.

**LensTuner never overwrites a file when correcting.** If any output file already exists, it
stops with an error before correcting anything, so delete such files first or give another
`-output` (for a folder, an empty one).

