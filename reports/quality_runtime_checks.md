# When does the released software report a score?

We ran these checks through the public `colon_he.analysis.analyze` entry point with the frozen mucosa, crypt, Shan and IMPC models. Blank slides, simulated color casts and artificially marked images were used to test software behavior. [Quality rules](../QC_RELEASE.md) · [Model and rule checksums](../weights/quality_freeze.json)

| Test image | Area measurements and outlines | Reported scores |
| --- | --- | --- |
| White glass, a simulated red-tinted blank slide and two blank slides with simulated scale-bar labels | The precheck found insufficient tissue texture. No results directory was created. | Neither scoring model ran. |
| Complete colon ring from development image 016_1, short side 1,102 µm | Crypts occupied 25.74% of the predicted mucosa on the original scan. | Shan relative score z = 0.20. |
| The same 016_1 image with a simulated camera color cast | Crypt area fraction was 0% before correction and 26.74% afterward. | IMPC still returned a score on its original scale. The color cast shifted the raw Shan score to z = 1.35, which remains in the audit fields. |
| Simulated color-cast image with sufficient texture and less than 4% bright glass support | Raw measurements were retained and the image was flagged for color review. | Both reported scores were empty. Raw outputs remained available for audit. |
| Partial 512 µm tissue field with a simulated scale bar | The local mask was retained with status `review_partial_field`. | Both whole-ring scores were empty. |
| Public longitudinal field from mouse 621, short side 270.60 µm | The precheck detected tissue texture. The model found no measurable mucosa denominator, so the fraction was left empty. | Whole-ring scores were empty. The field has no manual annotations for assessing crypt accuracy. |

The software also withholds results when pixel calibration is missing and the user has not selected an assumed value, when calibration is negative or nonfinite, or when it substantially conflicts with calibration recorded in the original file. We checked that no results directory remained in each of these failure cases. The software uses image dimensions to screen for partial fields. Confirm section orientation from the sampling records and the source image. [Original mouse 621 data](https://doi.org/10.25452/figshare.plus.20425416.v1)
