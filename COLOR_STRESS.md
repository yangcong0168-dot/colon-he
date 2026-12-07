# Camera color perturbation on four development sections

## Prespecified design

This sensitivity check was specified before reading a reserved result. It does not select a model, threshold, or deployment preprocessing setting. Its sole purpose is to measure how the deployed pipeline responds when the same tissue and labels are photographed under a simple simulated color cast.

Use the original 0.5 µm/pixel Shan validation sections 013_10, 013_13, 013_a1 and 077_1. Use the single IMPC **training** camera image `0a4b766de88cdb50e9a511431b5829d6_s1.jpg` as the source of the simulated illumination. Read only its color image. On a regularly subsampled grid in the central 90% of each image dimension, rank pixels by Rec. 709 luma and keep the brightest 2%. Take the channel-wise median of those pixels as the image's bright-glass RGB estimate.

Measure three conditions at full native image resolution:

1. **Original** uses the supplied unmodified public Shan image.
2. **Tinted** multiplies each 8-bit RGB channel by the corresponding IMPC bright-glass estimate divided by 255, then rounds and clips to 0–255.
3. **White-balanced** starts with the tinted image. Estimate its own bright-glass RGB using the same rule. Multiply each channel by 255 divided by that estimate, then round and clip. The correction sees neither the original scan nor the original reference outlines.

Use the final mucosa context network and the original Shan gland network at the frozen score threshold of greater than 127. Record mucosal Dice, gland Dice inside manual mucosa and signed error in the automated gland/mucosa area fraction against the manual gland/mucosa area fraction, in percentage points. Also record manual and predicted fractions, then average sections within each mouse and average the two mice. Report mean absolute fraction error alongside signed error. Empty predicted mucosa makes the automatic fraction undefined. No extra correction will be tuned after running this experiment.

The same section and label geometry are used for each condition. The deployed mucosa model's final refit already used these four sections. The source project may have used them to fit its supplied gland network. This is a paired color-sensitivity check on development data. It cannot establish real camera-domain accuracy. The multiplicative simulation and the correction embody the same simple illumination model. Focus, staining, resolution, spatially varying tint, compression, and different tissue preparations introduce other shifts. The frozen raw RGB core was used throughout.

## Paired development results

The source photograph's estimated glass color was RGB (250, 172, 155). The simulated tint eliminated crypt detection in every reference mucosa. White balance recovered much of the original overlap. Even after correction the complete pipeline underestimated the crypt fraction on these development sections. Each table entry averages sections within a specimen and then weights the two mice equally.

| Condition | Mucosa Dice | Crypt Dice in manual mucosa | Automatic crypt fraction | Absolute end-to-end error |
| --- | ---: | ---: | ---: | ---: |
| Original scanner image | 0.863 | 0.888 | 33.37% | 8.30 percentage points |
| Simulated camera tint | 0.300 | 0.000 | 0.00% | 41.67 percentage points |
| Tinted, then white-balanced | 0.879 | 0.886 | 34.46% | 7.21 percentage points |

The corresponding manual fraction was 41.67%. The published Shan and newly fitted mucosa weights stayed fixed. The separately versioned acquisition adapter passed its development gate. [Study summary](reports/camera_color_summary.json) · [Per mouse](reports/camera_color_mice.csv) · [Per section](reports/camera_color_sections.csv) · [Adapter decision](CAMERA_POLICY.md)

## Source and reproduction

The camera reference is BioStudies accession S-BIAD3147, observation `005544ed49bf577035eb6a6886ca214c`, original instrument filename `m02279876-1.jpg`. The training partition rule assigns its specimen a remainder of 7. This calibration image need not be in the final selected IMPC model-fitting panel. Save the linked file as `0a4b766de88cdb50e9a511431b5829d6_s1.jpg`. Its SHA-256 is `db7feee74f1100d3c04297c85b41e7567521af48f5626ad8238297dd46cd54d1`. [Original camera image](https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/147/S-BIAD3147/Files/WTSI/DSS_001/DSS_DSS_001/DSS_DSS_018_001/experimental/005544ed49bf577035eb6a6886ca214c.jpg)

```text
python tools/camera_color_stress.py --data /path/to/manual --camera /path/to/0a4b766de88cdb50e9a511431b5829d6_s1.jpg --threads 2
```
