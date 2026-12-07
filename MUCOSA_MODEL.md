# Automatic mucosal segmentation

The mucosa classifier predicts the tissue compartment used as the denominator for crypt measurements. It was trained on the publicly deposited mucosal outlines accompanying Shan et al. The authors supplied reference polygons and images. We fitted this classifier for this project. Their published U-Net performs gland segmentation as a separate task. [Original study](https://doi.org/10.1371/journal.pone.0252429) · [Source data](https://osf.io/s93hw/)

## Intended input and output

Use one calibrated H&E image showing a murine colonic cross-section. Supply an RGB uint8 array and its isotropic micrometres per pixel. The function returns a Boolean array with the input dimensions. The selected context model runs on CPU using NumPy, OpenCV and TensorFlow. The forest baseline can be loaded with only NumPy and OpenCV.

```python
import numpy as np
from PIL import Image
from colon_he.mucosa import load_mucosa_model, predict_mucosa

with Image.open("section.png") as source:
    rgb = np.asarray(source.convert("RGB"))
model = load_mucosa_model()
mask = predict_mucosa(rgb, mpp=0.5, model=model)
```

Use the measured calibration of each input. Outputs are produced on a 3 µm analysis grid and transferred back to the native dimensions. Mask edges therefore have a coarser resolution than the original scan.

## Forest baseline

The classifier sees H&E optical-density color, a high-resolution estimate of dark nuclear material, local color variation, the fraction of nearly unstained pixels, and the strength and directional alignment of local contrast. Neighborhood scales range from 7.5 to 90 µm. A 64-tree random forest returns the fraction of trees voting for mucosa. The software smooths the votes at 7.5 µm, removes isolated fragments below 450 µm², and fills enclosed gaps up to 1,500 µm².

Training uses image regions inside the supplied mucosal outline as positives and the remaining image as negatives. Muscle, submucosa, lumen and other tissue can occur outside that outline. The negative class is pooled; the model produces no separate labels for those structures. The training code balances contributions by specimen prefix and oversamples stained background.

## Development and testing

The repository protocol identifies all images by mouse prefix. Training used 002, 005 and 016. Validation used 013 and 077. Forest depths 10 and 16 and vote cutpoints 0.40, 0.50 and 0.60 were compared using per-section Dice, averaged within animal and then across animals. The chosen parameters were fixed for one final refit on the five development mice. Each image from 079 and 083 was reserved for final evaluation. See the protocol for the limits of inferring mouse identity from repository filenames.

To refit with the same material, pass a directory containing one subfolder per section. Within each subfolder, `crop.png` is the original RGB image and `mucosa_mask.png` holds the rasterized positive mucosa in white. All reference images use the study's stated 0.5 µm/pixel.

```text
python tools/train_mucosa.py fit --data /path/to/manual
python tools/train_mucosa.py evaluate --data /path/to/manual
```

The first command reads only development images. The second uses frozen weights and writes section-level confusion counts and metrics for the reserved specimens. Masks are evaluated at the input dimensions. Per-section area relative error is (predicted area − reference area) / reference area. A positive value denotes overestimation.

The selected configuration had depth 16 and a vote cutpoint of 0.60. Validation Dice averaged 0.788 across the two development-validation mice. Individual values were 0.935, 0.755 and 0.924 for mouse 013, and 0.705 for mouse 077. The predicted area in 077 was 55.1% larger than the reference with pixel precision of 0.580. Similar total area can also conceal misplaced boundaries: for 013_13 the area error was −1.2% despite Dice of 0.755. [Candidate results](reports/mucosa_validation_candidates.csv) · [Section-level results](reports/mucosa_validation_sections.csv)

## Adaptive development round

The following challenger was specified after seeing the forest's development-validation results, before fitting the challenger and before evaluating either approach on the reserved test animals. The motivation was excess predictions around the outer wall and missed areas inside gland-rich mucosa. Reusing these validation animals makes challenger selection exploratory.

The specified challenger was a four-level encoder–decoder trained from scratch on the same seven training images. Its eight input channels on the 3 µm grid are red, green and blue optical density, dark nuclear fraction, local pale fraction, local nuclear density, and two clipped distance maps to exterior background and enclosed pale spaces. The five network widths are 12, 20, 28, 40 and 56. Training samples 160-pixel square fields by mouse and includes positive, boundary, stained-background and uniform locations. Rotations, reflections, moderate zoom, optical-density perturbations and occasional suppression of the topology channels are training augmentations. The seed is 98117. Training uses 850 batches of four crops, Adam with cosine learning-rate decay, and combined binary cross-entropy and soft Dice loss. The candidate uses the last fixed step, threshold 0.50 and the existing physical-size cleanup. The required gain on reused validation mouse-macro Dice was 0.020 over 0.788197.

The context model reached 0.876848 macro Dice, a gain of 0.088651. Section Dice values for 013_10, 013_13, 013_a1 and 077_1 were 0.930, 0.858, 0.929 and 0.848. The last section's predicted area was still 27.7% larger than its reference. The selected network was refit for 850 batches on all five development mice, converted to 704 KB of numeric NPZ weights, and frozen before testing. [Candidate decision](reports/mucosa_challenger_selection.json) · [Section-level data](reports/mucosa_challenger_validation_sections.csv)

To reproduce the spatial candidate comparison and refit, run the forest fit command above in a fresh model directory, then run `python tools/train_mucosa_context.py --data /path/to/manual` using that same directory. The forest-only manifest remains available as `weights/mucosa_model_rf.json` after the context model is promoted.

## Interpretation

Inspect outlines on the original H&E. In severely injured or denuded regions, a classifier trained on mucosal texture can miss mucosa along with its absent crypts. That error can raise the estimated crypt fraction. Tangential sections, tears, folds, stool and staining shifts can affect the denominator. A good reference overlap on these few source animals does not establish transportability to a different scanner, laboratory, genotype or tissue preparation. A pixel classifier cannot establish a histopathology injury grade by itself.
