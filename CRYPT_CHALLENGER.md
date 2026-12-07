# Crypt segmentation trained from scratch

## Prespecified development study

This comparison was committed to the workspace on 2026-12-07 before fitting the independent crypt model and before opening the reserved mice. Shan's previously selected threshold was 127 on its uint8 score scale and its validation mouse-macro Dice was 0.888329309. The new model must improve that score by at least 0.015 to replace Shan as the default. Whichever default is selected, the from-scratch model will be kept as an independent comparator on the final test.

The new U-Net uses random initialization and the deposited manual gland outlines. Only pixels inside the source manual mucosal annotation enter the loss or the standalone segmentation metric. Outside tissue remains available as visual context. The primary standalone measure is Dice for each section, averaged within a mouse and then across mice. The fixed native-aligned score threshold is greater than 127 on a 0–255 scale.

Training mice are 002, 005 and 016. Validation mice are 013 and 077. The validation mice have already been used in the project's earlier model choices. The from-scratch network is compared once after a fixed number of batches. It will be refit under the same schedule on all five development mice for the final frozen comparator. All images from 079 and 083 remain reserved.

The working grid is 1.0 µm/pixel. Eight appearance channels describe optical-density RGB, hematoxylin and eosin estimates, local density variation, and two locally averaged stain channels. The four-level U-Net has widths 12, 20, 28, 40 and 56. The seed is 317021. Adam with cosine learning-rate decay runs for 1,800 batches of four 192 × 192 crops. Sampling is balanced by animal and uses gland interior, gland boundary and nongland mucosal centers. Augmentation includes rotation, reflection, moderate zoom, blur and optical-density perturbations. Boundary-weighted binary cross-entropy and soft Dice are computed within annotated mucosa.

All training supervision in this comparison comes from the public manual gland and mucosal outlines. The weights start from random initialization. This comparison uses one small single-study collection. [Images and outlines](https://osf.io/s93hw/) · [Study](https://doi.org/10.1371/journal.pone.0252429)

## Development result

The published Shan gland network remained the default under the prespecified decision rule. Its mouse-macro Dice was 0.8883. The independent U-Net reached 0.8676, a difference of −0.0208. The original gland model may have seen the manually outlined images. The independent candidate's initial fit saw only images from 002, 005 and 016. The comparison reports how the two available components behaved on the same validation images.

| Validation section | Shan Dice | Independent Dice | Independent gland-fraction error inside manual mucosa |
| --- | ---: | ---: | ---: |
| 013_10 | 0.899 | 0.855 | +1.6 percentage points |
| 013_13 | 0.915 | 0.844 | −8.0 percentage points |
| 013_a1 | 0.915 | 0.882 | +0.7 percentage points |
| 077_1 | 0.867 | 0.875 | +5.9 percentage points |

Mouse 013's mean independent Dice over three validation sections was 0.860. Mouse 077's single section had sensitivity 0.945 and precision 0.814. Positive gland-fraction error means the predicted glands occupied more of the manually outlined mucosa than the source gland mask. [Development choice](reports/crypt_challenger_selection.json) · [Section measures](reports/crypt_challenger_validation_sections.csv) · [Mouse means](reports/crypt_challenger_validation_mice.csv)

The independent model was refit on 002, 005, 013, 016 and 077 using the fixed 1,800-batch schedule. Its 704,731-byte numeric NPZ has SHA-256 `6556e0e509d267e81873af3eda9ae53212ae317dac6d435baceeb21255cdcc3f`. The reloaded network was checked on a 384 × 512 development crop at 0.5 µm/pixel and produced a native-aligned uint8 map. [Frozen model manifest](weights/crypt_challenger.json)

## Inference and reproduction

Run the following from the project directory. Supply the actual native isotropic pixel calibration of the RGB image. The score is aligned to the original image and rounded down to uint8. The reported area is meaningful inside a mucosal region, because the training loss ignored every pixel outside the manual mucosal outline.

```python
import numpy as np
from PIL import Image
from colon_he.crypt_challenger import crypt_challenger_scores, load_crypt_challenger_model
from colon_he.mucosa import predict_mucosa

with Image.open("ring.png") as source:
    rgb = np.asarray(source.convert("RGB"))
mpp = 0.5  # Replace with the scanner's calibrated micrometres per pixel.
model = load_crypt_challenger_model()
score = crypt_challenger_scores(rgb, model=model, mpp=mpp)
mucosa = predict_mucosa(rgb, mpp=mpp)
gland = (score > 127) & mucosa
crypt_fraction = gland.sum() / mucosa.sum() if mucosa.any() else float("nan")
```

To reproduce development and the fixed refit, use the original RGB and manual masks staged as described in [SHAN_DATA.md](SHAN_DATA.md). The training code samples and reports the fixed specimen prefixes. Running `fit` writes the development section confusion counts, model choice, and final weights. Running `evaluate` with the frozen model computes the comparator's reserved per-section metrics inside **manual** mucosa. The inference example above instead uses the automated denominator available on a new image.

```text
python tools/train_crypt_challenger.py fit --data /path/to/manual --threads 3
python tools/train_crypt_challenger.py evaluate --data /path/to/manual --threads 3
```
