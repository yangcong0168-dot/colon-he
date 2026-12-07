# Crypt segmentation in mice with manually labelled atrophic crypts

**The new mouse-excluded models covered at least half of 115 of 149 visible atrophic crypts (77.2%) and entirely missed 15 (10.1%).** All 15 complete misses occurred in mouse 002. Pixel recall across all gland types was 65.1% for mouse 002 and 89.9% for mouse 005. The difference between these two animals limits any estimate for unseen injured mice. [Results summary](summary.json) · [Per-mouse pixel measurements](mice.csv)

| Mouse and source annotation | Manual glands | At least half covered, mouse-excluded U-Net | Entirely missed, mouse-excluded U-Net | At least half covered, published Shan | Entirely missed, published Shan |
| --- | ---: | ---: | ---: | ---: | ---: |
| 002 · `atropic` | 17 | 15 | 0 | 16 | 0 |
| 002 · `atropic_light` | 54 | 33 | 8 | 46 | 1 |
| 002 · `atropic_severe` | 44 | 34 | 7 | 40 | 2 |
| 005 · `atropic` | 1 | 1 | 0 | 1 | 0 |
| 005 · `atropic_light` | 13 | 12 | 0 | 13 | 0 |
| 005 · `atropic_severe` | 20 | 20 | 0 | 20 | 0 |
| Both mice, all three source attributes | **149** | **115** | **15** | **136** | **3** |

For the mouse-excluded networks, 19 additional atrophic polygons received some overlap below 50%. Coverage of at least half was 82/115 (71.3%) in mouse 002 and 33/34 (97.1%) in mouse 005. Averaging these two percentages gives 84.2%. Pooling all polygons gives 77.2% because mouse 002 contributed more outlines. Mouse IDs, section IDs and each polygon's original label and overlap fraction are available for review. [Full polygon audit](polygons.csv)

| Mouse | Sections | Mouse-excluded Dice | Mouse-excluded pixel recall | Mouse-excluded pixel precision | Published Shan Dice | Published Shan pixel recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 002 | 3 | 0.738 | 65.1% | 85.0% | 0.909 | 88.7% |
| 005 | 2 | 0.841 | 89.9% | 79.1% | 0.918 | 92.3% |

These pixel measurements pool each animal's sections and include all gland types in the manual mucosa. The new models’ mean absolute section area errors were 0.0510 mm² for mouse 002 and 0.0809 mm² for mouse 005. The published model covered at least half of 136/149 atrophic glands. Its animals are present in the source training folders, so this result serves as a same-source descriptive reference. [Native pixel counts and area errors](sections.csv)

## Cohort and reference

The original primary test animals had no crypt polygons labelled atrophic in the public archive. This supplementary challenge therefore uses the two original development mice with the requested labels. Mouse 002 contributed three sections and mouse 005 contributed two. The animals and training recipe were locked before either challenge fit. The choice of these animals was informed by their known pathology. [Locked protocol and fold lists](protocol.json) · [Source-image and mask checksums](development_manifest.csv) · [Public dataset and methods](https://doi.org/10.1371/journal.pone.0252429)

For each target, a separate U-Net learned from four other original development animals. The network evaluated on 002 trained on 005, 013, 016 and 077. The network evaluated on 005 trained on 002, 013, 016 and 077. Each began with random weights and used 720 fixed optimizer steps with four manually labelled 192 × 192 patches per update, at 1 µm/pixel. Both fits finished before either target was evaluated. The original primary test animals were excluded. [Training and evaluation code](../../tools/atrophy_challenge.py) · [Frozen weights and protocol digest](freeze.json)

All predictions were intersected with each section's **manually outlined mucosa**. This measures the ability to recognize gland pixels once the correct mucosal boundary is supplied. It omits errors that fully automated mucosa detection can introduce. Native 0.5 µm pixels and a strict score threshold above 127 were used for both U-Nets and the published Shan network. The public archive puts all five challenge sections in its own `trainData` directory. The comparison with the published network therefore may include training-image overlap. [Section-level measurements](sections.csv) · [Shan archive](https://osf.io/s93hw/)

The public annotations use the spellings `atropic`, `atropic_light` and `atropic_severe`. For an individual reference polygon we intersected its filled area with the source gland mask and manual mucosa, then measured how much of the remaining area the model covered. One prediction can overlap multiple polygons. Zero overlap counts a complete miss. At least 50% overlap counts a reference gland with at least half its eligible area covered. The endpoint measures visible glands a person can outline. Where injury has already destroyed an entire gland, there is no polygon to score. Two independently assessed mice contributed the annotations, and their two training folds share three animals. [Every original attribute and polygon](polygons.csv) · [Per-mouse attribute counts](by_mouse_and_attribute.csv)

## Local illustrated comparison

The local results folder contains `Shan_holdout/atrophy_challenge.png`. Three rows show H&E, the manually traced target gland and the complete foreground prediction within the same manual mucosal ROI. All three targets have the authors’ `atropic_severe` attribute. The cases were chosen to illustrate both outcomes. They were ordered by section ID and numeric polygon ID. We took the first zero-coverage example from 002, the first example with at least 80% coverage from 002 and the first with at least 80% coverage from 005. The estimates for the cohort use all 149 atrophic outlines. [Figure-generation code](../../tools/plot_atrophy_challenge.py) · [Cohort results](by_mouse_and_attribute.csv)

| Mouse | Section | Original polygon ID | Predicted pixels inside the native manual target / eligible target pixels |
| --- | ---: | ---: | ---: |
| 002 | 2 | 7 | 0 / 1,503 |
| 002 | 1 | 16 | 7,500 / 8,141 |
| 005 | 1 | 5 | 7,859 / 8,535 |

Each panel covers 128 × 128 µm from 256 × 256 native pixels at 0.5 µm/pixel. Blue shows the manual target, orange shows the model's positive crypt pixels and the dashed blue boundary locates the target on the prediction panel. The scale bar spans 25 µm. The script recomputes predictions from the frozen model that excluded each displayed animal, checks source checksums and native overlap counts, and verifies the displayed H&E panels pixel-for-pixel after resampling. The PNG embeds source crop coordinates and hashes for local review. Raw source pixels remain outside this repository. [Public source images and annotations](https://osf.io/s93hw/)

## Reproduce

From the software directory, use a new scratch path. The raw manual images and verified Shan teacher must already be present in the usual locations, or passed with `--data` and `--teacher`. The following commands create two research checkpoints and a separate results folder. [Data acquisition](../../SHAN_DATA.md)

```sh
python tools/atrophy_challenge.py lock --out ../scratch/atrophy/reports --weights ../scratch/atrophy/weights
python tools/atrophy_challenge.py fit --out ../scratch/atrophy/reports --weights ../scratch/atrophy/weights
python tools/atrophy_challenge.py evaluate --out ../scratch/atrophy/reports --weights ../scratch/atrophy/weights
```
