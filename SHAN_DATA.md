# Shan mouse colon cohort and injury reference

Shan, Zheng, Klimowicz, Panzenbeck, Liu and Feng published H&E images of middle and distal mouse colon from a naïve, DSS and DSS plus sulfasalazine study. The authors scanned tissue with an Aperio AT2 at 20× and reported 0.5 µm/pixel. The paper gives group sizes of 12, 11 and 12 mice, respectively. [Article and methods](https://doi.org/10.1371/journal.pone.0252429) · [OSF project](https://osf.io/s93hw/)

## Get the sources

Run from the software directory with Python 3.11 or newer, NumPy, Pillow and OpenCV. Choose a separate data directory with about 8 GB of free space. The first command downloads about 383 MB and prepares the manual reference masks. The second downloads the full 3.29 GB file for the larger cohort and retrieves the publisher's original TIFF. An existing official ZIP can be supplied with `fetch_shan.py --archive /path/to/public_data.zip`. For the second command, place that ZIP directly inside the output directory as `public_data.zip`. Each command verifies its pinned source before extraction.

```sh
python tools/fetch_shan.py --out ../colon_data/shan
python tools/fetch_shan_cohort.py --out ../colon_data/shan
```

The official SHA-256 of `public_data.zip` version 1 is `ab77464c9579af19afdee8fc772ac261dd3607bad21238967841d204ddbe0213`. The manual-image downloader can verify the ZIP suffix independently with a pinned SHA-256 and the original ZIP CRCs for each member. Both manifests include source member paths and checksums. Keep the source images outside the software repository. The paper licenses its figures under Creative Commons Attribution. The OSF project's `node_license` field was empty when checked on 7 December 2026. [Official ZIP metadata](https://api.osf.io/v2/files/5fac2590b07c3000090d7f1e/) · [Project metadata](https://api.osf.io/v2/nodes/s93hw/)

## Images and manual annotations

The archive has 14 direct `trainData/<specimen>/crop.png` members with manual gland and mucosa polygon JSONs and 105 direct `testData/<specimen>/crop.png` members. Across these folders the identifiers have 21 distinct three-digit animal prefixes, also printed below Fig. 9b. Group all sections from a common prefix. The archive contains two additional, nested extraction directories whose filenames reference a different study number. They are outside the 119 named top-level sections. The direct test folders contain model outputs. The software uses their H&E images for the mouse-level analysis. Only the 14 manually outlined sections supply reference masks. Use `cohort_manifest.csv` after exact decoded-RGB deduplication. The audit trail in `cohort_all_source_members.csv` preserves the original 119 names.

All 119 direct images have distinct decoded RGB pixel hashes. The frozen inventory contains 65 training images from 12 mice, 26 validation images from four mice and 28 reserved images from five mice. The SHA-256 for `cohort_manifest.csv` is `db482a959e72fd672afbcbefed57035af88e65106ceef00e3f28eff5de75fd9a`. Image file SHA-256, width, height and calibrated pixel size are included. The phenotypes and treatment codes are kept in separate mouse-level tables.

`manifest.csv` covers manual references. Paths are relative to the data directory. The input JSONs use integer native-image x/y coordinates. The author's notebook fills each polygon independently with OpenCV. The preparation script applies the same rule to produce native-resolution masks with foreground 255 and background 0. The raw per-crypt `attr` strings stay intact in the JSONs. A blank attribute has no specified morphology class. Individual crypt attributes differ in both scale and anatomy from a whole-mouse pathology score. The paper identifies the sampled colon regions collectively. The archive does not supply a per-section middle/distal correspondence. [Author's inspection notebook](https://osf.io/9anjy/) · [Author's training notebook](https://osf.io/fuv9n/)

The seven training sections contain 843 gland polygons. Of these, 595 carry explicit attributes and 248 have a blank attribute. Only specimens 002 and 005 contribute identified training phenotypes. Among the 739 validation polygons, 737 have blank attributes. The two remaining polygons belong to mouse 013, one marked `atrophic` and one `proliferated`. Both carry family-level labels. These available labels cannot support a defensible validation of local injury grades. The software reports the linked animal-level epithelial-change target and does not deploy an individual crypt-severity classifier.

## Mouse-level epithelial change

Fig. 7a plots a histopathologist's epithelial-change score for individual sections. Fig. 8a plots mouse-level means across sections. Both use anonymous symbols, with several points overlapping or hidden by boxplot lines. Fig. 9b shows a heatmap with 35 printed mouse IDs, a treatment-color strip and a row named **Epithelial change**. The figure caption explicitly reports z-score normalization. Eight other feature rows in the color image have reconstructed cross-mouse means from 0.015 to 0.035 and standard deviations from 0.997 to 1.042. This supports the interpretation that each feature was standardized across the cohort. The authors do not specify the normalization axis or publish the underlying mean, standard deviation or ID-linked raw score table in the accompanying dataset. [Fig. 7](https://doi.org/10.1371/journal.pone.0252429.g007) · [Fig. 8](https://doi.org/10.1371/journal.pone.0252429.g008) · [Fig. 9](https://doi.org/10.1371/journal.pone.0252429.g009) · [Supplement](https://doi.org/10.1371/journal.pone.0252429.s001)

The reproducible target is the color-encoded z value of this row. More positive values denote greater published epithelial change. Fig. 8a independently checks the direction. The naïve animals cluster near the low end of the raw axis and the DSS group toward the high end. The original case score, histologic rubric details and a raw 0–4 grade cannot be recovered exactly for every linked mouse. Photomicrographs inherit their mouse's aggregate target for weakly supervised training. Some of the sections used to compute the paper's average may be absent from the public archive.

- The figure's original TIFF has 2,392 × 2,299 pixels. SHA-256 is `50e530f25f0c46d33411463893ae4b220e007e2bd1cd4c110ed2d20346e688b3`. The code transcribes printed IDs from left to right, using the center of each heatmap column between x=136 and x=1903.
- The epithelial-change row is sampled near y=1774. The printed legend marks +2, +1, 0, −1 and −2 at approximately y=1253, 1307, 1362, 1416 and 1471. The procedure compares three flat interiors in each cell with three strips inside the printed color bar and uses the median z reading.
- `z_digitization_low` and `z_digitization_high` include the observed variation between patch and palette-strip choices plus a two-pixel legend allowance. They measure sensitivity to reading the figure. They do not quantify uncertainty across animals, observers or slides.
- `relative_band` uses cut points of −0.5 and +0.5 fixed in the project protocol. Values at either cut lie in the middle band, named `intermediate` in the analysis output. `band_boundary_sensitive` flags a digitization interval touching either cut. The original study did not define these three bands as pathology stages.
- `figure9_labels_train.csv`, `figure9_labels_val.csv` and `figure9_labels_test.csv` contain one row per linked mouse. Another table retains the 14 figure IDs without a named direct image crop. The CSV column `group_figure9b` supplies source context. Treatment, filename, specimen number and source-folder partition must never be predictors. The concatenated label revision hash is `646c053c45036b60e282667ad778c16fe637424a8746979214a4a39363d5c488`.

The 12/4/5 animal split for the mouse-level readout was fixed before label extraction. It preserves the independent group assignments for the seven manually outlined mice. The seven-mouse split evaluates newly fitted segmentation components within this public cohort. The original gland U-Net was trained from the same source archive. [Frozen protocol](PROTOCOL.md)

## Secondary crypt-area benchmark

The predictor is the number of predicted gland pixels inside predicted mucosa divided by the predicted mucosal pixel count. The measurement uses the original Shan gland network, raw stain colors, a strict threshold above 127/255 and the frozen mucosa network. The regression fits one slope and one intercept on training mice. When several sections from a mouse are used in an optional analysis, their combined training weight equals the weight of any other mouse. A training-mouse median supplies the comparison for absolute error.

The prespecified short benchmark uses the first section of each mouse in lexical sample-ID order on every split. Its sampling table includes only IDs, assignments and input hashes. The 12 training mice and four validation mice are reported first. The five test mice use the same rule after the shared model freeze. These results answer a single-section question. The software also supports a separate analysis that averages all available sections from each animal.

```sh
python tools/prepare_area_snapshot.py
python tools/area_benchmark.py plan --data ../colon_data/shan
python tools/area_benchmark.py prepare --data ../colon_data/shan --limit-per-mouse 1 --weights .cache/area_settings_snapshot
python tools/area_benchmark.py fit-val --data ../colon_data/shan --limit-per-mouse 1 --weights .cache/area_settings_snapshot
python tools/area_benchmark.py prepare --data ../colon_data/shan --limit-per-mouse 1 --weights .cache/area_settings_snapshot --prepare-test
python tools/area_benchmark.py test --data ../colon_data/shan --limit-per-mouse 1 --weights .cache/area_settings_snapshot
```

The frozen first-ring model uses the gland selection file as it existed when its regression coefficients were fitted. Later in the same development run the deployment selection appended `deployed_backend: shan` to this JSON. The snapshot helper verifies the original file hash and links the same frozen segmentation weights. Both selections use identical raw inputs and threshold 127. Re-run benchmarks into a new directory with `--out` to preserve the distributed result files.

The public area split contains four validation animals. Two of them supplied mucosal outline labels for refitting the segmentation component after model selection. Gland thresholds were also selected in the manual validation subset. This development comparison therefore estimates correspondence with the mouse-level injury reference under the fitted segmentation pipeline. The final test uses separate mouse IDs.
