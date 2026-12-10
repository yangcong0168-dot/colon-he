# Colon H&E

Upload one H&E-stained cross section of a mouse colon to see the predicted mucosal boundary, measure crypt area, and estimate epithelial injury. The software outlines the mucosa automatically. The local web app, Python interface, and command line use the same analysis function. Before using the measurements in an experiment, check the segmentation overlay and confirm the original image's pixel size.

Try a bundled H&E image with a published reference score. On the 0–3 epithelial injury scale, mean absolute error was 0.27 points in the primary test cohort of 154 mice and 0.46 points in a separate test of 37 mice from different dates and litters. Crypt segmentation was more sensitive to the image source. On three manually outlined Shan images from two mice, the mean absolute error in crypt area fraction was 2.33 percentage points. On images from another source, the original model detected no crypts in 13 of 16 mice. The software flags empty crypt masks and implausible mucosal area measurements and preserves the original outputs for review. [Scored example images](examples/README.md) · [Test results and limitations](reports/RESULTS.md)

## Team contributions

- **Waver Zhao** added the module for checking the runtime environment and debugging setup issues.
- **Li** wrote test code for the project.
- **yangcong0168-dot** developed the image analysis component.

## Run the Windows app

After setup, run `python Start_Colon_HE.py` from the repository root (or double-click the file on Windows) to check the model weights and open the local web app. Choose a color image containing one colon ring and click **Run analysis**. You can download the overlay, both segmentation masks, a CSV of connected regions, and a JSON file containing all measurements.

On the result page, choose a zoom level and overlay opacity, then select **Apply view**. These controls use the saved masks and the original image. They do not rerun inference. The web interface, graphical launcher, image analysis, and statistics are implemented in Python.

| Output | Interpretation |
|---|---|
| Crypt area fraction within the mucosa | 100 × predicted crypt area inside the mucosal mask ÷ predicted mucosal area. Tissue folds, missed crypts, and errors in the mucosal boundary can all affect this value. |
| Crypt and mucosal areas | Areas in mm², calculated using the input image calibration. Results with an unconfirmed pixel size are marked as previews. |
| IMPC epithelial injury estimate | A continuous 0–3 estimate of the original study's blinded epithelial subscore for one colon ring. The displayed integer is the rounded estimate. |
| Shan relative injury grade | One cross section is used to estimate the mouse's mean epithelial injury z-score. Cutoffs at −0.5 and +0.5 define the lower, intermediate, and higher categories. |
| Quality flags | Flags identify cropped mucosa, low source resolution, assumed calibration, unmeasurable mucosa, or insufficient tissue. The model can also miss severely damaged regions. |

## Install on a teammate’s computer

The tested setup uses 64-bit Python 3.12. Run the following from the repository root in PowerShell. The initial download retrieves two checksum-verified third-party models. Subsequent local inference works offline.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools/fetch_weights.py --include-transfer
.\.venv\Scripts\python.exe -m colon_he.web --open
```

The web app listens on `127.0.0.1:8765` and writes each analysis to a new directory in `outputs/`. Set `COLON_HE_OUTPUT` to choose a different directory. PNG, JPEG, single-plane RGB TIFF, and appropriately cropped single-ring slides in SVS/NDPI are supported. Multi-ring slides need a single-ring export. Images below 256 µm on the shorter side or above 48 million pixels at the analysis resolution are rejected. Ordinary print DPI provides no microscope calibration. If the upload lacks optical calibration, the web interface offers a clearly marked 0.5 µm/px preview. Enter the real microscope or export calibration for experimental area measurements.

## Python interface

### Exploratory measurements with the independent crypt model

Run `python Start_Experimental_Crypt.py` for the graphical launcher, or run `python tools/experimental_crypt.py IMAGE --mpp MICRONS_PER_PIXEL --out NEW_DIRECTORY`. This exports the experimental masks, an overlay on the original image, and a quality-control JSON file. Supply the measured pixel size for ordinary microscope photos. You can omit `--mpp` when the OME metadata or slide scanner provides physical calibration.

In a separate, prespecified test of 20 IMPC mice, the experimental model produced a measurable crypt area fraction for all 20 photos. Spearman's rank correlation with the published epithelial subscore was −0.498 (95% mouse-bootstrap interval −0.836 to −0.030). The default model detected no crypts in 19 of the same 20 images. This cohort has no manual crypt or mucosal outlines, so it cannot establish the accuracy of the area measurements. Using the area fraction to predict an individual mouse's pathology score also requires separate validation. [Example command, output interpretation, and results for each mouse](reports/crypt_replication/README.md)

### Default analysis interface

The input module is independent of training, Flask and model weights. It returns an RGB NumPy array with the exact horizontal and vertical pixel sizes of the mask grid.

```python
from colon_he.image_input import load_section
from colon_he.release import analyze

section = load_section("colon_ring.ome.tif")
print(section.rgb.shape, section.mpp_x, section.mpp_y)

# Supply mpp only when it represents this export's actual source pixel size.
result = analyze("colon_ring.png", "outputs/mouse01_ringA", mpp=0.50)
print(result["crypt_area_pct"], result.get("impc_epithelial_injury"))
```

```powershell
python -m colon_he colon_ring.png --mpp 0.50 --out outputs/mouse01_ringA
```

PNG masks are aligned to the physically resampled image. For cross-image mapping use `source_size_px`, `mask_size_px`, `mask_mpp_x` and `mask_mpp_y` from the JSON. The preview places the source on the left and the overlaid prediction on the right. Gold represents predicted crypt pixels inside the teal mucosal boundary. A connected component can contain merged crypts or a fragment.

Strongly tinted microscope illumination can suppress the original network's crypt output. The acquisition adapter estimates the glass color, requires enough stable bright glass and applies a fixed correction to segmentation only. The overlay remains aligned to the original RGB slide. The original area, color evidence and applied gains are preserved in the audit fields. On four paired development sections, a simulated red cast reduced gland Dice to zero; white balancing recovered Dice to 0.886. These images model one illumination change. See [paired development experiment](COLOR_STRESS.md) and [camera settings](CAMERA_POLICY.md).

## Experimental statistics

To share just the image reader and statistics scripts with a teammate, run `python tools/export_team_tools.py teammate_tools` from the repository root. The output directory contains standalone copies of `image_input.py` and `experiment_statistics.py`, their dependencies, and usage instructions.

Create a CSV with one row per actual section. Include every intended section before examining group differences. A mouse may have repeated sections. Paths are relative to this CSV.

```csv
mouse_id,group,result_json
mouse01,control,outputs/mouse01_ringA/summary.json
mouse01,control,outputs/mouse01_ringB/summary.json
mouse02,KO,outputs/mouse02_ringA/summary.json
```

```powershell
python -m colon_he.experiment_statistics experiment.csv --out experiment_statistics
```

`mice.csv` contains one row per mouse. Crypt coverage pools numerators and denominators within each mouse. A mouse missing a calibrated, measurable section is listed as missing for that primary endpoint. The independent epithelial score can still be summarized for its scored sections. For two groups, `comparison.json` reports mean differences and a two-sided permutation test at the mouse level, including the sign of each contrast. The epithelial comparison is secondary and exploratory. With three independent mice per group there are twenty allocations and the minimum attainable two-sided exact p value is 0.10. The exchangeability assumption depends on the experiment’s allocation, litter and cage structure. [ARRIVE 2.0](https://doi.org/10.1371/journal.pbio.3000411)

## Models

```mermaid
flowchart LR
    A[One transverse H&E] --> B[Microscope calibration]
    B --> C[Mucosa encoder-decoder]
    B --> D[Shan crypt U-Net]
    C --> E[Intersect masks and measure areas]
    D --> E
    A --> F[Illumination correction and multi-scale tissue views]
    F --> G[IMPC section-level epithelial score]
    B --> H[Shan mouse-relative epithelial estimate]
```

Shan’s gland network uses overlapping 512-pixel tiles at 0.5 µm/px. A validation-selected cutoff of 127 on its 0–255 output retained more crypt tissue. A separate small U-Net trained on manual tissue boundaries identifies mucosa on a 3 µm grid. The independent crypt U-Net benchmark was trained from random initialization. The IMPC analysis uses the corresponding numbered section’s epithelial subscore and compares fixed image features, a supervised ordinal head and adaptation of the last convolutional layers. It preserves the study’s fractional scores. Wild-type and mutant animals in the IMPC study underwent DSS challenge. The Shan model compares hand-engineered texture with an image encoder and estimates a digitized **mouse-level** reference.

## Evidence and reproduction

The [combined scored-photo index](manifests/impc_scored_photos.csv) links every eligible section to its native image URL, original epithelial subscore, specimen, section number, pixel digest and locked study role. It covers **1,916 distinct images from 958 mice** over three studies. The primary study used 441/139/154 mice for training/validation/testing. A second study used 37 new mice for date- and litter-independent testing. A third targeted 192 more animals and analyzed 92/32/63 for additional training/validation/testing. Data-quality exclusions were applied to entire animals. [Expanded training study](reports/impc_expansion/README.md) · [Separate test of atrophic crypts](reports/atrophy_challenge/README.md)

On the upload page, select **Also run the experimental crypt model** to see both overlays and the independent epithelial injury estimate for the same calibrated image. The standalone experimental launcher creates a results directory under `Experimental_Crypt_Results` beside the source image. If that location is read-only, you can choose another directory. In the experimental overlay, cyan marks mucosa and bright green marks crypts. On three expert-outlined Shan images containing mostly normal crypts, this workflow achieved an end-to-end crypt Dice score of 0.886 and a mean absolute error in crypt area fraction of 3.32 percentage points. [Standalone launcher](Start_Experimental_Crypt.py) · [Comparison with expert outlines](reports/experimental_mask_agreement/README.md)

- Read [held-out results and limits](reports/RESULTS.md) before interpreting a prediction as an experimental finding.
- Compare the [same-center date/litter replication](reports/impc_replication/README.md), [independent-source crypt-area challenge](reports/area_results.md) and [paired self-training experiment](reports/self_training/README.md). Run `python tools/check_report_numbers.py` to cross-check the published measurements directly from the CSV files using the Python standard library.
- The [IMPC image and score manifest](manifests/impc_numbered_sections.csv) lists the original image URL, matching epithelial score, predefined partition and eligibility for each locked photo. [Study characteristics](manifests/impc_split_characteristics.csv) give animal and grade counts. [Shan image manifest](manifests/shan_sections.csv) identifies each archive member and its mouse-level reference interval.
- [Reproduce training and testing](REPRODUCE.md) documents acquisition, fixed partitions, fitting, freeze verification and evaluation.
- [Recipient-side verification](REPRODUCIBILITY_CHECKS.md) records the clean Windows installation, verified model downloads, offline analysis of a public sample and independent execution of the two teammate modules.
- Source methods and data are documented in [Shan data](SHAN_DATA.md), [IMPC protocol](IMPC_PROTOCOL.md), [Shan protocol](PROTOCOL.md), and [third-party materials](THIRD_PARTY.md).
- The original studies use different endpoints. Tables and confidence intervals in this repository identify their source, unit of analysis, sampling rule and reference standard. [CLAIM 2024](https://doi.org/10.1148/ryai.240300)

## Repository layout

| Location | Responsibility |
|---|---|
| `colon_he/image_input.py` | Standalone calibrated image reading |
| `colon_he/release.py`, `analysis.py`, `camera.py`, `pipeline.py` | Public inference, structural and input checks, color-aware quantification and frozen raw reference |
| `colon_he/statistics.py` | Mouse-level aggregation, inference and metrics |
| `colon_he/web.py` | Local upload interface |
| `colon_he/mucosa*.py`, `glands.py`, `crypt_challenger.py` | Segmentation and independent comparison |
| `colon_he/impc.py`, `severity.py`, `transfer.py` | Epithelial-injury estimators |
| `tools/`, `weights/`, `reports/` | Acquisition/training scripts, fitted models and actual results |
| `tests/` | Image calibration, upload, inference and animal-level bookkeeping checks |
