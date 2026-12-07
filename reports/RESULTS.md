# Mouse colon H&E analysis of a single cross section

We evaluated two endpoints separately. For a single transverse colon ring, the software measures crypt area as a percentage of mucosal area and estimates the IMPC epithelial injury subscore for the same section. The original subscore ranges from 0 to 3 and includes fractional values. All sections from a mouse stayed in the same partition. These public evaluations did not include CD4-Cre Opa1 KO mice from the intended experiment.

| Held-out task | Sample | Result |
|---|---:|---|
| IMPC epithelial injury score per image | 154 mice, 308 images | Mean absolute error (MAE) **0.268 on the 0–3 scale**, mouse-cluster bootstrap 95% interval 0.239–0.298 |
| Rounded IMPC grades | Same test set | **72.7%** exact agreement, quadratic weighted κ 0.848, errors of at least two grades 0.3% |
| Same-center replication on separate dates and litters | 37 mice, 74 images | MAE **0.458 on the 0–3 scale**, exact agreement **59.5%** |
| Automated crypt area fraction | 2 mice, 3 manually annotated images | MAE **2.33 percentage points**, weighting each mouse equally |
| Relative injury from a single Shan section | 5 mice, 28 images | MAE 0.404 z units against the mouse-level epithelial injury reference |

![Held-out epithelial injury and crypt-area results](performance.png)

## 1. Epithelial injury against the original scores

We matched public IMPC 3i/Sanger cross sections to blinded records using specimen ID, experiment ID, file number and official image sequence number. The target combines epithelial injury, hyperplasia and goblet cell loss in the corresponding section. Fitting and primary error estimates used the original fractional scores. Displayed grades round at 0.5, 1.5 and 2.5. Both wild-type and mutant mice received DSS. [Original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7338221/) · [IMPC scoring fields](https://web.mousephenotype.org/impress/pdf?procID=235)

Of 2,064 candidate mice with numbered image pairs, a prespecified hash order selected 750 mice and 1,500 photographs. Initial training, validation and test assignments were 450, 140 and 160 mice. After checking file availability, duplicate pixels, source scores and acquisition mode, the final sets contained **441 mice/882 images for training**, **139 mice/278 images for validation** and **154 mice/308 images for testing**. Both images from each included mouse used the 3664 × 2748 transverse photography mode. Tissue reached the frame edge in some included images. [Eligibility and analysis protocol](../IMPC_PROTOCOL.md)

Single-image MAE on validation mice selected **Ridge regression with multiscale features**. We refitted the model on training and validation mice before opening test scores. Constant predictions from the pooled development mean and median had test MAEs of 0.767 and 0.749 points, respectively.

| Validation candidate | Image features | Fitting parameter | Validation MAE |
|---|---|---:|---:|
| Training mean | texture | 0 | 0.830 |
| Ridge regression | texture | 10 | 0.502 |
| Ridge regression | texture | 100 | 0.548 |
| Ridge regression | global | 10 | 0.397 |
| Ridge regression | global | 100 | 0.339 |
| Ridge regression | multiscale | 10 | 0.363 |
| Ridge regression | multiscale | 100 | 0.301 |
| Ordinal neural head | multiscale | 0.001 | 0.344 |
| Fine-tuned whole-ring CNN | whole_ring | 0 | 0.312 |

The test confusion matrix counts photographs. Rows show reference grades and columns show predicted grades. Reference-grade recall was grade 0, 78%, grade 1, 75%, grade 2, 58%, grade 3, 71%. Predicting the most frequent development grade for every image achieved 32.5% test agreement. Original scores include fractions, so 1.49 and 1.51 fall into different rounded grades.

| Reference grade | Predicted 0 | Predicted 1 | Predicted 2 | Predicted 3 |
|---|---:|---:|---:|---:|
| 0 | 78 | 22 | 0 | 0 |
| 1 | 23 | 90 | 6 | 1 |
| 2 | 0 | 18 | 29 | 3 |
| 3 | 0 | 0 | 11 | 27 |

We calculated 95% intervals from 5,000 bootstrap samples of mice. The 95% interval for single-image grade agreement was 67.5%–77.6%. This IMPC test used new mice from the same laboratory. Of 144 test litters with recorded IDs, 61 also appeared in development. Error may change with laboratory, tissue preparation or genotype. [Image-level predictions](impc_test_sections.csv) · [Full metrics](impc_test.json)

## 2. Crypt and mucosal segmentation against manual outlines

The Shan set comprised 14 annotated sections from seven mice. Three mice were assigned to training, two to validation and two to this project's test set. Test Dice was **0.948** for automated mucosa, **0.932** for Shan crypt segmentation inside manually outlined mucosa and **0.922** for end-to-end crypt segmentation when both masks were predicted. The independently initialized crypt network achieved Dice 0.905 under the corresponding test. The published Shan network may have seen images from this source. The newly trained mucosa and crypt networks had no access to the two test mice during fitting. [Original paper and data description](https://doi.org/10.1371/journal.pone.0252429)

| Section | Manual crypt area (% of mucosa) | Automated (%) | Error (percentage points) |
|---|---:|---:|---:|
| DSS-2018-28-079_1 | 45.20 | 48.93 | +3.74 |
| DSS-2018-28-079_5 | 59.11 | 57.98 | -1.13 |
| DSS-2018-28-083_2 | 65.93 | 63.70 | -2.23 |

Each fraction uses the crypt numerator and mucosal denominator from its own manual or automated masks. All three sections yielded measurements. This sample is too small to establish accuracy in other laboratories. A simulated red illumination cast was applied to four development images with manual outlines. Crypt Dice was 0.888 before the simulation, 0.000 under the cast, and 0.886 after white balancing the same images. [Section-level segmentation evaluation](segmentation_holdout.md) · [End-to-end area measurements](coverage_test.csv)

## 3. Two scoring systems and a cross-laboratory test

The Shan study released 119 transverse images linked to 21 mice. Figure 9b gives a mean epithelial-change z score for each mouse. Training, validation and test sets comprised 12/4/5 mice (65/26/28 images). The test set contained four lower-band mice and one higher-band mouse, with no intermediate cases. Mouse-weighted single-image band accuracy was 80%. Assigning every test mouse to the lower band would give 80%. Continuous-score test MAE fell from 1.279 z units for the development-mean baseline to 0.404. These five animals give no estimate of intermediate-band accuracy. Averaging section predictions within each mouse yielded MAE 0.321 z units. [Original heatmap](https://doi.org/10.1371/journal.pone.0252429.g009) · [Sensitivity to digitization](grade_test_uncertainty.json)

The frozen IMPC model predicted all 28 images from the five Shan test mice. After averaging within mice, its rank correlation with the independent Shan reference was **ρ = 0.344**, with exact permutation p = 0.650. This tests cross-laboratory ranking across different scales. Absolute error on a common scale cannot be estimated from these data. [Mouse-level results](transport_shan_mice.csv)

Fitting Shan relative injury using only the crypt fraction in each mouse's first image gave held-out MAE 0.217 z units. The Spearman correlation between area fraction and reference injury was -0.894. This exploratory comparison included five mice and no intermediate-band animal. [First-ring results](area_first_test_mice.csv)

## 4. Replication and supplementary checks

### Same-center replication on separate dates and litters

We locked a further 37 mice and saved all predictions before opening any new reference scores. Their 34 recorded experimental dates and 25 litters had no overlap with the original 750 mice. All 74 photographs passed the study's image checks. Epithelial-injury MAE was **0.458 on the 0–3 scale** (95% interval 0.359–0.565), with **59.5%** rounded-grade agreement. The model underestimated 11 of 25 images in the highest reference grade. Each mouse received equal weight. The interval does not adjust for residual correlation within litters or dates. [Replication report](impc_replication/README.md)

### Expanded training in new litters and a third held-out test

We locked 192 mice and 384 photographs from the same source, each mouse from a distinct new litter. The expanded model kept the original image encoder and regression settings, adding **92 newly scored training mice** for a total of 672 mice. Predictions from both models were locked before opening new validation and test scores. Among 63 new test mice, MAE was **0.316** for the original model and **0.312** for the expanded model. The paired difference (expanded minus original) was -0.004 points (95% interval -0.018 to +0.010). Images came from the same center and some experimental dates may overlap. The release retains the original model selected on validation data. [New cohort, validation and test results](impc_expansion/README.md)

### Web app grading coverage in the two additional cohorts

The default model reapplied image, color and physical field-of-view checks. Each mouse received equal weight among sections with a displayed score.

| Cohort | Graded / total images | MAE among graded images | Rounded agreement among graded images | Record |
|---|---:|---:|---:|---|
| Replication on new dates and litters | 74/74 | 0.458 | 59.5% | [Image-level audit](impc_replication_coverage/README.md) |
| Expansion test mice | 111/126 | 0.320 | 63.3% | [Image-level audit](impc_expansion_coverage/README.md) |

### How often the software returns a grade

Of the original 308 test photographs, **279/308 (90.6%)** received an IMPC score after input quality checks. The other 29 required review because of a strong color cast and insufficient glass background. In the graded subset, mouse-weighted MAE was 0.244 and agreement was 75.4%. Reference grade 2 had the lowest retention (38/50). [Coverage by grade](impc_public_coverage/README.md)

### Acquisition effects within the development set

With the architecture fixed, five-fold cross-validation by litter in the original 441 training mice yielded a pooled MAE of 0.294. Holding out 27 mice from the last 10 experimental dates gave MAE 0.434. On the original 139 validation mice, a model using only color and dispersion in the brightest part of the image had MAE 0.810. A model using only date and section number had MAE 0.823. The full-image model had MAE 0.301 on those same animals. Bright pixels may include pale tissue, and these controls capture only some acquisition effects. [Litter and date analyses](impc_dev_relatedness.json) · [Acquisition controls](impc_acquisition_controls/results.json)

### Crypt area in a different image source

We prespecified one image (section 1) for each of 16 IMPC test mice. On native-color images, the model detected mucosa but no crypts in 13/16 sections. Spearman correlation between crypt area fraction and the section's manual epithelial score was -0.072 with native colors and -0.090 with camera correction among 15 mice. This source has no manual crypt masks. These area estimates are insufficient to infer individual injury across sources. After reviewing this study, we added checks for mucosal predictions on glass and empty crypt masks, retaining the raw zero values for audit. Severe injury can also trigger review, so report missing results. [Area replication](area_results.md) · [Zero-detection rule](../DETECTION_LIMIT.md) · [Review of independent manual references](crypt_external_sources.md)

### Independently trained crypt network on new camera photographs

Of 37 IMPC mice from new dates and litters at the same center, we prespecified the first section from 20 mice. We applied two frozen workflows to the same scale-bar images before linking the original epithelial scores. The standard Shan workflow detected no crypts on 19 images and reported an area fraction for **1/20**. The independent crypt network with glass white-point correction reported a fraction for **20/20**. Spearman correlation between its fraction and injury was **-0.498** (mouse-bootstrap 95% interval -0.836 to -0.030). This source has no manual crypt masks and the interval does not account for shared litters. The findings warrant further cross-camera testing. Absolute crypt area accuracy per section remains unknown. The experimental command runs separately from the web default. [Mouse-level results and experimental use](crypt_replication/README.md)

### Coverage of individual manually outlined crypts

Of 735 eligible manual crypt outlines in the two Shan test mice, the default end-to-end mask **missed 3 entirely** and **covered at least half of 728**. The original labels classified **733 as normal** and two as mildly hyperplastic. None were atrophic. One connected prediction can span adjacent crypts. These counts describe pixel coverage per manual outline. The published Shan model may have seen images from this source during training. [By mouse](crypt_polygons/by_mouse.csv) · [By original annotation](crypt_polygons/by_original_attribute.csv)

### Experimental workflow against manual outlines

We ran the complete experimental workflow on three annotated images from the two original Shan holdout mice. Native-color end-to-end crypt Dice was **0.886** and crypt area fraction MAE was **3.32 percentage points**. Simulating dim, green illumination on the same pixels gave 0.886 and 3.16 percentage points, respectively. This supplementary check reused the existing sections. Almost all annotated crypts in these images were labeled normal. [Section-level references and results](experimental_mask_agreement/README.md)

### Missed crypts after semi-supervised training

Two networks trained from random initialization used the same seven manually annotated training images, random seed and 480 updates. One also used images without manual outlines from eight other training mice, with high-confidence predictions from the public Shan model as pseudo-labels. On four annotated validation images from two mice, Dice increased from 0.778 to 0.800 and pixel recall increased from 80.5% to 82.0%. Among 739 manual crypts, complete misses rose from one to four. A longer-trained model using only manual labels achieved Dice 0.868 on the same validation set. The release retains the Shan crypt model selected during validation. The semi-supervised weights are available for research comparison. [Paired experiment](self_training/README.md)

### Leave-one-mouse-out evaluation of atrophic crypts

For two additional mice with atrophy labels, we trained each crypt model from scratch on the remaining development mice and reserved all sections from the target mouse for evaluation. Across 5 sections, experts had outlined 149 atrophic crypts. Within manually outlined mucosa, the model covered at least half the area in **115/149 (77.2%)** and **missed 15 entirely**. All complete misses came from one mouse. Crypts destroyed beyond recognition have no traceable reference outline. The published Shan model's training directory contained these five images, limiting what its results can establish about new injured mice. [Results by mouse and severity of atrophy](atrophy_challenge/README.md)

### Paired perturbation of illumination

Four Shan development images shared the same manual outlines across three simulated conditions. Additional white balancing required an estimable glass color. Crypt Dice was measured inside manual mucosa and summarized within mouse first. These results describe simulated illumination.

| Simulated illumination | Default mucosa Dice | Experimental correction, mucosa Dice | Default crypt Dice | Experimental correction, crypt Dice |
|---|---:|---:|---:|---:|
| Uniform dimming | 0.374 | 0.871 | 0.888 | 0.888 |
| Dim with a green cast | 0.352 | 0.861 | 0.893 | 0.890 |
| Green background with vignetting | 0.350 | 0.744 | 0.893 | 0.891 |

[Prespecified conditions](../ILLUMINATION_PROTOCOL.md) · [Section-level results](dim_illumination/sections.csv)

### Statistics example with three mice per group

From the public Shan development set, we prespecified three DSS and three naïve mice by ID and one section per mouse. Mean crypt area fractions were 20.64% and 42.67%, respectively. The naïve-minus-DSS difference was +22.02 percentage points (two-sided exact permutation p = 0.20). With three mice per group there are 20 assignments and the smallest possible two-sided p is 0.10. These values describe the selected public animals and demonstrate the workflow. [Mouse-level table](statistics_3v3_mice.csv) · [Statistical results](statistics_3v3_comparison.json)

## Use in a DSS experiment

Keep each image's overlay and quality flags. Check crypt and mucosal outlines against the tissue, especially with extensive erosion or ulceration, incomplete sampling, or a strong color cast. Crypt area fraction per mouse can serve as a structural endpoint alongside the continuous IMPC epithelial subscore. The scoring target excludes separate ulcer area and a total inflammation score. With three mice per group, show individual animals and the group difference after aggregating repeated sections within mice. The software supports classroom and exploratory analyses. A formal study requires validation under its own sampling and imaging conditions. [Statistics module](../colon_he/statistics.py) · [ARRIVE guidelines](https://doi.org/10.1371/journal.pbio.3000411) · [CLAIM 2024](https://doi.org/10.1148/ryai.240300)
