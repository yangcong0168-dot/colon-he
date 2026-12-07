# Does crypt area fraction track colonic epithelial injury?

In Shan’s mouse colon H&E images, a smaller predicted crypt area fraction generally accompanied more severe epithelial injury. The association did not replicate in independent IMPC micrographs. On 13 of 16 original-color IMPC images the model returned zero crypt pixels. Such a result alone cannot establish complete crypt loss.

## Shan data

We selected one section per mouse using a prespecified filename order. The crypt area fraction was the number of predicted crypt pixels within predicted mucosa divided by the number of predicted mucosa pixels. The fit to 12 training mice gave **predicted epithelial change z = 2.027 − 6.260 × area fraction**, with the fraction expressed on a 0–1 scale. The reference was the animal-level epithelial change z score for each mouse labeled in the heatmap in Fig. 9b of the original paper. That score summarizes several sections per mouse and was standardized within the original study cohort. [Data and calculations](../SHAN_DATA.md) · [Original Fig. 9](https://doi.org/10.1371/journal.pone.0252429.g009)

| One section per mouse | Spearman ρ, area fraction vs. reference injury | Mean absolute error (z) | Error using the training-mouse median (z) | Three-grade agreement |
|---|---:|---:|---:|---:|
| Validation, 4 mice | −0.60 | 0.694 | 0.757 | 2/4 |
| Held-out test, 5 mice | −0.89 | 0.217 | 1.446 | 5/5 |

Four test mice had a low reference grade and one had a high grade. None had an intermediate grade. The largest individual error was 0.804 z, even though the predicted and reference grades agreed for that mouse. The original gland U-Net came from the study that supplied these sections, so these data cannot establish segmentation accuracy on external sections. [Validation results by mouse](area_first_val_mice.csv) · [Test results by mouse](area_first_test_mice.csv)

## Independent IMPC micrographs

In the locked test set, 153 mice met the image quality and scale-bar criteria for section 1. We selected the first 16 in the preregistered order, one photo per mouse from 16 different litters. The 200 µm scale bar spanned 342 native pixels in every photo, or approximately 0.585 µm/pixel. We calibrated both axes using the 1:1 pixel aspect ratio recorded in the image header, resampled to 0.5 µm/pixel, and excluded the printed scale-bar region. We linked the official epithelial score for the same mouse and section only after measuring every image. [Preregistered protocol](../IMPC_AREA_PROTOCOL.md) · [IMPC scoring procedure](https://web.mousephenotype.org/impress/pdf?procID=235)

| Fixed method | Mice with paired results | Paired photos with zero predicted crypt pixels | Spearman ρ, area fraction vs. epithelial score | 95% mouse bootstrap interval |
|---|---:|---:|---:|---:|
| Original-color H&E | 16 | 13/16 | −0.072 | −0.461 to +0.372 |
| Fixed camera color policy | 15 | 12/15 | −0.090 | −0.510 to +0.396 |

The color policy passed 13 photos without correction and corrected two. One required color review and was excluded from that arm’s correlation analysis. All 16 had a nonempty predicted mucosa mask and an epithelial reference score. The original-color model classified a median of 98.6% of the entire frame as mucosa. Both correlations were close to zero and both intervals included zero. Of 10,000 mouse-level bootstrap samples per arm, 324 and 332, respectively, had a constant variable and an undefined rank correlation. Pixel-level reference crypt masks were unavailable, so segmentation accuracy could not be calculated. [Measurements by image](impc_area_sections.csv) · [Statistical output](impc_area_association.json)

**Post hoc structural quality check.** We used the same 16 original images with their scale bars intact. Applying the released camera policy and mucosa model, we separately checked whether predicted mucosa covered almost the entire frame despite substantial bright slide glass. All 16 passed the tissue precheck. Nine triggered mucosal extent review and seven passed. All nine flagged photos had zero predicted crypt pixels in the primary analysis. Four other zero-detection photos passed the extent check. The table retains the original sample counts and correlations. This cohort informed the later zero-crypt review rule, which requires evaluation on other animals. [Extent audit by image](impc_area_posthoc_extent.csv) · [Audit summary](impc_area_posthoc_extent.json)
