# How often the released software reports an IMPC epithelial score

Each of the 154 held-out mice had two matched photos. The software reported an IMPC epithelial score on the 0–3 scale for **279/308 photos (90.6%)**. Of the 154 mice, 142 had at least one scored photo and 137 had both photos scored. The remaining 29 photos all showed a strong color cast without enough stable glass background to support automated correction.

| Evaluation set | Photos | Mice | Mean absolute error on the 0–3 scale | Agreement after rounding to integer grades |
| --- | ---: | ---: | ---: | ---: |
| All held-out photos evaluated by the model | 308 | 154 | 0.268 | 72.7% |
| Photos for which the software reported a score | 279 | 142 | 0.244 | 75.4% |

We averaged the available sections within each mouse, then weighted mice equally. Mean absolute error (MAE) uses the original scores, including fractional reference values. Grade agreement uses the nearest integer from 0 to 3, with half points rounded up. Which photos passed the checks affects performance in the reported subset. For reference grades 0 through 3, coverage was **95/100, 110/120, 38/50 and 36/38**, respectively. Only 76% of grade 2 photos passed.

The printed 200 µm scale bar matched the template on 307 photos. One photo used an assumed 0.5 µm/px. The software processed 194 photos through its ordinary image path, automatically corrected strong color casts on 85, and referred 29 for color review. Color correction applies to crypt segmentation. The IMPC estimator uses the original image with its own preprocessing. The additional mucosal extent check affects reporting of structural area measurements only. The epithelial scores and coverage here are independent of that check.

These held-out mice came from the same IMPC/Sanger image source. Slide scanning, tissue sampling, genotype and staining may differ in another laboratory. The error estimates apply to the data evaluated here. [Results by photo](sections.csv) · [Coverage by mouse](mice.csv) · [Full statistics](summary.json) · [Prespecified score reporting rules](../../QC_RELEASE.md)
