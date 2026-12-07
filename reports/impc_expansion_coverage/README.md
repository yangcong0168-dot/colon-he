# Web app epithelial injury grading — Independent test set of the expansion study

We applied the released software's image quality, color and physical field-of-view checks. The frozen model predicted scores for 126 photographs from 63 mice. The app displayed scores for 111 images (88.1%). At least one image received a score in 60 mice, and every image received a score in 51 mice. A matching 200 µm scale bar was available in 126 images. The other 0 used the app's default calibration path.

| Images evaluated | Mouse-weighted MAE on the 0–3 scale | Mouse-weighted rounded-grade agreement |
|---|---:|---:|
| All images with a reference score | 0.316 | 65.1% |
| Images graded by the app | 0.320 | 63.3% |

Images withheld: 15 due to a color cast with insufficient stable glass for correction. The table averages within each mouse and weights each evaluable mouse equally. The graded subset depends on which images pass the checks. This study evaluated the epithelial injury subscore. Independent expert crypt masks were unavailable for a boundary comparison. [Image-level results](sections.csv) · [Grading coverage by mouse](mice.csv) · [Metrics and checksums](summary.json) · [Public image source](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD3147)
