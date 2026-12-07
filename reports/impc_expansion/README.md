# Does adding mice with original epithelial scores improve prediction?

At 2026-12-07T06:34:43.771647+00:00 (UTC) we locked 192 previously unused mice with two photographs per animal. Each came from a distinct litter, and the mice and litters were separate from the two earlier scored cohorts. One added training mouse and one added test mouse each had a littermate whose images were used in an earlier camera illumination check. Experimental dates could overlap. We allocated 96 additional mice to training, 32 to validation and 64 to testing. After checks of native formats and pixel data, 188/192 mice passed imaging quality control. We included only animals with complete source scores and made no replacements.

The original model was fitted on 580 development mice. The expanded model used the same image features and fixed ridge penalty, adding the original section-level scores for 92 mice and 184 sections, for 672 mice in total. We locked the model at 2026-12-07T06:50:06.173669+00:00 (UTC) and locked both models' predictions for new validation and test mice at 2026-12-07T06:50:06.584599+00:00 (UTC) before opening their reference scores. The original model remains the default.

| Cohort | Mice / sections | Original MAE / 3 | Expanded MAE / 3 | Paired change (mouse-level 95% interval) | Rounded agreement, original / expanded |
|---|---:|---:|---:|---|---:|
| New validation | 32 / 64 | 0.264 | 0.263 | -0.001 (-0.020 to +0.018) | 70.3% / 73.4% |
| New test | 63 / 126 | 0.316 | 0.312 | -0.004 (-0.018 to +0.010) | 65.1% / 68.3% |

MAE averages the two sections within each mouse, then averages across mice. The paired change is expanded minus original MAE, so a negative value indicates a reduction in error. The difference uses 10,000 paired mouse-level bootstrap samples. Individual model intervals use 5,000 mouse-level samples. All animals came from the same center.

[Locked cohort and assignments](cohort_lock.csv) · [Reference scores and predictions per image](sections.csv) · [Full metrics](results.json) · [Imaging exclusions](media_decisions.csv)
