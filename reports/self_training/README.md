# Does teacher-assisted training recover more manually outlined crypts?

The extra teacher labels improved pixel overlap and increased the number of reference crypts with at least half their area covered. The number of entirely missed reference crypts rose from 1 to 4. All four misses occurred in mouse 013. The two development mice support a descriptive comparison and cannot establish that self-training reduces missed crypts in a new experiment. [Per-mouse polygon counts](polygon_mice.csv) · [Mouse-weighted metrics](summary.json)

| Development validation, 4 sections / 2 mice | Matched manual control | Matched teacher-assisted | Earlier manual model |
| --- | ---: | ---: | ---: |
| Optimizer updates | 480 | 480 | 1,800 |
| Dice | 0.7784 | 0.7996 | 0.8676 |
| Pixel recall | 80.45% | 82.04% | 89.73% |
| Pixel precision | 76.18% | 78.93% | 84.44% |
| Mean absolute area error, mm² | 0.0730 | 0.0755 | 0.0554 |
| Manual crypts at least half covered, pooled | 670/739 | 684/739 | Unavailable |
| Manual crypts with zero overlap, pooled | 1/739 | 4/739 | Unavailable |

Dice, recall, precision and absolute area error give equal weight to each mouse. The last two rows count all native manual polygons, with 549 in mouse 013 and 190 in mouse 077. Giving the mice equal weight, at-least-half coverage rose from 91.65% to 94.30% and zero overlap rose from 0.09% to 0.36%. Mouse 013 lost 0.80 percentage points in pixel recall and mouse 077 gained 3.98 points. The historical model used more iterations and a different training schedule. Its stored development validation scores come from three training mice, before its subsequent refit. This supplementary comparison uses one training seed, two validation animals and tissue annotations from one study. The release continues to use its previously frozen crypt model. [Individual measurements](validation_mice.csv) · [Coverage summary](polygon_summary.json) · [Historical development comparison](../crypt_challenger_validation_sections.csv)

## Training and evaluation

Two networks started with identical random weights and saw the same three expert-labelled image patches at each of 480 optimizer steps. The control learned from the 7 manually annotated source sections from 3 original training mice. The second network also received a patch from 1 of 8 additional training mice per step. Its targets came from the published Shan gland segmentation network. The additional eight sections had no manual gland mask in this archive. Selection used the first eligible mouse and section IDs in lexical order. The source images are transverse mouse colon H&E at 0.5 µm/pixel. [Locked experiment](protocol.json) · [Source image list](selection.csv) · [Original paper](https://doi.org/10.1371/journal.pone.0252429) · [Authors’ archive](https://osf.io/s93hw/)

Both students used the same five-level U-Net operating at 1 µm/pixel, the same stained-image augmentation, the same Adam settings and the same number of expert-labelled patches. The extra loss had weight 0.30, and its pass used frozen batch-normalization statistics. At the training grid, the published teacher and an optical tissue mask selected 1,426,504 high-confidence gland pixels and 2,350,515 nearby high-confidence background pixels in the eight sections. All other pixels received zero weight in the extra loss. This was a single round of teacher-generated labels. An additional H&E uploaded for analysis is processed using the fixed release weights. The teacher's confident mistakes can propagate to the student. The original teacher came from the same study and its exact training-image membership is uncertain. [Learning code](../../tools/self_train_crypts.py) · [Per-section pseudo-label coverage](training_pixel_counts.csv) · [Before-validation weight digests](training_finished.json)

Both students were frozen before scoring the original four development validation sections from mice 013 and 077. Their native-resolution predictions were thresholded strictly above 127 within the manual mucosal boundary. The section-level results include native-pixel confusion counts and mm² area errors using 0.25 µm² per pixel. Each mouse has equal weight in the comparison, after averaging sections within that animal. The separate polygon audit intersects each manual gland polygon with the reference gland union and mucosa and measures the fraction covered by a prediction. It retains the distinction between zero overlap and at least half the polygon covered. A prediction touching two glands can overlap both, so this measure does not establish one-to-one gland detection or counting accuracy. [Native pixel counts](validation_sections.csv) · [Per-mouse measurements](validation_mice.csv) · [Polygon protocol](secondary_polygon_audit_protocol.json) · [Per-polygon measurements](validation_polygon_coverage.csv)

## Reproduce in a separate directory

From the software directory, populate the raw data as described in the source audit. Place the verified authors’ `gland_unet.hdf5` in the scratch weights directory. Each command uses the original source manifest, image hashes and fixed random seed. The completed report and weight locations are protected against reuse. [Source acquisition and calibration](../../SHAN_DATA.md) · [Saved research weight pair](../../weights/research/crypt_self_training/)

```sh
python tools/self_train_crypts.py lock --out ../scratch/self_training/reports --weights ../scratch/self_training/weights
python tools/self_train_crypts.py train --out ../scratch/self_training/reports --weights ../scratch/self_training/weights --cache ../scratch/self_training/cache
python tools/self_train_crypts.py validate --out ../scratch/self_training/reports --weights ../scratch/self_training/weights
```
