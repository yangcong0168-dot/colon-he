# Experimental single-image crypt segmentation against manual outlines

We prespecified the two held-out mice in the original split and included all three sections with pixel annotations. We uploaded each image twice at 0.5 µm/px, once in its native colors and once under a fixed multiplicative green cast (RGB white point 178, 200, 172). The experimental workflow estimated the glass white point, mucosa and crypts. We compared its aligned masks to manual crypt and mucosal outlines. This supplementary check followed the rank-association study in 20 IMPC mice. Parameters were unchanged after viewing the results.

| Condition | Images passing checks | Mucosa Dice | End-to-end crypt Dice | Crypt fraction MAE (percentage points) |
|---|---:|---:|---:|---:|
| Native color | 3/3 | 0.948 | 0.886 | 3.32 |
| Simulated dim green illumination | 3/3 | 0.948 | 0.886 | 3.16 |

Dice includes the raw masks for every upload. Area error includes every audited reading with an available raw denominator, averaged within mouse and then across mice. Of 735 eligible manual outlines on the three images, 733 were labeled normal. Both illumination conditions use the same tissue. This check estimates pixel overlap in these sections. Accuracy on damaged crypts in other laboratories remains unknown.

[Section-level measurements](sections.csv) · [Machine-readable results](results.json) · [Independent camera-image study](../crypt_replication/README.md)
