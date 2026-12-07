# Frozen segmentation results on the two reserved Shan specimens

The 05:46 UTC freeze preceded a single evaluation of 079 and 083. All 23 entries in the freeze manifest matched their recorded SHA-256 at evaluation. Each of these mice was absent from the training and validation of both new models. The original Shan study supplies the manual reference outlines for all three sections. [Freeze manifest](../weights/analysis_freeze.json) · [Dataset](../SHAN_DATA.md)

| Specimen | Sections | Automatic mucosa Dice | Independent crypt Dice in manual mucosa | Independent crypt-fraction error in manual mucosa |
| --- | ---: | ---: | ---: | ---: |
| 079 | 2 | 0.9443 | 0.8923 | −2.59 percentage points |
| 083 | 1 | 0.9511 | 0.9174 | −4.39 percentage points |
| Equal-mouse mean | 3 sections in 2 mice | 0.9477 | 0.9049 | −3.49 percentage points |

The table averages section-level values within each mouse. Across the individual sections, predicted mucosal area differed from the manual reference by −4.68%, +2.76% and +0.72% for 079_1, 079_5 and 083_2, respectively. The independent gland model underestimated the proportion occupied by glands on all three, even when the manual mucosal region was supplied. A negative gland-fraction error denotes underestimation. [Mucosa sections](mucosa_test_sections.csv) · [Mucosa mice](mucosa_test_mice.csv) · [Independent crypt sections](crypt_challenger_test_sections.csv) · [Independent crypt mice](crypt_challenger_test_mice.csv)

Summing pixels across sections instead gives mucosal Dice 0.9484 (TP 11,912,787, FP 665,187, FN 630,529) and independent crypt Dice 0.9054 (TP 6,414,936, FP 466,702, FN 873,628). These pooled values weight larger sections more heavily. Two held-out mice from the same image source do not establish accuracy in a new laboratory. The deployed crypt default was fixed separately to the published Shan model on the development data. The independent model is a prespecified comparator. [Development comparison](../CRYPT_CHALLENGER.md)
