# Crypt area measurements in an independent IMPC replication sample

From 37 newly acquired IMPC mice, we prespecified the first 20 in lexicographic order by `specimen_id` and used section 1 from each animal. We verified the 200 µm scale bar in all 20 original photos. These mice came from 16 litters. Neither a mouse identifier nor a pixel-identical image overlapped with the earlier IMPC cohort. [Sample manifest](sampling.csv) · [Prespecified measurement protocol](protocol.json)

Both pipelines measured the same full photographs at 0.5 µm/pixel and used the previously trained mucosa model. The first used the Shan authors’ gland U-Net with the frozen camera color policy. The second used an independent crypt network trained solely on the Shan source data. Its fixed white-point correction requires at least 5% of grid pixels to support a stable glass color and an estimated white point of at least 100/255 in every RGB channel. When those criteria hold, each channel is multiplied by 255 divided by its white-point value. All segmentations were computed before linkage to the epithelial scores. [Model and code checksums](model_sources.json)

The **raw area fraction** is predicted crypt area divided by predicted mucosa area. The **reportable fraction** also requires the image to pass checks on scale, tissue, field of view, color and mucosal extent, with at least one crypt pixel in a nonempty mucosa mask. A zero detection remains zero in the audit output. The reportable result is left empty with a reason for review. If the independent network’s white-point criteria are unmet, its original-image estimate is provided for review only. All selected mice were retained without substitutions. The area percentage was not converted to the official 0–3 epithelial score.

## Results

Across the 20 photos, smaller crypt area fractions from the independent network generally accompanied higher official epithelial injury scores. The Shan network detected crypts in only one photo, which limited quantitative comparison. All 40 image-by-method predictions were locked at 06:46:20 UTC before linkage to official scores. Every mouse had a score, and the scores spanned 0 to 3. [Prediction lock](predictions_locked.json) · [Numerators, denominators, timing and review reasons by mouse](scored_sections.csv)

| Method and quality checks | Mice with an available fraction | Mice with zero detected crypt pixels | Spearman ρ | 95% mouse bootstrap interval |
|---|---:|---:|---:|---:|
| Shan with released color policy, before review | 20/20 | 19/20 | −0.041 | −0.270 to +0.164 |
| Shan with released color policy, after quality checks | 1/20 | 19 referred for review | Not estimable | Not estimable |
| Independent network with fixed white point, before and after quality checks | 20/20 | 0/20 | −0.498 | −0.836 to −0.030 |

The Shan camera policy corrected 12 photos and retained the original colors in eight. Even for its one photo that passed quality checks, the pipeline detected only 47 crypt pixels among 10,558,061 predicted mucosal pixels (0.00045%). Reference scores for the other 19 zero-detection photos spanned 0 to 3. All 20 images met the independent network’s white-point criteria. Its area fractions ranged from **0.061% to 7.563%, with a median of 1.444%**. Only one photo passed quality checks for both methods, leaving too few for a comparison restricted to jointly reportable results. [Statistical output](results.json)

**Interpretation.** This rank association comes from a small external image sample. The photos lack manual crypt and mucosa outlines, so the correlation cannot establish segmentation accuracy or convert an area fraction into an individual animal’s pathology score. Intervals used 10,000 mouse-level bootstrap samples without adjustment for shared litter. In the Shan analysis before review, 3,551 resamples had a constant value and an undefined correlation. All 10,000 correlations were defined for the independent network. The earlier 16-mouse cohort informed the zero-detection review rule. These 20 mice provide a separate test. [Earlier 16-mouse results](../area_results.md)

On an Intel Core i7-11700K, both pipelines together took approximately **19.8 minutes, or 59.3 seconds per mouse**. The Shan segmentation branch averaged 50.9 seconds per mouse and the independent network 8.1 seconds, with additional time for image loading and shared quality checks. The per-mouse file records timing for each image and each branch.

## Run the analysis on your own images

On Windows, double-click **Start_Experimental_Crypt.cmd** in the repository root and select one native-resolution transverse mouse colon H&E image. Alternatively, run the following command in PowerShell from the repository root. The example uses 0.5847953216374269 µm/pixel because the 200 µm scale bar on this public image spans 342 native pixels. Use the actual microscope calibration for your own image.

```powershell
python tools/experimental_crypt.py "../colon_data/impc_replication/images/037ef98db6c125dee4fade4333baf866_s1.jpg" --mpp 0.5847953216374269 --out "experimental_outputs/first_mouse"
```

The software can read physical calibration from OME or scanner metadata. Ordinary JPGs, PNGs and TIFFs with only generic resolution tags require an explicit `--mpp`. Use a new or empty output directory for each run. Run `python tools/experimental_crypt.py --help` to inspect the options. Record the image source and sample identifiers with `--source-url`, `--specimen-id` and `--observation-id`.

| Output file | What to check |
|---|---|
| `overlay.png` | Outlines on the original-color image. Cyan marks predicted mucosa. Bright green with a dark outer edge marks predicted crypts. |
| `experimental_mask.png` | Pixel value 0 is outside predicted mucosa, 128 is other tissue within predicted mucosa, and 255 is predicted crypt within mucosa. Every pixel above 0 contributes to the denominator. |
| `experimental_result.json` | `measurement.raw_fraction` gives the area fraction on a 0–1 scale. `research_fraction_after_qc` records the same fraction if quality checks pass. If review is required, this field is empty and `review_reasons` explains why. |

In the example overlay, a small green circle on bare glass just above the black scale bar at the lower right was labeled as crypt. Some gland-like structures within the tissue lack a green outline. Review each overlay with someone familiar with colon histology to identify false positives and missed crypts, including in images that pass automated checks.

We reran section 1 from the first mouse shown above. The exported mask contains **93,401** crypt pixels and **6,327,762** mucosa pixels, a fraction of **1.4761%**, matching the value locked before unblinding. This exploratory command writes separate outputs. The default experimental statistics use results from the released pipeline. Original photos are from IMPC, Wellcome Sanger Institute 3i and BioImage Archive S-BIAD3147. [Original photograph](https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/147/S-BIAD3147/Files/WTSI/DSS_001/DSS_DSS_001/DSS_DSS_018_001/experimental/c2e4ac0f74f1211f812d12e29f9d19c5.jpg) · [Attribution license](https://creativecommons.org/licenses/by/4.0/)
