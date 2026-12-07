# Reproducing the experiments

This repository contains the fitted, CPU-compatible study models. Run `python tools/fetch_weights.py --include-transfer` to obtain the two official third-party weight files, and `python -m unittest discover -s tests -v` to exercise the public interfaces. Install `requirements-research.txt` in the same Python 3.12 environment for research tools. Network downloads can take longer than inference. The commands below assume the current directory is the repository root.

## Source data and assignments

```powershell
python tools/fetch_shan.py --out ../colon_data/shan
python tools/fetch_shan_cohort.py --out ../colon_data/shan
python tools/fetch_impc_histology.py lock --root ../colon_data/impc --limit 750
python tools/fetch_impc_histology.py labels --root ../colon_data/impc
python tools/fetch_impc_histology.py fetch --root ../colon_data/impc --workers 10
python tools/fetch_optical_pilots.py --root ../colon_data/impc
python tools/audit_impc_images.py --root ../colon_data/impc --require-complete --check-archive
python tools/prepare_dicker_fields.py ../colon_data/score_sources/dicker_2022 --fetch
```

Shan’s official source ZIP is approximately 3.3 GB. The IMPC downloader selects only the fixed cohort. Six additional optical-pilot photos were used during development and excluded when selecting the subsequent independent replication sample. Their source URLs and SHA-256 values are pinned in the [optical-pilot manifest](manifests/impc_optical_pilots.csv). Preserve the exact `cohort_manifest.csv`, `cohort_lock.csv`, `eligible_mice.csv` and file hashes. Retain the software version corresponding to the published results if an upstream source changes.

Each Shan section inherits its original mouse prefix. The manual-mask study assigns seven mice across 3/2/2 train/validation/test animals. The weakly supervised grade study assigns 21 mice across 12/4/5 animals. The much larger IMPC study partitions the original specimen IDs by hash before inspecting outcomes. Its media audit verifies paired section numbers, original file identity, dimensions and true decoded-pixel uniqueness. Eligibility requires two canonical ring photographs and a complete matched scoring record. Source group, genotype, date, animal ID and filenames are excluded from image features. [Shan protocol](PROTOCOL.md) · [IMPC protocol](IMPC_PROTOCOL.md)

## Refit without replacing the released results

Use a **separate disposable checkout** for refitting. Keep original reports and weights for comparison. In the refit checkout, archive the precomputed `reports/` and project-fitted `weights/` directories elsewhere, create empty output directories, and run the weight downloader. The trainer’s existing-output guards are intentional. Cache paths under `.cache/` can be reused for the same source data and feature version.

```powershell
python tools/train_mucosa.py fit --data ../colon_data/shan/manual
python tools/train_mucosa_context.py --data ../colon_data/shan/manual
python tools/crypt_validation.py select ../colon_data/shan/manual --split validation
python tools/train_crypt_challenger.py fit --data ../colon_data/shan/manual
python -c "import json,pathlib; p=pathlib.Path('weights/gland_settings.json'); d=json.loads(p.read_text()); c=json.loads(pathlib.Path('reports/crypt_challenger_selection.json').read_text()); d['deployed_backend']={'shan':'shan','independent_unet':'independent'}[c['selected_backend']]; p.write_text(json.dumps(d,indent=2),encoding='utf-8')"
python tools/train_grade.py fit ../colon_data/shan/cohort_manifest.csv
python tools/freeze.py --inventory ../colon_data/shan/cohort_manifest.csv
python tools/camera_color_stress.py --data ../colon_data/shan/manual --camera ../colon_data/impc/images/train/0a4b766de88cdb50e9a511431b5829d6_s1.jpg
python tools/qualify_camera.py
python tools/train_impc.py fit ../colon_data/impc --endpoint section
```

The published Shan U-Net is fixed. Threshold selection uses validation animals exclusively. The independent crypt network and mucosa encoder–decoder use random initialization and refit on development mice once their settings are chosen. The Shan epithelial grade comparison selects among a constant, fixed H&E texture and frozen MobileNet features, weighted equally by animal. The IMPC study separately compares its prespecified candidates on section-specific epithelial scores. Its files `impc_injury.json` and `impc_freeze.json` store the selected coefficients, encoder settings, development input hashes and selection scope. Review the generated crypt challenger selection before any new implementation is deployed. The released gland settings record the selected default explicitly.

```powershell
python tools/freeze.py --verify --inventory ../colon_data/shan/cohort_manifest.csv
python tools/crypt_validation.py test ../colon_data/shan/manual --split test
python tools/train_mucosa.py evaluate --data ../colon_data/shan/manual
python tools/train_crypt_challenger.py evaluate --data ../colon_data/shan/manual
python tools/evaluate_coverage.py ../colon_data/shan/manual
python tools/train_grade.py test ../colon_data/shan/cohort_manifest.csv
python tools/audit_shan_grade.py ../colon_data/shan
python tools/train_impc.py test ../colon_data/impc
python tools/cross_study.py ../colon_data/shan
python tools/export_manifests.py ../colon_data
```

The manual-gland Dice table uses the reference mucosa as its region of evaluation. The end-to-end coverage table uses **both predicted masks** and compares the resulting percentage against the ratio from **both manual masks**. Per-section errors are averaged within each mouse and then across mice. The cell and crypt counts are nested within each animal. The primary injury error is the absolute difference on the original continuous scale, averaged with the same mouse weights. Whole-mouse pooled predictions and confusion tables have separate labels. Confidence intervals resample complete mice. A five-mouse holdout has limited grade coverage.

## Independent checks

**Replay with the released weights.** Run these commands from a disposable copy containing the released `weights/` and the source data above. Use a fresh output directory for each replay. The area-only comparator predates the additional deployment-backend field in `gland_settings.json`. The snapshot helper reconstructs its original byte-checked configuration. One section per mouse is chosen alphabetically before reading the outcomes.

```powershell
python tools/prepare_area_snapshot.py
$areaWeights = ".cache/area_settings_snapshot"
python tools/area_benchmark.py plan --data ../colon_data/shan --out .cache/replay/area
python tools/area_benchmark.py prepare --data ../colon_data/shan --weights $areaWeights --limit-per-mouse 1 --out .cache/replay/area
python tools/area_benchmark.py fit-val --data ../colon_data/shan --weights $areaWeights --limit-per-mouse 1 --out .cache/replay/area
python tools/area_benchmark.py prepare --prepare-test --data ../colon_data/shan --weights $areaWeights --limit-per-mouse 1 --out .cache/replay/area
python tools/area_benchmark.py test --data ../colon_data/shan --weights $areaWeights --limit-per-mouse 1 --out .cache/replay/area
```

The independent IMPC replication excludes the original panel, known optical pilots, and overlapping experiment dates and litters. Run the four stages in order. The prediction stage precedes the scoring-data join. The separate coverage audit combines the main IMPC predictions with release decisions and physical-scale evidence.

```powershell
$replica = "../colon_data/impc_replication_replay"
python tools/replicate_impc.py select --data $replica --out .cache/replay/replication
python tools/replicate_impc.py fetch --data $replica --out .cache/replay/replication
python tools/replicate_impc.py predict --data $replica --out .cache/replay/replication
python tools/replicate_impc.py evaluate --data $replica --out .cache/replay/replication
python tools/replication_grade_coverage.py replication --data $replica --study .cache/replay/replication --out .cache/replay/replication-coverage
python tools/audit_public_coverage.py --data ../colon_data/impc --out .cache/replay/coverage
python tools/external_area.py --data ../colon_data/impc --impc-freeze weights/impc_freeze.json --out .cache/replay/impc-area
```

The mouse-level statistics example preselects one public section for each of three control and three DSS mice. It records the input files in `selected_sections.csv` and writes a relative-path `manifest.csv`. The run stage verifies the selection, analyzes the six files and aggregates sections by mouse. The separate Dicker rings have another scoring rubric. The Shan transport check compares rankings across two epithelial scoring systems.

```powershell
python tools/run_statistics_example.py preselect --data ../colon_data/shan --out .cache/replay/three-v-three
python tools/run_statistics_example.py run --data ../colon_data/shan --out .cache/replay/three-v-three --reports .cache/replay/statistics
```

For your own measurements, use `python -m colon_he.experiment_statistics experiment.csv --out results_by_mouse`. The public wrapper retains the frozen mouse-level calculation and publishes its CSV/JSON with the permissions of the selected parent folder. The standalone team export exposes the same calculation as `python experiment_statistics.py experiment.csv --out results_by_mouse`.

### Additional scored mice from new litters

The expansion adds a prespecified round of training using genuinely new scored animals, followed by paired comparisons on separate new validation and test mice. Use the original IMPC raw data and completed 37-mouse replication. Work in a new checkout where `weights/research/impc_expansion` has not been fitted. Alternatively create a separate weights directory containing copies of `impc_injury.json` and `impc_freeze.json` and pass it as shown. The frozen encoder uses the two verified third-party weights in the repository's usual weights directory.

```powershell
$extraData = "../colon_data/impc_expansion_replay"
$extraOut = ".cache/replay/expanded-study"
$extraWeights = ".cache/replay/expanded-weights"
New-Item -ItemType Directory -Force $extraWeights
Copy-Item weights/impc_injury.json,weights/impc_freeze.json -Destination $extraWeights
python tools/expand_grade_study.py select --data $extraData --out $extraOut --weights $extraWeights --previous $replica
python tools/expand_grade_study.py fetch --data $extraData --out $extraOut --weights $extraWeights --previous $replica
python tools/expand_grade_study.py fit --data $extraData --out $extraOut --weights $extraWeights --previous $replica
python tools/expand_grade_study.py evaluate --data $extraData --out $extraOut --weights $extraWeights --previous $replica
```

The fitting stage reads only the additional training scores, freezes the new candidate and writes the candidate and original model's validation/test predictions. The evaluation stage verifies these checksums before requesting the new validation and test scores. The public default uses the original frozen fit. The supplementary [atrophic crypt challenge](reports/atrophy_challenge/README.md) and [semi-supervised crypt comparison](reports/self_training/README.md) document their separate development folds, source annotations and training recipes.

**Rebuild the summary figures and text.** These commands read completed evaluation tables. In a clean refit checkout, use the primary training/testing commands above and generate the area comparator with the five area commands above, setting their `--out` to `reports`. This supplies the required `reports/area_first_test.json`. The camera development experiment supplies `reports/camera_color_summary.json`. For a replay of existing published predictions, the distributed `reports/` already contains the inputs.

```powershell
python tools/plot_results.py
python tools/write_report.py
```

The software pins its image analysis dependencies. Floating-point scores can vary slightly across TensorFlow, CPU and hardware builds. Pixel measurements and the versioned JSON/NPZ estimators remain inspectable without unpickling external objects. [CLAIM 2024](https://doi.org/10.1148/ryai.240300)
