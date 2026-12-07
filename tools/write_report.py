"""Build a readable report directly from final, frozen predictions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def records(path):
    """Read section or mouse observations from the published CSV tables."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def json_file(path):
    """Load the saved study metrics from a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def macro(rows, key):
    """Average the chosen metric over sections within each mouse first."""
    ids = sorted({r["mouse_id"] for r in rows})
    return float(
        np.mean(
            [
                np.mean([float(r[key]) for r in rows if r["mouse_id"] == i])
                for i in ids
            ]
        )
    )


def interval(bounds, digits=2):
    """Format both bounds of an interval at the specified decimal precision."""
    return "–".join(f"{x:.{digits}f}" for x in bounds)


def generate(root):
    """Write the main report from held-out predictions and reference masks."""
    grade = json_file(root / "impc_test.json")
    val = json_file(root / "impc_selection.json")
    result = grade["selected"]
    base = grade["mean_baseline"]
    med = grade["median_baseline"]
    modal_accuracy = grade["modal_grade_baseline"][
        "exact_rounded_grade_accuracy_mouse_macro"
    ]
    ci = result["bootstrap_95pct_mouse_cluster"]
    sg = json_file(root / "grade_test.json")
    weak = sg["selected"]
    baseline_z_mae = sg["development_mean_baseline"][
        "single_section_mouse_macro_mae_z"
    ]
    cross = json_file(root / "transport_shan.json")
    strict = records(root / "gland_test.csv")
    cover = records(root / "coverage_test.csv")
    fresh = records(root / "crypt_challenger_test_sections.csv")
    area = json_file(root / "coverage_test.json")
    area_model = json_file(root / "area_first_test.json")["test"]
    mu = macro(cover, "mucosa_dice")
    crypt = macro(strict, "dice")
    end = macro(cover, "end_to_end_crypt_dice")
    counts = result["confusion_image_counts_true_rows"]
    chosen = val["selected"]
    replication = json_file(root / "impc_replication/results.json")
    replica = replication["frozen_model"]
    external_rank = (
        f"{cross['spearman']:.3f}"
        if cross["spearman"] is not None
        else "not estimable"
    )
    external_p = (
        f"{cross['p_exact_two_sided']:.3f}"
        if cross["p_exact_two_sided"] is not None
        else "not estimable"
    )
    candidate_names = {
        "mean": "Training mean",
        "ridge": "Ridge regression",
        "ordinal_neural": "Ordinal neural head",
        "fine_tuned_ring": "Fine-tuned whole-ring CNN",
    }
    models = "\n".join(
        (
            f"| {candidate_names[r['kind']]} | {r['feature_set']} | "
            f"{r['penalty']:g} | "
            f"{r['metrics']['single_section_mouse_macro_mae']:.3f} |"
        )
        for r in val["candidates"]
    )
    matrix = "\n".join(
        "| " + str(k) + " | " + " | ".join(map(str, row)) + " |"
        for k, row in enumerate(counts)
    )
    recalls = ", ".join(
        f"grade {i}, {v:.0%}"
        if v is not None
        else f"grade {i}, no observations"
        for i, v in enumerate(result["per_grade_recall"])
    )
    sections = "\n".join(
        (
            f"| {r['sample_id']} | {float(r['reference_pct']):.2f} | "
            f"{float(r['predicted_pct']):.2f} | "
            f"{float(r['error_percentage_points']):+.2f} |"
        )
        for r in cover
    )
    color = json_file(root / "camera_color_summary.json")[
        "mouse_macro_measures"
    ]
    note = (
        "A simulated red illumination cast was applied to four "
        "development images with manual outlines. Crypt Dice was "
        f"{color['original']['gland_dice_manual_mucosa']:.3f} before the "
        f"simulation, {color['tinted']['gland_dice_manual_mucosa']:.3f} "
        "under the cast, and "
        f"{color['white_balanced']['gland_dice_manual_mucosa']:.3f} after "
        "white balancing the same images."
    )
    text = (
        "# Mouse colon H&E analysis of a single cross section\n\nWe evaluated "
        "two endpoints separately. For a single transverse colon ring, the "
        "software measures crypt area as a percentage of mucosal area and "
        "estimates the IMPC epithelial injury subscore for the same section. "
        "The original subscore ranges from 0 to 3 and includes fractional "
        "values. All sections from a mouse stayed in the same partition. "
        "These public evaluations did not include CD4-Cre Opa1 KO mice from "
        "the intended experiment.\n\n| Held-out task | Sample | Result |\n"
        "|---|---:|---|\n| IMPC epithelial injury score per image | "
        f"{result['n_mice']} mice, {result['n_sections']} images | Mean "
        "absolute error (MAE) **"
        f"{result['single_section_mouse_macro_mae']:.3f} on the 0–3 scale**, "
        "mouse-cluster bootstrap 95% interval "
        f"{interval(ci['single_section_mouse_macro_mae'], 3)} |\n| Rounded "
        "IMPC grades | Same test set | **"
        f"{result['exact_rounded_grade_accuracy_mouse_macro']:.1%}** exact "
        "agreement, quadratic weighted κ "
        f"{result['quadratic_weighted_kappa']:.3f}, errors of at least two "
        f"grades {result['distant_errors_mouse_macro']:.1%} |\n| Same-center "
        "replication on separate dates and litters | "
        f"{replication['scored_mice']} mice, {replication['scored_sections']} "
        f"images | MAE **{replica['mae_0_3']:.3f} on the 0–3 scale**, exact "
        f"agreement **{replica['rounded_accuracy']:.1%}** |\n| Automated "
        "crypt area fraction | 2 mice, 3 manually annotated images | MAE **"
        f"{area['mouse_macro_mae_pp']:.2f} percentage points**, weighting "
        "each mouse equally |\n| Relative injury from a single Shan section | "
        "5 mice, 28 images | MAE "
        f"{weak['single_section_mouse_macro_mae_z']:.3f} z units against the "
        "mouse-level epithelial injury reference |\n\n![Held-out epithelial "
        "injury and crypt-area results](performance.png)\n\n## 1. Epithelial "
        "injury against the original scores\n\nWe matched public IMPC "
        "3i/Sanger cross sections to blinded records using specimen ID, "
        "experiment ID, file number and official image sequence number. The "
        "target combines epithelial injury, hyperplasia and goblet cell loss "
        "in the corresponding section. Fitting and primary error estimates "
        "used the original fractional scores. Displayed grades round at 0.5, "
        "1.5 and 2.5. Both wild-type and mutant mice received DSS. [Original "
        "study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7338221/) · [IMPC "
        "scoring "
        "fields](https://web.mousephenotype.org/impress/pdf?procID=235)\n\nOf "
        "2,064 candidate mice with numbered image pairs, a prespecified hash "
        "order selected 750 mice and 1,500 photographs. Initial training, "
        "validation and test assignments were 450, 140 and 160 mice. After "
        "checking file availability, duplicate pixels, source scores and "
        f"acquisition mode, the final sets contained **{val['train_mice']} "
        f"mice/{val['train_sections']} images for training**, **"
        f"{val['val_mice']} mice/{val['val_sections']} images for "
        f"validation** and **{result['n_mice']} mice/{result['n_sections']} "
        "images for testing**. Both images from each included mouse used the "
        "3664 × 2748 transverse photography mode. Tissue reached the frame "
        "edge in some included images. [Eligibility and analysis "
        "protocol](../IMPC_PROTOCOL.md)\n\nSingle-image MAE on validation "
        f"mice selected **{candidate_names[chosen['kind']]} with "
        f"{chosen['feature_set']} features**. We refitted the model on "
        "training and validation mice before opening test scores. Constant "
        "predictions from the pooled development mean and median had test "
        f"MAEs of {base['single_section_mouse_macro_mae']:.3f} and "
        f"{med['single_section_mouse_macro_mae']:.3f} points, respectively.\n"
        "\n| Validation candidate | Image features | Fitting parameter | "
        f"Validation MAE |\n|---|---|---:|---:|\n{models}\n\nThe test "
        "confusion matrix counts photographs. Rows show reference grades and "
        f"columns show predicted grades. Reference-grade recall was {recalls}"
        ". Predicting the most frequent development grade for every image "
        "achieved "
        f"{modal_accuracy:.1%}"
        " test agreement. Original scores include fractions, so 1.49 and 1.51 "
        "fall into different rounded grades.\n\n| Reference grade | Predicted "
        "0 | Predicted 1 | Predicted 2 | Predicted 3 |\n"
        f"|---|---:|---:|---:|---:|\n{matrix}\n\nWe calculated 95% intervals "
        "from 5,000 bootstrap samples of mice. The 95% interval for "
        "single-image grade agreement was "
        f"{ci['exact_rounded_grade_accuracy_mouse_macro'][0]:.1%}–"
        f"{ci['exact_rounded_grade_accuracy_mouse_macro'][1]:.1%}. This IMPC "
        "test used new mice from the same laboratory. Of "
        f"{grade['metadata_overlap']['heldout_distinct_litters_with_id']} "
        "test litters with recorded IDs, "
        f"{grade['metadata_overlap']['litter_ids_also_in_development']} also "
        "appeared in development. Error may change with laboratory, tissue "
        "preparation or genotype. [Image-level "
        "predictions](impc_test_sections.csv) · [Full metrics](impc_test.json)"
        "\n\n## 2. Crypt and mucosal segmentation against manual outlines\n\n"
        "The Shan set comprised 14 annotated sections from seven mice. Three "
        "mice were assigned to training, two to validation and two to this "
        f"project's test set. Test Dice was **{mu:.3f}** for automated "
        f"mucosa, **{crypt:.3f}** for Shan crypt segmentation inside manually "
        f"outlined mucosa and **{end:.3f}** for end-to-end crypt segmentation "
        "when both masks were predicted. The independently initialized crypt "
        f"network achieved Dice {macro(fresh, 'dice'):.3f} under the "
        "corresponding test. The published Shan network may have seen images "
        "from this source. The newly trained mucosa and crypt networks had no "
        "access to the two test mice during fitting. [Original paper and data "
        "description](https://doi.org/10.1371/journal.pone.0252429)\n\n| "
        "Section | Manual crypt area (% of mucosa) | Automated (%) | Error "
        f"(percentage points) |\n|---|---:|---:|---:|\n{sections}\n\nEach "
        "fraction uses the crypt numerator and mucosal denominator from its "
        "own manual or automated masks. All three sections yielded "
        "measurements. This sample is too small to establish accuracy in "
        f"other laboratories. {note} [Section-level segmentation "
        "evaluation](segmentation_holdout.md) · [End-to-end area "
        "measurements](coverage_test.csv)\n\n## 3. Two scoring systems and a "
        "cross-laboratory test\n\nThe Shan study released 119 transverse "
        "images linked to 21 mice. Figure 9b gives a mean epithelial-change z "
        "score for each mouse. Training, validation and test sets comprised "
        "12/4/5 mice (65/26/28 images). The test set contained four "
        "lower-band mice and one higher-band mouse, with no intermediate "
        "cases. Mouse-weighted single-image band accuracy was "
        f"{weak['single_section_mouse_macro_band_accuracy']:.0%}. Assigning "
        "every test mouse to the lower band would give 80%. Continuous-score "
        "test MAE fell from "
        f"{baseline_z_mae:.3f}"
        " z units for the development-mean baseline to "
        f"{weak['single_section_mouse_macro_mae_z']:.3f}. These five animals "
        "give no estimate of intermediate-band accuracy. Averaging section "
        f"predictions within each mouse yielded MAE {weak['mae_z']:.3f} z "
        "units. [Original "
        "heatmap](https://doi.org/10.1371/journal.pone.0252429.g009) · "
        "[Sensitivity to digitization](grade_test_uncertainty.json)\n\nThe "
        "frozen IMPC model predicted all 28 images from the five Shan test "
        "mice. After averaging within mice, its rank correlation with the "
        f"independent Shan reference was **ρ = {external_rank}**, with exact "
        f"permutation p = {external_p}. This tests cross-laboratory ranking "
        "across different scales. Absolute error on a common scale cannot be "
        "estimated from these data. [Mouse-level "
        "results](transport_shan_mice.csv)\n\nFitting Shan relative injury "
        "using only the crypt fraction in each mouse's first image gave "
        f"held-out MAE {area_model['mae_z']:.3f} z units. The Spearman "
        "correlation between area fraction and reference injury was "
        f"{area_model['fraction_vs_injury_spearman']:.3f}. This exploratory "
        "comparison included five mice and no intermediate-band animal. "
        "[First-ring results](area_first_test_mice.csv)\n\n## Use in a DSS "
        "experiment\n\nKeep each image's overlay and quality flags. Check "
        "crypt and mucosal outlines against the tissue, especially with "
        "extensive erosion or ulceration, incomplete sampling, or a strong "
        "color cast. Crypt area fraction per mouse can serve as a structural "
        "endpoint alongside the continuous IMPC epithelial subscore. The "
        "scoring target excludes separate ulcer area and a total inflammation "
        "score. With three mice per group, show individual animals and the "
        "group difference after aggregating repeated sections within mice. "
        "The software supports classroom and exploratory analyses. A formal "
        "study requires validation under its own sampling and imaging "
        "conditions. [Statistics module](../colon_he/statistics.py) · [ARRIVE "
        "guidelines](https://doi.org/10.1371/journal.pbio.3000411) · [CLAIM "
        "2024](https://doi.org/10.1148/ryai.240300)\n"
    )
    (root / "RESULTS.md").write_text(text, encoding="utf-8")


def supplements(root):
    """Append available supplementary evaluations to the main results."""
    report = root / "RESULTS.md"
    sections = []
    if (root / "impc_replication/results.json").exists():
        independent = json_file(root / "impc_replication/results.json")
        model = independent["frozen_model"]
        sections.append(
            (
                "### Same-center replication on separate dates and litters"
                f"\n\nWe locked a further {independent['selected_mice']} "
                "mice and saved all predictions before opening any new "
                "reference scores. Their "
                f"{independent['scored_distinct_dates']} recorded "
                "experimental dates and "
                f"{independent['scored_distinct_litters']} litters had no "
                "overlap with the original 750 mice. All "
                f"{independent['scored_sections']} photographs passed the "
                "study's image checks. Epithelial-injury MAE was **"
                f"{model['mae_0_3']:.3f} on the 0–3 scale** (95% interval "
                f"{interval(model['mae_mouse_bootstrap_95'], 3)}), with **"
                f"{model['rounded_accuracy']:.1%}** rounded-grade "
                "agreement. The model underestimated 11 of 25 images in "
                "the highest reference grade. Each mouse received equal "
                "weight. The interval does not adjust for residual "
                "correlation within litters or dates. [Replication "
                "report](impc_replication/README.md)"
            )
        )
    if (root / "impc_expansion/results.json").exists():
        outcomes = json_file(root / "impc_expansion/results.json")
        freeze = json_file(root / "impc_expansion/model_lock.json")
        test = outcomes["added_test"]
        change = test["paired_change_mae_expanded_minus_frozen"]
        low, high = change["bootstrap_95"]
        sections.append(
            (
                "### Expanded training in new litters and a third "
                "held-out test\n\nWe locked 192 mice and 384 photographs "
                "from the same source, each mouse from a distinct new "
                "litter. The expanded model kept the original image "
                "encoder and regression settings, adding **"
                f"{freeze['n_added_train_mice']} newly scored training "
                f"mice** for a total of {freeze['total_fit_mice']} mice. "
                "Predictions from both models were locked before opening "
                "new validation and test scores. Among "
                f"{test['expanded']['n_mice']} new test mice, MAE was **"
                f"{test['frozen']['single_section_mouse_macro_mae']:.3f}"
                "** for the original model and **"
                f"{test['expanded']['single_section_mouse_macro_mae']:.3f}"
                "** for the expanded model. The paired difference "
                f"(expanded minus original) was {change['estimate']:+.3f} "
                f"points (95% interval {low:+.3f} to {high:+.3f}). Images "
                "came from the same center and some experimental dates "
                "may overlap. The release retains the original model "
                "selected on validation data. [New cohort, validation and "
                "test results](impc_expansion/README.md)"
            )
        )
    additional_coverage = []
    for name, label in (
        ("impc_replication_coverage", "Replication on new dates and litters"),
        ("impc_expansion_coverage", "Expansion test mice"),
    ):
        path = root / name / "summary.json"
        if path.exists():
            record = json_file(path)
            sub = record["grade_released_only"]
            additional_coverage.append(
                (
                    f"| {label} | {record['n_grades_released']}/"
                    f"{record['n_photos']} | "
                    f"{sub['single_section_mouse_macro_mae']:.3f} | "
                    f"{sub['exact_rounded_grade_accuracy_mouse_macro']:.1%} | "
                    f"[Image-level audit]({name}/README.md) |"
                )
            )
    if additional_coverage:
        sections.append(
            (
                "### Web app grading coverage in the two additional cohorts\n"
                "\nThe default model reapplied image, color and physical "
                "field-of-view checks. Each mouse received equal weight among "
                "sections with a displayed score.\n\n| Cohort | Graded / "
                "total images | MAE among graded images | Rounded agreement "
                "among graded images | Record |\n|---|---:|---:|---:|---|\n"
            )
            + "\n".join(additional_coverage)
        )
    if (root / "impc_public_coverage/summary.json").exists():
        available = json_file(root / "impc_public_coverage/summary.json")
        subset = available["grade_released_only"]
        sections.append(
            (
                "### How often the software returns a grade\n\nOf the "
                "original 308 test photographs, **"
                f"{available['n_grades_released']}/{available['n_photos']}"
                f" ({available['release_fraction']:.1%})** received an "
                "IMPC score after input quality checks. The other 29 "
                "required review because of a strong color cast and "
                "insufficient glass background. In the graded subset, "
                "mouse-weighted MAE was "
                f"{subset['single_section_mouse_macro_mae']:.3f} and "
                "agreement was "
                f"{subset['exact_rounded_grade_accuracy_mouse_macro']:.1%}"
                ". Reference grade 2 had the lowest retention (38/50). "
                "[Coverage by grade](impc_public_coverage/README.md)"
            )
        )
    if (root / "impc_dev_relatedness.json").exists() and (
        root / "impc_acquisition_controls/results.json"
    ).exists():
        robustness = json_file(root / "impc_dev_relatedness.json")
        date = robustness["folds"][-1]
        controls = json_file(root / "impc_acquisition_controls/results.json")[
            "outcomes"
        ]
        mae_key = "single_section_mouse_macro_mae"
        pooled_mae = robustness["litter_crossvalidation_pooled"][mae_key]
        color_mae = controls["bright_field_color"][mae_key]
        date_mae = controls["recorded_date_section"][mae_key]
        sections.append(
            (
                "### Acquisition effects within the development set\n\n"
                "With the architecture fixed, five-fold cross-validation "
                "by litter in the original 441 training mice yielded a "
                "pooled MAE of "
                f"{pooled_mae:.3f}"
                f". Holding out {date['eval_mice']} mice from the last 10 "
                f"experimental dates gave MAE {date['mae']:.3f}. On the "
                "original 139 validation mice, a model using only color "
                "and dispersion in the brightest part of the image had "
                "MAE "
                f"{color_mae:.3f}"
                ". A model using only date and section number had MAE "
                f"{date_mae:.3f}"
                ". The full-image model had MAE 0.301 on those same "
                "animals. Bright pixels may include pale tissue, and "
                "these controls capture only some acquisition effects. "
                "[Litter and date analyses](impc_dev_relatedness.json) · "
                "[Acquisition "
                "controls](impc_acquisition_controls/results.json)"
            )
        )
    if (root / "impc_area_association.json").exists():
        ext = json_file(root / "impc_area_association.json")
        sections.append(
            (
                "### Crypt area in a different image source\n\nWe "
                "prespecified one image (section 1) for each of "
                f"{ext['selected_mice']} IMPC test mice. On native-color "
                "images, the model detected mucosa but no crypts in "
                f"{ext['raw']['zero_gland_with_mucosa']}/"
                f"{ext['selected_mice']} sections. Spearman correlation "
                "between crypt area fraction and the section's manual "
                f"epithelial score was {ext['raw']['spearman_rho']:.3f} "
                "with native colors and "
                f"{ext['camera_policy']['spearman_rho']:.3f} with camera "
                f"correction among {ext['camera_policy']['paired_mice']} "
                "mice. This source has no manual crypt masks. These area "
                "estimates are insufficient to infer individual injury "
                "across sources. After reviewing this study, we added "
                "checks for mucosal predictions on glass and empty crypt "
                "masks, retaining the raw zero values for audit. Severe "
                "injury can also trigger review, so report missing "
                "results. [Area replication](area_results.md) · "
                "[Zero-detection rule](../DETECTION_LIMIT.md) · [Review "
                "of independent manual "
                "references](crypt_external_sources.md)"
            )
        )
    if (root / "crypt_replication/results.json").exists():
        comparison = json_file(root / "crypt_replication/results.json")
        source = comparison["arms"]["shan_camera"]
        candidate = comparison["arms"]["independent_whitepoint"]
        association = candidate["released_fraction"]
        lower, upper = association["bootstrap_95_percentile"]
        sections.append(
            (
                "### Independently trained crypt network on new camera "
                "photographs\n\nOf 37 IMPC mice from new dates and "
                "litters at the same center, we prespecified the first "
                f"section from {comparison['selected_mice']} mice. We "
                "applied two frozen workflows to the same scale-bar "
                "images before linking the original epithelial scores. "
                "The standard Shan workflow detected no crypts on "
                f"{source['raw_zero_count']} images and reported an area "
                f"fraction for **{source['released_fraction']['coverage']}"
                f"/{comparison['selected_mice']}**. The independent crypt "
                "network with glass white-point correction reported a "
                f"fraction for **{association['coverage']}/"
                f"{comparison['selected_mice']}**. Spearman correlation "
                "between its fraction and injury was **"
                f"{association['spearman_rho']:.3f}** (mouse-bootstrap "
                f"95% interval {lower:.3f} to {upper:.3f}). This source "
                "has no manual crypt masks and the interval does not "
                "account for shared litters. The findings warrant further "
                "cross-camera testing. Absolute crypt area accuracy per "
                "section remains unknown. The experimental command runs "
                "separately from the web default. [Mouse-level results "
                "and experimental use](crypt_replication/README.md)"
            )
        )
    if (root / "crypt_polygons/by_partition.csv").exists():
        q = next(
            r
            for r in records(root / "crypt_polygons/by_partition.csv")
            if r["partition"] == "test"
        )
        classes = [
            r
            for r in records(root / "crypt_polygons/by_original_attribute.csv")
            if r["partition"] == "test"
        ]
        normal = sum(
            int(r["eligible_polygons"])
            for r in classes
            if r["original_attribute"] == "normal"
        )
        sections.append(
            (
                "### Coverage of individual manually outlined crypts\n\n"
                f"Of {q['eligible_polygons']} eligible manual crypt "
                "outlines in the two Shan test mice, the default "
                f"end-to-end mask **missed {q['entirely_missed']} "
                "entirely** and **covered at least half of "
                f"{q['at_least_half_covered']}**. The original labels "
                f"classified **{normal} as normal** and two as mildly "
                "hyperplastic. None were atrophic. One connected "
                "prediction can span adjacent crypts. These counts "
                "describe pixel coverage per manual outline. The "
                "published Shan model may have seen images from this "
                "source during training. [By "
                "mouse](crypt_polygons/by_mouse.csv) · [By original "
                "annotation](crypt_polygons/by_original_attribute.csv)"
            )
        )
    if (root / "experimental_mask_agreement/results.json").exists():
        checked = json_file(root / "experimental_mask_agreement/results.json")
        control, stress = checked["native"], checked["dim_green"]
        sections.append(
            (
                "### Experimental workflow against manual outlines\n\nWe "
                "ran the complete experimental workflow on three "
                "annotated images from the two original Shan holdout "
                "mice. Native-color end-to-end crypt Dice was **"
                f"{control['end_to_end_crypt_dice']:.3f}** and crypt area "
                f"fraction MAE was **{control['absolute_error_pp']:.2f} "
                "percentage points**. Simulating dim, green illumination "
                "on the same pixels gave "
                f"{stress['end_to_end_crypt_dice']:.3f} and "
                f"{stress['absolute_error_pp']:.2f} percentage points, "
                "respectively. This supplementary check reused the "
                "existing sections. Almost all annotated crypts in these "
                "images were labeled normal. [Section-level references "
                "and results](experimental_mask_agreement/README.md)"
            )
        )
    if (root / "self_training/summary.json").exists():
        training = json_file(root / "self_training/summary.json")[
            "mouse_macro"
        ]
        plain, teacher = training["manual_only"], training["teacher_assisted"]
        sections.append(
            (
                "### Missed crypts after semi-supervised training\n\nTwo "
                "networks trained from random initialization used the "
                "same seven manually annotated training images, random "
                "seed and 480 updates. One also used images without "
                "manual outlines from eight other training mice, with "
                "high-confidence predictions from the public Shan model "
                "as pseudo-labels. On four annotated validation images "
                f"from two mice, Dice increased from {plain['dice']:.3f} "
                f"to {teacher['dice']:.3f} and pixel recall increased "
                f"from {plain['sensitivity']:.1%} to "
                f"{teacher['sensitivity']:.1%}. Among 739 manual crypts, "
                "complete misses rose from one to four. A longer-trained "
                "model using only manual labels achieved Dice "
                f"{training['historical_supervised_1800']['dice']:.3f} on "
                "the same validation set. The release retains the Shan "
                "crypt model selected during validation. The "
                "semi-supervised weights are available for research "
                "comparison. [Paired experiment](self_training/README.md)"
            )
        )
    if (root / "atrophy_challenge/summary.json").exists():
        study = json_file(root / "atrophy_challenge/summary.json")
        damaged = study["groups"]["heldout_mouse_unet"]["all_atropic_pooled"]
        sections.append(
            (
                "### Leave-one-mouse-out evaluation of atrophic crypts\n\n"
                "For two additional mice with atrophy labels, we trained "
                "each crypt model from scratch on the remaining "
                "development mice and reserved all sections from the "
                f"target mouse for evaluation. Across {study['sections']} "
                f"sections, experts had outlined {damaged['eligible']} "
                "atrophic crypts. Within manually outlined mucosa, the "
                "model covered at least half the area in **"
                f"{damaged['at_least_half']}/{damaged['eligible']} ("
                f"{damaged['fraction_at_least_half']:.1%})** and **missed "
                f"{damaged['zero_overlap']} entirely**. All complete "
                "misses came from one mouse. Crypts destroyed beyond "
                "recognition have no traceable reference outline. The "
                "published Shan model's training directory contained "
                "these five images, limiting what its results can "
                "establish about new injured mice. [Results by mouse and "
                "severity of atrophy](atrophy_challenge/README.md)"
            )
        )
    if (root / "dim_illumination/summary.json").exists():
        dim = json_file(root / "dim_illumination/summary.json")
        values = {(a["condition"], a["arm"]): a for a in dim}
        rows = [
            (
                "| Simulated illumination | Default mucosa Dice | "
                "Experimental correction, mucosa Dice | Default crypt Dice | "
                "Experimental correction, crypt Dice |"
            ),
            "|---|---:|---:|---:|---:|",
        ]
        for key, label in (
            ("dim_neutral", "Uniform dimming"),
            ("dim_green", "Dim with a green cast"),
            ("green_vignette", "Green background with vignetting"),
        ):
            a, b = values[key, "release"], values[key, "alternate"]
            rows.append(
                (
                    f"| {label} | {a['mucosa_dice']:.3f} | "
                    f"{b['mucosa_dice']:.3f} | "
                    f"{a['gland_dice_manual_mucosa']:.3f} | "
                    f"{b['gland_dice_manual_mucosa']:.3f} |"
                )
            )
        sections.append(
            (
                "### Paired perturbation of illumination\n\nFour Shan "
                "development images shared the same manual outlines across "
                "three simulated conditions. Additional white balancing "
                "required an estimable glass color. Crypt Dice was measured "
                "inside manual mucosa and summarized within mouse first. "
                "These results describe simulated illumination.\n\n"
            )
            + "\n".join(rows)
            + (
                "\n\n[Prespecified conditions](../ILLUMINATION_PROTOCOL.md) · "
                "[Section-level results](dim_illumination/sections.csv)"
            )
        )
    sections.append(
        (
            "### Statistics example with three mice per group\n\nFrom the "
            "public Shan development set, we prespecified three DSS and "
            "three naïve mice by ID and one section per mouse. Mean crypt "
            "area fractions were 20.64% and 42.67%, respectively. The "
            "naïve-minus-DSS difference was +22.02 percentage points "
            "(two-sided exact permutation p = 0.20). With three mice per "
            "group there are 20 assignments and the smallest possible "
            "two-sided p is 0.10. These values describe the selected "
            "public animals and demonstrate the workflow. [Mouse-level "
            "table](statistics_3v3_mice.csv) · [Statistical "
            "results](statistics_3v3_comparison.json)"
        )
    )
    original = report.read_text(encoding="utf-8")
    final = original.replace(
        "## Use in a DSS experiment",
        "## 4. Replication and supplementary checks\n\n"
        + "\n\n".join(sections)
        + "\n\n## Use in a DSS experiment",
    )
    report.write_text(final, encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--reports",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "reports",
    )
    a = p.parse_args()
    generate(a.reports)
    supplements(a.reports)
