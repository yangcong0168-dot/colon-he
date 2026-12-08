"""Build a self-contained English report from public case outputs."""

import argparse
import base64
import csv
from html import escape
from io import BytesIO
import json
import mimetypes
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    """Read a UTF-8 JSON result for the report."""
    return json.loads(path.read_text(encoding="utf-8"))


def embed(path):
    """Encode an image as a data URI for the self-contained HTML page."""
    kind = mimetypes.guess_type(path.name)[0]
    return f"data:{kind};base64," + base64.b64encode(path.read_bytes()).decode(
        "ascii"
    )


def build(delivery, reports):
    """Assemble the study metrics, public cases, and figures into one
    report.
    """
    main = load(reports / "impc_test.json")["selected"]
    new = load(reports / "impc_replication/results.json")
    alt = new["frozen_model"]
    covers = load(reports / "coverage_test.json")
    availability = load(reports / "impc_public_coverage/summary.json")
    ext = load(reports / "impc_area_association.json")
    stats = load(reports / "statistics_3v3_comparison.json")
    challenged = load(reports / "atrophy_challenge/summary.json")
    atrophy = challenged["groups"]["heldout_mouse_unet"]["all_atropic_pooled"]
    alternative = load(reports / "crypt_replication/results.json")["arms"]
    source_arm = alternative["shan_camera"]["released_fraction"]
    better = alternative["independent_whitepoint"]["released_fraction"]
    mask_check = load(reports / "experimental_mask_agreement/results.json")[
        "native"
    ]
    other_figure = delivery / "IMPC_crypt_comparison/overlay.png"
    independent_picture = ""
    if other_figure.is_file():
        with Image.open(other_figure) as source:
            source.thumbnail((1600, 1300), Image.Resampling.LANCZOS)
            preview = BytesIO()
            source.convert("RGB").save(
                preview, format="JPEG", quality=88, optimize=True
            )
        thumbnail = base64.b64encode(preview.getvalue()).decode("ascii")
        independent_picture = (
            '<img loading="lazy" alt="Experimental crypt prediction for the '
            'first public ring selected by mouse ID" '
            f'src="data:image/jpeg;base64,{thumbnail}"><p class="caption"><a '
            'href="IMPC_crypt_comparison/overlay.png">Full-resolution '
            'overlay</a> · <a href="IMPC_crypt_comparison/experimental_result.'
            'json">Experimental measurements for this image</a></p>'
        )
    atrophy_figure = delivery / "Shan_holdout/atrophy_challenge.png"
    detail = ""
    if atrophy_figure.is_file():
        detail = (
            '<img loading="lazy" alt="H&amp;E, manual outlines and '
            "leave-one-mouse-out predictions for severely atrophic crypts, "
            'including examples of zero and high coverage" src="'
            f'{embed(atrophy_figure)}">'
        )
    extra = ""
    if (reports / "impc_expansion/results.json").is_file():
        expansion = load(reports / "impc_expansion/results.json")["added_test"]
        fit = load(reports / "impc_expansion/model_lock.json")
        old, fresh = expansion["frozen"], expansion["expanded"]
        diff = expansion["paired_change_mae_expanded_minus_frozen"]
        lo, hi = diff["bootstrap_95"]
        extra = (
            "<h3>Expanded training set</h3><p>We added "
            f"{fit['n_added_train_mice']} training mice with original section "
            f"scores and compared the models on {fresh['n_mice']} independent "
            "mice from distinct new litters. Original model MAE was "
            f"{old['single_section_mouse_macro_mae']:.3f} and expanded model "
            f"MAE was {fresh['single_section_mouse_macro_mae']:.3f}. The "
            f"paired difference was {diff['estimate']:+.3f} points "
            f"(mouse-level 95% interval {lo:+.3f} to {hi:+.3f}). Both models "
            "were locked before opening the scores. The web app retains the "
            "original model as its default.</p>"
        )
    cases = []
    for folder, name, explanation in (
        (
            "IMPC_example",
            "Transverse section with a manual epithelial score of 3",
            (
                "The predicted mucosa extends onto the glass. The software "
                "retains the epithelial score and flags the crypt area for "
                "review."
            ),
        ),
        (
            "IMPC_low_example",
            "Transverse section with a manual epithelial score of 0",
            (
                "Part of the tissue extends beyond the frame. Some visible "
                "crypts were missed."
            ),
        ),
    ):
        s = load(delivery / folder / "analysis/summary.json")
        source = load(delivery / folder / "source.json")
        raw = s["crypt_area_pct"]
        measured = "Review required" if raw is None else f"{raw:.2f}%"
        grade = s["impc_epithelial_injury"]
        legend = (
            "Cyan outlines predicted crypts. Gold outlines the mucosa."
            if s.get("overlay_palette") == "human-reference-v1"
            else "Gold shading marks predicted crypts. Teal outlines "
            "the mucosa."
        )
        cases.append(
            (
                f"<article><h3>{name}</h3>\n<p>Estimated epithelial score "
                f"<strong>{grade['score']:.2f} / 3</strong>. Crypt area "
                f"as a percentage of mucosal area: <strong>{measured}"
                f'</strong>. {explanation}</p>\n<img loading="lazy" '
                'alt="Original H&amp;E on the left and the predicted crypts '
                'and mucosa on the right." src="'
                f'{embed(delivery / folder / "analysis/overlay.png")}">\n'
                f'<p class="caption">{legend} Image from '
                "IMPC / Wellcome Sanger Institute / 3i, S-BIAD3147, CC BY "
                '4.0.\n<a href="'
                f'{escape(source["source_url"], quote=True)}">Source '
                f'image</a> · <a href="{folder}'
                '/analysis/summary.json">Image results '
                "(JSON)</a></p></article>"
            )
        )
    with (reports / "coverage_test.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        measurements = "".join(
            f"<tr><td>{escape(r['sample_id'])}</td>"
            f"<td>{float(r['reference_pct']):.2f}%</td>"
            f"<td>{float(r['predicted_pct']):.2f}%</td></tr>"
            for r in csv.DictReader(stream)
        )
    summary_table = (
        "<table><thead><tr><th>Evaluation</th><th>Sample</th><th>Continuous-"
        "score MAE</th><th>Rounded-grade agreement</th></tr></thead><tbody>\n"
        f"<tr><td>Original locked test set</td><td>{main['n_mice']} mice, "
        f"{main['n_sections']} images</td><td>"
        f"{main['single_section_mouse_macro_mae']:.3f} / 3</td><td>"
        f"{main['exact_rounded_grade_accuracy_mouse_macro']:.1%}</td></tr>\n"
        "<tr><td>Same center, new dates and litters</td><td>"
        f"{new['scored_mice']} mice, {new['scored_sections']} images</td><td>"
        f"{alt['mae_0_3']:.3f} / 3</td><td>{alt['rounded_accuracy']:.1%}"
        "</td></tr></tbody></table>"
    )
    source_3 = (
        '<a href="https://doi.org/10.1371/journal.pone.0252429">Shan et '
        "al.</a> · <a "
        'href="https://web.mousephenotype.org/impress/pdf?procID=235">IMPC '
        "blinded scoring protocol</a>"
    )
    document = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta '
        'name="viewport" content="width=device-width,initial-scale=1">\n'
        "<title>Mouse colon H&amp;E single-image analysis "
        "results</title><style>\n:root{color-scheme:light;font-family:Inter,"
        "system-ui,sans-serif;background:#f5f6f3;color:#172b2a}\n"
        "body{margin:0}main{max-width:980px;margin:0 auto;padding:36px 24px "
        "80px}header{border-top:5px solid #176965;padding:18px 0 8px}\n"
        "h1{font-size:clamp(27px,4vw,42px);margin:8px 0 "
        "15px;line-height:1.25}h2{font-size:24px;margin:36px 0 "
        "12px}h3{font-size:19px;margin:0 0 6px}\n"
        "p{line-height:1.75;margin:8px 0 12px}a{color:#005c65;text-underline-"
        "offset:3px}img{width:100%;height:auto;display:block;margin:12px 0}\n"
        "table{width:100%;border-collapse:collapse;font-variant-numeric:"
        "tabular-nums;margin:12px 0}td,th{text-align:left;border-bottom:1px "
        "solid #c8d2ce;padding:10px 8px}th{font-size:14px;color:#335454}\n"
        "article{border:1px solid "
        "#d6deda;background:#fff;padding:18px;margin:15px 0;border-radius:8px}"
        ".caption{font-size:13px;color:#425851}.note{border-left:4px solid "
        "#9f6b1f;background:#faf3e8;padding:12px 16px}\n"
        "@media(max-width:600px){main{padding:18px 13px "
        "48px}td,th{padding:7px 4px;font-size:13px}article{padding:11px}}\n"
        "@media print{main{padding:0}article,table,figure{break-inside:"
        "avoid}body{background:white}}\n"
        "</style></head><body><main><header><h1>Mouse colon H&amp;E "
        "single-image analysis</h1><p>From one transverse ring, the software "
        "outlines the mucosa and crypts and independently estimates the "
        "epithelial injury subscore for that section. The images, scores and "
        "examples come from public studies.</p></header>\n<p>Of 1,954 "
        "downloaded IMPC photographs, 1,916 from 958 mice met the "
        "requirements for complete images and original scores. The primary "
        "study used 441 mice for training, 139 for validation and 154 for "
        "testing. Both sections from each mouse stayed in the same partition. "
        "A further 37 mice formed the replication cohort. The expansion used "
        "92 additional training mice, 32 validation mice and 63 test mice. <a "
        'href="Scored_photo_index.csv">Download URLs, reference scores and '
        "partitions (CSV)</a></p>\n<h2>Epithelial injury grading</h2>"
        f"{summary_table}\n<p>The continuous score preserves fractional "
        "values on the original 0–3 scale. Displayed grades round to "
        "integers. Mouse-bootstrap 95% intervals for mean absolute error "
        "(MAE) were 0.239–0.298 on the main test and 0.359–0.565 on new dates "
        "and litters. In the main test set, the software displayed scores for "
        f"{availability['n_grades_released']}/{availability['n_photos']} "
        f"images and flagged the others for quality review. {source_3}</p>\n"
        f'{extra}<div class="note"><strong>Applying the model to a different '
        "DSS experiment</strong><p>The IMPC protocol used 1.5% DSS for 7 "
        "days, with collection on day 10. The planned CD4-Cre Opa1 KO "
        "experiment uses 2.5% DSS for 10 days. Its sections were outside the "
        "validation set. Treat their measurements as exploratory and include "
        "all flagged and missing results when summarizing by mouse.</p></div>"
        "\n<h2>Crypt area as a fraction of mucosal area</h2>\n<p>The "
        "following three Shan sections have original expert outlines. The "
        "predicted crypt-to-mucosa fraction differed from the manual fraction "
        f"by a mean absolute <strong>{covers['mouse_macro_mae_pp']:.2f} "
        "percentage points</strong>, with equal weight per mouse. Experts "
        "labeled 733 of 735 crypts normal and two mildly hyperplastic. This "
        "sample is insufficient to measure atrophic crypt accuracy. The "
        "original Shan model may have seen images from this source.</p>\n<"
        "table><thead><tr><th>Section</th><th>Manual</th><th>Automated</th></"
        f"tr></thead><tbody>{measurements}</tbody></table>\n<img "
        'loading="lazy" alt="Pixelwise comparison with expert outlines: green '
        "shows overlap, magenta shows missed pixels, and orange shows excess "
        'predictions." src="'
        f'{embed(delivery / "Shan_holdout/crypt_error_detail.png")}">\n<p '
        'class="caption">The bottom row shows the field with the largest '
        "missed area. The top row shows a field with median pixel error among "
        "nonoverlapping candidate fields. Within each row, the three columns "
        "show the original tissue, manual outlines and prediction errors at "
        "the same location. Shan et al., OSF s93hw.</p>\n<h3>Atrophic "
        "crypts</h3>\n<p>For two additional mice with atrophy labels, each "
        "crypt model trained on the remaining development mice. Within "
        "expert-defined mucosa, it covered at least half the area of <strong>"
        f"{atrophy['at_least_half']} of {atrophy['eligible']} atrophic "
        "crypts</strong> and <strong>entirely missed "
        f"{atrophy['zero_overlap']}</strong>. All complete misses came from "
        "one mouse. Only crypts identifiable by an expert could enter this "
        f"comparison.</p>{detail}\n<p>On native IMPC camera images from "
        f"{ext['selected_mice']} prespecified mice, the model "
        f"<strong>detected no crypts in {ext['raw']['zero_gland_with_mucosa']}"
        " images</strong>. Crypt fraction and manual epithelial score had "
        f"rank correlation ρ = {ext['raw']['spearman_rho']:.3f}. The software "
        "flags zero detections and abnormal mucosal denominators for "
        "review.</p>\n<h3>How often did the independent crypt model return a "
        "measurement?</h3>\n<p>In cross sections from 20 additional mice, the "
        "original Shan workflow returned a crypt fraction for "
        f"{source_arm['coverage']}/20 images. An independent crypt network "
        "with glass white-point correction yielded measurements on "
        f"{better['coverage']}/20. The rank correlation with the manual "
        f"epithelial score was ρ = {better['spearman_rho']:.3f} (mouse-level "
        f"95% interval {better['bootstrap_95_percentile'][0]:.3f} to "
        f"{better['bootstrap_95_percentile'][1]:.3f}). These images have "
        "section-level scores but lack manual crypt outlines. Absolute area "
        "error on individual sections remains unknown. The experimental "
        f"workflow provides its own overlay.</p>{independent_picture}\n<p>We "
        "also ran that workflow on three manually annotated Shan images from "
        "two holdout mice. Native-color end-to-end crypt Dice was "
        f"{mask_check['end_to_end_crypt_dice']:.3f} and the crypt fraction "
        f"MAE was {mask_check['absolute_error_pp']:.2f} percentage points. "
        "Almost all manual outlines were labeled normal. In the IMPC example, "
        "one patch of glass near the scale bar was falsely labeled as "
        "crypt.</p>\n<h2>Images to try</h2><p>To view both workflows on one "
        "image, upload <a "
        'href="IMPC_crypt_comparison/impc_calibrated.ome.tif">this calibrated '
        "OME-TIFF</a> and enable the experimental crypt model. The source "
        "image comes from the first mouse by prespecified ID order in the "
        f"20-mouse replication.</p>{''.join(cases)}\n<h2>Statistics example "
        "with three mice per group</h2><p>For three public DSS mice and three "
        "naïve mice, mean crypt fractions were "
        f"{stats['groups']['DSS']['mean_pct']:.2f}% and "
        f"{stats['groups']['naive']['mean_pct']:.2f}%, respectively. We "
        "summarized sections within mice and used mice as independent units. "
        "The two-sided exact permutation test gave p = "
        f"{stats['two_group_comparison']['p_two_sided']:.2f}. These "
        "measurements come from the statistics script applied to the selected "
        "animals.</p>\n<p><a "
        'href="Statistics_3v3/analysis/statistics/mice.csv">Mouse-level '
        'CSV</a> · <a href="Teammate_Python_Modules.zip">Standalone Python '
        'modules</a> · <a href="Colon_HE_GitHub.zip">Complete source '
        'archive</a></p>\n<h2>Held-out results</h2><img loading="lazy" '
        'alt="Main test epithelial scores, confusion matrix, manual and '
        'automated crypt fractions, and Shan relative scores." src="'
        f'{embed(reports / "performance.png")}">\n</main></body></html>'
    )
    path = delivery / "Analysis_Results.html"
    path.write_text(document, encoding="utf-8")
    print(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("delivery", type=Path)
    p.add_argument("--reports", type=Path, default=ROOT / "reports")
    args = p.parse_args()
    build(args.delivery, args.reports)
