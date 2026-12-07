"""Reproduce a prospectively selected, six-mouse Shan development-data
workflow example.
"""

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

PROTOCOL = (
    "# Mouse-level statistics example with three mice per group\n\nThis "
    "example uses published colon H&E images from Shan et al. and the groups "
    "in their Figure 9b. The animals belong to the public development cohort."
    "\n\nBefore inference, we specified that only Shan training or validation "
    "mice labeled DSS or naïve in Figure 9b could enter. We sorted original "
    "mouse IDs lexicographically and selected the first three animals per "
    "group. Within each mouse, we sorted original section IDs (including the "
    "a and b prefixes) and used the first unique archived, readable section. "
    "DSS plus sulfasalazine was a separate intervention group and was "
    "excluded. Selection used only group, animal ID, section ID and source "
    "availability. Quality failures and missing scores stay in the results, "
    "with no replacement of mice or sections.\n\nThe primary endpoint is "
    "crypt area as a percentage of mucosal area per mouse, using the original "
    "calibration and only areas passing quality checks. Each mouse is one "
    "independent unit. The statistics module sorts group names and computes "
    "the second group minus the first, giving naïve minus DSS in percentage "
    "points. The two-sided permutation test fixes the group sizes and assumes "
    "mouse labels are exchangeable under the null. Three mice per group give "
    "20 allocations. With measurements from all six, the smallest attainable "
    "two-sided p value is 0.10. Available IMPC epithelial score estimates and "
    "their group difference are reported separately. This example describes "
    "the selected public development animals and cannot estimate a genotype "
    "effect in a separate experiment.\n\nSee [Shan et "
    "al.](https://doi.org/10.1371/journal.pone.0252429) and [group "
    "assignments in Figure "
    "9](https://doi.org/10.1371/journal.pone.0252429.g009). The "
    "selected_sections.csv file locks the source images, calibrations and "
    "SHA-256 digests. The statistical module accepts manifest.csv, whose "
    "relative paths point to each section's quality-checked result JSON.\n"
)


def read(path):
    """Read the selected-section or mouse-level CSV table."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    """Write the example rows with field order taken from the first record."""
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def choose(data):
    # Only original treatment designations are read into the selector.
    """Select one development section per mouse for three mice per group."""
    groups = {}
    for part in ("train", "val"):
        for r in read(data / f"figure9_labels_{part}.csv"):
            if r["split"] != part or r["mouse_id"] in groups:
                raise ValueError("Inconsistent Shan development assignment.")
            groups[r["mouse_id"]] = r["group_figure9b"]
    sections = read(data / "cohort_manifest.csv")
    selected = []
    for group in ("DSS", "naive"):
        mice = sorted(m for m, g in groups.items() if g == group)[:3]
        if len(mice) != 3:
            raise ValueError(
                f"Fewer than three development mice have group {group}."
            )
        for mouse in mice:
            candidates = [
                r
                for r in sections
                if r["mouse_id"] == mouse
                and r["split"] in ("train", "val")
                and not r["duplicate_of"]
                and (data / r["image"]).is_file()
            ]
            if not candidates:
                raise ValueError(
                    f"No archived section for preselected mouse {mouse}."
                )
            r = min(
                candidates,
                key=lambda v: v["sample_id"],
            )
            if (
                hashlib.sha256((data / r["image"]).read_bytes()).hexdigest()
                != r["image_sha256"]
            ):
                raise ValueError(
                    f"Original source checksum differs for {r['sample_id']}."
                )
            selected.append(
                {
                    "mouse_id": mouse,
                    "group": group,
                    "sample_id": r["sample_id"],
                    "split": r["split"],
                    **{
                        k: r[k]
                        for k in (
                            "image",
                            "source_member",
                            "mpp_x",
                            "mpp_y",
                            "image_sha256",
                        )
                    },
                }
            )
    return selected


def manifest(rows):
    """Link each selected mouse and group to its future section result."""
    return [
        {
            "mouse_id": r["mouse_id"],
            "group": r["group"],
            "result_json": f"analysis/sections/{r['sample_id']}/summary.json",
        }
        for r in rows
    ]


def preselect(data, out):
    """Record the selection before inference and verify it on reuse."""
    selected = choose(data)
    if out.exists():
        if read(out / "selected_sections.csv") != selected or read(
            out / "manifest.csv"
        ) != manifest(selected):
            raise ValueError(
                (
                    "Existing example selection differs. Choose a fresh "
                    "output location."
                )
            )
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.parent / f".statistics-selection-{uuid.uuid4().hex}"
    stage.mkdir()
    try:
        (stage / "README.md").write_text(PROTOCOL, encoding="utf-8")
        write(stage / "selected_sections.csv", selected)
        write(stage / "manifest.csv", manifest(selected))
        stage.rename(out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def write_overview(out):
    """Render the six-mouse statistics and quality findings as Markdown."""
    folder = out / "analysis" / "statistics"
    result = json.loads(
        (folder / "comparison.json").read_text(encoding="utf-8")
    )
    lines = [
        "# Mouse-level comparison of public colon H&E images",
        "",
        (
            (
                "Three mice per group and one section per mouse were selected "
                "in advance. The table includes animals passing the relevant "
                "quality checks. Mean crypt fraction averages the "
                "animal-level fractions. IMPC scores estimate epithelial "
                "injury."
            ),
        ),
        "",
        (
            "| Figure 9b group | Mice with measurable area | Mean crypt area "
            "(% of mucosa) | Mice with an IMPC score | Mean IMPC score (0–3) |"
        ),
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for group in ("DSS", "naive"):
        area = result["groups"].get(group, {})
        grade = result.get("impc_epithelial_score_groups", {}).get(group, {})
        percent = f"{area['mean_pct']:.2f}%" if area else "—"
        score = f"{grade['mean_score_0_3']:.3f}" if grade else "—"
        lines.append(
            (
                f"| {group} | {area.get('n_mice', 0)} | {percent} | "
                f"{grade.get('n_mice', 0)} | {score} |"
            )
        )
    if primary := result.get("two_group_comparison"):
        lines += [
            "",
            (
                "The mean crypt fraction difference (naïve minus DSS) was "
                f"{primary['percentage_points']:+.2f} percentage points. "
                "Two-sided exact permutation p = "
                f"{primary['p_two_sided']:.3f} across "
                f"{primary['assignments']} allocations."
            ),
        ]
    if secondary := result.get("secondary_epithelial_score_comparison"):
        lines += [
            "",
            (
                "The exploratory mean IMPC epithelial score difference "
                "(naïve minus DSS) was "
                f"{secondary['mean_score_difference']:+.3f} points. "
                "Two-sided permutation p = "
                f"{secondary['p_two_sided_exploratory']:.3f}."
            ),
        ]
    lines += [
        "",
        (
            "The six animals were selected by ID from the public Shan "
            "development cohort. These values describe the selected mice and "
            "demonstrate the workflow."
        ),
        "",
        (
            "[Mouse-level results](analysis/statistics/mice.csv) · "
            "[Statistical output](analysis/statistics/comparison.json) · "
            "[Input manifest](manifest.csv) · [Prespecified selection "
            "rules](README.md)"
        ),
        "",
    ]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def run(data, out, weights, reports):
    """Analyze the prespecified sections and compare groups at mouse level."""
    selected = choose(data)
    if read(out / "selected_sections.csv") != selected or read(
        out / "manifest.csv"
    ) != manifest(selected):
        raise ValueError(
            "Run preselect first and preserve the selection and manifest."
        )
    freeze = json.loads(
        (weights / "impc_freeze.json").read_text(encoding="utf-8")
    )
    if (
        hashlib.sha256((weights / "impc_injury.json").read_bytes()).hexdigest()
        != freeze["model_sha256"]
    ):
        raise ValueError("IMPC weights differ from the frozen release.")
    if (out / "analysis").exists():
        raise ValueError("The six-mouse analysis has already been published.")
    from colon_he.release import _copy_contents, analyze
    from colon_he.statistics import summarize_experiment

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        write(stage / "manifest.csv", manifest(selected))
        for r in selected:
            analyze(
                data / r["image"],
                stage / "analysis" / "sections" / r["sample_id"],
                mpp=(float(r["mpp_x"]), float(r["mpp_y"])),
                weights=weights,
                display_name=r["sample_id"],
            )
        summarize_experiment(
            stage / "manifest.csv", stage / "analysis" / "statistics"
        )
        public = out / f".statistics-release-{uuid.uuid4().hex}"
        public.mkdir()
        try:
            _copy_contents(stage / "analysis", public)
            public.rename(out / "analysis")
        finally:
            if public.exists():
                shutil.rmtree(public)
    reports.mkdir(parents=True, exist_ok=True)
    for src, dest in (
        ("mice.csv", "statistics_3v3_mice.csv"),
        ("comparison.json", "statistics_3v3_comparison.json"),
    ):
        source = out / "analysis" / "statistics" / src
        target = reports / dest
        if target.is_file() and target.read_bytes() != source.read_bytes():
            raise FileExistsError(
                f"A different published example already exists at {target}."
            )
        if not target.is_file():
            shutil.copyfile(source, target)
    write_overview(out)


def main():
    """Select the public example mice or run their registered analysis."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("preselect", "run"))
    cli.add_argument(
        "--data", type=Path, required=True, help="Shan data directory"
    )
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--weights", type=Path, default=PROJECT / "weights")
    cli.add_argument("--reports", type=Path, default=PROJECT / "reports")
    a = cli.parse_args()
    if a.phase == "preselect":
        preselect(a.data, a.out)
    else:
        run(a.data, a.out, a.weights, a.reports)


if __name__ == "__main__":
    main()
