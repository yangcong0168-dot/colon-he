"""Cross-check published cohort assignments and metrics with Python."""

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def records(path):
    """Read a shipped CSV relative to the repository root."""
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load(path):
    """Read a shipped JSON result relative to the repository root."""
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def confirm(ok, message):
    """Raise a reproducibility error when a published claim fails its check."""
    if not ok:
        raise ValueError(message)


def same(a, b):
    """Check two published numeric values within rounding tolerance."""
    confirm(
        math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-10),
        f"Published numeric values disagree: {a} and {b}",
    )


def paired_metric(rows, animal, ref, pred):
    """Compute mouse-weighted errors, grade agreement, and confusion counts."""
    per_mouse = defaultdict(list)
    matrix = [[0] * 4 for _ in range(4)]
    for row in rows:
        a, b = float(row[ref]), float(row[pred])
        confirm(
            0 <= a <= 3 and 0 <= b <= 3, "Out-of-range source or prediction"
        )
        k, j = math.floor(a + 0.5), math.floor(b + 0.5)
        matrix[k][j] += 1
        per_mouse[row[animal]].append((abs(a - b), k == j))
    return (
        len(per_mouse),
        mean(mean(v[0] for v in r) for r in per_mouse.values()),
        mean(mean(v[1] for v in r) for r in per_mouse.values()),
        matrix,
    )


def main():
    """Recalculate headline counts and metrics from the shipped tables."""
    source = records("manifests/impc_numbered_sections.csv")
    by_mouse = defaultdict(set)
    for row in source:
        by_mouse[row["specimen_id"]].add(row["split"])
    confirm(
        all(len(s) == 1 for s in by_mouse.values()),
        "A primary mouse crosses partitions",
    )
    good = [r for r in source if r["eligible"] == "True"]
    hashes = [r["decoded_rgb_sha256"] for r in good]
    confirm(
        "" not in hashes and len(hashes) == len(set(hashes)),
        "Missing or duplicated eligible pixels",
    )
    expected = {r["observation_id"]: r for r in good if r["split"] == "test"}
    primary = records("reports/impc_test_sections.csv")
    confirm(
        {r["sample_id"] for r in primary} == set(expected)
        and len(primary) == len(expected),
        "Primary test case mismatch",
    )
    for r in primary:
        original = expected[r["sample_id"]]
        confirm(
            original["specimen_id"] == r["mouse_id"], "Mismatched test animal"
        )
        same(float(original["epithelial_score_0_3"]), float(r["reference"]))
    primary_metrics = paired_metric(
        primary, "mouse_id", "reference", "prediction"
    )
    stored = load("reports/impc_test.json")["selected"]
    confirm(
        primary_metrics[0] == stored["n_mice"]
        and primary_metrics[3] == stored["confusion_image_counts_true_rows"],
        "Wrong primary counts",
    )
    same(primary_metrics[1], stored["single_section_mouse_macro_mae"])
    same(
        primary_metrics[2], stored["exact_rounded_grade_accuracy_mouse_macro"]
    )
    replication = records("reports/impc_replication/sections.csv")
    confirm(
        not ({r["specimen_id"] for r in replication} & set(by_mouse)),
        "Replication overlaps primary animals",
    )
    m, mae, acc, matrix = paired_metric(
        replication, "specimen_id", "epithelium_reference", "prediction"
    )
    repl = load("reports/impc_replication/results.json")
    confirm(
        m == repl["scored_mice"]
        and matrix
        == repl["frozen_model"]["confusion_rows_reference_cols_prediction"],
        "Wrong replication counts",
    )
    same(mae, repl["frozen_model"]["mae_0_3"])
    same(acc, repl["frozen_model"]["rounded_accuracy"])
    coverage = records("reports/impc_public_coverage/sections.csv")
    released = [r for r in coverage if r["grade_released"] == "True"]
    coverage_json = load("reports/impc_public_coverage/summary.json")
    confirm(
        len(coverage) == len(primary)
        and len(released) == coverage_json["n_grades_released"],
        "Wrong coverage",
    )
    separately = paired_metric(released, "mouse_id", "reference", "prediction")
    same(
        separately[1],
        coverage_json["grade_released_only"]["single_section_mouse_macro_mae"],
    )
    masked = defaultdict(list)
    for r in records("reports/coverage_test.csv"):
        masked[r["mouse_id"]].append(
            abs(float(r["predicted_pct"]) - float(r["reference_pct"]))
        )
    same(
        mean(mean(s) for s in masked.values()),
        load("reports/coverage_test.json")["mouse_macro_mae_pp"],
    )
    expansion_path = ROOT / "reports/impc_expansion/results.json"
    if expansion_path.is_file():
        expansion = records("reports/impc_expansion/sections.csv")
        cohort = records("reports/impc_expansion/cohort_lock.csv")
        confirm(
            not (
                {r["specimen_id"] for r in cohort}
                & (set(by_mouse) | {r["specimen_id"] for r in replication})
            ),
            "Expansion overlaps earlier animals",
        )
        unique = {
            (r["specimen_id"], r["litter_id"], r["split"]) for r in cohort
        }
        confirm(
            len(unique) == len({r[1] for r in unique}),
            "Expanded study has repeated litters",
        )
        outcomes = load("reports/impc_expansion/results.json")
        for split, result in outcomes.items():
            sub = [r for r in expansion if r["split"] == split]
            for name in ("frozen", "expanded"):
                metric = paired_metric(sub, "specimen_id", "reference", name)
                same(metric[1], result[name]["single_section_mouse_macro_mae"])
                same(
                    metric[2],
                    result[name]["exact_rounded_grade_accuracy_mouse_macro"],
                )
    all_photos = records("manifests/impc_scored_photos.csv")
    all_mice = defaultdict(list)
    for row in all_photos:
        all_mice[row["specimen_id"]].append(row)
        confirm(
            0 <= float(row["epithelial_score_0_3"]) <= 3,
            "Invalid original epithelial subscore.",
        )
    confirm(
        len(all_photos) == 1916 and len(all_mice) == 958,
        "Scored cohort count differs.",
    )
    confirm(
        len({r["decoded_rgb_sha256"] for r in all_photos}) == len(all_photos),
        "Identical decoded images crossed the combined cohort index.",
    )
    for pair in all_mice.values():
        confirm(
            sorted(x["section"] for x in pair) == ["1", "2"]
            and len({(x["cohort"], x["split"]) for x in pair}) == 1,
            "An animal crossed partitions or lacks a numbered partner.",
        )
    print(
        (
            "Verified case identities, independent animals, fractions, "
            "confusion counts and original-scale errors."
        )
    )


if __name__ == "__main__":
    main()
