"""Combine three scored IMPC cohorts using their original study roles."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = (
    "cohort",
    "split",
    "specimen_id",
    "external_sample_id",
    "experiment_id",
    "section",
    "observation_id",
    "source_filename",
    "source_url",
    "epithelial_score_0_3",
    "score_parameter_id",
    "decoded_rgb_sha256",
)


def read(path):
    """Load the source inventory or the associated scored-photo table."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def record(cohort, source, value, digest):
    """Pair a photo and its subscore while retaining its study role."""
    n = int(source["section"])
    if n not in (1, 2) or not (0 <= float(value) <= 3):
        raise ValueError(
            (
                "Image section or epithelial subscore is outside its "
                "source definition."
            )
        )
    identity = {key: source[key] for key in FIELDS[1:9]}
    return dict(
        cohort=cohort,
        **identity,
        epithelial_score_0_3=value,
        score_parameter_id=f"DSS_DSS_{1 if n == 1 else 5:03d}_001",
        decoded_rgb_sha256=digest,
    )


def main(reports, original, replication_audit, output):
    """Merge cohorts and check each mouse's section pair."""
    rows = []
    for source in read(original):
        if source["eligible"] == "True":
            rows.append(
                record(
                    "primary",
                    source,
                    source["epithelial_score_0_3"],
                    source["decoded_rgb_sha256"],
                )
            )
    for cohort, audit, labels in (
        (
            "impc_replication",
            replication_audit,
            read(reports / "impc_replication/sections.csv"),
        ),
        (
            "impc_expansion",
            reports / "impc_expansion/pixel_audit.csv",
            read(reports / "impc_expansion/added_train_scores.csv")
            + read(reports / "impc_expansion/sections.csv"),
        ),
    ):
        directory = reports / cohort
        images = {
            r["observation_id"]: r for r in read(directory / "cohort_lock.csv")
        }
        hashes = {
            r["observation_id"]: r["native_rgb_sha256"] for r in read(audit)
        }
        for label in labels:
            case = images[label["observation_id"]]
            if any(case[k] != label[k] for k in ("specimen_id", "section")):
                raise ValueError(
                    (
                        "Specimen or section mismatch while joining "
                        "original scoring."
                    )
                )
            rows.append(
                record(
                    cohort,
                    case,
                    label.get("reference", label.get("epithelium_reference")),
                    hashes[label["observation_id"]],
                )
            )
    for key in ("decoded_rgb_sha256", "observation_id", "source_url"):
        if any(not r[key] for r in rows) or len({r[key] for r in rows}) != len(
            rows
        ):
            raise ValueError("Missing or repeated " + key)
    animals = defaultdict(list)
    for row in rows:
        animals[row["specimen_id"]].append(row)
    for group in animals.values():
        if (
            sorted(r["section"] for r in group) != ["1", "2"]
            or len({(r["cohort"], r["split"]) for r in group}) != 1
        ):
            raise ValueError(
                "An included mouse is not a pair in one locked partition."
            )
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print("Native source photos", len(rows), "distinct mice", len(animals))
    print(
        dict(
            Counter((p[0]["cohort"], p[0]["split"]) for p in animals.values())
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=ROOT / "reports")
    p.add_argument(
        "--primary",
        type=Path,
        default=ROOT / "manifests/impc_numbered_sections.csv",
    )
    p.add_argument(
        "--replication-audit",
        type=Path,
        default=ROOT / "reports/impc_replication/pixel_audit.csv",
    )
    p.add_argument(
        "--out", type=Path, default=ROOT / "manifests/impc_scored_photos.csv"
    )
    a = p.parse_args()
    main(a.reports, a.primary, a.replication_audit, a.out)
