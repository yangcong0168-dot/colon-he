"""Export post-test sources, quality decisions, and original-scale scores."""

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    """Read study metadata without altering the source identifiers."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, data):
    """Write the exported section records and their original field names."""
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def run(data, output):
    """Publish the IMPC and Shan inventories after their test results exist."""
    if (
        not (ROOT / "reports/impc_test.json").is_file()
        or not (ROOT / "reports/grade_test.json").is_file()
    ):
        raise ValueError(
            (
                "Complete both independent evaluations before publishing "
                "held-out labels."
            )
        )
    output.mkdir(parents=True, exist_ok=True)
    base = data / "impc"
    good = {r["specimen_id"] for r in rows(base / "eligible_mice.csv")}
    excluded = {
        r["specimen_id"]: r["reason"]
        for r in rows(base / "excluded_media_mice.csv")
    }
    paired = {
        r["observation_id"]: r
        for path in (
            base / "train_labels.csv",
            base / "val_labels.csv",
            base / "sealed/test_labels.csv",
        )
        for r in rows(path)
    }
    qc = {r["observation_id"]: r for r in rows(base / "pixel_audit.csv")}
    cohort = []
    for r in rows(base / "cohort_lock.csv"):
        key = r["observation_id"]
        media = qc.get(key, {})
        rec = {
            k: r[k]
            for k in (
                "selection_rank",
                "split",
                "specimen_id",
                "external_sample_id",
                "experiment_id",
                "section",
                "observation_id",
                "source_filename",
                "source_url",
            )
        }
        rec.update(
            epithelial_score_0_3=paired.get(key, {}).get("epithelium", ""),
            eligible=r["specimen_id"] in good,
            exclusion_reason=excluded.get(r["specimen_id"], ""),
            width_px=media.get("width", ""),
            height_px=media.get("height", ""),
            decoded_rgb_sha256=media.get("native_rgb_sha256", ""),
            sex=r["sex"],
            source_genotype_group=r["sample_group"],
        )
        cohort.append(rec)
    write(output / "impc_numbered_sections.csv", cohort)
    strata = []
    import math

    for part in ("train", "val", "test"):
        subset = [r for r in cohort if r["split"] == part and r["eligible"]]
        animals = {r["specimen_id"]: r for r in subset}
        for sex in sorted({r["sex"] for r in animals.values()}):
            strata.append(
                dict(
                    split=part,
                    unit="mouse",
                    grouping="sex",
                    value=sex,
                    n=sum(r["sex"] == sex for r in animals.values()),
                )
            )
        for source_group in sorted(
            {r["source_genotype_group"] for r in animals.values()}
        ):
            strata.append(
                dict(
                    split=part,
                    unit="mouse",
                    grouping="source_genotype_group",
                    value=source_group,
                    n=sum(
                        r["source_genotype_group"] == source_group
                        for r in animals.values()
                    ),
                )
            )
        for grade in range(4):
            strata.append(
                dict(
                    split=part,
                    unit="section",
                    grouping="rounded_epithelial_score",
                    value=grade,
                    n=sum(
                        math.floor(float(r["epithelial_score_0_3"]) + 0.5)
                        == grade
                        for r in subset
                    ),
                )
            )
    write(output / "impc_split_characteristics.csv", strata)
    base = data / "shan"
    labels = {
        r["mouse_id"]: r
        for part in ("train", "val", "test")
        for r in rows(base / f"figure9_labels_{part}.csv")
    }
    public = []
    for r in rows(base / "cohort_manifest.csv"):
        ref = labels[r["mouse_id"]]
        rec = {
            k: r[k]
            for k in (
                "sample_id",
                "mouse_id",
                "split",
                "source_member",
                "image_sha256",
                "decoded_rgb_sha256",
            )
        }
        rec.update(
            mouse_score_z=ref["epithelial_change_z"],
            digitization_low=ref["z_digitization_low"],
            digitization_high=ref["z_digitization_high"],
            source_doi="10.1371/journal.pone.0252429.g009",
        )
        public.append(rec)
    write(output / "shan_sections.csv", public)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "manifests")
    a = p.parse_args()
    run(a.data, a.out)
