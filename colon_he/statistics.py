"""Mouse-level model evaluation and two-group experimental comparisons.

CLI input is a CSV with mouse_id,group,result_json; paths are relative
to that CSV. Every section must have been analyzed with the same fixed
models and settings.
"""

import argparse
from collections import defaultdict
import csv
import itertools
import json
import math
from pathlib import Path
import tempfile

import numpy as np
from scipy.stats import spearmanr

from .severity import band

BANDS = ("lower", "intermediate", "higher")


def segmentation_counts(prediction, reference):
    """Count TP/FP/FN from two aligned binary masks."""
    p = np.asarray(prediction, dtype=bool)
    r = np.asarray(reference, dtype=bool)
    if p.shape != r.shape:
        raise ValueError("Prediction and reference shapes differ.")
    return int((p & r).sum()), int((p & ~r).sum()), int((~p & r).sum())


def ordinal_summary(reference, prediction):
    """One observation per mouse; macro recall excludes unsupported true
    bands.
    """
    y = np.asarray(reference, dtype=float)
    z = np.asarray(prediction, dtype=float)
    if (
        y.ndim != 1
        or y.shape != z.shape
        or not len(y)
        or not np.all(np.isfinite([y, z]))
    ):
        raise ValueError("Expected paired finite scores.")
    table = np.zeros((3, 3), dtype=int)
    for a, b in zip(y, z):
        table[BANDS.index(band(a)), BANDS.index(band(b))] += 1
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / len(y)
    weights = (np.arange(3)[:, None] - np.arange(3)[None, :]) ** 2
    denominator = float((expected * weights).sum())
    support = table.sum(axis=1)
    return {
        "n_mice": len(y),
        "mae_z": float(np.abs(y - z).mean()),
        "rmse_z": float(np.sqrt(np.mean((y - z) ** 2))),
        "spearman": float(spearmanr(y, z).statistic)
        if len(y) > 1 and len(set(y)) > 1 and len(set(z)) > 1
        else None,
        "band_order": BANDS,
        "confusion_true_rows": table.tolist(),
        "band_accuracy": float(table.trace() / len(y)),
        "mean_recall_supported_bands": float(
            np.mean(table.diagonal()[support > 0] / support[support > 0])
        ),
        "two_band_errors": int(table[0, 2] + table[2, 0]),
        "quadratic_weighted_kappa": 1
        - float((table * weights).sum()) / denominator
        if denominator
        else None,
    }


def permutation_difference(group_a, group_b, seed=20261207, trials=20000):
    """Two-sided randomization test on independent mouse means; B minus A."""
    a, b = map(lambda v: np.asarray(v, dtype=float), (group_a, group_b))
    if min(len(a), len(b)) < 2 or not np.isfinite(np.r_[a, b]).all():
        raise ValueError(
            "Need two or more finite mouse values in each independent group."
        )
    values = np.r_[a, b]
    n_a = len(a)
    n = len(values)
    observed = float(b.mean() - a.mean())

    def contrast(idx):
        """Compute the group mean difference for one allocation of mouse
        indices.
        """
        sum_a = values[np.asarray(idx, dtype=int)].sum()
        return (values.sum() - sum_a) / (n - n_a) - sum_a / n_a

    combinations = math.comb(n, n_a)
    if combinations <= 200000:
        extreme = sum(
            abs(contrast(c)) >= abs(observed) - 1e-12
            for c in itertools.combinations(range(n), n_a)
        )
        return observed, extreme / combinations, "exact", combinations
    rng = np.random.default_rng(seed)
    extreme = sum(
        abs(contrast(rng.choice(n, n_a, replace=False)))
        >= abs(observed) - 1e-12
        for _ in range(trials)
    )
    return observed, (extreme + 1) / (trials + 1), "Monte Carlo", trials


def summarize_experiment(manifest, out):
    """Pool crypt and mucosa areas per animal; never use sections as
    replicates.
    """
    manifest, out = Path(manifest), Path(out)
    if out.exists():
        raise ValueError("Choose a new output folder.")
    mice = {}
    seen = set()
    model_versions = set()
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"mouse_id", "group", "result_json"}.issubset(
            reader.fieldnames or []
        ):
            raise ValueError("Required columns: mouse_id,group,result_json.")
        for row in reader:
            mouse, group, path = (
                row[k].strip() for k in ("mouse_id", "group", "result_json")
            )
            if not all((mouse, group, path)):
                raise ValueError("Empty mouse ID, group or result path.")
            res = json.loads(
                (manifest.parent / path).read_text(encoding="utf-8")
            )
            key = res["input_sha256"]
            if key in seen:
                raise ValueError("A section image occurs more than once.")
            seen.add(key)
            model_versions.add(res["model_signature"])
            measurable = (
                res.get("measurement_status") == "available"
                and res.get("scale_source") != "assumed_profile"
            )
            cr, mu = (
                float(res[k]) for k in ("crypt_area_mm2", "mucosa_area_mm2")
            )
            if not (
                math.isfinite(mu) and math.isfinite(cr) and 0 <= cr <= mu
            ) or (measurable and mu <= 0):
                raise ValueError("Invalid predicted areas.")
            rec = mice.setdefault(
                mouse,
                dict(
                    group=group,
                    crypt=0.0,
                    mucosa=0.0,
                    sections=0,
                    measured=0,
                    scores=[],
                    impc_scores=[],
                ),
            )
            if rec["group"] != group:
                raise ValueError(
                    f"Mouse {mouse} has conflicting group labels."
                )
            if measurable:
                rec["crypt"] += cr
                rec["mucosa"] += mu
                rec["measured"] += 1
            rec["sections"] += 1
            z = res.get("injury", {}).get("score_z")
            if (
                z is not None
                and math.isfinite(z)
                and res.get("scale_source") != "assumed_profile"
            ):
                rec["scores"].append(z)
            official = res.get("impc_epithelial_injury", {})
            if official.get("grade") is not None:
                score = float(official["score"])
                if not 0 <= score <= 3 or not res.get("impc_model_sha256"):
                    raise ValueError("Invalid IMPC score or missing version.")
                rec["impc_scores"].append((res["impc_model_sha256"], score))
    if not mice or len(model_versions) != 1:
        raise ValueError("No data or mixed inference settings.")
    rows = []
    by_group = defaultdict(list)
    impc_by_group = defaultdict(list)
    impc_versions = set()
    for mouse, r in sorted(mice.items()):
        # Require all listed sections for this animal's primary crypt fraction.
        # A missing denominator in severe damage must never count as zero
        # injury.
        pct = (
            100 * r["crypt"] / r["mucosa"]
            if r["measured"] == r["sections"]
            else None
        )
        impc_versions.update(v for v, _ in r["impc_scores"])
        impc_mean = (
            float(np.mean([v for _, v in r["impc_scores"]]))
            if r["impc_scores"]
            else None
        )
        rows.append(
            dict(
                mouse_id=mouse,
                group=r["group"],
                n_sections=r["sections"],
                n_calibrated_measurable_sections=r["measured"],
                crypt_area_mm2=r["crypt"],
                mucosa_area_mm2=r["mucosa"],
                crypt_area_pct=pct,
                n_scored_sections=len(r["scores"]),
                n_impc_scored_sections=len(r["impc_scores"]),
                mean_impc_epithelial_score=impc_mean,
                mean_estimated_injury_z=float(np.mean(r["scores"]))
                if r["scores"]
                else None,
            )
        )
        if pct is not None:
            by_group[r["group"]].append(pct)
        if impc_mean is not None:
            impc_by_group[r["group"]].append(impc_mean)
    if len(impc_versions) > 1:
        raise ValueError(
            "Mixed IMPC grading weights. Use results from one release."
        )
    result = {
        "endpoint": "mouse crypt area percentage",
        "model_signature": model_versions.pop(),
        "mice_excluded_from_crypt_endpoint": [
            row["mouse_id"] for row in rows if row["crypt_area_pct"] is None
        ],
        "groups": {
            k: {"n_mice": len(v), "mean_pct": float(np.mean(v))}
            for k, v in sorted(by_group.items())
        },
    }
    if (
        len({r["group"] for r in rows}) == 2
        and len(by_group) == 2
        and min(map(len, by_group.values())) >= 2
    ):
        a, b = sorted(by_group)
        diff, p, method, n = permutation_difference(by_group[a], by_group[b])
        result["two_group_comparison"] = {
            "contrast": f"{b} minus {a}",
            "percentage_points": diff,
            "p_two_sided": p,
            "method": method,
            "assignments": n,
            "assumption": (
                "Independent mice and exchangeable group labels "
                "under the null."
            ),
        }
    if impc_by_group:
        result["impc_epithelial_score_groups"] = {
            k: {"n_mice": len(v), "mean_score_0_3": float(np.mean(v))}
            for k, v in sorted(impc_by_group.items())
        }
    if (
        len(impc_by_group) == 2
        and len({r["group"] for r in rows}) == 2
        and min(map(len, impc_by_group.values())) >= 2
    ):
        a, b = sorted(impc_by_group)
        diff, p, method, n = permutation_difference(
            impc_by_group[a], impc_by_group[b]
        )
        result["secondary_epithelial_score_comparison"] = {
            "contrast": f"{b} minus {a}",
            "mean_score_difference": diff,
            "p_two_sided_exploratory": p,
            "method": method,
            "assignments": n,
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp) / "result"
        staging.mkdir()
        with (staging / "mice.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        (staging / "comparison.json").write_text(
            json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
        )
        staging.rename(out)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize_experiment(args.manifest, args.out), indent=2))
