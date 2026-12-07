"""Locked unseen-experiment-date and unseen-litter replication of the
frozen IMPC scorer.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from audit_impc_images import archive_index, inspect, make_ruler_template
from fetch_impc_histology import (
    BIOSTUDIES,
    MOUSE_FILE,
    SOLR,
    acquire,
    read_csv,
    upstream,
    write_csv,
)
from PIL import Image
from study_sources import matches_study_file

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def hashfile(path):
    """Compute the SHA-256 digest of a replication input or output file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc():
    """Return the timezone-aware UTC timestamp used in study records."""
    return datetime.now(UTC).isoformat()


def save_new(path, content):
    """Write a JSON study record without replacing an existing lock."""
    with path.open("x", encoding="utf-8") as f:
        json.dump(content, f, indent=2, allow_nan=False)
        f.write("\n")


def select(a):
    """Prespecify new mice and numbered sections from independent litters."""
    original = read_csv(a.primary / "cohort_lock.csv")
    pilots = {
        r["specimen_id"] for r in read_csv(a.primary / "pilot_sources.csv")
    }
    old_mice = {r["specimen_id"] for r in original}
    old_external = {r["external_sample_id"] for r in original}
    old_experiments = {r["experiment_id"] for r in original}
    old_dates = {
        r["experiment_date"][:10] for r in original if r["experiment_date"]
    }
    old_litters = {r["litter_id"] for r in original if r["litter_id"]}
    increments = {
        r["observation_id"]: r for r in upstream(a.primary, "image_increments")
    }
    files = archive_index(a.primary)
    grouped = defaultdict(list)
    for r in upstream(a.primary, "impc_images"):
        m = r["specimen_id"]
        name = r["download_file_path"].rsplit("/", 1)[-1]
        number = MOUSE_FILE.fullmatch(name)
        if (
            m not in old_mice | pilots
            and number
            and int(number[1]) == int(r["external_sample_id"])
        ):
            grouped[m].append((int(number[2]), r))
    rows = []
    for m, items in sorted(grouped.items()):
        if sorted(n for n, r in items) != [1, 2]:
            continue
        identity = {
            (
                r["external_sample_id"],
                r["experiment_id"],
                r.get("litter_id", ""),
                r.get("date_of_experiment", "")[:10],
            )
            for n, r in items
        }
        if len(identity) != 1:
            continue
        external, experiment, litter, date = identity.pop()
        if (
            not litter
            or not date
            or litter in old_litters
            or date in old_dates
            or external in old_external
            or experiment in old_experiments
        ):
            continue
        pair = []
        for n, r in sorted(items):
            oid = r["observation_id"]
            inc = increments.get(oid, {})
            archive = (
                "WTSI/DSS_001/DSS_DSS_001/DSS_DSS_018_001/"
                f"{r['biological_sample_group']}/{oid}.jpg"
            )
            if archive not in files or str(inc.get("increment_value")) != str(
                n
            ):
                break
            size, attrs = files[archive]
            keys = (
                "observation_id",
                "external_sample_id",
                "experiment_id",
                "specimen_id",
            )
            if any(
                str(attrs.get(k)) != r[k] or str(inc.get(k)) != r[k]
                for k in keys
            ):
                break
            if inc.get("download_file_path") != r["download_file_path"]:
                break
            pair.append(
                {
                    "specimen_id": m,
                    "external_sample_id": external,
                    "experiment_id": experiment,
                    "section": n,
                    "observation_id": oid,
                    "split": "replication",
                    "litter_id": litter,
                    "date_of_experiment": date,
                    "image": f"images/{m}_s{n}.jpg",
                    "source_url": BIOSTUDIES + archive,
                    "source_filename": r["download_file_path"].rsplit("/", 1)[
                        -1
                    ],
                    "source_bytes": size,
                }
            )
        if len(pair) == 2:
            rows.extend(pair)
    if len(rows) != 74 or len({r["external_sample_id"] for r in rows}) != 37:
        raise ValueError(
            "Source changed since the 37-mouse feasibility count."
        )
    if (a.out / "protocol.json").exists() or (
        a.data / "cohort_lock.csv"
    ).exists():
        raise FileExistsError(
            "A prospectively locked replication already exists."
        )
    a.out.mkdir(parents=True, exist_ok=True)
    a.data.mkdir(parents=True, exist_ok=True)
    write_csv(a.data / "cohort_lock.csv", rows)
    shutil.copyfile(a.data / "cohort_lock.csv", a.out / "cohort_lock.csv")
    frozen = json.loads(
        (a.weights / "impc_freeze.json").read_text(encoding="utf-8")
    )
    if (
        frozen["model_sha256"] != hashfile(a.weights / "impc_injury.json")
        or frozen["endpoint"] != "section"
    ):
        raise ValueError(
            "Frozen primary section model differs from its checksum."
        )
    protocol = {
        "locked_utc": utc(),
        "candidate_mice": 37,
        "candidate_photographs": 74,
        "archive": "S-BIAD3147",
        "original_acquisition_mice": len(old_mice),
        "cohort_lock_sha256": hashfile(a.data / "cohort_lock.csv"),
        "original_lock_sha256": hashfile(a.primary / "cohort_lock.csv"),
        "frozen_model_sha256": frozen["model_sha256"],
        "original_freeze_sha256": hashfile(a.weights / "impc_freeze.json"),
        ("selection"): (
            "All eligible numbered pairs outside original 750 and optical "
            "pilots. Nonempty date_of_experiment calendar day and litter ID "
            "must both be absent from all 750. No score use, replacement or "
            "adaptation."
        ),
        ("source_qc"): (
            "Original listed JPEG sizes, independent image-series numbers and "
            "mouse/experiment identifiers; require both native canonical "
            "3664x2748 RGB images. Exclude whole pair if native RGB "
            "duplicates any primary or pilot or other replication photo."
        ),
        ("sequence"): (
            "Freeze original model; lock all 37 animals; acquire and check "
            "native pixels; save and hash continuous predictions before "
            "retrieving any replication scores; then open original scored "
            "phenotypes only for these animals."
        ),
        ("label_qc"): (
            "Require unique complete 11 source phenotype entries across both "
            "sections, finite four-component scores in [0,3] and section "
            "totals and mouse average in [0,12]. Use the official epithelial "
            "grade for the matching section number."
        ),
        ("metrics"): (
            "Clip frozen continuous predictions to [0,3]. Mouse-equal mean "
            "absolute error and exact rounded-band agreement, "
            "floor(score+0.5), with percentiles of 10000 resamples of "
            "independent mice (seed 20261207). Also report fixed development "
            "baselines and an unweighted confusion table. No model adjustment."
        ),
        ("interpretation"): (
            "Independent images and animals on previously unseen recorded "
            "experiment dates and litters, within the same source center and "
            "protocol; dates can precede or overlap the time span of the "
            "primary cohort. Mouse bootstrap does not capture residual "
            "within-litter or within-date dependence."
        ),
    }
    save_new(a.out / "protocol.json", protocol)
    with (a.out / "protocol.sha256").open("x", encoding="ascii") as proof:
        proof.write(hashfile(a.out / "protocol.json") + "\n")
    print(
        json.dumps(
            {
                k: protocol[k]
                for k in [
                    "locked_utc",
                    "candidate_mice",
                    "cohort_lock_sha256",
                    "frozen_model_sha256",
                ]
            }
        ),
        flush=True,
    )


def locked(a):
    """Verify the protocol and cohort hashes before returning selected mice."""
    if (a.out / "protocol.sha256").read_text(
        encoding="ascii"
    ).strip() != hashfile(a.out / "protocol.json"):
        raise ValueError("Prospectively registered protocol content changed.")
    record = json.loads((a.out / "protocol.json").read_text(encoding="utf-8"))
    if (
        record["cohort_lock_sha256"] != hashfile(a.data / "cohort_lock.csv")
        or record["original_lock_sha256"]
        != hashfile(a.primary / "cohort_lock.csv")
        or record["frozen_model_sha256"]
        != hashfile(a.weights / "impc_injury.json")
        or record["original_freeze_sha256"]
        != hashfile(a.weights / "impc_freeze.json")
    ):
        raise ValueError("Locked cohort or frozen model changed.")
    return read_csv(a.data / "cohort_lock.csv")


def fetch(a):
    """Download the prespecified photographs and record their pixel hashes."""
    rows = locked(a)
    with ThreadPoolExecutor(max_workers=8) as pool:
        acquired = list(pool.map(lambda row: acquire(a.data, row), rows))
    write_csv(a.data / "files.csv", acquired)
    checked = []
    reasons = defaultdict(set)
    template = make_ruler_template(
        a.primary, read_csv(a.primary / "cohort_lock.csv")
    )
    old = {
        r["native_rgb_sha256"] for r in read_csv(a.primary / "pixel_audit.csv")
    }
    for r in read_csv(a.primary / "pilot_sources.csv"):
        with Image.open(a.primary / r["image"]) as im:
            import struct

            d = hashlib.sha256(b"RGB" + struct.pack(">II", *im.size))
            d.update(im.tobytes())
            old.add(d.hexdigest())
    for r in acquired:
        if r["error"]:
            reasons[r["specimen_id"]].add("missing or unreadable native image")
            continue
        q = inspect(a.data, r, template)
        if int(r["source_bytes"]) != q["byte_count"]:
            raise ValueError("Archive size differs.")
        if q["native_rgb_sha256"] in old:
            reasons[r["specimen_id"]].add(
                "duplicate RGB with primary or pilot"
            )
        if (q["width"], q["height"]) != (3664, 2748):
            reasons[r["specimen_id"]].add("noncanonical native dimensions")
        checked.append(q)
    counts = Counter(r["native_rgb_sha256"] for r in checked)
    for r in checked:
        if counts[r["native_rgb_sha256"]] > 1:
            reasons[r["specimen_id"]].add("duplicate RGB within replication")
    write_csv(a.data / "pixel_audit.csv", checked)
    decisions = [
        {
            "specimen_id": m,
            "media_eligible": int(m not in reasons),
            "reason": " | ".join(sorted(reasons[m])),
        }
        for m in sorted({r["specimen_id"] for r in rows})
    ]
    write_csv(a.out / "media_decisions.csv", decisions)
    print(
        "Media-eligible pairs",
        sum(r["media_eligible"] for r in decisions),
        "of",
        len(decisions),
        flush=True,
    )


def predict(a):
    """Apply the frozen grade model before linking the reference scores."""
    from colon_he import impc, transfer

    rows = locked(a)
    checkpoint = a.out / "predictions_locked.json"
    if checkpoint.exists():
        if json.loads(checkpoint.read_text(encoding="utf-8"))[
            "predictions_sha256"
        ] != hashfile(a.out / "predictions.csv"):
            raise ValueError("Locked replication predictions differ.")
        return
    frozen = json.loads(
        (a.weights / "impc_freeze.json").read_text(encoding="utf-8")
    )
    source = PROJECT / "colon_he/impc.py"
    current = hashlib.sha256(
        source.read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    if not matches_study_file(source, frozen["features_sha256"], current):
        raise ValueError(
            "Primary feature-extraction source differs from freeze."
        )
    decisions = read_csv(a.out / "media_decisions.csv")
    if {r["specimen_id"] for r in decisions} != {
        r["specimen_id"] for r in rows
    }:
        raise ValueError(
            "Media audit did not consider the entire locked cohort."
        )
    good = {r["specimen_id"] for r in decisions if r["media_eligible"] == "1"}
    pixels = {
        r["observation_id"]: r for r in read_csv(a.data / "pixel_audit.csv")
    }
    encoder = transfer.load_encoder(
        a.weights / "mobilenet_v3_small_imagenet.h5"
    )
    output = []
    for r in rows:
        if r["specimen_id"] not in good:
            continue
        image = a.data / r["image"]
        if (
            hashfile(image)
            != pixels[r["observation_id"]]["source_jpeg_sha256"]
        ):
            raise ValueError(f"Source bytes changed: {r['observation_id']}")
        try:
            res = impc.predict(
                impc.imread(image), a.weights / "impc_injury.json", encoder
            )
            score = float(res["score"])
            if not np.isfinite(score) or not 0 <= score <= 3:
                raise ValueError("Invalid frozen score.")
            reason = ""
        except ValueError as exc:
            if "tissue" not in str(exc).lower():
                raise
            score = ""
            reason = str(exc)
        output.append(
            {
                **{
                    k: r[k]
                    for k in ("specimen_id", "section", "observation_id")
                },
                "prediction": score,
                "unscored_reason": reason,
            }
        )
    write_csv(a.out / "predictions.csv", output)
    checkpoint_data = {
        "written_utc": utc(),
        "cohort_lock_sha256": hashfile(a.data / "cohort_lock.csv"),
        "predictions_sha256": hashfile(a.out / "predictions.csv"),
        "media_decisions_sha256": hashfile(a.out / "media_decisions.csv"),
        "pixel_audit_sha256": hashfile(a.data / "pixel_audit.csv"),
        "frozen_model_sha256": hashfile(a.weights / "impc_injury.json"),
        "n_sections": len(output),
    }
    save_new(checkpoint, checkpoint_data)
    print(json.dumps(checkpoint_data), flush=True)


def get_references(a, mice):
    # The targeted official query contains only replication animals. This
    # function
    # is reachable only after the SHA-verified prediction file is finalized.
    """Retrieve the numbered epithelial subscores for the selected mice."""
    raw = a.data / "scored_source_after_predictions.json"
    if not raw.exists():
        targets = " OR ".join('"' + m + '"' for m in sorted(mice))
        params = " OR ".join(f'"DSS_DSS_{i:03}_001"' for i in range(1, 12))
        query = (
            f"procedure_stable_id:DSS_DSS_001 AND specimen_id:({targets}) AND "
            f"parameter_stable_id:({params})"
        )
        url = (
            SOLR
            + "experiment/select?"
            + urlencode(
                {
                    "q": query,
                    "rows": 1000,
                    "sort": "observation_id asc",
                    ("fl"): (
                        "specimen_id,external_sample_id,experiment_id,"
                        "parameter_stable_id,observation_id,data_point"
                    ),
                    "wt": "json",
                }
            )
        )
        with urlopen(url, timeout=90) as stream:
            data = stream.read()
        parsed = json.loads(data)
        if parsed["response"]["numFound"] != len(parsed["response"]["docs"]):
            raise ValueError("Incomplete source response.")
        tmp = raw.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(raw)
    refs = defaultdict(lambda: defaultdict(list))
    for row in json.loads(raw.read_bytes())["response"]["docs"]:
        if row["specimen_id"] not in mice:
            raise ValueError("Unexpected mouse in source response.")
        n = int(row["parameter_stable_id"].split("_")[2])
        refs[row["specimen_id"]][n].append(row)
    return refs


def metrics(ref, pred, mice, samples):
    """Estimate prediction error and uncertainty by resampling whole mice."""
    ref = np.asarray(ref, float)
    pred = np.asarray(pred, float)
    mice = np.asarray(mice)
    true = np.floor(ref + 0.5).astype(int)
    est = np.floor(pred + 0.5).astype(int)
    error = np.abs(ref - pred)
    correct = (true == est).astype(float)
    uniques = np.unique(mice)
    mae = np.array([error[mice == m].mean() for m in uniques])
    acc = np.array([correct[mice == m].mean() for m in uniques])
    confusion = np.zeros((4, 4), int)
    np.add.at(confusion, (true, est), 1)
    return {
        "mae_0_3": float(mae.mean()),
        "mae_mouse_bootstrap_95": np.quantile(
            mae[samples].mean(1), [0.025, 0.975]
        ).tolist(),
        "rounded_accuracy": float(acc.mean()),
        "accuracy_mouse_bootstrap_95": np.quantile(
            acc[samples].mean(1), [0.025, 0.975]
        ).tolist(),
        "confusion_rows_reference_cols_prediction": confusion.tolist(),
    }


def evaluate(a):
    """Link frozen predictions to scores and report replication performance."""
    rows = locked(a)
    proof = json.loads(
        (a.out / "predictions_locked.json").read_text(encoding="utf-8")
    )
    if (
        hashfile(a.out / "predictions.csv") != proof["predictions_sha256"]
        or proof["media_decisions_sha256"]
        != hashfile(a.out / "media_decisions.csv")
        or proof["pixel_audit_sha256"] != hashfile(a.data / "pixel_audit.csv")
        or proof["cohort_lock_sha256"] != hashfile(a.data / "cohort_lock.csv")
        or proof["frozen_model_sha256"]
        != hashfile(a.weights / "impc_injury.json")
    ):
        raise ValueError("Predictions or frozen model changed before scoring.")
    predictions = read_csv(a.out / "predictions.csv")
    by_mouse = defaultdict(list)
    for r in predictions:
        by_mouse[r["specimen_id"]].append(r)
    if not by_mouse:
        raise ValueError("No available numbered sections to evaluate.")
    refs = get_references(a, set(by_mouse))
    first = {r["specimen_id"]: r for r in rows if r["section"] == "1"}
    reasons = {
        r["specimen_id"]: r["reason"]
        for r in read_csv(a.out / "media_decisions.csv")
        if r["reason"]
    }
    scored = []
    for m, photos in sorted(by_mouse.items()):
        if len(photos) != 2 or any(not r["prediction"] for r in photos):
            reasons[m] = "pair has a missing frozen prediction"
            continue
        scores = refs[m]
        if any(len(scores[i]) != 1 for i in range(1, 12)):
            reasons[m] = "incomplete or duplicate original component record"
            continue
        if any(
            r["external_sample_id"] != first[m]["external_sample_id"]
            or r["experiment_id"] != first[m]["experiment_id"]
            for parts in scores.values()
            for r in parts
        ):
            reasons[m] = "source animal/experiment mismatch"
            continue
        if any(scores[i][0].get("data_point") is None for i in range(1, 12)):
            reasons[m] = "missing source phenotype value"
            continue
        vals = {i: float(scores[i][0]["data_point"]) for i in range(1, 12)}
        if not all(
            np.isfinite(v) and 0 <= v <= (3 if i <= 8 else 12)
            for i, v in vals.items()
        ):
            reasons[m] = "source phenotype outside rubric"
            continue
        for p in photos:
            n = 1 if p["section"] == "1" else 5
            scored.append(
                {
                    **p,
                    "epithelium_reference": vals[n],
                    "score_observation_id": scores[n][0]["observation_id"],
                }
            )
    if not scored:
        raise ValueError("No complete verified scored pairs.")
    if (a.out / "results.json").exists():
        raise FileExistsError("Replication already evaluated.")
    write_csv(a.out / "sections.csv", scored)
    all_reasons = [
        {"specimen_id": m, "reason": v} for m, v in sorted(reasons.items())
    ]
    write_csv(a.out / "exclusions.csv", all_reasons, ["specimen_id", "reason"])
    mice = [r["specimen_id"] for r in scored]
    ref = [r["epithelium_reference"] for r in scored]
    estimates = [float(r["prediction"]) for r in scored]
    n = len(set(mice))
    samples = np.random.default_rng(20261207).integers(0, n, size=(10000, n))
    model = json.loads(
        (a.weights / "impc_injury.json").read_text(encoding="utf-8")
    )
    old = read_csv(a.primary / "cohort_lock.csv")
    date0 = {r["experiment_date"][:10] for r in old}
    lit0 = {r["litter_id"] for r in old}
    current = {first[m]["date_of_experiment"] for m in set(mice)}
    lit = {first[m]["litter_id"] for m in set(mice)}
    pixels = read_csv(a.data / "pixel_audit.csv")
    results = {
        "evaluated_utc": utc(),
        "reference_response_sha256": hashfile(
            a.data / "scored_source_after_predictions.json"
        ),
        "held_prediction_sha256": proof["predictions_sha256"],
        "selected_mice": len(first),
        "selected_images": len(rows),
        "native_images_verified": len(pixels),
        "media_eligible_mice": len(by_mouse),
        "scored_mice": n,
        "scored_sections": len(scored),
        "original_recorded_dates_shared": len(current & date0),
        "original_litters_shared": len(lit & lit0),
        "scored_distinct_dates": len(current),
        "scored_distinct_litters": len(lit),
        "excluded_mice_by_reason": dict(Counter(reasons.values())),
        "native_size_distribution": dict(
            Counter(f"{q['width']}x{q['height']}" for q in pixels)
        ),
        "duplicate_related_exclusions": sum(
            "duplicate RGB" in r for r in reasons.values()
        ),
        "same_source_center": "WTSI",
        ("confidence_interval_unit"): (
            "mouse, percentile bootstrap, 10000 draws, seed 20261207"
        ),
        "frozen_model": metrics(ref, estimates, mice, samples),
    }
    for field in ("mean_baseline", "median_baseline", "modal_grade_baseline"):
        results[field] = {
            "constant": model[field],
            **metrics(ref, [model[field]] * len(scored), mice, samples),
        }
    save_new(a.out / "results.json", results)
    print(
        json.dumps(
            {
                k: results[k]
                for k in [
                    "scored_mice",
                    "scored_sections",
                    "scored_distinct_dates",
                    "scored_distinct_litters",
                    "frozen_model",
                ]
            }
        ),
        flush=True,
    )


def main():
    """Run the requested replication phase using its locked inputs."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("select", "fetch", "predict", "evaluate"))
    p.add_argument(
        "--primary", type=Path, default=PROJECT.parent / "colon_data/impc"
    )
    p.add_argument(
        "--data",
        type=Path,
        default=PROJECT.parent / "colon_data/impc_replication",
    )
    p.add_argument(
        "--out", type=Path, default=PROJECT / "reports/impc_replication"
    )
    p.add_argument("--weights", type=Path, default=PROJECT / "weights")
    a = p.parse_args()
    if a.stage == "select":
        select(a)
    elif a.stage == "fetch":
        fetch(a)
    elif a.stage == "predict":
        predict(a)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
