"""Prospectively compare a larger image training set with the original frozen epithelial scorer."""

import argparse
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import shutil
import time
from types import SimpleNamespace

import numpy as np
from audit_impc_images import archive_index
from fetch_impc_histology import BIOSTUDIES, MOUSE_FILE, read_csv, upstream, write_csv
from replicate_impc import (
    PROJECT,
    fetch,
    get_references,
    hashfile,
    locked,
    save_new,
    utc,
)

COUNTS = {"added_train": 96, "added_val": 32, "added_test": 64}


def order(label, mouse):
    return hashlib.sha256(
        f"colonhe-expansion-dec7-{label}-{mouse}".encode()
    ).hexdigest()


def choose(a):
    previous = read_csv(a.primary / "cohort_lock.csv") + read_csv(
        a.previous / "cohort_lock.csv"
    )
    excluded = {
        r["specimen_id"] for r in previous + read_csv(a.primary / "pilot_sources.csv")
    }
    old_litters = {r["litter_id"] for r in previous if r["litter_id"]}
    old_external = {r["external_sample_id"] for r in previous}
    old_exps = {r["experiment_id"] for r in previous}
    increments = {
        r["observation_id"]: r for r in upstream(a.primary, "image_increments")
    }
    files = archive_index(a.primary)
    groups = defaultdict(list)
    for r in upstream(a.primary, "impc_images"):
        mouse = r["specimen_id"]
        if (
            mouse in excluded
            or r["external_sample_id"] in old_external
            or r["experiment_id"] in old_exps
        ):
            continue
        label = r["download_file_path"].rsplit("/", 1)[-1]
        match = MOUSE_FILE.fullmatch(label)
        obs = r["observation_id"]
        step = increments.get(obs, {})
        if (
            not match
            or int(match[1]) != int(r["external_sample_id"])
            or str(int(match[2])) != str(step.get("increment_value"))
        ):
            continue
        key = f"WTSI/DSS_001/DSS_DSS_001/DSS_DSS_018_001/{r['biological_sample_group']}/{obs}.jpg"
        if key not in files or not r.get("litter_id"):
            continue
        count, attrs = files[key]
        names = ("observation_id", "specimen_id", "external_sample_id", "experiment_id")
        if any(str(attrs.get(k)) != r[k] or str(step.get(k)) != r[k] for k in names):
            continue
        n = int(match[2])
        groups[mouse].append(
            dict(
                specimen_id=mouse,
                external_sample_id=r["external_sample_id"],
                experiment_id=r["experiment_id"],
                observation_id=obs,
                section=n,
                litter_id=r["litter_id"],
                date_of_experiment=r["date_of_experiment"][:10],
                image=f"images/{mouse}_s{n}.jpg",
                source_url=BIOSTUDIES + key,
                source_bytes=count,
                source_filename=label,
            )
        )
    valid = {
        m: sorted(rows, key=lambda r: r["section"])
        for m, rows in groups.items()
        if sorted(r["section"] for r in rows) == [1, 2]
        and all(
            len({r[k] for r in rows}) == 1
            for k in ("litter_id", "external_sample_id", "experiment_id")
        )
    }
    assigned = {}
    occupied = set(old_litters)
    for part in ("added_test", "added_val", "added_train"):
        n = 0
        new_litters = set()
        for m in sorted(valid, key=lambda m: order(part, m)):
            litter = valid[m][0]["litter_id"]
            if m in assigned or litter in occupied or litter in new_litters:
                continue
            assigned[m] = part
            n += 1
            new_litters.add(litter)
            if n == COUNTS[part]:
                break
        if n != COUNTS[part]:
            raise ValueError(f"Only {n} mice qualify for {part}.")
        occupied.update(new_litters)
    rows = [dict(**r, split=part) for m, part in assigned.items() for r in valid[m]]
    a.data.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "protocol.json").exists():
        raise ValueError("Already locked.")
    write_csv(a.data / "cohort_lock.csv", rows)
    shutil.copyfile(a.data / "cohort_lock.csv", a.out / "cohort_lock.csv")
    protocol = dict(
        locked_utc=utc(),
        counts=COUNTS,
        cohort_lock_sha256=hashfile(a.data / "cohort_lock.csv"),
        original_lock_sha256=hashfile(a.primary / "cohort_lock.csv"),
        frozen_model_sha256=hashfile(a.weights / "impc_injury.json"),
        original_freeze_sha256=hashfile(a.weights / "impc_freeze.json"),
        replication_lock_sha256=hashfile(a.previous / "cohort_lock.csv"),
        selection="Distinct new mice, dates may overlap; each selected litter is distinct and absent from both earlier panels. Test then validation then training by salted specimen hash. Numbered native paired photographs; no score use or replacement.",
        model="Fixed original multi-scale image encoder and ridge alpha=100. Fit on original 580 development animals plus eligible added_train. No feature choice or tuning. Fresh validation and test predictions for both candidate and original are jointly locked before retrieving either panel's scores. Original software remains the primary version.",
        endpoint="Mouse-equal section-level original epithelial subscore MAE. Secondary half-up integer accuracy, mouse bootstrap 95% intervals and paired change in MAE. Separate validation and test panels.",
    )
    save_new(a.out / "protocol.json", protocol)
    (a.out / "protocol.sha256").write_text(
        hashfile(a.out / "protocol.json") + "\n", encoding="ascii"
    )
    print("Sealed", len(assigned), "mice", len(rows), "photos", utc(), flush=True)


def included(a):
    rows = locked(a)
    previous_lock = json.loads((a.out / "protocol.json").read_text(encoding="utf-8"))
    if previous_lock["replication_lock_sha256"] != hashfile(
        a.previous / "cohort_lock.csv"
    ):
        raise ValueError(
            "Original independent replication manifest differs from the locked checksum."
        )
    good = {
        r["specimen_id"]
        for r in read_csv(a.out / "media_decisions.csv")
        if r["media_eligible"] == "1"
    }
    previous = {
        r["native_rgb_sha256"] for r in read_csv(a.previous / "pixel_audit.csv")
    }
    duplicate = {
        r["specimen_id"]
        for r in read_csv(a.data / "pixel_audit.csv")
        if r["native_rgb_sha256"] in previous
    }
    if duplicate:
        raise ValueError(
            "New photo duplicates earlier replication; explicitly audit before fitting."
        )
    return [r for r in rows if r["specimen_id"] in good]


def precompute(a):
    """Cache fixed image features during acquisition using no phenotype records."""
    from train_impc import Features

    cache = Features(PROJECT / ".cache/impc")
    remaining = {
        r["observation_id"]: r
        for r in locked(a)
        if int(r["observation_id"][:8], 16) % a.shards == a.shard
    }
    if not 0 <= a.shard < a.shards:
        raise ValueError("Invalid feature cache partition.")
    done = 0
    deadline = time.monotonic() + a.max_minutes * 60
    while remaining and time.monotonic() < deadline:
        ready = [
            (obs, r) for obs, r in remaining.items() if (a.data / r["image"]).is_file()
        ]
        if not ready:
            if (a.out / "media_decisions.csv").exists():
                break
            time.sleep(2)
            continue
        for obs, r in ready:
            cache.for_path(a.data / r["image"])
            del remaining[obs]
            done += 1
            if done % 25 == 0:
                print(
                    "Score-blind images cached", done, "partition", a.shard, flush=True
                )
    print("Cached", done, "outstanding or unavailable", len(remaining), flush=True)


def target(a, rows, part):
    chosen = {r["specimen_id"]: r for r in rows if r["split"] == part}
    animals = sorted(chosen)
    values = {}
    for start in range(0, len(animals), 36):
        sub = set(animals[start : start + 36])
        raw = a.data / "phenotypes" / part / str(start)
        raw.mkdir(parents=True, exist_ok=True)
        all_scores = get_references(SimpleNamespace(data=raw), sub)
        for m in sub:
            v = all_scores[m]
            if any(
                len(v[i]) != 1 or v[i][0].get("data_point") is None
                for i in range(1, 12)
            ):
                continue
            if any(
                v[i][0][k] != chosen[m][k]
                for i in range(1, 12)
                for k in ("external_sample_id", "experiment_id")
            ):
                raise ValueError("Mismatched phenotype association.")
            original = [float(v[i][0]["data_point"]) for i in range(1, 12)]
            if not all(
                np.isfinite(x) and 0 <= x <= (3 if i < 8 else 12)
                for i, x in enumerate(original)
            ):
                continue
            for n, i in ((1, 1), (2, 5)):
                values[m, n] = (float(v[i][0]["data_point"]), v[i][0]["observation_id"])
    return values


def fit(a):
    from train_impc import Features, fit_candidate, load, impc

    rows = included(a)
    shutil.copyfile(a.data / "pixel_audit.csv", a.out / "pixel_audit.csv")
    train = target(a, rows, "added_train")
    cache = Features(PROJECT / ".cache/impc")
    original = [load(a.primary, part, cache, "section") for part in ("train", "val")]
    xs, ys, ids = [], [], []
    labels = []
    for r in rows:
        key = (r["specimen_id"], int(r["section"]))
        if r["split"] == "added_train" and key in train:
            _, blocks = cache.for_path(a.data / r["image"])
            xs.append(impc.combine(blocks, "multiscale"))
            ys.append(train[key][0])
            ids.append(key[0])
            labels.append(
                {
                    **{k: r[k] for k in ("specimen_id", "observation_id", "section")},
                    "reference": train[key][0],
                    "score_observation_id": train[key][1],
                }
            )
    if not labels:
        raise ValueError(
            "No eligible additional training animals have the full source score panel."
        )
    write_csv(a.out / "added_train_scores.csv", labels)
    candidate = fit_candidate(
        np.vstack([v["x"]["multiscale"] for v in original] + [np.stack(xs)]),
        np.concatenate([v["y"] for v in original] + [ys]),
        np.concatenate([v["ids"] for v in original] + [ids]),
        "ridge",
        100.0,
    )
    candidate.pop("feature_names", None)
    base = json.loads((a.weights / "impc_injury.json").read_text(encoding="utf-8"))
    for k in ("feature_version", "reference_endpoint", "reference_unit", "feature_set"):
        candidate[k] = base[k]
    candidate["status"] = "supplementary_expanded_training"
    candidate["release_eligible"] = False
    path = a.weights / "research/impc_expansion"
    path.mkdir(parents=True, exist_ok=True)
    artifact = path / "expanded.json"
    freeze = a.out / "model_lock.json"
    if artifact.is_file():
        if json.loads(artifact.read_text(encoding="utf-8")) != candidate:
            raise ValueError("A different expanded model already exists.")
    else:
        save_new(artifact, candidate)
    metadata = dict(
        n_added_train_mice=len(set(ids)),
        n_added_train_sections=len(ys),
        total_fit_mice=len(set(ids))
        + len(set(original[0]["ids"]) | set(original[1]["ids"])),
        model_sha256=hashfile(artifact),
        train_scores_sha256=hashfile(a.out / "added_train_scores.csv"),
        media_decisions_sha256=hashfile(a.out / "media_decisions.csv"),
        pixel_audit_sha256=hashfile(a.data / "pixel_audit.csv"),
    )
    if freeze.is_file():
        signed = json.loads(freeze.read_text(encoding="utf-8"))
        if any(signed.get(k) != v for k, v in metadata.items()):
            raise ValueError("Existing expanded model or data differs from its lock.")
    else:
        save_new(freeze, dict(utc=utc(), **metadata))
    print(
        "Expanded model frozen",
        len(set(ids)),
        "additional train mice",
        utc(),
        flush=True,
    )
    if (a.out / "predictions_locked.json").exists():
        checked_predictions(a)
        return
    predictions = []
    for r in rows:
        if r["split"] == "added_train":
            continue
        _, blocks = cache.for_path(a.data / r["image"])
        x = impc.combine(blocks, "multiscale")
        predictions.append(
            {
                **{
                    k: r[k]
                    for k in ("specimen_id", "section", "observation_id", "split")
                },
                **{
                    k: float(np.clip(impc.model_scores(x, model)[0], 0, 3))
                    for k, model in (("frozen", base), ("expanded", candidate))
                },
            }
        )
    write_csv(a.out / "predictions.csv", predictions)
    save_new(
        a.out / "predictions_locked.json",
        dict(
            utc=utc(),
            sha256=hashfile(a.out / "predictions.csv"),
            model_lock_sha256=hashfile(freeze),
            protocol_sha256=hashfile(a.out / "protocol.json"),
        ),
    )
    print("Frozen validation and test predictions", len(predictions), utc(), flush=True)


def checked_predictions(a):
    proof = json.loads((a.out / "predictions_locked.json").read_text(encoding="utf-8"))
    freeze = a.out / "model_lock.json"
    model = json.loads(freeze.read_text(encoding="utf-8"))
    checks = (
        (a.out / "predictions.csv", proof["sha256"]),
        (freeze, proof["model_lock_sha256"]),
        (a.out / "protocol.json", proof["protocol_sha256"]),
        (a.weights / "research/impc_expansion/expanded.json", model["model_sha256"]),
        (a.out / "media_decisions.csv", model["media_decisions_sha256"]),
        (a.data / "pixel_audit.csv", model["pixel_audit_sha256"]),
        (a.out / "added_train_scores.csv", model["train_scores_sha256"]),
    )
    if any(hashfile(path) != expected for path, expected in checks):
        raise ValueError(
            "Predictions, source images, labels or fitted model differ from the pre-score lock."
        )
    return read_csv(a.out / "predictions.csv")


def measure(a):
    from train_impc import evaluate

    rows = included(a)
    preds = checked_predictions(a)
    details = []
    outcomes = {}
    label_sources = {}
    for part in ("added_val", "added_test"):
        refs = target(a, rows, part)
        label_sources[part] = {
            p.parent.name: hashfile(p)
            for p in sorted(
                (a.data / "phenotypes" / part).glob(
                    "*/scored_source_after_predictions.json"
                )
            )
        }
        values = []
        for row in preds:
            key = (row["specimen_id"], int(row["section"]))
            if row["split"] == part and key in refs:
                values.append(
                    dict(
                        **row, reference=refs[key][0], score_observation_id=refs[key][1]
                    )
                )
        if not values:
            raise ValueError(f"No eligible paired reference scores for {part}.")
        details.extend(values)
        y = np.array([r["reference"] for r in values])
        ids = np.array([r["specimen_id"] for r in values])
        result = {}
        diff = []
        for name in ("frozen", "expanded"):
            score = np.array([float(r[name]) for r in values])
            result[name] = evaluate(ids, y, score, bootstrap=True)
            diff.append(
                np.array(
                    [
                        np.abs(score[ids == m] - y[ids == m]).mean()
                        for m in np.unique(ids)
                    ]
                )
            )
        delta = diff[1] - diff[0]
        samples = (
            np.random.default_rng(20261207)
            .choice(delta, (10000, len(delta)))
            .mean(axis=1)
        )
        result["paired_change_mae_expanded_minus_frozen"] = {
            "estimate": float(delta.mean()),
            "bootstrap_95": np.quantile(samples, [0.025, 0.975]).tolist(),
        }
        outcomes[part] = result
    write_csv(a.out / "sections.csv", details)
    receipts = a.out / "reference_sources.json"
    if receipts.is_file():
        saved = json.loads(receipts.read_text(encoding="utf-8"))
        if saved["sha256_by_partition_and_offset"] != label_sources:
            raise ValueError("Scoring responses differ from the original evaluation.")
    else:
        save_new(
            receipts,
            dict(retrieved_utc=utc(), sha256_by_partition_and_offset=label_sources),
        )
    results = a.out / "results.json"
    if results.is_file():
        if json.loads(results.read_text(encoding="utf-8")) != outcomes:
            raise ValueError("Results differ from the archived evaluation.")
    else:
        save_new(results, outcomes)
    report_expansion(a.out, outcomes)


def report_expansion(folder, outcomes):
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    model = json.loads((folder / "model_lock.json").read_text(encoding="utf-8"))
    prediction = json.loads(
        (folder / "predictions_locked.json").read_text(encoding="utf-8")
    )
    decisions = read_csv(folder / "media_decisions.csv")
    eligible = sum(r["media_eligible"] == "1" for r in decisions)
    lines = [
        "# 增加有原始上皮评分的小鼠后，模型是否改善",
        "",
        f"在 {protocol['locked_utc']}（UTC）锁定 192 只此前未入组的小鼠及每鼠两张照片。每只鼠来自不同的窝别，与前两批评分队列的小鼠及窝别均无重叠。另有 1 只追加训练鼠和 1 只追加测试鼠各有同窝动物用于早先的相机试验，早先试验使用图像进行光照检查。实验日期允许重叠。预分配为追加训练 96 只、验证 32 只、测试 64 只。按原始图像格式和像素核查后，{eligible}/{len(decisions)} 只通过成像质控。仅纳入有完整来源评分的动物，未替补。",
        "",
        f"原模型已用 580 只开发鼠拟合。扩充模型使用相同图像特征和固定岭回归系数，增加 {model['n_added_train_mice']} 只、{model['n_added_train_sections']} 张的原始逐切片评分，合计 {model['total_fit_mice']} 只。于 {model['utc']}（UTC）锁定模型，再于 {prediction['utc']}（UTC）锁定两套模型在新验证与新测试鼠上的预测，之后读取这两组原始评分。没有按这次测试结果切换默认模型。",
        "",
        "| 队列 | 小鼠 / 切片 | 原模型 MAE / 3 | 扩充模型 MAE / 3 | 配对变化及鼠级 95% 区间 | 原模型 / 扩充模型整数一致率 |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for split, label in (("added_val", "新验证"), ("added_test", "新测试")):
        a, b = outcomes[split]["frozen"], outcomes[split]["expanded"]
        change = outcomes[split]["paired_change_mae_expanded_minus_frozen"]
        lo, hi = change["bootstrap_95"]
        lines.append(
            f"| {label} | {b['n_mice']} / {b['n_sections']} | {a['single_section_mouse_macro_mae']:.3f} | {b['single_section_mouse_macro_mae']:.3f} | {change['estimate']:+.3f}（{lo:+.3f} 至 {hi:+.3f}） | {a['exact_rounded_grade_accuracy_mouse_macro']:.1%} / {b['exact_rounded_grade_accuracy_mouse_macro']:.1%} |"
        )
    lines += [
        "",
        "MAE 先在每只鼠的两张切片上求均值，再在鼠之间平均。配对变化以扩充减原模型，负值表示误差更小。差值使用 10,000 次按鼠的配对 bootstrap。两种模型的单独置信区间来自 5,000 次按鼠抽样。这些动物仍来自同一数据中心。",
        "",
        "[锁定样本与分组](cohort_lock.csv) · [逐图真实分与预测](sections.csv) · [完整指标](results.json) · [成像排除](media_decisions.csv)",
    ]
    (folder / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("select", "fetch", "features", "fit", "evaluate"))
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--max-minutes", type=float, default=18)
    p.add_argument("--primary", type=Path, default=PROJECT.parent / "colon_data/impc")
    p.add_argument(
        "--previous", type=Path, default=PROJECT.parent / "colon_data/impc_replication"
    )
    p.add_argument(
        "--data", type=Path, default=PROJECT.parent / "colon_data/impc_expansion"
    )
    p.add_argument("--out", type=Path, default=PROJECT / "reports/impc_expansion")
    p.add_argument("--weights", type=Path, default=PROJECT / "weights")
    args = p.parse_args()
    {
        "select": choose,
        "fetch": fetch,
        "features": precompute,
        "fit": fit,
        "evaluate": measure,
    }[args.stage](args)
