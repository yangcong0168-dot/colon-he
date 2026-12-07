"""Compare frozen IMPC predictions with the distinct Shan endpoint."""

import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he import impc, impc_finetune
from train_grade import load_rows, read_csv, write_csv
from train_impc import Features, ROOT, ring_views


def evaluate(shan, out):
    """Compare IMPC predictions and mouse-level Shan references by rank."""
    weights = ROOT / "weights"
    for mark in ("analysis_freeze.json", "impc_freeze.json"):
        if not (weights / mark).is_file():
            raise ValueError(f"Missing freeze file {mark}.")
    if (out / "transport_shan.json").exists():
        raise ValueError("Transport evaluation already recorded.")
    model = json.loads(
        (weights / "impc_injury.json").read_text(encoding="utf-8")
    )
    manifest = shan / "cohort_manifest.csv"
    rows = load_rows(manifest, "test")
    features = Features(ROOT / ".cache/impc")
    # All estimates are formed before reading the external reference scores.
    if model["kind"] == "fine_tuned_ring":
        net = impc_finetune.load_delta(
            weights / model["delta_file"], model["delta_sha256"]
        )
        predictions = impc_finetune.estimate(net, ring_views(shan, rows))
    else:
        x = np.stack(
            [
                impc.combine(
                    features.for_path(shan / r["image"])[1],
                    model["feature_set"],
                )
                for r in rows
            ]
        )
        predictions = np.clip(impc.model_scores(x, model), 0, 3)
    mice = np.array([r["mouse_id"] for r in rows])
    records = []
    ref = {
        r["mouse_id"]: float(r["epithelial_change_z"])
        for r in read_csv(shan / "figure9_labels_test.csv")
    }
    for mouse in sorted(set(mice)):
        take = mice == mouse
        records.append(
            dict(
                mouse_id=mouse,
                n_images=int(take.sum()),
                mean_impc_estimate=float(predictions[take].mean()),
                shan_reference_z=ref[mouse],
            )
        )
    pred = np.array([r["mean_impc_estimate"] for r in records])
    truth = np.array([r["shan_reference_z"] for r in records])
    stats = {
        "n_mice": len(records),
        "n_images": len(rows),
        "spearman": None,
        "p_exact_two_sided": None,
        "method": (
            "Permute labels at mouse level; distinct source scales "
            "permit rank agreement only."
        ),
    }
    if np.ptp(pred) > 0 and np.ptp(truth) > 0:
        rho = float(spearmanr(pred, truth).statistic)
        perm = np.array(
            [
                spearmanr(pred, order).statistic
                for order in itertools.permutations(truth)
            ]
        )
        stats.update(
            spearman=rho,
            p_exact_two_sided=float(np.mean(np.abs(perm) >= abs(rho) - 1e-12)),
        )
    write_csv(out / "transport_shan_mice.csv", records)
    (out / "transport_shan.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shan", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "reports")
    a = p.parse_args()
    evaluate(a.shan, a.out)
