"""Cache U-Net scores, select a validation cutoff, and test once."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he.glands import ROOT, WEIGHT_SHA256, gland_scores, load_gland_model

SPLITS = {
    "train": {"002", "005", "016"},
    "validation": {"013", "077"},
    "test": {"079", "083"},
}
EXPECTED = {"train": 7, "validation": 4, "test": 3}
CANDIDATES = [210, 127, 64]


def animal(sample):
    """Specimen prefix; all suffixes of one specimen stay in the same split."""
    return sample.split("_")[0].rsplit("-", 1)[1]


def read_array(path, mode):
    """Decode a source image or manual annotation in the requested mode."""
    with Image.open(path) as im:
        return np.array(im.convert(mode))


def cached_scores(folder, cache, get_net):
    """Cache depends on source content and weights; scores are never labels."""
    path = folder / "crop.png"
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    key = cache / "shan-u8-v1" / WEIGHT_SHA256[:12] / folder.name
    key.mkdir(exist_ok=True, parents=True)
    stored = key / f"{digest}.png"
    if stored.exists():
        return read_array(stored, "L")
    scores = gland_scores(read_array(path, "RGB"), get_net())
    with tempfile.TemporaryDirectory(dir=key) as tmp:
        staging = Path(tmp) / "prob.png"
        Image.fromarray(scores).save(staging)
        staging.replace(stored)
    return scores


def evaluate(data, cache, split, mode, selected, out, ids=None):
    """Measure overlap on the selected sections at fixed cutoffs."""
    folders = sorted(
        p
        for p in data.iterdir()
        if p.is_dir()
        and p.name.startswith("DSS-")
        and animal(p.name) in SPLITS[split]
        and (not ids or p.name in ids)
    )
    if mode != "cache" and len(folders) != EXPECTED[split]:
        raise ValueError(
            f"Expected {EXPECTED[split]} complete {split} sections."
        )
    if split == "test" and (
        not selected.is_file()
        or not (selected.parent / "analysis_freeze.json").is_file()
    ):
        raise ValueError(
            (
                "Freeze the pipeline and record the threshold before "
                "opening test data."
            )
        )
    if mode == "select" and split != "validation":
        raise ValueError("Threshold selection requires the validation split.")
    if mode == "test" and split != "test":
        raise ValueError("Use the untouched test partition.")
    thresholds = (
        [json.loads(selected.read_text())["threshold"]]
        if mode == "test"
        else CANDIDATES
    )
    net = None

    def model():
        """Load the gland U-Net only for uncached sections."""
        nonlocal net
        if net is None:
            net = load_gland_model()
        return net

    rows = []
    for folder in folders:
        print(f"{split} {folder.name}", flush=True)
        scores = cached_scores(folder, cache, model)
        if mode == "cache":
            continue
        mucosa = read_array(folder / "mucosa_mask.png", "L") > 0
        target = (read_array(folder / "gland_mask.png", "L") > 0) & mucosa
        for cutoff in thresholds:
            pred = (scores > cutoff) & mucosa
            tp = int(np.count_nonzero(pred & target))
            n_pred, n_ref = int(pred.sum()), int(target.sum())
            rows.append(
                dict(
                    sample_id=folder.name,
                    mouse_id=animal(folder.name),
                    partition=split,
                    threshold=cutoff,
                    pred_pixels=n_pred,
                    reference_pixels=n_ref,
                    tp=tp,
                    dice=2 * tp / (n_pred + n_ref) if n_pred + n_ref else 1.0,
                    recall=tp / n_ref if n_ref else None,
                    precision=tp / n_pred if n_pred else None,
                )
            )
    if mode == "cache":
        return
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"gland_{split}.csv").open(
        "x", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if mode == "select":
        by_cut = {
            t: float(
                np.mean(
                    [
                        np.mean(
                            [
                                r["dice"]
                                for r in rows
                                if r["threshold"] == t
                                and r["mouse_id"] == mouse
                            ]
                        )
                        for mouse in SPLITS[split]
                    ]
                )
            )
            for t in thresholds
        }
        best = max(by_cut, key=lambda t: (by_cut[t], t))
        selected.parent.mkdir(exist_ok=True, parents=True)
        with selected.open("x", encoding="utf-8") as f:
            json.dump(
                {
                    "threshold": best,
                    "comparison_mouse_macro_dice": by_cut,
                    "selection_partition": "validation",
                    "color": "raw",
                },
                f,
                indent=2,
            )
        print(by_cut, best)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["cache", "select", "test"])
    p.add_argument(
        "data", type=Path, help="Directory containing DSS-* source folders"
    )
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--cache", type=Path, default=ROOT / ".cache")
    p.add_argument("--out", type=Path, default=ROOT / "reports")
    p.add_argument(
        "--selection", type=Path, default=ROOT / "weights/gland_settings.json"
    )
    p.add_argument("--id", action="append")
    a = p.parse_args()
    evaluate(a.data, a.cache, a.split, a.mode, a.selection, a.out, a.id)
