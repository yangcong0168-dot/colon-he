"""Count missed crypt polygons in each Shan study partition."""

import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he.glands import ROOT, load_gland_model
from colon_he.mucosa import load_mucosa_model, predict_mucosa
from crypt_validation import cached_scores, read_array
from train_mucosa import samples


def polygon_measurements(annotations, manual, pred):
    """Measure each manual polygon's overlap with the predicted mask."""
    result = []
    h, w = manual.shape
    for key, record in annotations.items():
        points = np.asarray(record["coors"], dtype=np.int32)
        left, top = np.maximum(points.min(axis=0), (0, 0))
        right, bottom = np.minimum(points.max(axis=0) + 1, (w, h))
        count = overlap = 0
        if right > left and bottom > top:
            region = np.s_[top:bottom, left:right]
            local = np.zeros((bottom - top, right - left), dtype=np.uint8)
            cv2.fillPoly(
                local, [points - np.array([left, top], dtype=np.int32)], 1
            )
            included = local.astype(bool) & manual[region]
            count = int(included.sum())
            overlap = int((included & pred[region]).sum())
        result.append(
            dict(
                polygon_id=key,
                original_attribute=record.get("attr") or "",
                reference_pixels=count,
                overlapping_prediction_pixels=overlap,
                covered_fraction=overlap / count if count else None,
            )
        )
    return result


def summarize(rows, group_fields):
    """Group manual polygons and count those missed entirely by the model."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in group_fields)].append(row)
    results = []
    for group, material in sorted(grouped.items()):
        values = [
            r["covered_fraction"]
            for r in material
            if r["covered_fraction"] is not None
        ]
        results.append(
            {
                **dict(zip(group_fields, group)),
                "n_mice": len({r["mouse_id"] for r in material}),
                "annotated_polygons": len(material),
                "eligible_polygons": len(values),
                "entirely_missed": sum(v == 0 for v in values),
                "at_least_half_covered": sum(v >= 0.5 for v in values),
            }
        )
    return results


def write(path, rows):
    """Create a new CSV containing the polygon audit rows."""
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(data, out):
    """Measure crypt polygon overlap and summarize each partition."""
    if not (ROOT / "weights/analysis_freeze.json").is_file():
        raise ValueError("Frozen model files are required.")
    cv2.setNumThreads(1)
    settings = json.loads(
        (ROOT / "weights/gland_settings.json").read_text(encoding="utf-8")
    )
    if (
        settings["threshold"] != 127
        or settings.get("deployed_backend") != "shan"
    ):
        raise ValueError(
            (
                "This audit is defined for the frozen >127 published "
                "crypt network."
            )
        )
    mucosa_net = load_mucosa_model()
    gland_net = load_gland_model()
    rows = []
    for part in ("train", "val", "test"):
        for mouse, folder in samples(data, part):
            rgb = read_array(folder / "crop.png", "RGB")
            mu = read_array(folder / "mucosa_mask.png", "L") > 0
            manual = (read_array(folder / "gland_mask.png", "L") > 0) & mu
            score = cached_scores(folder, ROOT / ".cache", lambda: gland_net)
            pred = (score > 127) & predict_mucosa(rgb, 0.5, mucosa_net)
            annotations = json.loads(
                (folder / "gland_anno.json").read_text(encoding="utf-8")
            )
            for row in polygon_measurements(annotations, manual, pred):
                rows.append(
                    dict(
                        partition=part,
                        mouse_id=mouse,
                        sample_id=folder.name,
                        **row,
                    )
                )
    out.mkdir(parents=True, exist_ok=False)
    write(out / "polygons.csv", rows)
    write(out / "by_mouse.csv", summarize(rows, ("partition", "mouse_id")))
    write(
        out / "by_original_attribute.csv",
        summarize(rows, ("partition", "original_attribute")),
    )
    write(out / "by_partition.csv", summarize(rows, ("partition",)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "reports/crypt_polygons"
    )
    args = parser.parse_args()
    run(args.data, args.out)
