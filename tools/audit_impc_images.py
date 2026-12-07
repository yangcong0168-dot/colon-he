"""Check IMPC image duplicates and scale bars before reading labels."""

import argparse
import hashlib
import io
import json
import struct
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from fetch_impc_histology import BIOSTUDIES, read_csv, write_csv
from PIL import Image

RULER_BOX = (3100, 2523, 3520, 2618)
RULER_REFERENCE_OBSERVATIONS = (
    "8624881ffa8ed3e7f636e42ae7dd84ac",
    "541d35336bea93d079fbb99aa96d5ffc",
    "66053eabf9f972e5334d145e3c40a1b1",
    "b50f2aeac1a33c68cd6a17017b14c58e",
)


def make_ruler_template(root, cohort):
    # Four different development mice visually checked for the identical
    # printed 0.2 mm glyphs.
    """Extract reference ruler text and digit patches from training images."""
    train = {
        r["observation_id"]: root / r["image"]
        for r in cohort
        if r["split"] == "train"
    }
    masks = []
    for obs in RULER_REFERENCE_OBSERVATIONS:
        if obs not in train or not train[obs].is_file():
            return None
        with Image.open(train[obs]) as im:
            if im.size != (3664, 2748):
                raise ValueError(
                    (
                        "Reference images differ from the audited native "
                        "acquisition."
                    )
                )
            patch = np.asarray(im.crop(RULER_BOX))
            masks.append(np.max(patch, axis=2) <= 32)
    common = np.logical_and.reduce(masks)
    text = common.copy()
    text[:29, :] = False
    # Compare the changing numeric digit separately so a different ruler label
    # fails.
    digit = text.copy()
    digit[:, :130] = False
    digit[:, 195:] = False
    if text.sum() < 2000 or digit.sum() < 250:
        raise ValueError(
            "Could not establish the development ruler text template."
        )
    return text, digit


def inspect(root, row, templates):
    """Fingerprint one decoded image and inspect its ruler and dimensions."""
    path = root / row["image"]
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        if im.mode != "RGB":
            raise ValueError(f"Unexpected mode for {row['image']}.")
        width, height = im.size
        # Hash the native decoded RGB stream. Include dimensions and mode in
        # the domain.
        hasher = hashlib.sha256(b"RGB" + struct.pack(">II", width, height))
        hasher.update(im.tobytes())
        matched = False
        bar_pixels = ""
        if im.size == (3664, 2748) and templates is not None:
            pixel_max = np.asarray(im.crop(RULER_BOX)).max(axis=2)
            ink = pixel_max < 65
            text, digit = templates
            # The measured native bar is constant across the checked
            # acquisition template.
            on_line = ink[7, :]  # Native y=2530.
            ends = np.flatnonzero(np.diff(np.r_[False, on_line, False]))
            runs = ends[1::2] - ends[::2]
            if len(runs):
                run = int(np.argmax(runs))
                left = RULER_BOX[0] + ends[2 * run]
                length = int(runs[run])
                if abs(left - 3139) <= 2 and abs(length - 342) <= 2:
                    bar_pixels = length
                    matched = (
                        ink[text].mean() >= 0.985
                        and ink[digit].mean() >= 0.985
                    )
        return {
            "observation_id": row["observation_id"],
            "specimen_id": row["specimen_id"],
            "split": row["split"],
            "section": row["section"],
            "image": row["image"],
            "byte_count": path.stat().st_size,
            "source_jpeg_sha256": hashlib.sha256(data).hexdigest(),
            "mtime_ns": path.stat().st_mtime_ns,
            "width": width,
            "height": height,
            "native_rgb_sha256": hasher.hexdigest(),
            "ruler_200um_match": int(matched),
            "ruler_reference_available": int(templates is not None),
            "bar_px": bar_pixels,
            "approx_um_per_px": round(200 / bar_pixels, 6) if matched else "",
        }


def archive_index(root):
    """Index the archived photos by path for identity and size checks."""
    index = {}
    for name in ("images_wildtype.json", "images_ko_mice.json"):
        path = root / "upstream" / name
        if not path.exists():
            with urlopen(BIOSTUDIES + name, timeout=180) as response:
                data = response.read()
            parsed = json.loads(data)
            if not isinstance(parsed, list) or not parsed:
                raise ValueError(
                    f"Unexpected BioImage Archive file list {name}."
                )
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)
        for row in json.loads(path.read_bytes()):
            if row["path"].endswith(".jpg"):
                attrs = {
                    a["name"]: a.get("value", "") for a in row["attributes"]
                }
                index[row["path"]] = (int(row["size"]), attrs)
    return index


def main():
    """Audit locked images for duplicate pixels and acquisition differences."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--require-complete", action="store_true")
    cli.add_argument("--check-archive", action="store_true")
    args = cli.parse_args()
    root = args.root
    cohort = read_csv(root / "cohort_lock.csv")
    if args.workers <= 0:
        cli.error("--workers must be positive")
    available = [r for r in cohort if (root / r["image"]).is_file()]
    acquisition_rows = []
    if args.require_complete:
        for split in ("train", "val", "test"):
            acquisition_rows.extend(read_csv(root / f"files_{split}.csv"))
        if {r["observation_id"] for r in acquisition_rows} != {
            r["observation_id"] for r in cohort
        }:
            raise ValueError(
                "Acquisition has not attempted every locked cohort file."
            )
        verified_ids = {
            r["observation_id"] for r in acquisition_rows if not r["error"]
        }
        if verified_ids != {r["observation_id"] for r in available}:
            raise ValueError(
                "Available files differ from source-download verification."
            )
    dest = root / "pixel_audit.csv"
    prior = (
        {r["observation_id"]: r for r in read_csv(dest)}
        if dest.is_file()
        else {}
    )
    templates = make_ruler_template(root, cohort)
    # Native pixel hashes are reusable only for an unchanged encoded JPEG.
    pending = [
        r
        for r in available
        if r["observation_id"] not in prior
        or int(prior[r["observation_id"]].get("ruler_reference_available", 1))
        != int(templates is not None)
        or int(prior[r["observation_id"]].get("mtime_ns", -1))
        != (root / r["image"]).stat().st_mtime_ns
        or int(prior[r["observation_id"]]["byte_count"])
        != (root / r["image"]).stat().st_size
    ]
    with ThreadPoolExecutor(args.workers) as pool:
        for result in pool.map(lambda r: inspect(root, r, templates), pending):
            prior[result["observation_id"]] = result
    result = [prior[r["observation_id"]] for r in available]
    square_pixel_headers = 0
    if args.require_complete:
        acquired_hash = {
            r["observation_id"]: r["sha256"]
            for r in acquisition_rows
            if not r["error"]
        }
        for r in result:
            data = (root / r["image"]).read_bytes()
            source_hash = hashlib.sha256(data).hexdigest()
            if (int(r["width"]), int(r["height"])) == (3664, 2748):
                with Image.open(io.BytesIO(data)) as im:
                    square_pixel_headers += im.info.get(
                        "jfif_unit"
                    ) == 0 and im.info.get("jfif_density") == (1, 1)
            if (
                source_hash != r["source_jpeg_sha256"]
                or source_hash != acquired_hash[r["observation_id"]]
            ):
                raise ValueError(
                    (
                        "Acquisition and native audit JPEG checksums "
                        f"differ for {r['image']}."
                    )
                )
    if args.check_archive:
        files = archive_index(root)
        for r, audit in zip(available, result):
            archive_size, attrs = files[
                r["source_url"].removeprefix(BIOSTUDIES)
            ]
            if int(audit["byte_count"]) != archive_size or any(
                str(attrs[k]) != r[k]
                for k in [
                    "observation_id",
                    "specimen_id",
                    "external_sample_id",
                    "experiment_id",
                ]
            ):
                raise ValueError(
                    f"Archive file-list mismatch: {r['observation_id']}"
                )
    # Older snapshots predate the availability flag and used the same checked
    # templates.
    for row in result:
        row.setdefault("ruler_reference_available", int(templates is not None))
    if result:
        write_csv(dest, result)
    groups = defaultdict(list)
    for r in result:
        groups[r["native_rgb_sha256"]].append(r)
    duplicates = [g for g in groups.values() if len(g) > 1]
    exclude = []
    for g in duplicates:
        for r in g:
            exclude.append(
                {
                    "specimen_id": r["specimen_id"],
                    "split": r["split"],
                    "observation_id": r["observation_id"],
                    "native_rgb_sha256": r["native_rgb_sha256"],
                    "copies": len(g),
                    "reason": "identical native RGB raster",
                }
            )
    excluded_columns = [
        "specimen_id",
        "split",
        "observation_id",
        "native_rgb_sha256",
        "copies",
        "reason",
    ]
    write_csv(root / "duplicate_images.csv", exclude, excluded_columns)
    summary = {
        "selected": len(cohort),
        "audited": len(result),
        "native_bytes_verified": sum(int(r["byte_count"]) for r in result),
        "acquisition_audit_finalized": args.require_complete,
        "all_selected_photos_available": len(result) == len(cohort),
        "dimensions": dict(
            Counter(f"{r['width']}x{r['height']}" for r in result)
        ),
        "cross_specimen_duplicate_groups": sum(
            len({r["specimen_id"] for r in g}) > 1 for g in duplicates
        ),
        "cross_split_duplicate_groups": sum(
            len({r["split"] for r in g}) > 1 for g in duplicates
        ),
        "all_duplicate_groups": len(duplicates),
        "duplicate_mice": len({r["specimen_id"] for r in exclude}),
        "ruler_template_matches": sum(
            int(r["ruler_200um_match"]) for r in result
        ),
        "archive_metadata_size_checked": args.check_archive,
    }
    if args.require_complete:
        summary["canonical_jfif_square_pixel_headers"] = square_pixel_headers
        byte_hashes = Counter(
            r["sha256"] for r in acquisition_rows if not r["error"]
        )
        summary["byte_duplicate_groups"] = sum(
            v > 1 for v in byte_hashes.values()
        )
        reasons = defaultdict(set)
        for src in read_csv(root / "excluded_source_mice.csv"):
            reasons[src["specimen_id"]].add(src["reason"])
        for src in acquisition_rows:
            if src["error"]:
                reasons[src["specimen_id"]].add(
                    "failed or missing selected native JPEG"
                )
        for src in result:
            if (int(src["width"]), int(src["height"])) != (3664, 2748):
                reasons[src["specimen_id"]].add(
                    "pair contains noncanonical native dimensions"
                )
        for src in exclude:
            reasons[src["specimen_id"]].add(src["reason"])
        mice = {r["specimen_id"]: r["split"] for r in cohort}
        blocked = [
            {
                "specimen_id": m,
                "split": s,
                "reason": " | ".join(sorted(reasons[m])),
            }
            for m, s in mice.items()
            if m in reasons
        ]
        include = [
            {"specimen_id": m, "split": s}
            for m, s in mice.items()
            if m not in reasons
        ]
        write_csv(
            root / "eligible_mice.csv", include, ["specimen_id", "split"]
        )
        write_csv(
            root / "excluded_media_mice.csv",
            blocked,
            ["specimen_id", "split", "reason"],
        )
        summary["eligible_mice_by_split"] = dict(
            Counter(r["split"] for r in include)
        )
        summary["excluded_mice"] = len(blocked)
    (root / "image_audit.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
