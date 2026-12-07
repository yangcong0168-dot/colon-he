"""Reproduce the Shan H&E inventory and Fig. 9b mouse-level references."""

import argparse
import csv
import hashlib
import http.client
import shutil
import tempfile
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from fetch_shan import ARCHIVE_BYTES, ARCHIVE_SHA, ARCHIVE_URL, digest


FIGURE_URL = (
    "https://journals.plos.org/plosone/article/figure/image?"
    "size=original&id=10.1371/journal.pone.0252429.g009"
)
FIGURE_SHA = "50e530f25f0c46d33411463893ae4b220e007e2bd1cd4c110ed2d20346e688b3"
# Transcription of the 35 printed column IDs in Fig. 9b (left to right).
MOUSE_ORDER = (
    "003 002 007 010 008 020 009 005 022 019 018 004 006 001 023 021 017 013 "
    "016 011 015 014 072 081 079 075 012 077 082 083 080 074 073 078 076"
).split()
# Locked in PROTOCOL.md from available image IDs alone before extracting target
# values.
SPLIT = {
    s: group
    for group, ids in {
        "train": "001 002 003 005 009 011 012 014 016 019 074 081",
        "val": "013 021 022 077",
        "test": "010 017 075 079 083",
    }.items()
    for s in ids.split()
}


def write_csv(path, rows):
    """Stage and atomically replace an inventory or reference table."""
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        with pending.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        pending.replace(path)


def get_file(url, destination, sha256):
    """Fetch a pinned source and verify its digest before publication."""
    if destination.exists():
        if digest(destination) != sha256:
            raise ValueError(f"Integrity check failed for {destination}")
        return
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        pending = Path(tmp) / destination.name
        with (
            urllib.request.urlopen(url, timeout=240) as source,
            pending.open("wb") as target,
        ):
            shutil.copyfileobj(source, target, 1 << 20)
        if digest(pending) != sha256:
            raise ValueError(
                f"Downloaded source failed SHA-256 integrity check: {url}"
            )
        pending.replace(destination)


def get_archive(root):
    """Resume individually verified byte ranges from the full OSF archive."""
    archive = root / "public_data.zip"
    if archive.is_file():
        return archive
    partial = root / ".public_data.zip.part"
    block = 64 << 20
    with partial.open("ab+") as output:
        start = output.tell()
        if start != ARCHIVE_BYTES and start % block:
            # A hard process kill may interrupt a committed range while
            # appending it.
            start -= start % block
            output.truncate(start)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            chunk = Path(tmp) / "range.bin"
            while start < ARCHIVE_BYTES:
                stop = min(start + block, ARCHIVE_BYTES) - 1
                url = ARCHIVE_URL + f"?direct&range={start}-{stop}"
                request = urllib.request.Request(
                    url, headers={"Range": f"bytes={start}-{stop}"}
                )
                for attempt in range(4):
                    try:
                        with (
                            urllib.request.urlopen(
                                request, timeout=120
                            ) as response,
                            chunk.open("wb") as target,
                        ):
                            if (
                                response.status != 206
                                or response.headers.get("Content-Range")
                                != f"bytes {start}-{stop}/{ARCHIVE_BYTES}"
                            ):
                                raise OSError(
                                    "OSF returned an unexpected byte range."
                                )
                            shutil.copyfileobj(response, target, 1 << 20)
                        if chunk.stat().st_size != stop - start + 1:
                            raise OSError("Incomplete OSF range.")
                        break
                    except (OSError, http.client.HTTPException):
                        if attempt == 3:
                            raise
                        time.sleep(2**attempt)
                with chunk.open("rb") as source:
                    shutil.copyfileobj(source, output, 1 << 20)
                output.flush()
                start = stop + 1
    if (
        partial.stat().st_size != ARCHIVE_BYTES
        or digest(partial) != ARCHIVE_SHA
    ):
        raise ValueError(f"Pinned OSF archive failed verification: {partial}")
    partial.replace(archive)
    return archive


def legend_palettes(rgb):
    # Three internal vertical strips avoid the white tick marks at either edge.
    """Sample reference colors from the source figure's color legends."""
    palettes = []
    for left, right in ((31, 50), (30, 39), (40, 52)):
        strip = np.mean(rgb[1247:1478, left:right], axis=1)
        palettes.append(
            np.stack(
                [
                    np.median(strip[max(0, i - 1) : i + 2], axis=0)
                    for i in range(len(strip))
                ]
            )
        )
    return palettes


def color_reading(rgb, cx, cy, palettes):
    # Tick centers at y = 1253/1307/1362/1416/1471 mark +2/+1/0/-1/-2.
    # Sample three non-overlapping regions and vary the legend strip.
    """Estimate a heatmap cell's z-score and its color-reading uncertainty."""
    estimates = []
    for dx, dy, radius in ((0, 0, 6), (-12, -14, 5), (12, 14, 5)):
        x, y = cx + dx, cy + dy
        color = rgb[
            y - radius : y + radius + 1, x - radius : x + radius + 1
        ].mean(axis=(0, 1))
        for palette in palettes:
            nearest = (
                int(np.argmin(np.linalg.norm(palette - color, axis=1))) + 1247
            )
            estimates.append((1362 - nearest) / 54.5)
    z = float(np.median(estimates))
    # Variation between region/strip choices and a two-pixel allowance on the
    # 54.5 px/z legend.
    # This is a digitization sensitivity interval. It does not quantify the
    # biological measurement error.
    return z, min(estimates) - 2 / 54.5, max(estimates) + 2 / 54.5


def prepare_labels(root):
    """Digitize mouse-level epithelial references from the pinned figure."""
    source = root / "shan_fig9_original.tif"
    get_file(FIGURE_URL, source, FIGURE_SHA)
    with Image.open(source) as image:
        if image.size != (2392, 2299):
            raise ValueError("Published figure dimensions changed.")
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    palettes = legend_palettes(rgb)
    rows = []
    for col, mouse in enumerate(MOUSE_ORDER):
        cx = round(136 + 1767 * (col + 0.5) / 35)
        z, lower, upper = color_reading(rgb, cx, 1774, palettes)
        strip = np.median(rgb[1367:1375, cx - 5 : cx + 6], axis=(0, 1))
        group = ("naive", "DSS_plus_SSZ", "DSS")[int(np.argmax(strip))]
        rows.append(
            {
                "mouse_id": "DSS-2018-28-" + mouse,
                "split": SPLIT.get(mouse, "no_linked_images"),
                "figure_column": col + 1,
                "group_figure9b": group,
                "epithelial_change_z": round(z, 3),
                "z_digitization_low": round(lower, 3),
                "z_digitization_high": round(upper, 3),
                "relative_band": "lower"
                if z < -0.5
                else ("higher" if z > 0.5 else "middle"),
                "band_boundary_sensitive": any(
                    lower <= cut <= upper for cut in (-0.5, 0.5)
                ),
                "source": "10.1371/journal.pone.0252429.g009",
                "score_unit": "published color-encoded mouse-level z",
            }
        )
    if len(set(MOUSE_ORDER)) != 35 or Counter(
        row["group_figure9b"] for row in rows
    ) != {"naive": 12, "DSS": 11, "DSS_plus_SSZ": 12}:
        raise ValueError(
            (
                "Printed IDs or treatment color strip differ from the "
                "published cohort."
            )
        )
    for split in ("train", "val", "test", "no_linked_images"):
        write_csv(
            root / f"figure9_labels_{split}.csv",
            [r for r in rows if r["split"] == split],
        )
    revision = hashlib.sha256()
    for split in ("train", "val", "test", "no_linked_images"):
        revision.update((root / f"figure9_labels_{split}.csv").read_bytes())
    return revision.hexdigest()


def prepare_images(root, archive=None):
    """Extract and fingerprint sections, excluding repeated image content."""
    archive = get_archive(root) if archive is None else archive
    if (
        archive.stat().st_size != ARCHIVE_BYTES
        or digest(archive) != ARCHIVE_SHA
    ):
        raise ValueError(
            "Expected checksum-verified OSF public_data.zip version 1."
        )
    all_rows = []
    seen = {}
    with zipfile.ZipFile(archive) as bundle:
        sources = [
            n
            for n in sorted(bundle.namelist())
            if n.endswith("/crop.png")
            and len(n.split("/")) == 4
            and n.startswith(
                ("public_data/trainData/", "public_data/testData/")
            )
        ]
        # Retain the manual-directory version when the exact pixels are
        # repeated elsewhere.
        sources.sort(key=lambda n: ("/trainData/" not in n, n))
        for item in sources:
            _, partition, sample, name = item.split("/")
            mouse = sample.split("_")[0]
            if not mouse.startswith("DSS-2018-28-") or mouse[-3:] not in SPLIT:
                raise ValueError(
                    f"Unexpected sample ID in pinned release: {sample}"
                )
            subdir = "manual" if partition == "trainData" else "cohort"
            folder = root / subdir / sample
            folder.mkdir(parents=True, exist_ok=True)
            out = folder / name
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                pending = Path(tmp) / "crop.png"
                with bundle.open(item) as source, pending.open("wb") as target:
                    shutil.copyfileobj(source, target, 1 << 20)
                sha = digest(pending)
                with Image.open(pending) as image:
                    rgb = image.convert("RGB")
                    width, height = rgb.size
                    pixels = hashlib.sha256(
                        f"{width}x{height}:".encode("ascii")
                    )
                    pixels.update(rgb.tobytes())
                signature = pixels.hexdigest()
                duplicate = seen.get(signature)
                if duplicate and duplicate["mouse_id"] != mouse:
                    raise ValueError(
                        (
                            "Identical pixels under distinct mouse IDs: "
                            f"{mouse}, {duplicate['mouse_id']}"
                        )
                    )
                row = {
                    "sample_id": sample,
                    "mouse_id": mouse,
                    "split": SPLIT[mouse[-3:]],
                    "image": out.relative_to(root).as_posix(),
                    "width_px": width,
                    "height_px": height,
                    "mpp_x": 0.5,
                    "mpp_y": 0.5,
                    "source_member": item,
                    "image_sha256": sha,
                    "decoded_rgb_sha256": signature,
                    "duplicate_of": duplicate["sample_id"]
                    if duplicate
                    else "",
                }
                if not duplicate:
                    pending.replace(out)
                    seen[signature] = row
                all_rows.append(row)
    if len(all_rows) != 119 or set(
        r["mouse_id"][-3:] for r in all_rows
    ) != set(SPLIT):
        raise ValueError(
            "Image/mouse inventory differs from the pinned archive."
        )
    write_csv(root / "cohort_all_source_members.csv", all_rows)
    write_csv(
        root / "cohort_manifest.csv",
        [r for r in all_rows if not r["duplicate_of"]],
    )
    return digest(root / "cohort_manifest.csv")


def main():
    """Prepare the requested Shan label and image inventories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--archive",
        type=Path,
        help="Optional existing official public_data.zip",
    )
    parser.add_argument(
        "--only", choices=("labels", "images", "both"), default="both"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.only in ("labels", "both"):
        print("Figure label revision SHA-256:", prepare_labels(args.out))
    if args.only in ("images", "both"):
        print(
            "Image inventory revision SHA-256:",
            prepare_images(args.out, args.archive),
        )


if __name__ == "__main__":
    main()
