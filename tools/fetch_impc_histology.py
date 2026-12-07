"""Lock IMPC mice, acquire S-BIAD3147 image pairs, and link source scores."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image

BIOSTUDIES = (
    "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/147/S-BIAD3147/Files/"
)
SOLR = "https://www.ebi.ac.uk/mi/impc/solr/"
MOUSE_FILE = re.compile(r"m0*(\d+)-([12])\.jpe?g", re.IGNORECASE)
IMAGES_FL = (
    "observation_id,specimen_id,"
    "external_sample_id,experiment_id,experiment_source_id,"
    "download_file_path,jpeg_url,sex,phenotyping_center,gene_symbol,zygosity,"
    "biological_sample_group,litter_id,"
    "colony_id,date_of_experiment,pipeline_name"
)
SCORES_FL = (
    "specimen_id,external_sample_id,"
    "experiment_id,parameter_name,parameter_stable_id,"
    "data_point,category,text_value,"
    "observation_type,observation_id,date_of_experiment,metadata"
)
COMPONENTS = ("epithelium", "lamina_propria", "area", "severe_markers")


def digest(text):
    """Hash a UTF-8 identifier with SHA-256."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_mouse(specimen_id):
    """Assign all sections from one mouse to the same stable study split."""
    residue = int(digest("colon-he-impc-v1:" + specimen_id)[:8], 16) % 10
    return "test" if residue < 2 else "val" if residue < 4 else "train"


def read_csv(path):
    """Read the locked cohort or acquisition records as dictionaries."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    """Publish CSV rows atomically, preserving the requested field order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def upstream(root, name):
    """Read cached IMPC records or retrieve the matching source collection."""
    metadata_root = root / "sealed" if name == "experiment" else root
    file = metadata_root / "upstream" / (name + ".json")
    if not file.is_file():
        q = 'procedure_name:"DSS Histology"'
        core = name
        fields = IMAGES_FL
        if name == "experiment":
            q += ' AND NOT parameter_name:"Images"'
            fields = SCORES_FL
        elif name == "image_increments":
            q += ' AND parameter_name:"Images"'
            core = "experiment"
            fields = (
                "specimen_id,observation_id,external_sample_"
                "id,experiment_id,increment_value,download_file_path"
            )
        params = {
            "q": q,
            "fl": fields,
            "sort": "observation_id asc",
            "rows": 50000,
            "wt": "json",
        }
        file.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(
            SOLR + core + "/select?" + urlencode(params), timeout=180
        ) as stream:
            data = stream.read()
        json.loads(data)
        file.write_bytes(data)
    response = json.loads(file.read_bytes())["response"]
    if response["numFound"] != len(response["docs"]):
        raise ValueError(f"Incomplete export for {name}")
    return response["docs"]


def lock(root, limit):
    """Verify numbered image pairs and lock their mouse-level study roles."""
    by_mouse = defaultdict(list)
    for item in upstream(root, "impc_images"):
        name = item["download_file_path"].rsplit("/", 1)[-1]
        match = MOUSE_FILE.fullmatch(name)
        if match and int(match[1]) == int(item["external_sample_id"]):
            by_mouse[item["specimen_id"]].append((int(match[2]), name, item))
    eligible = [
        m
        for m, v in by_mouse.items()
        if sorted(x[0] for x in v) == [1, 2]
        and len(
            {(x[2]["external_sample_id"], x[2]["experiment_id"]) for x in v}
        )
        == 1
    ]
    mice = sorted(
        eligible, key=lambda m: digest("colon-he-impc-sample-v1:" + m)
    )[:limit]
    increments = {
        r["observation_id"]: r for r in upstream(root, "image_increments")
    }
    rows = []
    for rank, mouse in enumerate(mice, start=1):
        part = split_mouse(mouse)
        for section, name, item in sorted(by_mouse[mouse]):
            observation = item["observation_id"]
            source_series = increments[observation]
            if not (
                int(source_series["increment_value"]) == section
                and source_series["specimen_id"] == mouse
                and source_series["external_sample_id"]
                == item["external_sample_id"]
                and source_series["experiment_id"] == item["experiment_id"]
                and source_series["download_file_path"]
                == item["download_file_path"]
            ):
                raise ValueError(
                    (
                        "Source photo series metadata disagrees for "
                        f"{observation}."
                    )
                )
            group = item["biological_sample_group"]
            archive = (
                f"WTSI/DSS_001/DSS_DSS_001/DSS_DSS_018_001/{group}/"
                f"{observation}.jpg"
            )
            rows.append(
                {
                    "selection_rank": rank,
                    "split": part,
                    "specimen_id": mouse,
                    "external_sample_id": item["external_sample_id"],
                    "experiment_id": item["experiment_id"],
                    "section": section,
                    "image": f"images/{part}/{mouse}_s{section}.jpg",
                    "observation_id": observation,
                    "source_filename": name,
                    "source_url": BIOSTUDIES + archive,
                    "sex": item.get("sex", ""),
                    "sample_group": group,
                    "gene_symbol": item.get("gene_symbol", ""),
                    "colony_id": item.get("colony_id", ""),
                    "litter_id": item.get("litter_id", ""),
                    "experiment_date": item.get("date_of_experiment", ""),
                }
            )
    dest = root / "cohort_lock.csv"
    if dest.exists():
        if read_csv(dest) != [
            {k: str(v) for k, v in row.items()} for row in rows
        ]:
            raise ValueError(
                "Existing cohort lock differs from requested membership"
            )
    else:
        write_csv(dest, rows)
    print(
        (
            f"{len(eligible)} eligible filename-verified pairs, locked "
            f"{len(mice)} mice;"
        ),
        dict(Counter(split_mouse(m) for m in mice)),
        flush=True,
    )


def acquire(root, row):
    """Verify or download one native photo, recording size and SHA-256."""
    path = root / row["image"]
    path.parent.mkdir(parents=True, exist_ok=True)
    last_error = ""
    for attempt in range(3):
        try:
            if path.is_file():
                data = path.read_bytes()
            else:
                req = Request(
                    row["source_url"],
                    headers={"User-Agent": "IMPC-academic-image-analysis/1.0"},
                )
                with urlopen(req, timeout=45) as stream:
                    data = stream.read()
            with Image.open(io.BytesIO(data)) as im:
                width, height = im.size
                if (
                    im.format != "JPEG"
                    or im.mode != "RGB"
                    or min(width, height) < 128
                ):
                    raise ValueError("Expected native RGB microscopy JPEG")
                im.load()
            if not path.is_file():
                tmp = path.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(path)
            return dict(
                **row,
                width=width,
                height=height,
                sha256=hashlib.sha256(data).hexdigest(),
                error="",
            )
        except (HTTPException, OSError, ValueError) as exc:
            last_error = str(exc)
            if isinstance(exc, HTTPError) and exc.code == 404:
                break
            time.sleep(1 + 2**attempt)
    return dict(**row, width="", height="", sha256="", error=last_error)


def fetch(root, workers, parts, retry_failed):
    """Download the selected cohort and record acquisition success by photo."""
    rows = [
        r for r in read_csv(root / "cohort_lock.csv") if r["split"] in parts
    ]
    results = []
    if retry_failed:
        previous = [
            r for part in parts for r in read_csv(root / f"files_{part}.csv")
        ]
        lock_paths = {r["observation_id"]: r["image"] for r in rows}
        results = [
            r
            for r in previous
            if not r["error"]
            and lock_paths.get(r["observation_id"]) == r["image"]
            and (root / r["image"]).is_file()
        ]
        done = {r["observation_id"] for r in results}
        rows = [r for r in rows if r["observation_id"] not in done]
    total = len(results) + len(rows)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(acquire, root, row) for row in rows]
        for task in as_completed(tasks):
            results.append(task.result())
            if len(results) % 50 == 0 or len(results) == total:
                for part in parts:
                    selected = sorted(
                        (r for r in results if r["split"] == part),
                        key=lambda r: (
                            int(r["selection_rank"]),
                            int(r["section"]),
                        ),
                    )
                    if selected:
                        write_csv(root / f"files_{part}.csv", selected)
                print(
                    "Images processed",
                    len(results),
                    "of",
                    total,
                    "verified",
                    sum(not r["error"] for r in results),
                    flush=True,
                )


def labels(root):
    """Join epithelial subscores to eligible pairs and seal test outcomes."""
    source = defaultdict(dict)
    duplicates = set()
    for obs in upstream(root, "experiment"):
        stable = obs["parameter_stable_id"]
        number = int(stable.split("_")[2])
        if not 1 <= number <= 11:
            continue
        key = (
            obs["specimen_id"],
            obs["external_sample_id"],
            obs["experiment_id"],
        )
        if number in source[key]:
            duplicates.add(key)
        source[key][number] = obs
    clean = defaultdict(list)
    exclusions = {}
    for row in read_csv(root / "cohort_lock.csv"):
        key = (
            row["specimen_id"],
            row["external_sample_id"],
            row["experiment_id"],
        )
        rel = source[key]
        if key in duplicates or any(
            i not in rel or rel[i].get("data_point") is None
            for i in range(1, 12)
        ):
            exclusions[key] = {
                "specimen_id": row["specimen_id"],
                "split": row["split"],
                "reason": "duplicate or incomplete source score records",
            }
            continue
        values = {i: float(rel[i]["data_point"]) for i in range(1, 12)}
        s = int(row["section"])
        within = all(0 <= values[i] <= 3 for i in range(1, 9))
        if not (
            within
            and all(0 <= values[i] <= 12 for i in (9, 10, 11))
            and all(math.isfinite(v) for v in values.values())
        ):
            exclusions[key] = {
                "specimen_id": row["specimen_id"],
                "split": row["split"],
                "reason": "source scores outside rubric or nonfinite",
            }
            continue
        sums = all(
            abs(
                sum(values[1 + offset + i] for i in range(4))
                - values[9 + offset // 4]
            )
            <= 0.011
            for offset in [0, 4]
        )
        mean = abs((values[9] + values[10]) / 2 - values[11]) <= 0.051
        lab = dict(
            section_score=values[8 + s],
            mouse_average=values[11],
            **{
                name: values[i + 1 + (s - 1) * 4]
                for i, name in enumerate(COMPONENTS)
            },
            section1_epithelium=values[1],
            section2_epithelium=values[5],
            section1_total=values[9],
            section2_total=values[10],
            source_components_all_in_0_3=within,
            source_both_sums_agree=sums,
            source_mouse_mean_agrees=mean,
            score_observation_id=rel[8 + s]["observation_id"],
        )
        clean[row["split"]].append({**row, **lab})
    for part, rows in clean.items():
        dest = (
            root / "sealed" / "test_labels.csv"
            if part == "test"
            else root / f"{part}_labels.csv"
        )
        write_csv(dest, rows)
    write_csv(
        root / "excluded_source_mice.csv",
        list(exclusions.values()),
        ["specimen_id", "split", "reason"],
    )
    print(
        "Development labelled mice",
        {p: len(clean[p]) // 2 for p in ("train", "val")},
        flush=True,
    )


def main():
    """Run cohort selection, acquisition, or score linkage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("lock", "fetch", "labels"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=750)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "val", "test"),
        default=("train", "val", "test"),
    )
    args = parser.parse_args()
    if args.limit <= 0 or args.workers <= 0:
        parser.error("--limit and --workers must be positive")
    if args.command == "lock":
        lock(args.root, args.limit)
    elif args.command == "fetch":
        fetch(args.root, args.workers, args.splits, args.retry_failed)
    else:
        labels(args.root)


if __name__ == "__main__":
    main()
