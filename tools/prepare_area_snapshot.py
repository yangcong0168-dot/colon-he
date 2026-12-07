"""Recover the weights metadata of the already fitted, separate first-ring
comparator.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
PRE_FIT_SHA = (
    "1f3ae08071f5f55fa6e744faf9407602ce60083f7158d00eaac4430c78cb7c76"
)


def prepare(source, out):
    """Assemble the first-ring comparator from fitted weights and settings."""
    if source.resolve() == out.resolve():
        raise ValueError("Choose a separate snapshot directory.")
    out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((source / "gland_settings.json").read_text())
    if metadata.pop("deployed_backend", "shan") != "shan":
        raise ValueError(
            "This frozen comparator requires the Shan gland model."
        )
    # The original metadata was written on Windows without a trailing newline.
    initial = (
        json.dumps(metadata, indent=2).replace("\n", "\r\n").encode("utf-8")
    )
    if hashlib.sha256(initial).hexdigest() != PRE_FIT_SHA:
        raise ValueError(
            (
                "The current gland selection differs from the frozen "
                "benchmark selection."
            )
        )
    saved = out / "gland_settings.json"
    if saved.exists() and saved.read_bytes() != initial:
        raise ValueError(f"Choose an empty snapshot directory: {out}")
    if not saved.exists():
        saved.write_bytes(initial)
    for name in (
        "gland_unet.hdf5",
        "mucosa_context.npz",
        "mucosa_model.json",
        "analysis_freeze.json",
    ):
        src, dest = source / name, out / name
        if dest.exists():
            if os.path.samefile(src, dest):
                continue
            with src.open("rb") as a, dest.open("rb") as b:
                if (
                    hashlib.file_digest(a, "sha256").digest()
                    != hashlib.file_digest(b, "sha256").digest()
                ):
                    raise ValueError(
                        f"Unexpected model in existing snapshot: {dest}"
                    )
            continue
        try:
            os.link(src, dest)
        except OSError:
            shutil.copyfile(src, dest)
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument(
        "--out", type=Path, default=ROOT / ".cache" / "area_settings_snapshot"
    )
    args = parser.parse_args()
    prepare(args.weights, args.out)
