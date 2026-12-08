"""Verify the current distribution, including all runtime models, without
downloading raw cohorts.
"""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "weights/runtime_manifest.json"
EXTERNAL = {
    "weights/gland_unet.hdf5",
    "weights/mobilenet_v3_small_imagenet.h5",
}
DEPLOYED_FILES = {
    "weights/mucosa_model.json",
    "weights/mucosa_context.npz",
    "weights/gland_settings.json",
    "weights/injury.json",
    "weights/impc_injury.json",
    "weights/camera_policy.json",
    "weights/analysis_freeze.json",
    "weights/impc_freeze.json",
    "weights/quality_freeze.json",
    "weights/camera_freeze.json",
    "weights/structural_release.json",
    "weights/reviewed_study_sources.json",
    "requirements.txt",
    "DETECTION_LIMIT.md",
    "Start_Colon_HE.py",
    "Start_Experimental_Crypt.py",
    "tools/experimental_crypt.py",
    "tools/experimental_crypt_launcher.py",
    "tools/fetch_weights.py",
    "tools/study_sources.py",
    "reports/study_sources/shan_pipeline.py",
    "weights/crypt_challenger.json",
    "weights/crypt_challenger.npz",
    "weights/crypt_residual.json",
    "weights/crypt_residual.npz",
    *EXTERNAL,
}
TEXT = {".py", ".md", ".txt"}


def digest(path):
    """Hash runtime assets using canonical line endings for source text."""
    if path.suffix in TEXT:
        return hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def runtime_files():
    """List the package sources and model files required for inference."""
    sources = {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "colon_he").rglob("*")
        if path.is_file()
        and path.suffix in TEXT
        and "__pycache__" not in path.parts
    }
    return sorted(sources | DEPLOYED_FILES)


def record():
    """Record checksums for a new release with verified external models."""
    if MANIFEST.exists():
        raise ValueError(
            "A runtime manifest already exists. Review changes in an "
            "isolated release before recording another."
        )
    manifest = dict(
        scope=(
            "Distribution identity after training and publication quality "
            "review; study freezes retain their recorded earlier dates."
        ),
        hash_convention=(
            "SHA-256; listed source, markup and documentation have normalized "
            "LF line endings. Model JSON and numeric files use raw bytes."
        ),
        download_separately=sorted(EXTERNAL),
        files={name: digest(ROOT / name) for name in runtime_files()},
    )
    with MANIFEST.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)


def verify(require_downloaded):
    """Verify runtime assets and optionally require both downloaded models."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if sorted(manifest["files"]) != runtime_files():
        raise ValueError("Runtime file list differs from the archive.")
    missing = []
    for name, expected in manifest["files"].items():
        path = ROOT / name
        if name in EXTERNAL and not require_downloaded and not path.exists():
            missing.append(name)
            continue
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"File missing or checksum differs: {name}")
    print(f"Verified {len(manifest['files']) - len(missing)} runtime files.")
    if missing:
        print(
            "Download the two external models with python "
            "tools/fetch_weights.py --include-transfer."
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--record",
        action="store_true",
        help="Create a manifest in a new distribution.",
    )
    p.add_argument(
        "--require-downloaded",
        action="store_true",
        help="Require both externally sourced models.",
    )
    a = p.parse_args()
    if a.record:
        record()
    verify(a.require_downloaded)
