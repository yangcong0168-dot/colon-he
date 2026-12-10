"""Diagnose a Colon H&E checkout without importing its inference models."""

import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile

EXTERNAL = {
    "weights/gland_unet.hdf5",
    "weights/mobilenet_v3_small_imagenet.h5",
}
DEPLOYED = (
    EXTERNAL
    | {
        "weights/" + name
        for name in (
            "mucosa_model.json",
            "mucosa_context.npz",
            "gland_settings.json",
            "injury.json",
            "impc_injury.json",
            "camera_policy.json",
            "analysis_freeze.json",
            "impc_freeze.json",
            "quality_freeze.json",
            "camera_freeze.json",
            "structural_release.json",
            "reviewed_study_sources.json",
            "crypt_challenger.json",
            "crypt_challenger.npz",
            "crypt_residual.json",
            "crypt_residual.npz",
        )
    }
    | {
        "requirements.txt",
        "DETECTION_LIMIT.md",
        "Start_Colon_HE.py",
        "Start_Experimental_Crypt.py",
        "tools/experimental_crypt.py",
        "tools/experimental_crypt_launcher.py",
        "tools/fetch_weights.py",
        "tools/study_sources.py",
        "reports/study_sources/shan_pipeline.py",
    }
)
CONVENTION = (
    "SHA-256; listed source, markup and documentation have normalized "
    "LF line endings. Model JSON and numeric files use raw bytes."
)


def item(name, status, message):
    """Build one machine-readable diagnostic result."""
    return {"check": name, "status": status, "message": message}


def check_python():
    """Require the documented Python baseline without loading dependencies."""
    status = "PASS" if sys.version_info >= (3, 12) else "FAIL"
    return item("python", status, f"{sys.version.split()[0]}; need >=3.12")


def check_dependencies(repo):
    """Compare installed distribution versions with every inference pin."""
    try:
        lines = (repo / "requirements.txt").read_text().splitlines()
    except (OSError, UnicodeError) as err:
        return [item("dependencies", "FAIL", str(err))]
    results = []
    for line in lines:
        pin = line.partition("#")[0].strip()
        if not pin:
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^\s;]+)", pin)
        if not match:
            results.append(item("dependencies", "FAIL", f"Unknown pin: {pin}"))
            continue
        name, wanted = match.groups()
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            results.append(item(name, "FAIL", f"Missing; need {wanted}"))
            continue
        status = "PASS" if installed == wanted else "FAIL"
        results.append(item(name, status, f"{installed}; pinned {wanted}"))
    return results or [item("dependencies", "FAIL", "No dependency pins")]


def check_openslide():
    """Load OpenSlide's native library in a bounded, isolated interpreter."""
    command = [
        sys.executable,
        "-I",
        "-c",
        "import openslide; print(openslide.__library_version__)",
    ]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, UnicodeError, subprocess.TimeoutExpired) as err:
        return item("openslide_native", "FAIL", str(err))
    if result.returncode:
        detail = result.stderr.strip() or f"Exit {result.returncode}"
        return item("openslide_native", "FAIL", detail[-500:])
    if not result.stdout.strip():
        return item("openslide_native", "FAIL", "No native library version")
    return item("openslide_native", "PASS", result.stdout.strip()[:100])


def safe_path(repo, name):
    """Reject traversal, Windows paths and symlinks escaping the checkout."""
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError(f"Invalid manifest path: {name!r}")
    parts = PurePosixPath(name)
    if (
        not parts.parts
        or parts.is_absolute()
        or str(parts) != name
        or any(part in {".", ".."} for part in parts.parts)
    ):
        raise ValueError(f"Invalid manifest path: {name!r}")
    path = repo / name
    if not path.resolve().is_relative_to(repo.resolve()):
        raise ValueError(f"Path escapes repository: {name}")
    return path


def check_manifest(repo, skip_external=False):
    """Check the runtime file list and hashes with the release convention."""
    try:
        manifest = json.loads(
            (repo / "weights/runtime_manifest.json").read_text()
        )
        files = manifest["files"]
        if not isinstance(files, dict) or not files:
            raise ValueError("Manifest files must be a nonempty object")
        if manifest.get("hash_convention") != CONVENTION:
            raise ValueError("Unknown checksum convention")
        paths = {name: safe_path(repo, name) for name in files}
        expected = DEPLOYED | {
            path.relative_to(repo).as_posix()
            for path in (repo / "colon_he").rglob("*")
            if path.is_file()
            and path.suffix in {".py", ".md", ".txt"}
            and "__pycache__" not in path.parts
        }
        if set(files) != expected:
            missing = sorted(expected - files.keys())
            extra = sorted(files.keys() - expected)
            raise ValueError(
                f"File list differs; missing={missing}; extra={extra}"
            )
        results = []
        for name, path in paths.items():
            wanted = files[name]
            if not isinstance(wanted, str) or not re.fullmatch(
                r"[0-9a-f]{64}", wanted
            ):
                raise ValueError(f"Invalid SHA-256: {name}")
            if name in EXTERNAL and skip_external:
                results.append(item(name, "WARN", "External model skipped"))
                continue
            if path.suffix in {".py", ".md", ".txt"}:
                content = path.read_bytes().replace(b"\r\n", b"\n")
                actual = hashlib.sha256(content).hexdigest()
            else:
                with path.open("rb") as source:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: source.read(1048576), b""):
                        digest.update(chunk)
                    actual = digest.hexdigest()
            status = "PASS" if actual == wanted else "FAIL"
            results.append(item(name, status, "SHA-256 " + actual))
        return results
    except (OSError, ValueError, KeyError, TypeError, UnicodeError) as err:
        return [item("runtime_manifest", "FAIL", str(err))]


def check_output(directory):
    """Create and remove a unique test file without touching saved cases."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".doctor-", dir=directory
        ) as tmp:
            probe = Path(tmp) / "probe"
            probe.write_bytes(b"colon-he-doctor")
            if probe.read_bytes() != b"colon-he-doctor":
                raise OSError("Output verification read differs")
    except OSError as err:
        return item("output_directory", "FAIL", str(err))
    return item("output_directory", "PASS", str(directory))


def run(repo, output_dir, skip_external=False):
    """Collect independent checks, keeping missing packages diagnosable."""
    checks = [check_python(), *check_dependencies(repo), check_openslide()]
    checks.extend(check_manifest(repo, skip_external))
    checks.append(check_output(output_dir))
    return {"ok": all(c["status"] != "FAIL" for c in checks), "checks": checks}


def main(argv=None):
    """Print diagnostics to stdout and return nonzero on failed checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).parent.parent
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--skip-external", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    repo = args.repo.expanduser().resolve()
    output = args.output_dir or repo / "outputs"
    report = run(repo, output.expanduser().resolve(), args.skip_external)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=True))
    else:
        for check in report["checks"]:
            print(f"[{check['status']}] {check['check']}: {check['message']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
