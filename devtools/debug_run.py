"""Run the existing analysis with separate stage logs and diagnostics."""

import argparse
from contextlib import contextmanager, ExitStack, redirect_stdout
from datetime import datetime, timezone
from functools import wraps
import importlib
from importlib import metadata
import json
import math
from pathlib import Path
import platform
import sys
import time
import traceback
from unittest.mock import patch
import uuid

TARGETS = {
    "analysis": ("preflight",),
    "camera": ("load_camera_policy", "load_section"),
    "pipeline": (
        "load_section",
        "_mucosa_model",
        "predict_mucosa",
        "segment_crypts",
        "_transfer",
        "image_injury",
        "components",
        "preview",
    ),
    "crypt_residual": ("_published_unet", "load_residual_unet"),
    "impc": ("predict",),
    "release": ("_check_extent", "check_detection", "_copy_contents"),
}
PACKAGES = (
    "numpy",
    "opencv-python-headless",
    "Pillow",
    "scipy",
    "tensorflow",
    "keras",
    "flask",
    "tifffile",
    "openslide-python",
    "openslide-bin",
)


def write_json(path, data):
    """Create a diagnostic file once without replacing an existing file."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=True, allow_nan=False)
        stream.write("\n")


def pixel_size(value):
    """Reject non-finite scales before creating diagnostic JSON files."""
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Pixel size must be finite and >0.")
    return number


def environment():
    """Record installed versions without importing numerical frameworks."""
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
    }


class Trace:
    """Write flushed JSON lines so completed stages survive a failure."""

    def __init__(self, stream, run_id):
        """Attach one trace to a unique run and its open output stream."""
        self.stream = stream
        self.run_id = run_id

    def emit(self, event, stage, **fields):
        """Append a machine-readable event and a short stderr message."""
        record = {
            "run_id": self.run_id,
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "stage": stage,
            **fields,
        }
        self.stream.write(json.dumps(record, ensure_ascii=True) + "\n")
        self.stream.flush()
        elapsed = fields.get("seconds")
        detail = "" if elapsed is None else f" ({elapsed:.3f}s)"
        print(f"[{event}] {stage}{detail}", file=sys.stderr, flush=True)

    @contextmanager
    def stage(self, label):
        """Measure a call, retaining the complete traceback on failure."""
        self.emit("start", label)
        started = time.perf_counter()
        try:
            yield
        except BaseException as error:
            self.emit(
                "failed",
                label,
                seconds=round(time.perf_counter() - started, 6),
                error_type=type(error).__name__,
                message=str(error),
                traceback=traceback.format_exc(),
            )
            raise
        else:
            self.emit(
                "finished",
                label,
                seconds=round(time.perf_counter() - started, 6),
            )


def timed(function, trace, label):
    """Wrap a function while preserving its arguments, return and errors."""

    @wraps(function)
    def call(*args, **kwargs):
        """Record timing around the original inference function."""
        with trace.stage(label):
            return function(*args, **kwargs)

    return call


def load_project(repo):
    """Import the requested checkout after logging has been initialized."""
    if not (repo / "colon_he/release.py").is_file():
        raise ValueError("Place devtools inside the Colon H&E repository.")
    sys.path.insert(0, str(repo))
    modules = {
        name: importlib.import_module("colon_he." + name) for name in TARGETS
    }
    if not Path(modules["release"].__file__).resolve().is_relative_to(repo):
        raise RuntimeError("A different colon_he checkout was imported.")
    return modules


def instrument(stack, modules, trace):
    """Temporarily wrap selected functions without changing source files."""
    for module_name, names in TARGETS.items():
        module = modules[module_name]
        for name in names:
            original = getattr(module, name)
            stack.enter_context(
                patch.object(
                    module,
                    name,
                    timed(original, trace, module_name + "." + name),
                )
            )


def run(args):
    """Analyze once and retain diagnostics even if inference fails."""
    run_id = uuid.uuid4().hex
    repo = args.repo.expanduser().resolve()
    image = args.image.expanduser().resolve()
    output = args.out.expanduser().resolve()
    weights = args.weights.expanduser().resolve() if args.weights else None
    debug = (
        args.debug_dir.expanduser().resolve()
        if args.debug_dir
        else output.with_name(output.name + "_debug_" + run_id[:12])
    )
    if output.is_relative_to(debug) or debug.is_relative_to(output):
        print("Choose separate result and debug directories.", file=sys.stderr)
        return 2
    try:
        debug.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        print(f"Cannot create debug directory: {error}", file=sys.stderr)
        return 2
    print(f"Diagnostics: {debug}", file=sys.stderr)
    state = {
        "run_id": run_id,
        "image": str(image),
        "output": str(output),
        "repo": str(repo),
        "mpp": args.mpp,
        "assume_shan_scale": args.assume_shan_scale,
        "weights": str(weights) if weights else None,
        "status": "failed",
    }
    exit_code = 2
    summary = None
    try:
        with (debug / "events.jsonl").open("x", encoding="utf-8") as stream:
            trace = Trace(stream, run_id)
            with trace.stage("run"):
                with trace.stage("environment"):
                    write_json(debug / "environment.json", environment())
                with trace.stage("validate_paths"):
                    if not image.is_file():
                        raise FileNotFoundError(
                            f"Image does not exist: {image}"
                        )
                    if output.exists():
                        raise ValueError("Choose a new result directory.")
                with (
                    trace.stage("import_project"),
                    redirect_stdout(sys.stderr),
                ):
                    modules = load_project(repo)
                with ExitStack() as stack, redirect_stdout(sys.stderr):
                    instrument(stack, modules, trace)
                    summary = modules["release"].analyze(
                        image,
                        output,
                        mpp=args.mpp,
                        fallback_mpp=0.5 if args.assume_shan_scale else None,
                        weights=weights,
                    )
                state.update(
                    status="succeeded",
                    model_signature=summary.get("model_signature"),
                    measurement_status=summary.get("measurement_status"),
                    qc_flags=summary.get("qc_flags", []),
                )
                exit_code = 0
    except KeyboardInterrupt:
        state.update(status="interrupted", error_type="KeyboardInterrupt")
        exit_code = 130
    except Exception as error:
        exit_code = 2
        state.update(
            status="failed",
            error_type=type(error).__name__,
            message=str(error),
        )
        print(f"Analysis stopped: {error}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
    finally:
        try:
            write_json(debug / "run.json", state)
        except (OSError, ValueError) as error:
            print(f"Cannot save run.json: {error}", file=sys.stderr)
            exit_code = 2
    if exit_code == 0:
        print(
            json.dumps(summary, indent=2, ensure_ascii=True, allow_nan=False)
        )
    return exit_code


def main(argv=None):
    """Parse the familiar image options and optional diagnostic location."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mpp", type=pixel_size)
    parser.add_argument("--assume-shan-scale", action="store_true")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--debug-dir", type=Path)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[1]
    )
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
