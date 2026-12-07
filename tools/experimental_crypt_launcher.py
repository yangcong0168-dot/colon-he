"""Windows file picker and noninteractive entry point for the independent research model."""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from uuid import uuid4

BACKEND = Path(__file__).with_name("experimental_crypt.py")
TITLE = "Experimental mouse crypt segmentation"


def pixel_size(text):
    try:
        value = float(text)
    except (TypeError, ValueError) as exc:
        raise ValueError("Enter the measured microscope pixel size in µm/px.") from exc
    if not math.isfinite(value) or not 0.02 <= value <= 8:
        raise ValueError("The pixel size must be between 0.02 and 8 µm/px.")
    return value


def new_output(image, parent):
    parent = (parent or image.parent / "Experimental_Crypt_Results").resolve()
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=parent):
        pass
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return parent / f"{image.stem[:70]}_{stamp}_{uuid4().hex[:8]}"


def start(image, out, mpp, log):
    if not image.is_file():
        raise FileNotFoundError(f"Input image not found: {image}")
    if not BACKEND.is_file():
        raise FileNotFoundError(f"Experimental analysis script not found: {BACKEND}")
    command = [sys.executable, str(BACKEND), str(image), "--out", str(out)]
    if mpp is not None:
        command.extend(("--mpp", str(mpp)))
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    return subprocess.Popen(
        command,
        cwd=BACKEND.parents[1],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def read_log(log):
    log.seek(0)
    return log.read().decode("utf8", errors="replace").strip()


def brief(log):
    lines = [v.strip() for v in log.splitlines() if v.strip()]
    return lines[-1] if lines else "The analysis program did not report a reason."


def result_files(out):
    result = out / "experimental_result.json"
    overlay = out / "overlay.png"
    if not result.is_file() or not overlay.is_file():
        raise ValueError("The analysis did not produce both the results JSON and the overlay.")
    return json.loads(result.read_text(encoding="utf-8")), overlay


def measurement_status(result):
    measure = result["measurement"]
    value = measure["research_fraction_after_qc"]
    if measure["status"] == "available" and value is not None:
        return f"Predicted crypts cover {100 * float(value):.1f}% of the predicted mucosa. Check the boundaries against the original H&E image."
    reasons = {
        "insufficient_tissue": "too little tissue is visible",
        "partial_field": "the field contains only part of the ring",
        "review_color": "staining or background color could not be reliably corrected",
        "missing_mucosa": "no measurable mucosa was detected",
        "review_mucosa_extent": "the mucosal boundary needs review",
        "review_no_detected_crypts": "no crypts were detected within the mucosa",
    }
    labels = [reasons.get(r, r) for r in measure.get("review_reasons", [])]
    reason = ", ".join(labels) or "the model flagged the measurement for review"
    return f"The experimental overlay is ready. Review the area fraction because {reason}."


def open_local(path):
    if os.name == "nt":
        os.startfile(str(path))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def noninteractive(args):
    if args.image is None:
        raise ValueError("Provide one transverse section image when using --non-interactive.")
    source = args.image.resolve()
    out = new_output(source, args.output_parent)
    with tempfile.TemporaryFile() as log:
        job = start(source, out, args.mpp, log)
        code = job.wait()
        diagnostic = read_log(log)
    if code:
        print(diagnostic, file=sys.stderr)
        if code == 3:
            print(
                "Use --mpp to enter the pixel size recorded by the camera or microscope.",
                file=sys.stderr,
            )
        return code
    data, overlay = result_files(out)
    print(measurement_status(data))
    print(f"Experimental overlay saved to {overlay}", flush=True)
    if not args.no_open:
        open_local(overlay)
    return 0


# Dialog parameters (including user paths and Unicode text) travel in the
# environment. The PowerShell program is fixed and never interpolates them.
WINDOWS_DIALOG = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
Add-Type -AssemblyName System.Windows.Forms
[System.Windows.Forms.Application]::EnableVisualStyles()
$title = $env:EXPERIMENTAL_CRYPT_TITLE
$message = $env:EXPERIMENTAL_CRYPT_MESSAGE
switch ($env:EXPERIMENTAL_CRYPT_DIALOG) {
    'file' {
        $box = New-Object System.Windows.Forms.OpenFileDialog
        $box.Title = $message
        $box.Filter = 'H&E|*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.svs;*.ndpi|All files|*.*'
        $box.Multiselect = $false
        if ($box.ShowDialog() -eq 'OK') { [Console]::Write($box.FileName) }
        $box.Dispose()
    }
    'folder' {
        $box = New-Object System.Windows.Forms.FolderBrowserDialog
        $box.Description = $message
        if ($box.ShowDialog() -eq 'OK') { [Console]::Write($box.SelectedPath) }
        $box.Dispose()
    }
    'scale' {
        Add-Type -AssemblyName Microsoft.VisualBasic
        [Console]::Write([Microsoft.VisualBasic.Interaction]::InputBox($message, $title, ''))
    }
    'error' {
        [void][System.Windows.Forms.MessageBox]::Show($message, $title, 'OK', 'Error')
    }
    'done' {
        [Console]::Write([System.Windows.Forms.MessageBox]::Show($message, $title, 'YesNo', 'Information'))
    }
    'probe' {
        $box = New-Object System.Windows.Forms.OpenFileDialog
        [Console]::Write($box.GetType().Name)
        $box.Dispose()
    }
}
"""


def native_dialog(kind, message):
    shell = (
        Path(os.environ.get("SystemRoot", "C:/Windows"))
        / "System32/WindowsPowerShell/v1.0/powershell.exe"
    )
    env = dict(
        os.environ,
        EXPERIMENTAL_CRYPT_TITLE=TITLE,
        EXPERIMENTAL_CRYPT_DIALOG=kind,
        EXPERIMENTAL_CRYPT_MESSAGE=message,
    )
    answer = subprocess.run(
        [
            str(shell),
            "-NoProfile",
            "-NonInteractive",
            "-STA",
            "-Command",
            WINDOWS_DIALOG,
        ],
        env=env,
        check=False,
        capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if answer.returncode:
        raise OSError(brief(answer.stderr.decode("utf8", errors="replace")))
    return answer.stdout.decode("utf-8-sig", errors="strict").strip()


def window(args):
    if os.name != "nt":
        raise ValueError(
            "The graphical launcher uses Windows dialogs. On other platforms, run with --non-interactive."
        )
    if args.image is None:
        selected = native_dialog("file", "Select one transverse mouse colon H&E image")
        if not selected:
            return 0
        source = Path(selected).resolve()
    else:
        source = args.image.resolve()
    try:
        out = new_output(source, args.output_parent)
    except OSError:
        selected = native_dialog("folder", "The original directory is read-only. Choose a folder for the experimental results.")
        if not selected:
            return 0
        out = new_output(source, Path(selected))
    measured = args.mpp
    while True:
        print(f"Analyzing {source.name}. Keep this window open.", flush=True)
        with tempfile.TemporaryFile() as log:
            proc = start(source, out, measured, log)
            code = proc.wait()
            diagnostic = read_log(log)
        if code != 3 or measured is not None:
            break
        while True:
            answer = native_dialog(
                "scale",
                "Enter the pixel size recorded by the scanner, camera or microscope (µm/px). This image has no reliable microscope calibration.\n\nPrint DPI cannot establish tissue scale. Enter one value for square pixels. If the axes differ, export an OME-TIFF with calibration for both axes.",
            )
            if not answer:
                print("Analysis canceled because no pixel size was supplied.")
                return 0
            try:
                measured = pixel_size(answer)
                break
            except ValueError as exc:
                native_dialog("error", str(exc))
    if code:
        reason = brief(diagnostic)
        print(reason, file=sys.stderr)
        native_dialog("error", "Measurement could not be completed for this image.\n\n" + reason)
        return code
    data, overlay = result_files(out)
    message = measurement_status(data)
    print(message, flush=True)
    if not args.no_open:
        try:
            open_local(overlay)
        except OSError as exc:
            message += f"\nThe default image viewer could not be opened. {exc}"
    if (
        native_dialog(
            "done", f"{message}\n\nResults saved to\n{out}\n\nOpen the results folder?"
        )
        == "Yes"
    ):
        open_local(out)
    return 0


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image", type=Path, nargs="?")
    cli.add_argument(
        "--mpp", type=pixel_size, help="Confirmed microscope scale in µm/px."
    )
    cli.add_argument(
        "--output-parent", type=Path, help="Parent for a uniquely named results folder."
    )
    cli.add_argument(
        "--non-interactive",
        action="store_true",
        help="Run without Windows dialogs. A missing physical calibration returns exit code 3.",
    )
    cli.add_argument(
        "--no-open",
        action="store_true",
        help="Save results without opening the overlay viewer.",
    )
    options = cli.parse_args()
    try:
        sys.exit(
            noninteractive(options) if options.non_interactive else window(options)
        )
    except (OSError, ValueError, ImportError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(2)
