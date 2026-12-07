"""Local single-image uploader. Start with python -m colon_he.web."""

import argparse
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import uuid
import webbrowser
import zipfile
from pathlib import Path

import cv2
from flask import Flask, Response, abort, redirect, request, send_file, url_for
from PIL import UnidentifiedImageError
from PIL.Image import DecompressionBombError

from .detail_view import LAYER_FILES, write_detail_layers
from .glands import ROOT
from .image_input import FORMATS
from .release import analyze, translate_endpoint_labels
from .web_pages import OPACITY_LEVELS, ZOOM_LEVELS, result_page, upload_page
from .web_styles import STYLESHEET

RESULT_FILES = (
    "overlay.png",
    "summary.json",
    "crypt_components.csv",
    "crypt_mask.png",
    "mucosa_mask.png",
)
EXPERIMENTAL_FILES = {
    "overlay.png",
    "experimental_mask.png",
    "experimental_result.json",
}


def _run_experimental(source, destination, mpp, display_name):
    """Run the optional model in a separate process using its CLI rules."""
    command = [
        sys.executable,
        str(ROOT / "tools" / "experimental_crypt.py"),
        str(source),
        "--out",
        str(destination),
        f"--display-name={display_name}",
    ]
    if mpp is not None:
        command.extend(["--mpp", str(mpp)])
    result = subprocess.run(
        command,
        capture_output=True,
        timeout=600,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode == 3:
        return "needs_calibration"
    if result.returncode:
        raise RuntimeError(
            f"Experimental segmentation exited with code {result.returncode}."
        )
    return "complete"


BANDS = {"lower": "Lower", "intermediate": "Intermediate", "higher": "Higher"}
FLAGS = {
    "review_no_detected_crypts": (
        "No crypts were detected in the predicted mucosa. Inspect the "
        "magnified image for missed crypts before interpreting the "
        "area."
    ),
    "review_mucosa_extent": (
        "The mucosa mask covers a large area of visible glass. Download "
        "the raw masks and check the mucosal boundary before "
        "interpreting the crypt area fraction."
    ),
    "partial_field_below_800um": (
        "At the current scale, the shorter side is under 800 µm. The "
        "crypt measurement covers this field only. Whole-ring grading "
        "requires a larger field."
    ),
    "raw_shan_grade_color_sensitive": (
        "The Shan relative score uses original image colors and is "
        "sensitive to a strong color cast. For these images, refer to "
        "the IMPC epithelial estimate, trained with glass-background "
        "correction."
    ),
    "camera_illumination_corrected": (
        "The glass background showed a color cast. The software "
        "white-balanced the image before measuring crypts. The overlay "
        "uses the original image colors."
    ),
    "strong_color_cast_review": (
        "This image has a strong color cast that could not be corrected "
        "automatically. Check the glass background and overlay before "
        "interpreting the area."
    ),
    "assumed_scale": (
        "This preview uses the selected assumption of 0.5 µm/px. Areas "
        "and model estimates depend on that scale."
    ),
    "coarse_source_resolution": (
        "The source resolution is lower than the training resolution. "
        "Check the overlay for crypt detail lost at acquisition."
    ),
    "no_detected_mucosa": (
        "The model detected no mucosa, so the crypt area fraction is "
        "unavailable. A separate model estimates the injury grade from "
        "the image."
    ),
    "no_detected_crypts": (
        "No crypts were detected in the predicted mucosa. Use the "
        "overlay to check for missed crypts or tissue loss."
    ),
    "mucosa_on_image_edge": (
        "The mucosa reaches the image edge. Check that the full ring is "
        "visible."
    ),
    "insufficient_tissue_for_grade": (
        "Too little tissue is visible to estimate an epithelial injury grade."
    ),
}


def create_app(output_dir=None, analyzer=analyze):
    """Build the local upload app and expose completed analyses by case ID."""
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024
    output = Path(
        output_dir or os.environ.get("COLON_HE_OUTPUT", ROOT / "outputs")
    ).resolve()
    gate = threading.Lock()
    eval_file = ROOT / "reports/impc_test.json"
    evidence = (
        json.loads(eval_file.read_text(encoding="utf-8"))["selected"]
        if eval_file.exists()
        else None
    )

    @app.get("/")
    def home():
        """Show the single-section analysis form."""
        return upload_page()

    @app.get("/static/app.css")
    def stylesheet():
        """Serve styling generated from the Python presentation module."""
        return Response(STYLESHEET, mimetype="text/css")

    @app.errorhandler(413)
    def too_large(_):
        """Explain the upload limit before processing any image data."""
        return upload_page(
            "The file exceeds 500 MB. Export one calibrated transverse "
            "colon ring."
        ), 413

    @app.post("/analyze")
    def upload():
        """Run the requested analyses and redirect to the saved case."""
        image = request.files.get("image")
        if image is None or not image.filename:
            return upload_page("Select a color H&E image."), 400
        # Browsers can submit a Windows-style path. Keep the basename.
        basename = image.filename.replace(chr(92), "/").rsplit("/", 1)[-1]
        ext = Path(basename).suffix.lower()
        if ext not in FORMATS:
            return upload_page(
                "Select a PNG, JPEG, TIFF, SVS or NDPI file."
            ), 400
        if not gate.acquire(blocking=False):
            return upload_page(
                "Another section is being analyzed. Submit this image when "
                "that analysis is complete."
            ), 409
        try:
            calibration = request.form.get("mpp", "").strip()
            mpp = float(calibration) if calibration else None
            fallback = 0.5 if request.form.get("shan") == "on" else None
            key = uuid.uuid4().hex
            output.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=output) as temporary:
                # Store bytes only under a generated, platform-safe path.
                source = Path(temporary) / ("section" + ext)
                image.save(source)
                summary = analyzer(
                    source,
                    output / key,
                    mpp=mpp,
                    fallback_mpp=fallback,
                    display_name=basename,
                )
                if (
                    isinstance(summary, dict)
                    and {
                        "mask_size_px",
                        "mask_mpp_x",
                        "mask_mpp_y",
                        "input_sha256",
                    }
                    <= summary.keys()
                ):
                    # Optional previews cannot invalidate finished results.
                    try:
                        write_detail_layers(
                            source,
                            output / key,
                            summary,
                            mpp=mpp,
                            fallback_mpp=fallback,
                        )
                    except (OSError, ValueError, RuntimeError, cv2.error):
                        app.logger.exception(
                            "Could not prepare optional detail layers"
                        )
                if request.form.get("experimental") == "on":
                    try:
                        research_status = _run_experimental(
                            source,
                            output / key / "experimental",
                            mpp,
                            basename,
                        )
                    except Exception:
                        app.logger.exception(
                            "Optional experimental segmentation failed"
                        )
                        research_status = "failed"
                    if research_status != "complete":
                        try:
                            (
                                output / key / "experimental_status.txt"
                            ).write_text(research_status, encoding="ascii")
                        except OSError:
                            app.logger.exception(
                                "Could not save optional experiment status"
                            )
                            return redirect(
                                url_for(
                                    "result",
                                    key=key,
                                    experimental=research_status,
                                ),
                                code=303,
                            )
            return redirect(url_for("result", key=key), code=303)
        except (
            ValueError,
            UnidentifiedImageError,
            DecompressionBombError,
        ) as err:
            return upload_page(str(err)), 422
        except (OSError, RuntimeError) as err:
            return upload_page(str(err)), 422
        finally:
            gate.release()

    def directory(key):
        """Find a completed case or return HTTP 404 for an invalid ID."""
        if (
            not re.fullmatch(r"[0-9a-f]{32}", key)
            or not (output / key / "summary.json").is_file()
        ):
            abort(404)
        return output / key

    @app.get("/results/<key>")
    def result(key):
        """Show a case with independent grading and optional detail layers."""
        location = directory(key)
        zoom = request.args.get("zoom", default=100, type=int)
        opacity = request.args.get("opacity", default=50, type=int)
        for name, value, allowed in (
            ("zoom", zoom, ZOOM_LEVELS),
            ("opacity", opacity, OPACITY_LEVELS),
        ):
            if value not in allowed or (
                name in request.args and request.args[name] != str(value)
            ):
                abort(400, description=f"Invalid {name} setting.")
        data = json.loads(
            (location / "summary.json").read_text(encoding="utf-8")
        )
        translate_endpoint_labels(data)
        research_status = request.args.get("experimental")
        research = None
        try:
            marker = location / "experimental_status.txt"
            if marker.is_file():
                research_status = marker.read_text(encoding="ascii")
            elif (
                location / "experimental" / "experimental_result.json"
            ).is_file():
                research = json.loads(
                    (
                        location / "experimental" / "experimental_result.json"
                    ).read_text(encoding="utf-8")
                )
                fraction = research["measurement"][
                    "research_fraction_after_qc"
                ]
                if fraction is not None and not (
                    math.isfinite(fraction) and 0 <= fraction <= 1
                ):
                    raise ValueError("Invalid experimental area fraction.")
        except (OSError, UnicodeError, ValueError, TypeError, KeyError):
            research = None
            research_status = "failed"
        return result_page(
            key=key,
            data=data,
            bands=BANDS,
            flags=FLAGS,
            evidence=evidence,
            research=research,
            research_status=research_status,
            zoom=zoom,
            opacity=opacity,
            expanded="zoom" in request.args or "opacity" in request.args,
            has_detail=all(
                (location / "detail" / name).is_file() for name in LAYER_FILES
            ),
        )

    @app.get("/results/<key>/experimental/<name>")
    def experimental_download(key, name):
        """Serve an allowed regular file from the optional model output."""
        location = directory(key) / "experimental"
        if name not in EXPERIMENTAL_FILES or location.is_symlink():
            abort(404)
        target = location / name
        if target.is_symlink() or not target.is_file():
            abort(404)
        return send_file(target, as_attachment=name != "overlay.png")

    @app.get("/results/<key>/detail/<name>")
    def detail_layer(key, name):
        """Serve the original-color preview or its registered mask layer."""
        location = directory(key)
        if name not in LAYER_FILES:
            abort(404)
        target = location / "detail" / name
        if (
            target.is_symlink()
            or target.parent.is_symlink()
            or not target.is_file()
        ):
            abort(404)
        return send_file(target, mimetype=LAYER_FILES[name])

    @app.get("/results/<key>/<name>")
    def download(key, name):
        """Download a primary result file or the complete case archive."""
        location = directory(key)
        if name == "results.zip":
            stream = io.BytesIO()
            with zipfile.ZipFile(
                stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
            ) as archive:
                for item in RESULT_FILES:
                    archive.write(location / item, arcname=item)
            stream.seek(0)
            return send_file(
                stream,
                mimetype="application/zip",
                as_attachment=True,
                download_name="colon-he-results.zip",
            )
        if name not in RESULT_FILES:
            abort(404)
        return send_file(location / name, as_attachment=name != "overlay.png")

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the local analysis page in a browser.",
    )
    args = parser.parse_args()
    if args.open:
        threading.Timer(
            1.2, lambda: webbrowser.open(f"http://127.0.0.1:{args.port}/")
        ).start()
    create_app().run(host="127.0.0.1", port=args.port, debug=False)
