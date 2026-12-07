"""Local single-image uploader. Start with python -m colon_he.web."""

import argparse
import io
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
from flask import Flask, abort, redirect, render_template, request, send_file, url_for
from PIL import UnidentifiedImageError
from PIL.Image import DecompressionBombError

from .detail_view import LAYER_FILES, write_detail_layers
from .glands import ROOT
from .image_input import FORMATS
from .release import analyze

RESULT_FILES = (
    "overlay.png",
    "summary.json",
    "crypt_components.csv",
    "crypt_mask.png",
    "mucosa_mask.png",
)
EXPERIMENTAL_FILES = {"overlay.png", "experimental_mask.png", "experimental_result.json"}


def _run_experimental(source, destination, mpp, display_name):
    """Run the optional model in its own process with the CLI's calibration and QC rules."""
    command = [sys.executable, str(ROOT / "tools" / "experimental_crypt.py"), str(source),
               "--out", str(destination), f"--display-name={display_name}"]
    if mpp is not None:
        command.extend(["--mpp", str(mpp)])
    result = subprocess.run(command, capture_output=True, timeout=600,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode == 3:
        return "needs_calibration"
    if result.returncode:
        raise RuntimeError(f"Experimental segmentation exited with code {result.returncode}.")
    return "complete"
BANDS = {"lower": "较低", "intermediate": "中间", "higher": "较高"}
FLAGS = {
    "review_no_detected_crypts": "黏膜内未检出隐窝。请在放大图核实隐窝是否真的消失，本次面积结果待复核。",
    "review_mucosa_extent": "预测黏膜覆盖了大片可见的玻片背景，面积分母不可靠。本图隐窝占比待复核，原始掩膜仍可下载。",
    "partial_field_below_800um": "按当前比例尺，该图短边不足 800 µm。保留局部隐窝分析，完整肠环分级需更大视野。",
    "raw_shan_grade_color_sensitive": "Shan 相对分来自原图，明显偏色时该分数可能变化很大。请优先参看经白背景校正训练的 IMPC 上皮分项。",
    "camera_illumination_corrected": "检测到显微照片的玻片背景偏色，已自动进行白平衡再测量隐窝。叠图保留原图颜色。",
    "strong_color_cast_review": "照片出现明显偏色且不满足自动校正条件。请核对玻片背景与叠图，本次面积单独标记复核。",
    "assumed_scale": "本次采用你选择的 0.5 µm/px 假设，面积和模型输出都依赖此校准。",
    "coarse_source_resolution": "源图分辨率低于训练图。放大不能恢复隐窝细节，请核对叠图。",
    "no_detected_mucosa": "模型未识别到黏膜，本次无法计算隐窝面积占比。损伤模型独立从图像估计分级。",
    "no_detected_crypts": "在预测黏膜内未识别到隐窝。请用叠图区分漏检与组织缺失。",
    "mucosa_on_image_edge": "黏膜延伸到图像边缘，请核对肠环是否完整。",
    "insufficient_tissue_for_grade": "含组织的视野不足，无法估计上皮损伤分级。",
}


def create_app(output_dir=None, analyzer=analyze):
    """Build the app. Only completed local results have a public route."""
    import json

    app = Flask(__name__)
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
        return render_template("index.html")

    @app.errorhandler(413)
    def too_large(_):
        return render_template(
            "index.html", error="文件超过 500 MB。请导出单个带校准的横切肠环。"
        ), 413

    @app.post("/analyze")
    def upload():
        image = request.files.get("image")
        if image is None or not image.filename:
            return render_template("index.html", error="请选择一张彩色 H&E 图像。"), 400
        # Browsers can send a Windows-style fake path. Keep only the displayed basename.
        basename = image.filename.replace(chr(92), "/").rsplit("/", 1)[-1]
        ext = Path(basename).suffix.lower()
        if ext not in FORMATS:
            return render_template(
                "index.html", error="请选择 PNG、JPEG、TIFF、SVS 或 NDPI 文件。"
            ), 400
        if not gate.acquire(blocking=False):
            return render_template(
                "index.html", error="正在分析另一张切片，请待其完成后再提交。"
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
                    and {"mask_size_px", "mask_mpp_x", "mask_mpp_y", "input_sha256"}
                    <= summary.keys()
                ):
                    # The viewer is optional. A display error must not discard a completed measurement.
                    try:
                        write_detail_layers(
                            source,
                            output / key,
                            summary,
                            mpp=mpp,
                            fallback_mpp=fallback,
                        )
                    except (OSError, ValueError, RuntimeError, cv2.error):
                        app.logger.exception("Could not prepare optional detail layers")
                if request.form.get("experimental") == "on":
                    try:
                        research_status = _run_experimental(source, output / key / "experimental", mpp, basename)
                    except Exception:
                        app.logger.exception("Optional experimental segmentation failed")
                        research_status = "failed"
                    if research_status != "complete":
                        try:
                            (output / key / "experimental_status.txt").write_text(research_status, encoding="ascii")
                        except OSError:
                            app.logger.exception("Could not save optional experiment status")
                            return redirect(url_for("result", key=key, experimental=research_status), code=303)
            return redirect(url_for("result", key=key), code=303)
        except (ValueError, UnidentifiedImageError, DecompressionBombError) as err:
            return render_template("index.html", error=str(err)), 422
        except (OSError, RuntimeError) as err:
            return render_template("index.html", error=str(err)), 422
        finally:
            gate.release()

    def directory(key):
        if (
            not re.fullmatch(r"[0-9a-f]{32}", key)
            or not (output / key / "summary.json").is_file()
        ):
            abort(404)
        return output / key

    @app.get("/results/<key>")
    def result(key):
        location = directory(key)
        data = json.loads((location / "summary.json").read_text(encoding="utf-8"))
        research_status = request.args.get("experimental")
        research = None
        try:
            marker = location / "experimental_status.txt"
            if marker.is_file():
                research_status = marker.read_text(encoding="ascii")
            elif (location / "experimental" / "experimental_result.json").is_file():
                research = json.loads((location / "experimental" / "experimental_result.json").read_text(encoding="utf-8"))
                fraction = research["measurement"]["research_fraction_after_qc"]
                if fraction is not None and not (math.isfinite(fraction) and 0 <= fraction <= 1):
                    raise ValueError("Invalid experimental area fraction.")
        except (OSError, UnicodeError, ValueError, TypeError, KeyError):
            research = None
            research_status = "failed"
        return render_template(
            "result.html",
            key=key,
            data=data,
            bands=BANDS,
            flags=FLAGS,
            evidence=evidence,
            research=research,
            research_status=research_status,
            has_detail=all(
                (location / "detail" / name).is_file() for name in LAYER_FILES
            ),
        )

    @app.get("/results/<key>/experimental/<name>")
    def experimental_download(key, name):
        location = directory(key) / "experimental"
        if name not in EXPERIMENTAL_FILES or location.is_symlink():
            abort(404)
        target = location / name
        if target.is_symlink() or not target.is_file():
            abort(404)
        return send_file(target, as_attachment=name != "overlay.png")

    @app.get("/results/<key>/detail/<name>")
    def detail_layer(key, name):
        location = directory(key)
        if name not in LAYER_FILES:
            abort(404)
        target = location / "detail" / name
        if target.is_symlink() or target.parent.is_symlink() or not target.is_file():
            abort(404)
        return send_file(target, mimetype=LAYER_FILES[name])

    @app.get("/results/<key>/<name>")
    def download(key, name):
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
        "--open", action="store_true", help="Open the local analysis page in a browser."
    )
    args = parser.parse_args()
    if args.open:
        threading.Timer(
            1.2, lambda: webbrowser.open(f"http://127.0.0.1:{args.port}/")
        ).start()
    create_app().run(host="127.0.0.1", port=args.port, debug=False)
