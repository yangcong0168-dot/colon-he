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
TITLE = "研究版 · 小鼠隐窝分割"


def pixel_size(text):
    try:
        value = float(text)
    except (TypeError, ValueError) as exc:
        raise ValueError("请输入实际显微标定值，单位为 µm/px。") from exc
    if not math.isfinite(value) or not 0.02 <= value <= 8:
        raise ValueError("像素尺寸必须在 0.02 到 8 µm/px 范围内。")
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
        raise FileNotFoundError(f"找不到输入图像。 {image}")
    if not BACKEND.is_file():
        raise FileNotFoundError(f"缺少研究版分析脚本。 {BACKEND}")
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
    return lines[-1] if lines else "分析程序未返回详细原因。"


def result_files(out):
    result = out / "experimental_result.json"
    overlay = out / "overlay.png"
    if not result.is_file() or not overlay.is_file():
        raise ValueError("分析未产生完整的结果 JSON 和叠图。")
    return json.loads(result.read_text(encoding="utf-8")), overlay


def measurement_status(result):
    measure = result["measurement"]
    value = measure["research_fraction_after_qc"]
    if measure["status"] == "available" and value is not None:
        return f"研究版隐窝面积占预测黏膜面积的 {100 * float(value):.1f}%。请结合原始 H&E 核对边界。"
    reasons = {
        "insufficient_tissue": "可评估组织不足",
        "partial_field": "视野仅包含部分肠环",
        "review_color": "无法可靠校正染色或背景",
        "missing_mucosa": "未检出可评估黏膜",
        "review_mucosa_extent": "预测黏膜范围需人工复核",
        "review_no_detected_crypts": "黏膜内未检出隐窝",
    }
    labels = [reasons.get(r, r) for r in measure.get("review_reasons", [])]
    reason = "、".join(labels) or "模型要求人工复核"
    return f"研究叠图已生成。面积比例需复核，原因是{reason}。"


def open_local(path):
    if os.name == "nt":
        os.startfile(str(path))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def noninteractive(args):
    if args.image is None:
        raise ValueError("--non-interactive 需要指定单张横切图。")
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
                "请提供相机或显微镜标定的实际像素尺寸，使用 --mpp 数值。",
                file=sys.stderr,
            )
        return code
    data, overlay = result_files(out)
    print(measurement_status(data))
    print(f"研究版叠图已保存到 {overlay}", flush=True)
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
            "本图形启动入口使用 Windows 自带的对话框。其他平台可以使用 --non-interactive。"
        )
    if args.image is None:
        selected = native_dialog("file", "选择一张小鼠结肠 H&E 横切面")
        if not selected:
            return 0
        source = Path(selected).resolve()
    else:
        source = args.image.resolve()
    try:
        out = new_output(source, args.output_parent)
    except OSError:
        selected = native_dialog("folder", "原位置不可写，请选择研究结果保存位置。")
        if not selected:
            return 0
        out = new_output(source, Path(selected))
    measured = args.mpp
    while True:
        print(f"研究版正在分析 {source.name}。请保持窗口打开。", flush=True)
        with tempfile.TemporaryFile() as log:
            proc = start(source, out, measured, log)
            code = proc.wait()
            diagnostic = read_log(log)
        if code != 3 or measured is not None:
            break
        while True:
            answer = native_dialog(
                "scale",
                "图像缺少可靠的显微标定。请输入扫描仪、相机或显微镜记录的实际像素尺寸（µm/px）。\n\n普通印刷 DPI 不能确定组织尺度。此输入框适用于正方形像素。两轴不同可导出保留两轴标定的 OME-TIFF。",
            )
            if not answer:
                print("没有提供实际像素尺寸。已取消本次研究分析。")
                return 0
            try:
                measured = pixel_size(answer)
                break
            except ValueError as exc:
                native_dialog("error", str(exc))
    if code:
        reason = brief(diagnostic)
        print(reason, file=sys.stderr)
        native_dialog("error", "此图未完成测量。\n\n" + reason)
        return code
    data, overlay = result_files(out)
    message = measurement_status(data)
    print(message, flush=True)
    if not args.no_open:
        try:
            open_local(overlay)
        except OSError as exc:
            message += f"\n系统未能打开默认图片查看器。{exc}"
    if (
        native_dialog(
            "done", f"{message}\n\n结果已保存到\n{out}\n\n是否打开结果文件夹？"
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
