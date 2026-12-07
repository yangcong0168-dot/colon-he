"""Export the image reader and statistics module as standalone scripts."""

import argparse
import ast
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def export(out):
    """Package the standalone tools, dependencies, and instructions."""
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "colon_he/image_input.py", out / "image_input.py")
    # The reusable statistics module has just one project-local dependency, the
    # fixed Shan band definition. Inline that exact source in the standalone
    # file.
    severity = (ROOT / "colon_he/severity.py").read_text(encoding="utf-8")
    desired = next(
        node
        for node in ast.parse(severity).body
        if isinstance(node, ast.FunctionDef) and node.name == "band"
    )
    band = ast.get_source_segment(severity, desired)
    source = (ROOT / "colon_he/statistics.py").read_text(encoding="utf-8")
    target = "from .severity import band"
    if source.count(target) != 1:
        raise ValueError(
            "Statistics module dependencies changed; review standalone export."
        )
    core, entry, _ = source.partition('\nif __name__ == "__main__":')
    wrapper = (ROOT / "colon_he/experiment_statistics.py").read_text(
        encoding="utf-8"
    )
    relative_import = (
        "from .statistics import summarize_experiment as _calculate"
    )
    if not entry or wrapper.count(relative_import) != 1:
        raise ValueError(
            "Statistics entry points changed; review standalone export."
        )
    standalone = (
        core.replace(target, band)
        + "\n"
        + wrapper.replace(relative_import, "_calculate = summarize_experiment")
    )
    compile(standalone, "experiment_statistics.py", "exec")
    (out / "experiment_statistics.py").write_text(standalone, encoding="utf-8")
    (out / "requirements.txt").write_text(
        "numpy==2.1.3\n"
        "scipy==1.18.1\n"
        "Pillow==13.0.0\n"
        "opencv-python-headless==4.11.0.86\n"
        "tifffile==2026.11.26\n"
        "openslide-python==1.4.7\n"
        "openslide-bin==4.0.1.2\n",
        encoding="utf-8",
    )
    (out / "README.md").write_text(
        (
            "# Teammate modules\n"
            "\n"
            "These are standalone exports from Colon H&E. Python 3.12 "
            "was used for verification.\n"
            "Install dependencies with `python -m pip install -r "
            "requirements.txt`.\n"
            "\n"
            "```python\n"
            "from image_input import load_section\n"
            'sample = load_section("ring.png", mpp=0.5)\n'
            "print(sample.rgb.shape, sample.mpp_x, sample.mpp_y)\n"
            "```\n"
            "\n"
            "Use the measured pixel size of your own image. Embedded "
            "microscope calibration can be read automatically. The input "
            "file returns the oriented RGB array and its calibrated "
            "physical grid and does not load a prediction model.\n"
            "\n"
            "Run `python experiment_statistics.py experiment.csv --out "
            "results_by_mouse`. The manifest columns are "
            "`mouse_id,group,result_json`; each result_json points to a "
            "completed per-image summary from the full application, "
            "relative to the manifest. Use one row per section and keep "
            "repeated sections under the same mouse ID.\n"
        ),
        encoding="utf-8",
    )
    dest = out.with_suffix(".zip")
    with zipfile.ZipFile(
        dest, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for name in (
            "image_input.py",
            "experiment_statistics.py",
            "requirements.txt",
            "README.md",
        ):
            archive.write(out / name, arcname=name)
    print(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    export(p.parse_args().out)
