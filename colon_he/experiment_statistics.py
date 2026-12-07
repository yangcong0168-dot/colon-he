"""Aggregate H&E measurements by mouse and publish shareable CSV and JSON
files.
"""

import argparse
import json
import shutil
import tempfile
import uuid
from pathlib import Path

from .statistics import summarize_experiment as _calculate


def summarize_experiment(manifest, out):
    """Use the frozen statistics and copy both completed files into a
    normal output directory.
    """
    out = Path(out)
    if out.exists():
        raise ValueError("Choose a new output folder.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as private:
        source = Path(private) / "calculated"
        summary = _calculate(Path(manifest), source)
        stage = out.parent / (".statistics-" + uuid.uuid4().hex)
        stage.mkdir()
        try:
            for name in ("mice.csv", "comparison.json"):
                shutil.copyfile(source / name, stage / name)
            if out.exists():
                raise ValueError(
                    "The output folder was created during analysis."
                )
            stage.rename(out)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize_experiment(args.manifest, args.out), indent=2))
