"""Verify the inference weights and open the local H&E analysis page."""

import argparse
import subprocess

from colon_he.launcher import ROOT, project_python


def main():
    """Run the weight check before starting Flask on the requested port."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=8765, type=int)
    args = parser.parse_args()
    python = project_python()
    setup = subprocess.run(
        [python, "tools/fetch_weights.py", "--include-transfer"], cwd=ROOT
    )
    if setup.returncode:
        return setup.returncode
    return subprocess.run(
        [python, "-m", "colon_he.web", "--open", "--port", str(args.port)],
        cwd=ROOT,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
