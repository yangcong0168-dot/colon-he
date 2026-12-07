"""Open the crypt segmentation tool with the project interpreter."""

import subprocess
import sys

from colon_he.launcher import ROOT, project_python


def main():
    """Forward the image and all options to the experimental launcher."""
    script = ROOT / "tools" / "experimental_crypt_launcher.py"
    return subprocess.run(
        [project_python(), "-X", "utf8", str(script), *sys.argv[1:]]
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
