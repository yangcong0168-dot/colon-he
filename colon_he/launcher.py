"""Find the project's Python environment for desktop launches."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def project_python():
    """Find the project interpreter or fall back to the current Python."""
    executable = (
        Path("Scripts/python.exe")
        if sys.platform == "win32"
        else Path("bin/python")
    )
    for environment in (ROOT / ".venv", ROOT.parent / ".venv-shan"):
        candidate = environment / executable
        if candidate.is_file():
            return str(candidate)
    return sys.executable
