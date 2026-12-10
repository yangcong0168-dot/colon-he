"""Test diagnostics with synthetic files and no inference dependencies."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import doctor  # noqa: E402


class DoctorTests(unittest.TestCase):
    """Exercise missing dependencies, checksums and non-destructive probes."""

    def setUp(self):
        """Construct a minimal release tree with one external weight."""
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.repo = Path(self.temporary.name)
        self.files = {
            "colon_he/__init__.py": b'"""Example."""\n',
            "weights/gland_unet.hdf5": b"external weights",
        }
        for name, content in self.files.items():
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        self.manifest = {
            "hash_convention": doctor.CONVENTION,
            "files": {
                name: hashlib.sha256(value).hexdigest()
                for name, value in self.files.items()
            },
        }
        self.write_manifest()
        deployed = patch.object(
            doctor, "DEPLOYED", {"weights/gland_unet.hdf5"}
        )
        deployed.start()
        self.addCleanup(deployed.stop)

    def write_manifest(self):
        """Persist only the synthetic fixture's release metadata."""
        (self.repo / "weights/runtime_manifest.json").write_text(
            json.dumps(self.manifest)
        )

    def test_manifest_line_endings_corruption_and_missing_external(self):
        """Normalize source CRLF; detect changed models and missing files."""
        source = self.repo / "colon_he/__init__.py"
        source.write_bytes(
            self.files["colon_he/__init__.py"].replace(b"\n", b"\r\n")
        )
        self.assertTrue(
            all(
                c["status"] == "PASS" for c in doctor.check_manifest(self.repo)
            )
        )
        weight = self.repo / "weights/gland_unet.hdf5"
        weight.write_bytes(b"corrupt")
        self.assertIn(
            "FAIL", [c["status"] for c in doctor.check_manifest(self.repo)]
        )
        weight.unlink()
        self.assertEqual(doctor.check_manifest(self.repo)[0]["status"], "FAIL")
        skipped = doctor.check_manifest(self.repo, skip_external=True)
        self.assertEqual([c["status"] for c in skipped], ["PASS", "WARN"])

    def test_manifest_rejects_unsafe_unknown_and_unsupported_metadata(self):
        """Reject traversal, unknown paths, empty lists and conventions."""
        for name in ("../outside", "C:/outside", "weights\\bad", "/tmp/bad"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    doctor.safe_path(self.repo, name)
        self.manifest["files"]["unknown.txt"] = "0" * 64
        self.write_manifest()
        self.assertEqual(doctor.check_manifest(self.repo)[0]["status"], "FAIL")
        self.manifest["files"] = {}
        self.write_manifest()
        self.assertEqual(doctor.check_manifest(self.repo)[0]["status"], "FAIL")
        self.manifest["files"] = {"colon_he/__init__.py": "0" * 64}
        self.manifest["hash_convention"] = "unknown"
        self.write_manifest()
        self.assertEqual(doctor.check_manifest(self.repo)[0]["status"], "FAIL")

    def test_distribution_pins_without_imports(self):
        """Report matched, mismatched and absent packages via metadata only."""
        (self.repo / "requirements.txt").write_text("A==1\nB==2\nC==3\n")
        with patch.object(
            doctor.metadata,
            "version",
            side_effect=["1", "0", doctor.metadata.PackageNotFoundError("C")],
        ):
            results = doctor.check_dependencies(self.repo)
        self.assertEqual(
            [c["status"] for c in results], ["PASS", "FAIL", "FAIL"]
        )

    def test_python_baseline_and_raw_model_bytes(self):
        """Reject old Python versions and normalize source text only."""
        with patch.object(doctor.sys, "version_info", (3, 9)):
            self.assertEqual(doctor.check_python()["status"], "FAIL")
        with patch.object(doctor.sys, "version_info", (3, 12)):
            self.assertEqual(doctor.check_python()["status"], "PASS")
        self.manifest["files"]["weights/model.json"] = hashlib.sha256(
            b"{}\n"
        ).hexdigest()
        (self.repo / "weights/model.json").write_bytes(b"{}\r\n")
        self.write_manifest()
        with patch.object(
            doctor, "DEPLOYED", doctor.DEPLOYED | {"weights/model.json"}
        ):
            statuses = [c["status"] for c in doctor.check_manifest(self.repo)]
        self.assertEqual(statuses, ["PASS", "PASS", "FAIL"])

    def test_native_probe_success_failure_timeout(self):
        """Keep native imports isolated and turn timeouts into failures."""
        with patch.object(doctor.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, "4.0\n", "")
            self.assertEqual(doctor.check_openslide()["status"], "PASS")
            self.assertIn("-I", run.call_args.args[0])
            self.assertEqual(run.call_args.kwargs["timeout"], 10)
            run.return_value = subprocess.CompletedProcess([], 1, "", "error")
            self.assertEqual(doctor.check_openslide()["status"], "FAIL")
            run.side_effect = subprocess.TimeoutExpired("openslide", 10)
            self.assertEqual(doctor.check_openslide()["status"], "FAIL")

    def test_output_probe_preserves_existing_files(self):
        """Remove probes and preserve an existing case file byte for byte."""
        saved = self.repo / "saved.json"
        saved.write_bytes(b"existing")
        before = set(self.repo.iterdir())
        self.assertEqual(doctor.check_output(self.repo)["status"], "PASS")
        self.assertEqual(saved.read_bytes(), b"existing")
        self.assertEqual(set(self.repo.iterdir()), before)
        self.assertEqual(doctor.check_output(saved)["status"], "FAIL")

    def test_json_exit_status_and_warning_success(self):
        """JSON stays parseable; explicit warnings do not fail the command."""
        for ok, status in ((True, "WARN"), (False, "FAIL")):
            report = {"ok": ok, "checks": [doctor.item("test", status, "x")]}
            output = io.StringIO()
            with patch.object(doctor, "run", return_value=report):
                with contextlib.redirect_stdout(output):
                    code = doctor.main(["--repo", str(self.repo), "--json"])
            self.assertEqual(code, 0 if ok else 1)
            self.assertEqual(json.loads(output.getvalue()), report)


if __name__ == "__main__":
    unittest.main()
