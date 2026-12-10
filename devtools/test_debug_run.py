"""Check diagnostics on failure and protection of existing analysis files."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from devtools import debug_run


class DebugRunTests(unittest.TestCase):
    """Exercise the debug entry point without loading a neural network."""

    def setUp(self):
        """Keep synthetic images and diagnostics in a private workspace."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.source = self.root / "image.png"
        self.source.write_bytes(b"synthetic source")
        self.output = self.root / "result"
        self.debug = self.root / "debug"
        self.stdout = io.StringIO()
        self.stderr = io.StringIO()

    def invoke(self, extra=None):
        """Run with explicit locations and capture both terminal streams."""
        arguments = [
            str(self.source),
            "--out",
            str(self.output),
            "--debug-dir",
            str(self.debug),
            "--repo",
            str(self.root),
            "--mpp",
            "0.5",
        ]
        with redirect_stdout(self.stdout), redirect_stderr(self.stderr):
            return debug_run.main(arguments + (extra or []))

    def events(self):
        """Read the flushed per-stage event log."""
        return [
            json.loads(line)
            for line in (self.debug / "events.jsonl").read_text().splitlines()
        ]

    def test_success_keeps_stdout_json_and_restores_wrapped_functions(self):
        """Preserve results and calibration while logging a model stage."""
        stage = Mock(return_value=42)
        pipeline = SimpleNamespace(segment=stage)
        summary = {
            "model_signature": "fixture",
            "measurement_status": "available",
            "qc_flags": [],
            "crypt_area_pct": 42,
        }

        def analyze(source, destination, **options):
            """Publish a small result after invoking the instrumented stage."""
            print("model progress fixture")
            self.assertEqual(source, self.source)
            self.assertEqual(options["mpp"], 0.5)
            self.assertIsNone(options["fallback_mpp"])
            self.assertEqual(pipeline.segment(), 42)
            destination.mkdir()
            (destination / "summary.json").write_text(json.dumps(summary))
            return summary

        modules = {
            "pipeline": pipeline,
            "release": SimpleNamespace(analyze=analyze),
        }
        with (
            patch.object(debug_run, "load_project", return_value=modules),
            patch.dict(
                debug_run.TARGETS, {"pipeline": ("segment",)}, clear=True
            ),
        ):
            code = self.invoke()
        self.assertEqual(code, 0)
        self.assertIs(pipeline.segment, stage)
        self.assertEqual(json.loads(self.stdout.getvalue()), summary)
        self.assertIn("model progress fixture", self.stderr.getvalue())
        self.assertEqual(
            json.loads((self.output / "summary.json").read_text()), summary
        )
        events = self.events()
        self.assertTrue(
            any(
                event["stage"] == "pipeline.segment"
                and event["event"] == "finished"
                for event in events
            )
        )
        state = json.loads((self.debug / "run.json").read_text())
        self.assertEqual(state["status"], "succeeded")

    def test_inference_failure_retains_traceback_and_restores_functions(self):
        """Retain the failing stage without swallowing its exception."""
        failure = ValueError("invalid calibration fixture")
        stage = Mock(side_effect=failure)
        pipeline = SimpleNamespace(segment=stage)

        def analyze(*args, **kwargs):
            """Delegate the failure to a temporarily wrapped function."""
            return pipeline.segment()

        modules = {
            "pipeline": pipeline,
            "release": SimpleNamespace(analyze=analyze),
        }
        with (
            patch.object(debug_run, "load_project", return_value=modules),
            patch.dict(
                debug_run.TARGETS, {"pipeline": ("segment",)}, clear=True
            ),
        ):
            code = self.invoke()
        self.assertEqual(code, 2)
        self.assertIs(pipeline.segment, stage)
        self.assertEqual(self.stdout.getvalue(), "")
        self.assertFalse(self.output.exists())
        failure = next(
            event
            for event in self.events()
            if event["stage"] == "pipeline.segment"
            and event["event"] == "failed"
        )
        self.assertEqual(failure["error_type"], "ValueError")
        self.assertIn("invalid calibration fixture", failure["traceback"])
        state = json.loads((self.debug / "run.json").read_text())
        self.assertEqual(state["status"], "failed")

    def test_missing_dependency_is_recorded_before_inference(self):
        """Keep an import failure readable even with no installed models."""
        with patch.object(
            debug_run, "load_project", side_effect=ModuleNotFoundError("cv2")
        ):
            code = self.invoke()
        self.assertEqual(code, 2)
        self.assertTrue((self.debug / "environment.json").is_file())
        self.assertTrue(
            any(
                event["stage"] == "import_project"
                and event["error_type"] == "ModuleNotFoundError"
                for event in self.events()
                if event["event"] == "failed"
            )
        )

    def test_environment_failure_still_has_a_traceback_and_run_report(self):
        """Record diagnostics setup errors before attempting model imports."""
        with patch.object(
            debug_run, "environment", side_effect=OSError("metadata failed")
        ):
            self.assertEqual(self.invoke(), 2)
        failure = next(
            event
            for event in self.events()
            if event["stage"] == "environment" and event["event"] == "failed"
        )
        self.assertIn("metadata failed", failure["traceback"])
        state = json.loads((self.debug / "run.json").read_text())
        self.assertEqual(state["status"], "failed")

    def test_existing_results_are_never_overwritten(self):
        """Reject a used output folder before importing the analysis."""
        self.output.mkdir()
        marker = self.output / "summary.json"
        marker.write_text("keep original")
        with patch.object(debug_run, "load_project") as loader:
            self.assertEqual(self.invoke(), 2)
        loader.assert_not_called()
        self.assertEqual(marker.read_text(), "keep original")

    def test_existing_diagnostics_are_never_overwritten(self):
        """Reject an existing debug directory without replacing its log."""
        self.debug.mkdir()
        marker = self.debug / "events.jsonl"
        marker.write_text("keep original")
        with patch.object(debug_run, "load_project") as loader:
            self.assertEqual(self.invoke(), 2)
        loader.assert_not_called()
        self.assertEqual(marker.read_text(), "keep original")
        self.assertEqual(list(self.debug.iterdir()), [marker])

    def test_nested_debug_directory_does_not_create_result_folder(self):
        """Keep diagnostic creation from making the result path exist."""
        self.debug = self.output / "debug"
        self.assertEqual(self.invoke(), 2)
        self.assertFalse(self.output.exists())

    def test_missing_image_is_reported_without_importing_models(self):
        """Retain a useful failure report when the input path is wrong."""
        self.source = self.root / "missing.png"
        with patch.object(debug_run, "load_project") as loader:
            self.assertEqual(self.invoke(), 2)
        loader.assert_not_called()
        state = json.loads((self.debug / "run.json").read_text())
        self.assertEqual(state["error_type"], "FileNotFoundError")

    def test_nonfinite_scale_is_rejected_without_creating_partial_reports(
        self,
    ):
        """Keep invalid numeric parameters out of the diagnostic JSON."""
        for value in ("nan", "inf", "-1", "0"):
            with (
                self.subTest(value=value),
                self.assertRaises(SystemExit) as err,
            ):
                self.invoke(["--mpp", value])
            self.assertEqual(err.exception.code, 2)
            self.assertFalse(self.debug.exists())

    def test_interrupt_records_state_and_returns_shell_interrupt_code(self):
        """Make an interrupted run distinguishable from an input failure."""
        with patch.object(
            debug_run, "load_project", side_effect=KeyboardInterrupt
        ):
            self.assertEqual(self.invoke(), 130)
        state = json.loads((self.debug / "run.json").read_text())
        self.assertEqual(state["status"], "interrupted")
        self.assertTrue(
            any(
                event.get("error_type") == "KeyboardInterrupt"
                for event in self.events()
            )
        )


if __name__ == "__main__":
    unittest.main()
