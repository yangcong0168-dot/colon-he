"""Check upload validation, failure cleanup and concurrent request recovery.

Place this file in devtools/ at the repository root, then run:
    python -m unittest discover -s devtools -p 'test_*.py' -v

These route tests inject an analyzer that does not decode image bytes or load
model weights. They exercise Flask's real multipart upload handling and the
application's request lock and temporary upload directory.
"""

import io
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from colon_he.web import create_app


class WebRecoveryTests(unittest.TestCase):
    """Keep failed and overlapping uploads from blocking later analyses."""

    def setUp(self):
        """Give each test a private directory outside normal result folders."""
        self.workspace = tempfile.TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.output = Path(self.workspace.name) / "outputs"

    def _app(self, analyzer):
        """Build the real Flask routes with an injected inference function."""
        app = create_app(self.output, analyzer=analyzer)
        app.testing = True
        return app

    @staticmethod
    def _upload(client, filename="section.png", payload=b"route fixture"):
        """Send multipart data without following the result-page redirect."""
        return client.post(
            "/analyze",
            data={"image": (io.BytesIO(payload), filename), "mpp": "0.5"},
        )

    def test_missing_file_is_rejected_before_analysis(self):
        """Reject an empty form without running inference or making output."""
        analyzer = Mock(return_value={})
        app = self._app(analyzer)
        with app.test_client() as client:
            response = client.post("/analyze", data={})
        self.assertEqual(response.status_code, 400)
        analyzer.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_unsupported_extension_is_rejected_before_analysis(self):
        """Reject non-image extensions before saving an uploaded source."""
        analyzer = Mock(return_value={})
        app = self._app(analyzer)
        with app.test_client() as client:
            response = self._upload(client, filename="section.txt")
        self.assertEqual(response.status_code, 400)
        analyzer.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_upload_limit_is_enforced_before_analysis(self):
        """Exercise the 413 handler with a small limit and a larger request."""
        analyzer = Mock(return_value={})
        app = self._app(analyzer)
        app.config["MAX_CONTENT_LENGTH"] = 512
        with app.test_client() as client:
            response = self._upload(client, payload=b"x" * 1024)
        self.assertEqual(response.status_code, 413)
        analyzer.assert_not_called()
        self.assertFalse(self.output.exists())

    def _assert_failure_then_recovery(self, error):
        """Check cleanup and a successful second upload after an exception."""
        sources = []

        def analyze(source, destination, **options):
            """Fail once after the uploaded bytes have reached the analyzer."""
            source = Path(source)
            sources.append(source)
            self.assertTrue(source.is_file())
            self.assertEqual(source.read_bytes(), b"route fixture")
            self.assertEqual(options["mpp"], 0.5)
            self.assertEqual(options["display_name"], "section.png")
            self.assertFalse(Path(destination).exists())
            if len(sources) == 1:
                raise error
            return {}

        app = self._app(analyze)
        with app.test_client() as client:
            failed = self._upload(client)
            self.assertEqual(failed.status_code, 422)
            self.assertIn(str(error), failed.get_data(as_text=True))
            self.assertEqual(len(sources), 1)
            self.assertFalse(sources[0].parent.exists())
            self.assertEqual(list(self.output.iterdir()), [])

            recovered = self._upload(client)
            self.assertEqual(recovered.status_code, 303)
            self.assertRegex(recovered.location, r"/results/[0-9a-f]{32}$")

        self.assertEqual(len(sources), 2)
        self.assertNotEqual(sources[0], sources[1])
        self.assertFalse(sources[1].parent.exists())
        self.assertEqual(list(self.output.iterdir()), [])

    def test_value_error_cleans_upload_and_allows_retry(self):
        """Recover from rejected calibration or other invalid input."""
        self._assert_failure_then_recovery(ValueError("invalid fixture"))

    def test_runtime_error_cleans_upload_and_allows_retry(self):
        """Recover from a model or analysis failure without retaining files."""
        self._assert_failure_then_recovery(RuntimeError("inference failed"))

    def test_os_error_cleans_upload_and_allows_retry(self):
        """Recover from an I/O failure without leaving the upload gate held."""
        self._assert_failure_then_recovery(OSError("fixture I/O failed"))

    def test_concurrent_upload_is_rejected_then_gate_recovers(self):
        """Reject overlap with 409, then accept a request after completion."""
        entered = threading.Event()
        release = threading.Event()
        sources = []
        statuses = []
        failures = []

        def analyze(source, destination, **options):
            """Hold only the first analysis until the test releases it."""
            sources.append(Path(source))
            self.assertTrue(Path(source).is_file())
            if len(sources) == 1:
                entered.set()
                if not release.wait(timeout=15):
                    raise RuntimeError("Timed out waiting for test release")
            return {}

        app = self._app(analyze)

        def first_upload():
            """Use a separate request client and report worker exceptions."""
            try:
                with app.test_client() as client:
                    statuses.append(self._upload(client).status_code)
            except BaseException as error:
                failures.append(error)

        worker = threading.Thread(
            target=first_upload, name="first-test-upload", daemon=True
        )
        worker.start()
        try:
            self.assertTrue(entered.wait(timeout=10), "Analyzer did not start")
            with app.test_client() as client:
                overlapping = self._upload(client)
            self.assertEqual(overlapping.status_code, 409)
            self.assertEqual(len(sources), 1)
        finally:
            release.set()
            worker.join(timeout=10)

        self.assertFalse(worker.is_alive(), "Upload worker did not terminate")
        if failures:
            raise failures[0]
        self.assertEqual(statuses, [303])
        self.assertFalse(sources[0].parent.exists())

        with app.test_client() as client:
            recovered = self._upload(client)
        self.assertEqual(recovered.status_code, 303)
        self.assertEqual(len(sources), 2)
        self.assertFalse(sources[1].parent.exists())
        self.assertEqual(list(self.output.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
