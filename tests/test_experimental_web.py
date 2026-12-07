"""Check that optional crypt measurements preserve the primary result."""

import io
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from colon_he.web import create_app, EXPERIMENTAL_FILES, RESULT_FILES


class OptionalResearchUpload(unittest.TestCase):
    """Check that optional crypt analysis preserves the primary readouts."""

    @staticmethod
    def primary(path, out, *, display_name, mpp, fallback_mpp):
        """Create a synthetic primary result using the posted image bytes."""
        if path.read_bytes() != b"same slide":
            raise AssertionError("Uploaded bytes changed.")
        out.mkdir()
        for name in RESULT_FILES:
            (out / name).write_bytes(name.encode())
        summary = {
            "input_name": display_name,
            "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "qc_flags": [],
            "crypt_area_pct": 25.0,
            "crypt_area_mm2": 0.5,
            "mucosa_area_mm2": 2.0,
            "injury": {"band": None, "score_z": None},
            "impc_epithelial_injury": {
                "grade": 2,
                "score": 1.9,
                "endpoint": "epithelium",
            },
        }
        (out / "summary.json").write_text(json.dumps(summary))
        return summary

    @staticmethod
    def upload(client, **fields):
        """Post one test image and retrieve its completed result page."""
        data = {"image": (io.BytesIO(b"same slide"), "original.png"), **fields}
        reply = client.post("/analyze", data=data)
        if reply.status_code != 303:
            raise AssertionError(reply.get_data(as_text=True))
        return reply.location, client.get(reply.location).get_data(
            as_text=True
        )

    def test_checkbox_both_models_and_separate_downloads(self):
        """Use one upload for two models and separate their outputs."""
        with (
            tempfile.TemporaryDirectory() as work,
            create_app(work, self.primary).test_client() as client,
        ):
            self.assertIn(
                'type="checkbox" name="experimental">',
                client.get("/").get_data(as_text=True),
            )
            with patch("colon_he.web._run_experimental") as unused:
                original, html = self.upload(client, mpp="0.63")
                unused.assert_not_called()
            self.assertNotIn("research-heading", html)

            def research(path, out, mpp, display_name):
                """Record the source image in the experimental result."""
                self.assertEqual(
                    (path.read_bytes(), mpp, display_name),
                    (b"same slide", 0.63, "original.png"),
                )
                out.mkdir()
                for name in EXPERIMENTAL_FILES:
                    (out / name).write_bytes(b"research")
                (out / "experimental_result.json").write_text(
                    json.dumps(
                        {
                            "source": {
                                "image_name": display_name,
                                "sha256": hashlib.sha256(
                                    path.read_bytes()
                                ).hexdigest(),
                            },
                            "measurement": {
                                "research_fraction_after_qc": 0.1425
                            },
                        }
                    )
                )
                return "complete"

            with patch("colon_he.web._run_experimental", side_effect=research):
                combined, html = self.upload(
                    client, mpp="0.63", experimental="on"
                )
            self.assertIn("14.25%", html)
            self.assertIn("2 / 3", html)
            self.assertIn("25.0%", html)
            for name in EXPERIMENTAL_FILES:
                with client.get(
                    combined + "/experimental/" + name
                ) as response:
                    self.assertEqual(response.status_code, 200)
            with client.get(
                combined + "/experimental/experimental_result.json"
            ) as response:
                provenance = json.loads(response.data)["source"]
            with client.get(combined + "/summary.json") as response:
                primary = json.loads(response.data)
            self.assertEqual(
                provenance,
                {
                    "image_name": primary["input_name"],
                    "sha256": primary["input_sha256"],
                },
            )
            self.assertEqual(
                client.get(
                    combined + "/experimental/summary.json"
                ).status_code,
                404,
            )
            self.assertEqual(
                client.get(original + "/experimental/overlay.png").status_code,
                404,
            )
            for address in (combined, original):
                with (
                    client.get(address + "/results.zip") as response,
                    zipfile.ZipFile(io.BytesIO(response.data)) as z,
                ):
                    self.assertEqual(set(z.namelist()), set(RESULT_FILES))
                    self.assertEqual(
                        z.read("crypt_mask.png"), b"crypt_mask.png"
                    )
            research_json = (
                Path(work)
                / combined.rsplit("/", 1)[1]
                / "experimental/experimental_result.json"
            )
            research_json.write_text('{"measurement": {}}')
            html = client.get(combined).get_data(as_text=True)
            self.assertIn("Experimental segmentation failed", html)
            self.assertIn("2 / 3", html)

    def test_missing_calibration_and_model_failure_preserve_main(self):
        """Retain primary results if optional segmentation fails."""
        with (
            tempfile.TemporaryDirectory() as work,
            create_app(work, self.primary).test_client() as client,
        ):
            with patch("colon_he.web.subprocess.run") as run:
                run.return_value.returncode = 3
                key, html = self.upload(client, shan="on", experimental="on")
                self.assertNotIn("--mpp", run.call_args.args[0])
                self.assertIn(
                    "--display-name=original.png", run.call_args.args[0]
                )
                self.assertIn(
                    "Experimental segmentation requires "
                    "microscope calibration",
                    html,
                )
            with patch(
                "colon_he.web._run_experimental",
                side_effect=RuntimeError("test failure"),
            ):
                with self.assertLogs("colon_he.web", "ERROR"):
                    key, html = self.upload(
                        client, mpp="0.61", experimental="on"
                    )
                self.assertIn("Experimental segmentation failed", html)
            self.assertIn("2 / 3", html)
            with client.get(key + "/summary.json") as primary:
                self.assertEqual(primary.status_code, 200)
                self.assertFalse(
                    json.loads(primary.data).get("research_use_only")
                )
            self.assertEqual(
                client.get(key + "/experimental/overlay.png").status_code, 404
            )


if __name__ == "__main__":
    unittest.main()
