"""Check the default DSS upload and access to results from older versions."""

import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
import zipfile

from colon_he.web import EXPERIMENTAL_FILES, RESULT_FILES, create_app


class CryptUpload(unittest.TestCase):
    """Exercise the single-result upload and archived secondary overlays."""

    @staticmethod
    def primary(path, out, *, display_name, mpp, fallback_mpp):
        """Represent the single DSS analysis using the posted source bytes."""
        source = path.read_bytes()
        out.mkdir()
        for name in RESULT_FILES:
            (out / name).write_bytes(name.encode())
        summary = {
            "input_name": display_name,
            "input_sha256": hashlib.sha256(source).hexdigest(),
            "crypt_method": "dss-refined",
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

    def test_single_upload_and_stale_model_choices(self):
        """Every form, including a cached legacy form, runs one analysis."""
        with tempfile.TemporaryDirectory() as tmp:
            analyzer = Mock(side_effect=self.primary)
            client = create_app(tmp, analyzer).test_client()
            html = client.get("/").get_data(as_text=True)
            self.assertIn("DSS crypt refinement", html)
            self.assertNotIn("Additional crypt analysis", html)
            self.assertNotIn('name="experimental"', html)
            for choice in (None, "on", "dss-refined"):
                with self.subTest(choice=choice):
                    analyzer.reset_mock()
                    form = {
                        "image": (io.BytesIO(b"same slide"), "original.png"),
                        "mpp": "0.63",
                    }
                    if choice is not None:
                        form["experimental"] = choice
                    reply = client.post("/analyze", data=form)
                    self.assertEqual(reply.status_code, 303)
                    analyzer.assert_called_once()
                    self.assertEqual(analyzer.call_args.kwargs["mpp"], 0.63)
                    url = reply.location
                    html = client.get(url).get_data(as_text=True)
                    self.assertIn("<h1>DSS crypt refinement</h1>", html)
                    self.assertIn("2 / 3", html)
                    self.assertIn("25.0%", html)
                    self.assertNotIn("research-heading", html)
                    with client.get(url + "/results.zip") as response:
                        with zipfile.ZipFile(io.BytesIO(response.data)) as z:
                            self.assertEqual(
                                set(z.namelist()), set(RESULT_FILES)
                            )
                            summary = json.loads(z.read("summary.json"))
                    self.assertEqual(summary["crypt_method"], "dss-refined")
                    self.assertEqual(
                        client.get(
                            url + "/experimental/overlay.png"
                        ).status_code,
                        404,
                    )

    def test_archived_supplement_remains_viewable(self):
        """Display and download the supplement for a historical case."""
        with tempfile.TemporaryDirectory() as tmp:
            key = "1" * 32
            out = Path(tmp) / key
            source = Path(tmp) / "original.png"
            source.write_bytes(b"old slide")
            primary = self.primary(
                source,
                out,
                display_name=source.name,
                mpp=0.63,
                fallback_mpp=None,
            )
            del primary["crypt_method"]
            (out / "summary.json").write_text(json.dumps(primary))
            extra = out / "experimental"
            extra.mkdir()
            for filename in EXPERIMENTAL_FILES:
                (extra / filename).write_bytes(b"archived")
            record = extra / "experimental_result.json"
            record.write_text(
                json.dumps(
                    {"measurement": {"research_fraction_after_qc": 0.1425}}
                )
            )
            client = create_app(tmp).test_client()
            url = "/results/" + key
            text = client.get(url).get_data(as_text=True)
            self.assertIn("<h1>Crypt analysis results</h1>", text)
            self.assertIn("14.25%", text)
            for filename in EXPERIMENTAL_FILES:
                with client.get(url + "/experimental/" + filename) as download:
                    self.assertEqual(download.status_code, 200)
            self.assertEqual(
                client.get(url + "/experimental/summary.json").status_code, 404
            )
            record.write_text('{"measurement": {}}')
            text = client.get(url).get_data(as_text=True)
            self.assertIn("Experimental segmentation failed", text)
            self.assertIn("2 / 3", text)


if __name__ == "__main__":
    unittest.main()
