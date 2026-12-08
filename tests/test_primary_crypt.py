"""Check the primary DSS masks, component measurements and model identity."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from colon_he import camera, crypt_residual, pipeline


class PrimaryCrypt(unittest.TestCase):
    """Keep all new exports aligned with the native refined prediction."""

    def test_single_pass_drives_primary_exports(self):
        """Measure the refined pixels with correct clipping and provenance."""
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name in ("mucosa_model.json", "injury.json"):
                (root / name).write_text("{}")
            manifest = root / "crypt_residual.json"
            manifest.write_text('{"sha256":"fixture","threshold":0.55}')
            source = root / "source.png"
            Image.new("RGB", (512, 512), (250, 178, 184)).save(source)
            mucosa = np.zeros((512, 512), bool)
            mucosa[100:200, 100:200] = True
            refined = np.zeros_like(mucosa)
            refined[90:110, 100:110] = True
            expected = mucosa & refined
            scores = np.zeros(mucosa.shape, np.uint8)
            with (
                patch.object(pipeline, "_mucosa_model", return_value=None),
                patch.object(pipeline, "predict_mucosa", return_value=mucosa),
                patch.object(
                    crypt_residual, "_published_unet", return_value=None
                ),
                patch.object(
                    crypt_residual, "gland_scores", return_value=scores
                ) as base,
                patch.object(
                    crypt_residual, "predict_crypt_mask", return_value=refined
                ) as correction,
                patch.object(
                    pipeline, "image_injury", return_value={"score_z": 2}
                ),
            ):
                path = root / "result"
                result = pipeline.analyze(source, path, mpp=0.5, weights=root)
            base.assert_called_once()
            correction.assert_called_once()
            rgb, prior, pitch, settings = correction.call_args.args
            self.assertEqual(rgb[0, 0].tolist(), [250, 178, 184])
            self.assertIs(prior, scores)
            self.assertEqual((pitch, settings), (0.5, manifest))
            with Image.open(path / "crypt_mask.png") as image:
                np.testing.assert_array_equal(
                    np.asarray(image) == 255, expected
                )
            self.assertEqual(result["crypt_method"], "dss-refined")
            self.assertEqual(result["crypt_probability_threshold"], 0.55)
            self.assertAlmostEqual(result["crypt_area_pct"], 1)
            self.assertEqual(result["crypt_component_count"], 1)
            self.assertEqual(result["injury"], {"score_z": 2})
            with (path / "crypt_components.csv").open(
                encoding="utf-8-sig"
            ) as f:
                self.assertAlmostEqual(
                    float(next(csv.DictReader(f))["area_um2"]), 25
                )
            saved = json.loads((path / "summary.json").read_bytes())
            self.assertEqual(json.loads(json.dumps(result)), saved)
            manifest.write_text('{"sha256":"fixture","threshold":0.6}')
            self.assertNotEqual(
                result["model_signature"], pipeline.model_signature(root)
            )

    def test_raw_crypt_measurement_requires_verified_calibration(self):
        """Keep preview masks and withhold uncalibrated measurements."""
        for scale in ("assumed_profile", "embedded_density", "TIFF"):
            with self.subTest(scale=scale):
                result = dict(
                    scale_source=scale,
                    qc_flags=[],
                    measurement_status="available",
                    crypt_area_pct=15.0,
                )
                info = dict(
                    decision="unchanged",
                    strong_cast=False,
                    glass_fraction=0.6,
                    bright_glass_rgb=[240] * 3,
                )
                camera._review_native_crypts(info, result)
                self.assertIsNone(result["crypt_area_pct"])
                self.assertEqual(result["unreviewed_crypt_area_pct"], 15.0)
                self.assertEqual(
                    result["measurement_status"], "review_crypt_calibration"
                )
