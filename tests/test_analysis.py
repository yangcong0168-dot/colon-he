"""Check image-level sufficiency independently from all model predictions."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from colon_he import analysis


def textured():
    """Create a synthetic stained image that passes the tissue precheck."""
    y, x = np.indices((864, 900))
    texture = 30 + 50 * np.sin(x / 7) * np.cos(y / 6)
    return np.uint8(
        np.clip(
            np.stack([185 + texture, 138 + texture, 174 + texture], axis=-1),
            0,
            255,
        )
    )


def mock_result(path, stage, decision, width=2000):
    """Build an inference fixture with known dimensions and scoring outputs."""
    stage.mkdir()
    (stage / "overlay.png").write_bytes(b"audit stub")
    return {
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "model_signature": "camera",
        "source_size_px": (width, 2200),
        "source_mpp_x": 0.5,
        "source_mpp_y": 0.5,
        "measurement_status": "available"
        if decision != "review"
        else "review_color_cast",
        "crypt_area_pct": 14.3,
        "injury": {
            "score_z": 1.3,
            "band": "higher",
            "status": "exploratory_internal",
        },
        "impc_epithelial_injury": {
            "score": 2.2,
            "grade": 2,
            "status": "estimated",
        },
        "camera_color": {"decision": decision},
        "qc_flags": [],
    }


class PublicationQuality(unittest.TestCase):
    """Exercise image sufficiency and the release rules for public scores."""

    def test_precheck_rejects_blank_sparse_and_instrument_views(
        self,
    ):
        """Reject blank and instrument-only images before running the
        models.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            white = Image.new("RGB", (768, 768), "white")
            red = Image.new("RGB", white.size, (250, 172, 155))
            sparse = white.copy()
            ImageDraw.Draw(sparse).ellipse(
                (350, 350, 378, 378), fill=(145, 86, 133)
            )
            signed = red.copy()
            pen = ImageDraw.Draw(signed)
            pen.rectangle((620, 703, 740, 708), fill="black")
            pen.text((660, 711), "100 um", fill="black")
            rng = np.random.default_rng(241)
            jitter = rng.integers(-2, 3, size=(768, 768, 3))
            noisy = Image.fromarray(np.uint8(np.asarray(red) + jitter))
            with patch.object(analysis.camera, "analyze") as infer:
                for n, img in enumerate((white, red, sparse, signed, noisy)):
                    p = root / f"source{n}.png"
                    dest = root / f"result{n}"
                    img.save(p)
                    with self.assertRaisesRegex(
                        ValueError, "Too little stained tissue texture"
                    ):
                        analysis.analyze(p, dest, mpp=0.5)
                    self.assertFalse(dest.exists())
                infer.assert_not_called()

    def test_source_relative_and_impc_audit_policies_and_common_signature(
        self,
    ):
        """Check both score policies and the shared signature across color
        cases.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            signatures = set()
            for decision in ("unchanged", "corrected", "review"):
                p = root / f"{decision}.png"
                Image.fromarray(textured()).save(p)
                with patch.object(
                    analysis.camera,
                    "analyze",
                    side_effect=lambda p, s, **opts: mock_result(
                        p, s, decision
                    ),
                ):
                    result = analysis.analyze(p, root / decision, mpp=0.5)
                signatures.add(result["model_signature"])
                self.assertTrue(
                    result["image_quality"]["precheck"]["sufficient"]
                )
                self.assertEqual(
                    result["image_quality"]["acquisition_model_signature"],
                    "camera",
                )
                self.assertEqual(result["crypt_area_pct"], 14.3)
                self.assertEqual(
                    (root / decision / "overlay.png").read_bytes(),
                    b"audit stub",
                )
                saved = json.loads(
                    (root / decision / "summary.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(saved["injury"], result["injury"])
                if decision == "unchanged":
                    self.assertEqual(result["injury"]["score_z"], 1.3)
                else:
                    self.assertIsNone(result["injury"]["score_z"])
                    self.assertEqual(result["raw_shan_injury"]["score_z"], 1.3)
                if decision == "review":
                    self.assertIsNone(
                        result["impc_epithelial_injury"]["grade"]
                    )
                    self.assertEqual(
                        result["raw_impc_epithelial_injury"]["grade"], 2
                    )
                else:
                    self.assertEqual(
                        result["impc_epithelial_injury"]["grade"], 2
                    )
            self.assertEqual(len(signatures), 1)

    def test_short_axis_uses_physical_units_and_strict_cut(self):
        """Check whole-ring eligibility on each side of the physical cutoff."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "short.png"
            Image.fromarray(textured()).save(p)
            for width in (1599, 1600):
                with patch.object(
                    analysis.camera,
                    "analyze",
                    side_effect=lambda path, stage, width=width, **opts: (
                        mock_result(path, stage, "unchanged", width)
                    ),
                ):
                    result = analysis.analyze(p, root / str(width), mpp=0.5)
                if width == 1599:
                    self.assertEqual(
                        result["measurement_status"], "review_partial_field"
                    )
                    self.assertEqual(
                        result["injury"]["status"], "withheld_partial_field"
                    )
                    self.assertIsNone(
                        result["impc_epithelial_injury"]["score"]
                    )
                    self.assertEqual(
                        result["raw_impc_epithelial_injury"]["score"], 2.2
                    )
                    self.assertEqual(result["crypt_area_pct"], 14.3)
                else:
                    self.assertEqual(result["measurement_status"], "available")
                    self.assertEqual(result["injury"]["score_z"], 1.3)

    def test_no_predicted_mucosa_alone_does_not_hide_a_grade(self):
        """Keep the independent grade when the mucosa denominator is
        missing.
        """
        result = {
            "source_size_px": [2200, 1750],
            "source_mpp_x": 0.5,
            "source_mpp_y": 0.5,
            "camera_color": {"decision": "corrected"},
            "measurement_status": "no_detected_mucosa",
            "injury": {"score_z": 1.6},
            "impc_epithelial_injury": {"score": 2.8, "grade": 3},
            "qc_flags": ["no_detected_mucosa"],
        }
        quality = {}
        analysis._public_scores(result, quality)
        self.assertIsNone(result["injury"]["score_z"])
        self.assertEqual(result["impc_epithelial_injury"]["grade"], 3)
        self.assertEqual(result["measurement_status"], "no_detected_mucosa")

    def test_supported_raster_previews_and_oversized_wsi_header(self):
        """Read supported previews and reject oversized slides from their
        headers.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for suffix in (".png", ".jpg", ".tif"):
                p = root / ("source" + suffix)
                Image.fromarray(textured()).save(p)
                result = analysis.preflight(p, 0.5)
                self.assertTrue(result["sufficient"])
                self.assertLessEqual(max(result["preview_size_px"]), 384)
            for suffix in (".svs", ".ndpi"):
                with patch("openslide.OpenSlide") as opener:
                    slide = opener.return_value.__enter__.return_value
                    slide.dimensions = (100_000, 100_000)
                    slide.properties = {}
                    with self.assertRaisesRegex(
                        ValueError, "field is too large"
                    ):
                        analysis.preflight(root / ("large" + suffix), 0.5)
                    slide.read_region.assert_not_called()
                    slide.get_thumbnail.assert_not_called()

    def test_invalid_scale_and_changed_input_do_not_publish(self):
        """Prevent publication after invalid calibration or input mutation."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "input.tif"
            Image.fromarray(textured()).save(p)
            with self.assertRaisesRegex(ValueError, "pixel size"):
                analysis.analyze(p, root / "invalid")
            self.assertFalse((root / "invalid").exists())

            def changed(path, stage, **opts):
                """Replace the input during mocked inference to exercise
                integrity checks.
                """
                result = mock_result(path, stage, "unchanged")
                result["input_sha256"] = "different"
                return result

            with (
                patch.object(analysis.camera, "analyze", side_effect=changed),
                self.assertRaisesRegex(ValueError, "changed during"),
            ):
                analysis.analyze(p, root / "changed", mpp=0.5)
            self.assertFalse((root / "changed").exists())
