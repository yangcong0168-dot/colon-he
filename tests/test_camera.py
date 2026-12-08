"""Acquisition policy triggers, publication guarantees and original-image
grades.
"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from colon_he import camera

POLICY = {
    "version": camera.VERSION,
    "qualified": True,
    "settings_verified": True,
    "signature": "policy-test",
}


class CameraTest(unittest.TestCase):
    """Check color correction, calibration evidence, and audit outputs."""

    def test_prespecified_evidence_gate_and_config_integrity(self):
        """Require the prespecified Dice improvement and matching settings."""
        self.assertTrue(camera.correction_qualified(0.8, 0.95))
        self.assertFalse(camera.correction_qualified(0.7, 0.84))
        self.assertFalse(camera.correction_qualified(0.2, 0.79))
        with self.assertRaises(ValueError):
            camera.correction_qualified(0.2, float("nan"))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            names = ("mucosa_model.json", "gland_settings.json")
            for name in names:
                (folder / name).write_bytes(b"{}")
            digest = hashlib.sha256(b"{}").hexdigest()
            config = {
                "version": camera.VERSION,
                "criteria": camera.CRITERIA,
                "reference_segmentation_settings_sha256": {
                    name: digest for name in names
                },
                "development_crypt_dice_mouse_macro": {
                    "tinted": 0.1,
                    "white_balanced": 0.86,
                },
                "correction_qualified": True,
            }
            path = folder / "camera_policy.json"
            path.write_text(json.dumps(config))
            self.assertTrue(
                camera.load_camera_policy(folder)["settings_verified"]
            )
            (folder / names[0]).write_bytes(b'{"version":2}')
            self.assertFalse(
                camera.load_camera_policy(folder)["settings_verified"]
            )
            config["correction_qualified"] = False
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "qualification disagrees"):
                camera.load_camera_policy(folder)

    def test_brightness_span_and_stable_area(self):
        """Check the channel-span and stable-glass criteria for correction."""
        white = np.full((256, 256, 3), [246, 246, 244], np.uint8)
        out, info = camera.prepare_segmentation_rgb(white, POLICY)
        self.assertIs(out, white)
        self.assertEqual(info["decision"], "unchanged")
        red = np.full_like(white, [250, 172, 155])
        out, info = camera.prepare_segmentation_rgb(red, POLICY)
        self.assertTrue(info["corrected"])
        self.assertEqual(info["bright_glass_rgb"], [250, 172, 155])
        self.assertTrue(np.all(out == 255))
        scant = np.full_like(white, [80, 44, 60])
        scant[50:56, 15:241] = [250, 172, 155]
        out, info = camera.prepare_segmentation_rgb(scant, POLICY)
        self.assertTrue(info["strong_cast"])
        self.assertLess(info["glass_fraction"], 0.04)
        self.assertFalse(info["corrected"])
        self.assertEqual(info["decision"], "review")
        self.assertIs(out, scant)
        for key in ("qualified", "settings_verified"):
            out, info = camera.prepare_segmentation_rgb(
                red, {**POLICY, key: False}
            )
            self.assertIs(out, red)
            self.assertEqual(info["decision"], "review")

    @staticmethod
    def baseline(path, destination, **kwargs):
        """Write a synthetic uncorrected analysis for the camera tests."""
        destination.mkdir()
        for name in ("mucosa_mask.png", "crypt_mask.png", "overlay.png"):
            Image.new("L", (512, 512), 0).save(destination / name)
        (destination / "crypt_components.csv").write_text(
            "component_id\n", encoding="utf-8"
        )
        return {
            "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "input_name": kwargs["display_name"] or path.name,
            "model_signature": "base-model",
            "source_mpp_x": 0.5,
            "source_mpp_y": 0.5,
            "mask_mpp_x": 0.5,
            "mask_mpp_y": 0.5,
            "scale_source": "provided",
            "mucosa_area_mm2": 0.02,
            "crypt_area_mm2": 0.0,
            "crypt_component_count": 0,
            "crypt_area_pct": 0.0,
            "measurement_status": "available",
            "injury": {"score_z": -0.5},
            "impc_epithelial_injury": {"score": 1.3},
            "qc_flags": ["no_detected_crypts"],
        }

    def test_native_masks_are_never_recomputed_on_tinted_images(self):
        """Review color without replacing the native crypt mask or grades."""
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            neutral = directory / "neutral.png"
            red = directory / "camera.png"
            Image.new("RGB", (512, 512), (247, 245, 246)).save(neutral)
            Image.new("RGB", (512, 512), (250, 172, 155)).save(red)
            with (
                patch.object(
                    camera, "load_camera_policy", return_value=POLICY
                ),
                patch.object(
                    camera.pipeline, "analyze", side_effect=self.baseline
                ) as core,
                patch.object(camera, "scale_color") as color_transform,
            ):
                a = camera.analyze(neutral, directory / "neutral", mpp=0.5)
                b = camera.analyze(
                    red, directory / "red", mpp=0.5, display_name="camera.jpg"
                )
            self.assertEqual(core.call_count, 2)
            color_transform.assert_not_called()
            self.assertEqual(a["model_signature"], b["model_signature"])
            self.assertEqual(b["camera_color"]["grade_decision"], "corrected")
            self.assertEqual(
                b["camera_color"]["segmentation_input"], "native_rgb"
            )
            self.assertFalse(b["camera_color"]["corrected"])
            self.assertEqual(b["measurement_status"], "review_color_cast")
            self.assertIn("strong_color_cast_review", b["qc_flags"])
            self.assertEqual(b["injury"], {"score_z": -0.5})
            self.assertEqual(b["impc_epithelial_injury"], {"score": 1.3})
            self.assertEqual(b["input_name"], "camera.jpg")
            for name in (
                "crypt_mask.png",
                "overlay.png",
                "crypt_components.csv",
            ):
                self.assertEqual(
                    (directory / "red" / name).read_bytes(),
                    (directory / "neutral" / name).read_bytes(),
                )
            saved = json.loads((directory / "red/summary.json").read_text())
            self.assertEqual(saved, b)

    def test_review_preserves_raw_and_failure_publishes_nothing(self):
        """Keep raw review values and prevent partial publication on
        failure.
        """
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            source = directory / "section.png"
            Image.new("RGB", (512, 512), (250, 172, 155)).save(source)
            with patch.object(
                camera.pipeline, "analyze", side_effect=self.baseline
            ):
                with patch.object(
                    camera,
                    "load_camera_policy",
                    return_value={**POLICY, "qualified": False},
                ):
                    result = camera.analyze(
                        source, directory / "review", mpp=0.5
                    )
                self.assertEqual(result["camera_color"]["decision"], "review")
                self.assertEqual(
                    result["crypt_area_pct"], result["raw_crypt_area_pct"]
                )
                self.assertIn("strong_color_cast_review", result["qc_flags"])
                self.assertEqual(
                    result["measurement_status"], "review_color_cast"
                )
                with (
                    patch.object(
                        camera, "load_camera_policy", return_value=POLICY
                    ),
                    patch.object(
                        camera,
                        "_assess_color",
                        side_effect=RuntimeError("inference failure"),
                    ),
                    self.assertRaisesRegex(RuntimeError, "inference failure"),
                ):
                    camera.analyze(source, directory / "failed", mpp=0.5)
                self.assertFalse((directory / "failed").exists())
                with self.assertRaisesRegex(ValueError, "new result"):
                    camera.analyze(source, directory / "review", mpp=0.5)
