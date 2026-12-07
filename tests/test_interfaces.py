"""Check calibration, grading, mouse-level pooling and uploads."""

import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image
import tifffile

from colon_he.image_input import load_section
from colon_he.severity import band
from colon_he.statistics import (
    ordinal_summary,
    permutation_difference,
    summarize_experiment,
)
from colon_he.web import create_app, RESULT_FILES


class ImageContract(unittest.TestCase):
    """Check image loading, physical calibration and accepted color modes."""

    def test_color_input_and_opt_in_calibration(self):
        """Use explicit or opt-in scales and reject grayscale exports."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "histology.png"
            Image.new("RGB", (600, 550), "pink").save(path, dpi=(300, 300))
            with self.assertRaisesRegex(ValueError, "pixel scale"):
                load_section(path)
            sample = load_section(path, fallback_mpp=0.5)
            self.assertEqual(sample.rgb.shape, (550, 600, 3))
            self.assertEqual(sample.scale_source, "assumed_profile")
            sample = load_section(path, mpp=(0.7, 0.8))
            self.assertEqual(sample.rgb.shape, (880, 840, 3))
            Image.new("L", (600, 600)).save(path)
            with self.assertRaisesRegex(ValueError, "color"):
                load_section(path, mpp=0.5)

    def test_ome_microscope_scale_and_conflicts(self):
        """Read anisotropic OME scales and detect conflicting overrides."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "calibrated.ome.tif"
            tifffile.imwrite(
                path,
                np.full((600, 800, 3), 210, np.uint8),
                photometric="rgb",
                metadata={
                    "axes": "YXS",
                    "PhysicalSizeX": 0.6,
                    "PhysicalSizeY": 0.75,
                    "PhysicalSizeXUnit": "µm",
                    "PhysicalSizeYUnit": "µm",
                },
            )
            sample = load_section(path)
            self.assertEqual(sample.scale_source, "OME")
            self.assertEqual(sample.rgb.shape, (900, 960, 3))
            with self.assertRaisesRegex(ValueError, "disagrees"):
                load_section(path, 0.5)

    def test_multiframe_is_not_one_section(self):
        """Reject multiframe TIFFs in a single-section workflow."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "stack.tif"
            image = Image.new("RGB", (600, 600))
            image.save(path, save_all=True, append_images=[image])
            with self.assertRaisesRegex(ValueError, "one RGB"):
                load_section(path, 0.5)


class MouseContract(unittest.TestCase):
    """Check grading and aggregation at the independent mouse level."""

    def test_relative_bands_and_order(self):
        """Check score cutoffs, exact ordinal agreement and permutations."""
        self.assertEqual(
            [band(x) for x in (-0.501, -0.5, 0, 0.5, 0.501)],
            [
                "lower",
                "intermediate",
                "intermediate",
                "intermediate",
                "higher",
            ],
        )
        summary = ordinal_summary([-1, 0, 1], [-1, 0, 1])
        self.assertEqual(summary["quadratic_weighted_kappa"], 1)
        self.assertEqual(summary["band_accuracy"], 1)
        d, p, _, permutations = permutation_difference([1, 2, 3], [4, 5, 6])
        self.assertEqual((d, p, permutations), (3.0, 0.1, 20))

    def test_mouse_area_pooling_and_duplicate_rejection(self):
        """Pool areas within mice and reject repeated source pixels."""
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            listing = folder / "sections.csv"
            listing.write_text(
                "mouse_id,group,result_json\n001,A,a.json\n001,A,b.json\n",
                encoding="utf-8",
            )
            for name, area, denom in [("a", 1.0, 2.0), ("b", 1.0, 8.0)]:
                (folder / (name + ".json")).write_text(
                    json.dumps(
                        dict(
                            input_sha256=name,
                            model_signature="v",
                            measurement_status="available",
                            crypt_area_mm2=area,
                            mucosa_area_mm2=denom,
                            injury={"score_z": 1.0},
                        )
                    ),
                    encoding="utf-8",
                )
            result = summarize_experiment(listing, folder / "out")
            self.assertEqual(result["groups"]["A"]["mean_pct"], 20.0)
            with (folder / "out/mice.csv").open(
                encoding="utf-8-sig", newline=""
            ) as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["n_sections"], "2")
            with listing.open("a", encoding="utf-8") as stream:
                stream.write("002,B,a.json\n")
            with self.assertRaisesRegex(ValueError, "more than once"):
                summarize_experiment(listing, folder / "other")


class WebContract(unittest.TestCase):
    """Exercise a complete single-ring upload and its result downloads."""

    def test_upload_results_and_archive(self):
        """Check filename handling, rendered measurements and archive files."""

        def predict(input_path, out, *, display_name, mpp, fallback_mpp):
            """Write a calibrated test result for the uploaded image."""
            self.assertTrue(input_path.exists())
            self.assertEqual(
                (display_name, mpp, fallback_mpp), ("slide.png", 0.5, None)
            )
            out.mkdir()
            for name in RESULT_FILES:
                (out / name).write_bytes(b"test")
            (out / "summary.json").write_text(
                json.dumps(
                    dict(
                        input_name=display_name,
                        crypt_area_pct=25.0,
                        crypt_area_mm2=0.5,
                        mucosa_area_mm2=2.0,
                        injury={"band": "intermediate", "score_z": 0.1},
                        qc_flags=[],
                    )
                ),
                encoding="utf-8",
            )

        with tempfile.TemporaryDirectory() as temp:
            app = create_app(temp, analyzer=predict)
            app.testing = True
            with app.test_client() as browser:
                reply = browser.post(
                    "/analyze",
                    data={
                        "image": (io.BytesIO(b"x"), "folder/slide.png"),
                        "mpp": ".5",
                    },
                )
                self.assertEqual(reply.status_code, 303)
                page = browser.get(reply.location)
                self.assertIn("25.0%", page.get_data(as_text=True))
                self.assertIn("Intermediate", page.get_data(as_text=True))
                archive = browser.get(reply.location + "/results.zip")
                with zipfile.ZipFile(io.BytesIO(archive.data)) as contents:
                    self.assertEqual(
                        set(contents.namelist()), set(RESULT_FILES)
                    )
                self.assertEqual(
                    browser.get(reply.location + "/secret.txt").status_code,
                    404,
                )
                self.assertEqual(
                    browser.post("/analyze", data={}).status_code, 400
                )


if __name__ == "__main__":
    unittest.main()
