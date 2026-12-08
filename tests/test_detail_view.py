"""Check spatial and color alignment of the two tissue display layers."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from colon_he.detail_view import MAX_SIDE, write_detail_layers
from colon_he.web import create_app


class DetailView(unittest.TestCase):
    """Check review states, spatial registration and detail controls."""

    def test_zero_crypt_review_withholds_area_but_keeps_independent_grade(
        self,
    ):
        """Retain the epithelial score when the area needs review."""
        with tempfile.TemporaryDirectory() as work:
            key = "b" * 32
            output = Path(work) / key
            output.mkdir()
            summary = {
                "input_name": "example.png",
                "measurement_status": "review_no_detected_crypts",
                "qc_flags": [
                    "no_detected_crypts",
                    "review_no_detected_crypts",
                ],
                "crypt_area_pct": None,
                "crypt_area_mm2": 0.0,
                "mucosa_area_mm2": 0.75,
                "injury": {"band": None, "score_z": None},
                "impc_epithelial_injury": {
                    "grade": 2,
                    "score": 2.1,
                    "endpoint": "同鼠同张切片的上皮评分",
                },
            }
            (output / "summary.json").write_text(
                json.dumps(summary), encoding="utf-8"
            )
            with create_app(work).test_client() as client:
                html = client.get("/results/" + key).get_data(as_text=True)
            self.assertNotIn("0.000 / 0.750", html)
            self.assertEqual(html.count(">Needs review<"), 2)
            self.assertIn("2 / 3", html)
            self.assertIn(
                "the epithelial score for this section of the same mouse", html
            )
            self.assertNotIn("detail-zoom", html)
            summary.update(
                measurement_status="review_partial_field",
                crypt_area_mm2=0.2,
                unreviewed_crypt_area_pct=26.7,
                qc_flags=[
                    "strong_color_cast_review",
                    "partial_field_below_800um",
                ],
            )
            (output / "summary.json").write_text(
                json.dumps(summary), encoding="utf-8"
            )
            with create_app(work).test_client() as client:
                partial = client.get("/results/" + key).get_data(as_text=True)
            self.assertEqual(partial.count(">Needs review<"), 2)
            self.assertNotIn("0.200 / 0.750", partial)

    def test_scaled_layers_alignment_transparency_and_web_files(self):
        """Align anisotropic source pixels and serve registered masks."""
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            key = "a" * 32
            output = root / key
            output.mkdir()
            source = root / "input.png"
            rgb = np.full((600, 1350, 3), 246, np.uint8)
            rgb[200:280, 900:970] = (151, 85, 126)
            Image.fromarray(rgb).save(source)

            # Doubled horizontal resolution simulates non-square source pixels.
            mucosa = np.zeros((600, 2700), np.uint8)
            mucosa[125:450, 1000:2200] = 255
            glands = np.zeros_like(mucosa)
            glands[200:280, 1800:1940] = 255
            Image.fromarray(mucosa).save(output / "mucosa_mask.png")
            Image.fromarray(glands).save(output / "crypt_mask.png")
            summary = {
                "mask_size_px": [2700, 600],
                "mask_mpp_x": 0.5,
                "mask_mpp_y": 0.5,
                "input_sha256": hashlib.sha256(
                    source.read_bytes()
                ).hexdigest(),
                "input_name": "<section>.png",
                "overlay_palette": "human-reference-v1",
                "qc_flags": [],
                "crypt_area_pct": 5.0,
                "crypt_area_mm2": 0.05,
                "mucosa_area_mm2": 1.0,
                "injury": {"band": None, "score_z": None},
            }
            (output / "summary.json").write_text(
                json.dumps(summary), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "spatial calibration"):
                write_detail_layers(
                    source,
                    output,
                    summary | {"mask_mpp_x": 0.75},
                    mpp=(1, 0.5),
                )
            self.assertFalse((output / "detail").exists())
            write_detail_layers(source, output, summary, mpp=(1, 0.5))

            base = "/results/" + key
            with create_app(root).test_client() as client:
                with client.get(base) as response:
                    markup = response.get_data(as_text=True)
                    self.assertIn("detail-zoom", markup)
                    self.assertIn('style="opacity:1"', markup)
                    self.assertIn("&lt;section&gt;.png", markup)
                    self.assertNotIn("<script", markup)
                with client.get(base + "?zoom=225&opacity=0") as response:
                    self.assertEqual(response.status_code, 200)
                    markup = response.get_data(as_text=True)
                    self.assertIn('style="width:225%"', markup)
                    self.assertIn('style="opacity:0"', markup)
                    self.assertIn('id="detail-view" open=', markup)
                for query in ("zoom=3000", "opacity=bogus", "opacity=-5"):
                    with self.subTest(query=query):
                        self.assertEqual(
                            client.get(f"{base}?{query}").status_code, 400
                        )
                with client.get(base + "/detail/source.jpg") as response:
                    self.assertEqual(response.mimetype, "image/jpeg")
                    with Image.open(io.BytesIO(response.data)) as image:
                        self.assertEqual(image.size, (MAX_SIDE, 533))
                        np.testing.assert_allclose(
                            image.getpixel((1660, 215)), (151, 85, 126), atol=4
                        )
                with client.get(base + "/detail/labels.png") as response:
                    self.assertEqual(response.mimetype, "image/png")
                    with Image.open(io.BytesIO(response.data)) as image:
                        self.assertEqual(image.size, (MAX_SIDE, 533))
                        layer = image.convert("RGBA")
                        self.assertEqual(layer.getpixel((1660, 215))[3], 0)
                        self.assertIn(
                            (0, 210, 213, 255),
                            [
                                layer.getpixel((x, 215))
                                for x in range(1598, 1603)
                            ],
                        )
                        self.assertIn(
                            (255, 175, 0, 255),
                            [
                                layer.getpixel((x, 225))
                                for x in range(887, 892)
                            ],
                        )
                        self.assertEqual(layer.getpixel((40, 25))[3], 0)
                self.assertEqual(
                    client.get(base + "/detail/summary.json").status_code, 404
                )
                self.assertEqual(
                    client.get(base + "/source.jpg").status_code, 404
                )


if __name__ == "__main__":
    unittest.main()
