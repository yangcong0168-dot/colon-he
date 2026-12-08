"""Check that saved prediction outlines match the human-reference colors."""

import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from colon_he.detail_view import write_detail_layers
from colon_he.pipeline import preview


class OutlineColors(unittest.TestCase):
    """Exercise both renderers using the same tissue ring."""

    def setUp(self):
        """Build a gland inside a mucosal ring with a central lumen."""
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.rgb = np.full((512, 512, 3), (182, 120, 154), dtype=np.uint8)
        self.mucosa = np.zeros((512, 512), dtype=np.uint8)
        self.mucosa[50:460, 50:460] = 255
        self.mucosa[190:320, 190:320] = 0
        self.crypt = np.zeros_like(self.mucosa)
        self.crypt[100:155, 100:155] = 255

    def assert_outline_colors(self, rendered):
        """Check exact stroke colors at crypt, outer mucosa and lumen edges."""
        for x, y, color in (
            (100, 125, (0, 210, 213)),
            (50, 250, (255, 175, 0)),
            (190, 250, (255, 175, 0)),
        ):
            with self.subTest(x=x, y=y):
                patch = rendered[y - 2 : y + 3, x - 2 : x + 3]
                self.assertTrue(np.any(np.all(patch == color, axis=-1)))

    def test_overview_shows_colored_edges_and_preserves_he(self):
        """Check the saved overview's original and outlined panels."""
        path = self.root / "overlay.png"
        preview(self.rgb, self.mucosa, self.crypt, path)
        with Image.open(path) as image:
            frame = np.asarray(image.convert("RGB"))
        height, width = self.mucosa.shape
        original = frame[-height:, :width]
        outlined = frame[-height:, -width:]
        np.testing.assert_array_equal(original, self.rgb)
        self.assert_outline_colors(outlined)
        for y, x in [(125, 125), (80, 80), (250, 250), (20, 20)]:
            np.testing.assert_array_equal(outlined[y, x], self.rgb[y, x])

    def test_detail_shows_only_opaque_outlines_on_transparent_background(self):
        """Inspect the indexed download after conversion to browser RGBA."""
        source = self.root / "raw.png"
        Image.fromarray(self.rgb).save(source)
        Image.fromarray(self.mucosa).save(self.root / "mucosa_mask.png")
        Image.fromarray(self.crypt).save(self.root / "crypt_mask.png")
        summary = {
            "mask_size_px": [512, 512],
            "mask_mpp_x": 0.5,
            "mask_mpp_y": 0.5,
            "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
        write_detail_layers(source, self.root, summary, mpp=0.5)
        with Image.open(self.root / "detail" / "labels.png") as image:
            self.assertEqual(image.mode, "P")
            rgba = np.asarray(image.convert("RGBA"))
        self.assert_outline_colors(rgba[:, :, :3])
        for color in [(0, 210, 213), (255, 175, 0)]:
            matching = np.all(rgba[:, :, :3] == color, axis=-1)
            self.assertTrue(np.all(rgba[:, :, 3][matching] == 255))
        for y, x in [(125, 125), (80, 80), (250, 250), (20, 20)]:
            self.assertEqual(rgba[y, x, 3], 0)
