"""Check physical field limits and transparent image handling."""

from pathlib import Path
import tempfile
import unittest

from PIL import Image

from colon_he.image_input import load_section


class ImageInputTests(unittest.TestCase):
    """Exercise the public loader without model weights or real slides."""

    def test_minimum_calibrated_field(self):
        """Accept a 256 µm field and reject one just below the limit."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "section.png"
            Image.new("RGB", (512, 512), "pink").save(path)
            section = load_section(path, mpp=0.5)
            self.assertEqual(section.rgb.shape, (512, 512, 3))
            Image.new("RGB", (511, 512), "pink").save(path)
            with self.assertRaisesRegex(ValueError, "smaller than 256"):
                load_section(path, mpp=0.5)

    def test_invalid_pixel_scales(self):
        """Reject non-finite and out-of-range physical calibration."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "section.png"
            Image.new("RGB", (512, 512), "pink").save(path)
            for scale in (0, -0.5, 0.01, 8.1, float("nan"), float("inf")):
                with self.subTest(scale=scale):
                    with self.assertRaisesRegex(ValueError, "pixel size"):
                        load_section(path, mpp=scale)

    def test_transparent_pixels_are_composited_on_white(self):
        """Preserve opaque stain colors and avoid black transparency."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "section.png"
            image = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
            image.putpixel((10, 20), (180, 80, 140, 255))
            image.save(path)
            section = load_section(path, mpp=0.5)
            self.assertEqual(tuple(section.rgb[0, 0]), (255, 255, 255))
            self.assertEqual(tuple(section.rgb[20, 10]), (180, 80, 140))

    def test_unsupported_extension(self):
        """Reject unrelated file types before attempting image decoding."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "section.txt"
            path.write_text("not an image", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Supported formats"):
                load_section(path, mpp=0.5)


if __name__ == "__main__":
    unittest.main()
