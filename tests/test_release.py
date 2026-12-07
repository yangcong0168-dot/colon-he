"""Guard thresholds, score preservation and publication without private
temporary permissions.
"""

import hashlib
import json
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from colon_he import release


def result(mucosa=0.998, glass=0.06, stable=True, partial=False):
    """Build a mask-area and glass-fraction fixture for structural review."""
    return {
        "mask_size_px": [2000, 2000],
        "mask_mpp_x": 0.5,
        "mask_mpp_y": 0.5,
        "mucosa_area_mm2": mucosa,
        "crypt_area_mm2": 0.0,
        "crypt_area_pct": 0.0,
        "measurement_status": "review_partial_field"
        if partial
        else "available",
        "image_quality": {"partial_field": partial},
        "camera_color": {"stable_glass": stable, "glass_fraction": glass},
        "model_signature": "baseline-public",
        "qc_flags": [],
        "injury": {"score_z": 0.2},
        "impc_epithelial_injury": {"score": 2.3, "grade": 2},
    }


class StructuralReview(unittest.TestCase):
    """Check the public release rules for implausible mucosal extent."""

    def test_flag_only_when_all_criteria_hold(self):
        """Require all area, glass, and field criteria for a structural
        flag.
        """
        cases = [
            ((0.998, 0.06, True, False), True),
            ((0.95, 0.10, True, False), False),
            ((0.951, 0.10, True, False), True),
            ((0.94, 0.35, True, False), False),
            ((0.999, 0.0499, True, False), False),
            ((0.998, 0.21, False, False), False),
            ((0.998, 0.10, True, True), False),
        ]
        signatures = set()
        for args, expected in cases:
            record = result(*args)
            grades = (
                record["injury"].copy(),
                record["impc_epithelial_injury"].copy(),
            )
            raw = record["crypt_area_pct"]
            release._check_extent(record)
            self.assertEqual(
                record["structural_qc"]["review_triggered"], expected
            )
            self.assertEqual(
                (record["injury"], record["impc_epithelial_injury"]), grades
            )
            if expected:
                self.assertIsNone(record["crypt_area_pct"])
                self.assertEqual(record["unreviewed_crypt_area_pct"], raw)
                self.assertEqual(
                    record["measurement_status"], "review_mucosa_extent"
                )
                self.assertEqual(record["mucosa_area_mm2"], args[0])
            else:
                self.assertEqual(record["crypt_area_pct"], raw)
            signatures.add(record["model_signature"])
        self.assertEqual(len(signatures), 1)

    @staticmethod
    def private_result(path, stage, **options):
        """Write private inference artifacts for the atomic publication
        test.
        """
        stage.mkdir(mode=0o700)
        record = result()
        record["impc_epithelial_injury"]["endpoint"] = "同鼠同张切片的上皮评分"
        record["input_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (stage / "summary.json").write_text(json.dumps(record))
        (stage / "crypt_mask.png").write_bytes(b"unchanged artifact bytes")
        (stage / "nested").mkdir(mode=0o700)
        (stage / "nested" / "coords.csv").write_bytes(b"x,y\n1,2\n")
        return record

    def test_artifact_bytes_atomic_cleanup_and_standard_parent_modes(self):
        """Check artifact bytes, cleanup, and inherited access after
        publication.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / "ordinary"
            reference.mkdir()
            (reference / "ordinary-file").write_bytes(b"test")
            source = root / "input.png"
            source.write_bytes(b"synthetic")
            dest = root / "result"
            with patch.object(
                release.analysis, "analyze", side_effect=self.private_result
            ):
                record = release.analyze(source, dest, mpp=0.5)
                with self.assertRaisesRegex(ValueError, "already exists"):
                    release.analyze(source, dest)
                with (
                    patch.object(
                        release,
                        "_copy_contents",
                        side_effect=OSError("copy failure"),
                    ),
                    self.assertRaisesRegex(OSError, "copy failure"),
                ):
                    release.analyze(source, root / "failed")
            self.assertEqual(
                sorted(path.name for path in root.iterdir()),
                ["input.png", "ordinary", "result"],
            )
            self.assertEqual(
                (dest / "crypt_mask.png").read_bytes(),
                b"unchanged artifact bytes",
            )
            self.assertEqual(
                (dest / "nested" / "coords.csv").read_bytes(), b"x,y\n1,2\n"
            )
            self.assertEqual(
                json.loads((dest / "summary.json").read_text()), record
            )
            self.assertEqual(
                record["impc_epithelial_injury"]["endpoint"],
                "the epithelial score for this section of the same mouse",
            )
            self.assertEqual(
                stat.S_IMODE(dest.stat().st_mode),
                stat.S_IMODE(reference.stat().st_mode),
            )
            self.assertEqual(
                stat.S_IMODE((dest / "crypt_mask.png").stat().st_mode),
                stat.S_IMODE((reference / "ordinary-file").stat().st_mode),
            )
