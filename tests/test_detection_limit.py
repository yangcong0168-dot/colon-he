"""Distinguish an empty crypt prediction from a quantitative observation
of tissue loss.
"""

import unittest

from colon_he.release import check_detection


class DetectionLimit(unittest.TestCase):
    """Exercise release rules for empty masks and unsupported illumination."""

    def test_zero_and_other_review_reasons_are_traceable(self):
        """Preserve the reason and audit fraction for zero crypt detections."""
        cases = (
            ("available", 1.0, 0.0, "review_no_detected_crypts"),
            ("available", 1.0, 0.2, "available"),
            ("review_mucosa_extent", 1.0, 0.0, "review_mucosa_extent"),
            ("no_detected_mucosa", 0.0, 0.0, "no_detected_mucosa"),
        )
        signatures = set()
        for before, mu, cr, after in cases:
            area = 100 * cr / mu if mu and before == "available" else None
            record = dict(
                measurement_status=before,
                mucosa_area_mm2=mu,
                crypt_area_mm2=cr,
                crypt_area_pct=area,
                model_signature="v1",
                qc_flags=[],
                impc_epithelial_injury={"score": 2.37, "grade": 2},
            )
            check_detection(record)
            self.assertEqual(record["measurement_status"], after)
            self.assertEqual(
                record["impc_epithelial_injury"], {"score": 2.37, "grade": 2}
            )
            if after == "review_no_detected_crypts":
                self.assertIsNone(record["crypt_area_pct"])
                self.assertEqual(record["unreviewed_crypt_area_pct"], 0.0)
            else:
                self.assertEqual(record["crypt_area_pct"], area)
            signatures.add(record["model_signature"])
            with self.assertRaises(ValueError):
                check_detection(record)
        self.assertEqual(len(signatures), 1)

    def test_unsupported_photometry_preserves_only_the_audit_percentage(self):
        """Withhold the public fraction when the image color lacks support."""
        record = dict(
            measurement_status="review_color_cast",
            mucosa_area_mm2=2.0,
            crypt_area_mm2=0.5,
            crypt_area_pct=25.0,
            model_signature="v1",
            qc_flags=[],
        )
        check_detection(record)
        self.assertEqual(record["measurement_status"], "review_color_cast")
        self.assertIsNone(record["crypt_area_pct"])
        self.assertEqual(record["unreviewed_crypt_area_pct"], 25.0)

    def test_partial_field_preserves_the_earlier_color_disposition(self):
        """Keep the acquisition decision when a field also fails the size
        check.
        """
        from colon_he.analysis import _public_scores

        for decision, status, expected in [
            ("review", "review_color_cast", None),
            ("unchanged", "available", 25.0),
        ]:
            record = dict(
                measurement_status=status,
                mucosa_area_mm2=2.0,
                crypt_area_mm2=0.5,
                crypt_area_pct=25.0,
                model_signature="example",
                qc_flags=[],
                camera_color={"decision": decision},
                source_size_px=(1300, 1000),
                source_mpp_x=0.5,
                source_mpp_y=0.5,
                injury={"band": "lower", "score_z": -1.0},
                impc_epithelial_injury={"score": 0.1, "grade": 0},
            )
            record["image_quality"] = {}
            _public_scores(record, record["image_quality"])
            check_detection(record)
            self.assertEqual(
                record["measurement_status"], "review_partial_field"
            )
            self.assertIsNone(record["impc_epithelial_injury"]["grade"])
            self.assertEqual(record["crypt_area_pct"], expected)
            if decision == "review":
                self.assertEqual(record["unreviewed_crypt_area_pct"], 25.0)
                self.assertEqual(
                    record["crypt_detection_review"][
                        "fraction_withheld_reason"
                    ],
                    "unsupported_color_in_partial_field",
                )
            else:
                self.assertNotIn("unreviewed_crypt_area_pct", record)
