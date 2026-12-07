"""Boundary and image-leakage checks for the independent grading workflow."""

import unittest

import numpy as np

from colon_he.impc import corrected_frame, model_scores


class IndependentGrade(unittest.TestCase):
    """Check image preprocessing and the IMPC ordinal score model."""

    def test_uniform_empty_glass_abstains(self):
        """Require abstention for a field containing only uniform glass."""
        glass = np.full((256, 384, 3), [250, 170, 155], np.uint8)
        with self.assertRaisesRegex(ValueError, "Insufficient stained tissue"):
            corrected_frame(glass)

    def test_instrument_text_is_removed_before_features(self):
        """Exclude the instrument annotation before computing image
        features.
        """
        frame = np.full((224, 320, 3), 235, np.uint8)
        frame[45:160, 60:215] = [120, 80, 140]
        marked = frame.copy()
        marked[205:212, 284:302] = 0
        clean = corrected_frame(frame)
        contaminated = corrected_frame(marked)
        for a, b in zip(clean, contaminated):
            np.testing.assert_array_equal(a, b)

    def test_ordinal_neural_axis(self):
        """Check the grade ordering and shape of ordinal model predictions."""
        m = {
            "kind": "ordinal_neural",
            "center": [0.0],
            "scale": [1.0],
            "hidden": [[1.0]],
            "hidden_bias": [0.0],
            "axis": [[2.0]],
            "axis_bias": [0.0],
        }
        scores = model_scores([[-1.0], [0.0], [1.0]], m)
        self.assertTrue(np.all(np.diff(scores) > 0))
        self.assertAlmostEqual(scores[1], 1.5)
        self.assertTrue(np.all((0 <= scores) & (scores <= 3)))


if __name__ == "__main__":
    unittest.main()
