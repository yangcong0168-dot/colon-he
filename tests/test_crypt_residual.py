"""Exercise the calibrated crypt correction at native image coordinates."""

import unittest
from unittest.mock import patch

import numpy as np

from colon_he import crypt_residual


class CryptResidualTest(unittest.TestCase):
    """Verify alignment, native prior probabilities and input checks."""

    def test_zero_correction_preserves_native_landmarks(self):
        """A zero logit correction preserves the original gland locations."""
        rgb = np.zeros((47, 65, 3), np.uint8)
        scores = np.zeros(rgb.shape[:2], np.uint8)
        scores[12:19, 34:45] = 230
        with (
            patch.object(
                crypt_residual, "_settings", return_value=(None, 0.55)
            ),
            patch.object(
                crypt_residual,
                "_residual_field",
                return_value=np.zeros((24, 32), np.float32),
            ),
        ):
            result = crypt_residual.predict_crypt_mask(rgb, scores, 0.5)
        np.testing.assert_array_equal(result, scores > 0)

    def test_shape_and_scale_checks(self):
        """Reject a misaligned prior or a missing physical scale."""
        rgb = np.zeros((30, 41, 3), np.uint8)
        wrong = np.zeros((41, 30), np.uint8)
        with self.assertRaises(ValueError):
            crypt_residual._pack(rgb, wrong, 0.5)
        with self.assertRaises(ValueError):
            crypt_residual._pack(rgb, wrong.T, float("nan"))
