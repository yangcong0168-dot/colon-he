"""Draw model boundaries in the colors used for the human reference images."""

import cv2
import numpy as np
from PIL import Image

CRYPT_RGB = (0, 210, 213)
MUCOSA_RGB = (255, 175, 0)


def outline_labels(mucosa, crypt):
    """Encode crypt edges as 1 and mucosal edges as 2 on the display grid."""
    labels = np.zeros(mucosa.shape, np.uint8)
    thickness = max(1, round(max(labels.shape) / 800))
    for mask, index in ((mucosa, 2), (crypt, 1)):
        contours, _ = cv2.findContours(
            mask.astype(np.uint8, copy=False),
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        # Draw crypts last, as in the human reference at shared boundaries.
        cv2.drawContours(labels, contours, -1, index, thickness)
    return labels


def outline_overlay(rgb, mucosa, crypt):
    """Paint both outlines while keeping their interiors visible on H&E."""
    labels = outline_labels(mucosa, crypt)
    overlay = rgb.copy()
    overlay[labels == 1] = CRYPT_RGB
    overlay[labels == 2] = MUCOSA_RGB
    return overlay


def outline_layer(mucosa, crypt):
    """Create a paletted PNG layer with transparent pixels away from edges."""
    layer = Image.fromarray(outline_labels(mucosa, crypt))
    layer.putpalette([0, 0, 0, *CRYPT_RGB, *MUCOSA_RGB])
    layer.info["transparency"] = 0
    return layer
