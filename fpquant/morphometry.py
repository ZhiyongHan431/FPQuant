"""Core–delta ridge measurements in the coordinate system of the input image."""

from dataclasses import dataclass
from math import hypot
from typing import Optional, Tuple

import cv2
import numpy as np


Point = Tuple[int, int]

# Indices refer to landmarks ordered from left to right in the scan.
# Each pair specifies (core, delta). Whorl measurements use core-major order.
_PAIRS = {
    1: (),
    2: (),
    3: ((0, 1),),
    4: ((1, 0),),
    5: ((1, 0), (1, 2)),
    6: ((1, 0), (1, 3), (2, 0), (2, 3)),
}
_NAMES = ("simple arch", "tented arch", "loop", "loop", "simple whorl", "double whorl")


@dataclass(frozen=True)
class Segment:
    core: Point
    delta: Point
    ridge_count: int
    length_px: int

    @property
    def spacing_px(self) -> Optional[float]:
        """Mean pixels per counted ridge along this segment."""
        if self.ridge_count == 0:
            return None
        return round(self.length_px / self.ridge_count, 2)


@dataclass(frozen=True)
class Phenotype:
    pattern: int
    name: str
    segments: Tuple[Segment, ...]

    @property
    def ridge_counts(self) -> Tuple[int, ...]:
        """An arch has no core–delta segment and a conventional count of zero."""
        if self.pattern in (1, 2):
            return (0,)
        return tuple(segment.ridge_count for segment in self.segments)


def _check_image(image):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 2 or not image.size):
        raise ValueError("Expected a nonempty 2-D uint8 grayscale image.")


def _check_pattern(pattern):
    if (isinstance(pattern, bool) or not isinstance(pattern, (int, np.integer))
            or pattern not in _PAIRS):
        raise ValueError("Expected an integer pattern code from 1 to 6.")
    return int(pattern)


def _ordered_points(landmarks, pattern, shape):
    count = (0, 0, 2, 2, 3, 4)[pattern - 1]
    points = np.asarray(landmarks)
    if not count and points.shape in ((0,), (0, 2)):
        return []
    if (points.shape != (count, 2) or points.dtype.kind not in "iuf"
            or not np.isfinite(points).all()):
        raise ValueError(f"Expected {count} finite (x, y) coordinate pairs.")
    height, width = shape
    if (points < 0).any() or (points >= [width, height]).any():
        raise ValueError("Landmarks must lie within the image.")
    pixels = [(int(x), int(y)) for x, y in points]
    if len(set(pixels)) != count:
        raise ValueError("Landmarks must occupy distinct pixels.")
    return sorted(pixels, key=lambda xy: xy[0])


def _measure(ridges, core, delta):
    # Each 8-connected foreground component on the line is one crossing.
    line = np.zeros_like(ridges)
    cv2.line(line, core, delta, 1, thickness=1, lineType=cv2.LINE_8)
    n_labels, _ = cv2.connectedComponents(ridges & line, connectivity=8)
    length = int(hypot(delta[0] - core[0], delta[1] - core[1]))
    return Segment(core, delta, n_labels - 1, length)


def quantify(image: np.ndarray, pattern: int, landmarks=(), *, hand=None) -> Phenotype:
    """Measure an upright scan from unordered (x, y) landmarks in pixel units.

    Supply 0 points for arches, 2 for loops, 3 for simple whorls and 4 for
    double whorls. Hand laterality disambiguates radial and ulnar loops.
    """
    _check_image(image)
    pattern = _check_pattern(pattern)
    if hand not in (None, "left", "right"):
        raise ValueError("hand must be 'left', 'right' or None.")
    points = _ordered_points(landmarks, pattern, image.shape)
    name = _NAMES[pattern - 1]
    if not points:
        return Phenotype(pattern, name, ())
    if pattern in (3, 4) and hand is not None:
        ulnar = (pattern == 3) == (hand == "left")
        name = "ulnar loop" if ulnar else "radial loop"
    smooth = cv2.GaussianBlur(image, (3, 3), 0)
    ridges = (smooth <= 128).astype(np.uint8)
    segments = tuple(_measure(ridges, points[c], points[d]) for c, d in _PAIRS[pattern])
    return Phenotype(pattern, name, segments)


def predict(image: np.ndarray, classifier, detector, *, hand=None) -> Phenotype:
    """Run the three stages with reusable, caller-supplied inference models."""
    _check_image(image)
    pattern = _check_pattern(classifier(image))
    points = () if pattern in (1, 2) else detector(image, pattern)
    return quantify(image, pattern, points, hand=hand)
