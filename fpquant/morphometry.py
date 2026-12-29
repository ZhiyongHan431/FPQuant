"""Pattern-specific core–delta measurements in the input image coordinate system."""

from dataclasses import dataclass
from math import hypot
from typing import Optional, Tuple

import numpy as np

from .measurements import (
    Coordinate, Point, WhorlGeometry, _check_image, _crossings,
    _mm_per_pixel, _ridges, _whorl_geometry,
)


# Landmark indices in left-to-right order under the original scan convention.
# First tuple: cores. Second tuple: deltas.
_ROLES = {
    1: ((0,), ()),
    2: ((0,), ()),
    3: ((0,), (1,)),
    4: ((1,), (0,)),
    5: ((1,), (0, 2)),
    6: ((1, 2), (0, 3)),
}
_NAMES = ("simple arch", "tented arch", "loop", "loop", "simple whorl", "double whorl")


@dataclass(frozen=True)
class Segment:
    core: Point
    delta: Point
    ridge_count: int
    length_px: int
    length_mm: Optional[float] = None

    @property
    def spacing_px(self) -> Optional[float]:
        """Legacy pixel spacing along a core–delta line with at least one crossing."""
        if self.ridge_count == 0:
            return None
        return round(self.length_px / self.ridge_count, 2)


@dataclass(frozen=True)
class Phenotype:
    pattern: int
    name: str
    segments: Tuple[Segment, ...]
    cores: Tuple[Coordinate, ...] = ()
    deltas: Tuple[Coordinate, ...] = ()
    geometry: Tuple[Optional[WhorlGeometry], ...] = ()

    @property
    def ridge_counts(self) -> Tuple[int, ...]:
        """An arch has no core–delta segment and a conventional count of zero."""
        if self.pattern in (1, 2):
            return (0,)
        return tuple(segment.ridge_count for segment in self.segments)


def _check_pattern(pattern):
    if (isinstance(pattern, bool) or not isinstance(pattern, (int, np.integer))
            or pattern not in _ROLES):
        raise ValueError("Expected an integer pattern code from 1 to 6.")
    return int(pattern)


def _ordered_points(landmarks, pattern, shape):
    count = sum(map(len, _ROLES[pattern]))
    points = np.asarray(landmarks)
    if count == 1 and points.shape in ((0,), (0, 2)):
        return ()
    if (points.shape != (count, 2) or points.dtype.kind not in "iuf"
            or not np.isfinite(points).all()):
        raise ValueError(f"Expected {count} finite (x, y) coordinate pairs.")
    height, width = shape
    if (points < 0).any() or (points >= [width, height]).any():
        raise ValueError("Landmarks must lie within the image.")
    if len({(int(x), int(y)) for x, y in points}) != count:
        raise ValueError("Landmarks must occupy distinct pixels.")
    if len({float(x) for x, _ in points}) != count:
        raise ValueError("Tied x coordinates make the landmark roles ambiguous.")
    return tuple(sorted(((float(x), float(y)) for x, y in points), key=lambda p: p[0]))


def _measure(ridges, core, delta, scale):
    # Preserve the original integer line rasterization for counts and spacing.
    start = (int(core[0]), int(core[1]))
    end = (int(delta[0]), int(delta[1]))
    count = _crossings(ridges, start, end)
    length_px = int(hypot(end[0] - start[0], end[1] - start[1]))
    length_mm = None
    if scale is not None:
        length_mm = scale * hypot(delta[0] - core[0], delta[1] - core[1])
    return Segment(start, end, count, length_px, length_mm)


def quantify(image: np.ndarray, pattern: int, landmarks=(), *, hand=None,
             ppi=None) -> Phenotype:
    """Measure an upright scan from unordered (x, y) points in the input image.

    Supply 1 point for arches, 2 for loops, 3 for simple whorls and 4 for
    double whorls. An arch without a supplied core still has a count of zero.
    Use the effective resolution of this image in pixels per inch for mm.
    """
    _check_image(image)
    pattern = _check_pattern(pattern)
    if hand not in (None, "left", "right"):
        raise ValueError("hand must be 'left', 'right' or None.")
    scale = None if ppi is None else _mm_per_pixel(ppi)
    points = _ordered_points(landmarks, pattern, image.shape)
    name = _NAMES[pattern - 1]
    if pattern in (1, 2):
        return Phenotype(pattern, name, (), cores=points)
    if pattern in (3, 4) and hand is not None:
        ulnar = (pattern == 3) == (hand == "left")
        name = "ulnar loop" if ulnar else "radial loop"

    core_ids, delta_ids = _ROLES[pattern]
    cores = tuple(points[i] for i in core_ids)
    deltas = tuple(points[i] for i in delta_ids)
    ridges = _ridges(image)
    segments = tuple(_measure(ridges, c, d, scale) for c in cores for d in deltas)
    geometry = ()
    if len(deltas) == 2:
        geometry = tuple(_whorl_geometry(c, *deltas) for c in cores)
    return Phenotype(pattern, name, segments, cores, deltas, geometry)


def predict(image: np.ndarray, classifier, detector, *, hand=None, ppi=None,
            detect_arch=True) -> Phenotype:
    """Run all three stages. Explicitly disable arch localization for count-only use."""
    _check_image(image)
    if not isinstance(detect_arch, (bool, np.bool_)):
        raise ValueError("detect_arch must be a boolean.")
    pattern = _check_pattern(classifier(image))
    if pattern in (1, 2) and not detect_arch:
        return quantify(image, pattern, hand=hand, ppi=ppi)
    points = detector(image, pattern)
    result = quantify(image, pattern, points, hand=hand, ppi=ppi)
    if not result.cores:
        raise ValueError("Expected the detector to return one arch core.")
    return result
