"""Reference measurements from Table 1, with explicit spatial calibration."""

from dataclasses import dataclass
from math import atan2, degrees, hypot, isfinite
from numbers import Real
from typing import Optional, Tuple

import cv2
import numpy as np


Point = Tuple[int, int]
Coordinate = Tuple[float, float]


def _check_image(image):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 2 or not image.size):
        raise ValueError("Expected a nonempty 2-D uint8 grayscale image.")


def _mm_per_pixel(ppi):
    if isinstance(ppi, bool) or not isinstance(ppi, Real) or ppi <= 0:
        raise ValueError("Provide a positive, finite resolution in pixels per inch.")
    try:
        scale = 25.4 / float(ppi)
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError("Resolution is outside the supported numeric range.") from exc
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Provide a positive, finite resolution in pixels per inch.")
    return scale


def _ridges(image):
    return cv2.GaussianBlur(image, (3, 3), 0) <= 128


def _pixel(point, shape):
    coords = np.asarray(point)
    if coords.shape != (2,) or coords.dtype.kind not in "iu":
        raise ValueError("Expected an integer pixel location (x, y).")
    x, y = map(int, coords)
    if not (0 <= x < shape[1] and 0 <= y < shape[0]):
        raise ValueError("Measurement region extends beyond the image.")
    return x, y


def _count_components(mask):
    """Iterative eight-neighbour DFS on a disposable binary line mask."""
    # Padding gives every visited pixel eight valid neighbours.
    foreground = np.pad(mask, 1, mode="constant")
    rows, cols = np.nonzero(foreground)
    count = 0
    for row, col in zip(rows.tolist(), cols.tolist()):
        if not foreground[row, col]:
            continue
        count += 1
        foreground[row, col] = False
        stack = [(row, col)]
        while stack:
            y, x = stack.pop()
            for j in range(y - 1, y + 2):
                for i in range(x - 1, x + 2):
                    if foreground[j, i]:
                        foreground[j, i] = False
                        stack.append((j, i))
    return count


def _crossings(ridges, start, end):
    """Count ridge intersections on a one-pixel segment in its bounding box."""
    x0, y0 = start
    x1, y1 = end
    left, right = sorted((x0, x1))
    top, bottom = sorted((y0, y1))
    roi = ridges[top:bottom + 1, left:right + 1]
    line = np.zeros(roi.shape, dtype=np.uint8)
    cv2.line(line, (x0 - left, y0 - top), (x1 - left, y1 - top), 1,
             thickness=1, lineType=cv2.LINE_8)
    return _count_components(roi & line)


@dataclass(frozen=True)
class RidgeDensity:
    """Diagonal ridge count in a nominal 5 mm square and its area-normalized value."""

    count_per_25_mm2: int

    @property
    def ridges_per_mm2(self) -> float:
        return self.count_per_25_mm2 / 25.0


def ridge_density(image: np.ndarray, top_left: Point, *, ppi: float,
                  diagonal: str = "descending") -> RidgeDensity:
    """Measure RD along one diagonal of a caller-selected 5 × 5 mm square.

    Image coordinates increase rightward and downward. Descending goes from
    the top left to the bottom right. The other direction is ascending.
    """
    _check_image(image)
    x, y = _pixel(top_left, image.shape)
    side = round(5.0 / _mm_per_pixel(ppi))
    if side < 2:
        raise ValueError("A 5 mm side must cover at least two pixels.")
    right, bottom = x + side - 1, y + side - 1
    if right >= image.shape[1] or bottom >= image.shape[0]:
        raise ValueError("The full 5 mm square must fit inside the image.")
    if diagonal == "descending":
        start, end = (x, y), (right, bottom)
    elif diagonal == "ascending":
        start, end = (x, bottom), (right, y)
    else:
        raise ValueError("diagonal must be 'ascending' or 'descending'.")
    return RidgeDensity(_crossings(_ridges(image), start, end))


def mprb_mm(image: np.ndarray, start: Point, end: Point, *, ppi: float) -> float:
    """Mean breadth of complete ridge–furrow pairs on a calibrated transect.

    Select furrow centres as endpoints and a line normal to local ridge flow.
    The caller establishes orientation and verifies the absence of minutiae.
    """
    _check_image(image)
    scale = _mm_per_pixel(ppi)
    start, end = _pixel(start, image.shape), _pixel(end, image.shape)
    ridges = _ridges(image)
    if ridges[start[1], start[0]] or ridges[end[1], end[0]]:
        raise ValueError("Both endpoints must lie in furrows.")
    pairs = _crossings(ridges, start, end)
    if not pairs:
        raise ValueError("The transect contains no complete ridge–furrow pair.")
    distance = hypot(end[0] - start[0], end[1] - start[1])
    return distance * scale / pairs


@dataclass(frozen=True)
class WhorlGeometry:
    """Angles relative to the delta-line normal, indexed by the corresponding delta."""

    left_angle_deg: float
    right_angle_deg: float
    bisector: str


def _whorl_geometry(core: Coordinate, left: Coordinate,
                    right: Coordinate) -> Optional[WhorlGeometry]:
    # Resolve the core into coordinates parallel and normal to the delta line.
    dx, dy = right[0] - left[0], right[1] - left[1]
    if dx == 0:  # No unambiguous image-left and image-right delta.
        return None
    base = hypot(dx, dy)
    cx, cy = core[0] - left[0], core[1] - left[1]
    foot = (cx * dx + cy * dy) / base
    height = abs(cx * dy - cy * dx) / base
    if height <= 1e-12 * base or not 0 <= foot <= base:
        # An exterior projection cannot partition the apex angle into two sides.
        return None
    left_angle = degrees(atan2(abs(foot), height))
    right_angle = degrees(atan2(abs(base - foot), height))

    # Project the triangle incenter onto the left-to-right delta axis.
    left_arm = hypot(foot, height)
    right_arm = hypot(base - foot, height)
    incenter = base * (left_arm + foot) / (base + left_arm + right_arm)
    offset = incenter - foot
    if abs(offset) <= 1e-12 * base:
        side = "center"
    else:
        side = "left" if offset < 0 else "right"
    return WhorlGeometry(left_angle, right_angle, side)
