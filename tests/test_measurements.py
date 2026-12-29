"""Calibration, component connectivity and landmark geometry on artificial images."""

import unittest

import cv2
import numpy as np

from fpquant import mprb_mm, quantify, ridge_density
from fpquant.measurements import _count_components, _crossings


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        # At 254 ppi each pixel spans 0.1 mm. Each period is ten pixels.
        self.bands = np.full((60, 80), 255, np.uint8)
        for x in range(5, 80, 10):
            self.bands[:, x - 1:x + 2] = 0

    def test_ridge_density(self):
        for orientation in ("ascending", "descending"):
            value = ridge_density(self.bands, (10, 10), ppi=254, diagonal=orientation)
            self.assertEqual(value.count_per_25_mm2, 5)
            self.assertAlmostEqual(value.ridges_per_mm2, 0.2)
        with self.assertRaises(ValueError):
            ridge_density(self.bands, (0, 11), ppi=254)
        with self.assertRaises(ValueError):
            ridge_density(self.bands, (0, 0), ppi=254, diagonal="horizontal")

    def test_pair_breadth(self):
        for start, end in [((10, 30), (60, 30)), ((60, 30), (10, 30))]:
            self.assertAlmostEqual(mprb_mm(self.bands, start, end, ppi=254), 1.0)
            self.assertAlmostEqual(mprb_mm(self.bands, start, end, ppi=508), 0.5)
        with self.assertRaisesRegex(ValueError, "furrow"):
            mprb_mm(self.bands, (5, 20), (10, 20), ppi=254)
        with self.assertRaisesRegex(ValueError, "no complete"):
            mprb_mm(self.bands, (0, 10), (0, 20), ppi=254)

    def test_resolution(self):
        points = [(0.5, 2.0), (40.75, 2.0)]
        result = quantify(self.bands, 3, points, ppi=254)
        self.assertEqual(result.segments[0].length_px, 40)
        self.assertAlmostEqual(result.segments[0].length_mm, 4.025)
        self.assertIsNone(quantify(self.bands, 3, points).segments[0].length_mm)
        for ppi in (True, 0, -1, np.inf, np.nan, "254", 1e-310, 10**500):
            with self.assertRaises(ValueError):
                quantify(self.bands, 3, points, ppi=ppi)
            with self.assertRaises(ValueError):
                ridge_density(self.bands, (0, 0), ppi=ppi)

    def test_whorl_angles_and_bisector(self):
        def triangle(x):
            return quantify(self.bands, 5, [(10, 40), (x, 20), (50, 40)]).geometry[0]

        center = triangle(30)
        self.assertAlmostEqual(center.left_angle_deg, 45.0)
        self.assertAlmostEqual(center.right_angle_deg, 45.0)
        self.assertEqual(center.bisector, "center")
        self.assertEqual(triangle(40).bisector, "left")
        self.assertEqual(triangle(20).bisector, "right")
        self.assertAlmostEqual(triangle(40).left_angle_deg, triangle(20).right_angle_deg)
        # Rotate the same isosceles right triangle in the image plane.
        rotated = quantify(self.bands, 5, [(10, 30), (30, 20), (40, 40)]).geometry[0]
        self.assertAlmostEqual(rotated.left_angle_deg, 45.0)
        self.assertAlmostEqual(rotated.right_angle_deg, 45.0)

    def test_double_and_degenerate_whorls(self):
        double = quantify(self.bands, 6, [(50, 40), (10, 40), (40, 20), (20, 20)])
        self.assertEqual([g.bisector for g in double.geometry], ["right", "left"])
        flat = quantify(self.bands, 5, [(5, 5), (10, 10), (20, 20)])
        self.assertEqual(flat.geometry, (None,))
        self.assertEqual(len(flat.segments), 2)
        outside = quantify(self.bands, 5, [(10, 40), (15, 10), (40, 55)])
        self.assertEqual(outside.geometry, (None,))
        self.assertEqual(quantify(self.bands, 1).geometry, ())

    def test_iterative_dfs(self):
        mask = np.eye(16, dtype=np.uint8)
        mask[0, -1] = mask[-1, 0] = 1
        self.assertEqual(_count_components(mask), 3)
        self.assertEqual(_count_components(np.ones((1, 4000), np.uint8)), 1)
        self.assertEqual(_count_components(np.zeros((10, 10), np.uint8)), 0)

    def test_dfs_matches_original_line_counts(self):
        rng = np.random.default_rng(11)
        for _ in range(100):
            mask = rng.integers(0, 2, (48, 64), dtype=np.uint8)
            a, b = rng.integers([0, 0], [64, 48], (2, 2)).tolist()
            line = np.zeros_like(mask)
            cv2.line(line, tuple(a), tuple(b), 255, 1)
            count = cv2.connectedComponentsWithStats(mask & line, connectivity=8)[0] - 1
            self.assertEqual(_crossings(mask, a, b), count)
