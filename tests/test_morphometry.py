"""Synthetic geometry tests. No files, pretrained weights or scans are needed."""

import unittest
from unittest.mock import Mock

import numpy as np

from fpquant import predict, quantify


def stripes():
    image = np.full((64, 96), 255, dtype=np.uint8)
    for x in range(16, 81, 16):
        image[:, x - 1:x + 2] = 0
    return image


class MorphometryTests(unittest.TestCase):
    def setUp(self):
        self.image = stripes()
        self.points = [(88, 32), (8, 32)]

    def test_loop(self):
        before = self.image.copy()
        result = quantify(self.image, 3, self.points, hand="left")
        self.assertEqual(result.name, "ulnar loop")
        self.assertEqual(result.ridge_counts, (5,))
        segment, = result.segments
        self.assertEqual((segment.core, segment.delta), ((8, 32), (88, 32)))
        self.assertEqual((segment.length_px, segment.spacing_px), (80, 16.0))
        np.testing.assert_array_equal(self.image, before)

    def test_laterality(self):
        self.assertEqual(quantify(self.image, 3, self.points).name, "loop")
        for pattern, hand, name in [(3, "right", "radial"), (4, "left", "radial"),
                                    (4, "right", "ulnar")]:
            result = quantify(self.image, pattern, self.points, hand=hand)
            self.assertEqual(result.name, name + " loop")
            expected_core = (8, 32) if pattern == 3 else (88, 32)
            self.assertEqual(result.segments[0].core, expected_core)

    def test_arch_has_one_core_and_no_delta(self):
        for pattern in (1, 2):
            detector = Mock(return_value=np.array([[23.5, 12.25]]))
            result = predict(self.image, Mock(return_value=pattern), detector)
            detector.assert_called_once_with(self.image, pattern)
            self.assertEqual(result.cores, ((23.5, 12.25),))
            self.assertEqual(result.deltas, ())
            self.assertEqual(result.segments, ())
            self.assertEqual(result.ridge_counts, (0,))
            with self.assertRaises(ValueError):
                predict(self.image, Mock(return_value=pattern), Mock(return_value=[]))

    def test_count_only_arch(self):
        detector = Mock()
        for pattern in (1, 2):
            result = predict(self.image, Mock(return_value=pattern), detector, detect_arch=False)
            self.assertEqual(result, quantify(self.image, pattern))
            self.assertEqual(result.cores, ())
            self.assertEqual(result.ridge_counts, (0,))
            self.assertEqual(result.segments, ())
        detector.assert_not_called()
        with self.assertRaisesRegex(ValueError, "boolean"):
            predict(self.image, Mock(return_value=1), detector, detect_arch="False")

    def test_whorl_segment_order(self):
        result = quantify(self.image, 5, self.points + [(40, 32)])
        self.assertEqual(result.ridge_counts, (2, 3))
        result = quantify(self.image, 6, self.points + [(72, 32), (24, 32)])
        self.assertEqual(result.ridge_counts, (1, 4, 4, 1))
        pairs = [(s.core[0], s.delta[0]) for s in result.segments]
        self.assertEqual(pairs, [(24, 8), (24, 88), (72, 8), (72, 88)])

    def test_zero_crossings(self):
        self.image[:] = 255
        segment, = quantify(self.image, 3, self.points).segments
        self.assertEqual(segment.ridge_count, 0)
        self.assertIsNone(segment.spacing_px)

    def test_threshold_and_diagonal_connectivity(self):
        for level, count in [(128, 1), (129, 0)]:
            self.image[:] = level
            segment, = quantify(self.image, 3, [(4, 4), (8, 8)]).segments
            self.assertEqual((segment.ridge_count, segment.length_px), (count, 5))

    def test_pipeline_uses_model_predictions(self):
        classifier = Mock(return_value=np.int64(4))
        detector = Mock(return_value=np.array(self.points) + 0.8)
        result = predict(self.image, classifier, detector, hand="right")
        classifier.assert_called_once_with(self.image)
        detector.assert_called_once_with(self.image, 4)
        self.assertEqual(result.segments[0].core, (88, 32))

    def test_invalid_landmarks(self):
        for points in [[], [(1, 1)], [(8, 32), (8.2, 32)], [(8, 32), (8, 64)],
                       [(8, 32), (-0.1, 32)], [(8, 32), (np.nan, 1)], ["x", "y"]]:
            with self.subTest(points=points), self.assertRaises(ValueError):
                quantify(self.image, 3, points)
        with self.assertRaises(ValueError):
            quantify(self.image, 1, self.points)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            quantify(self.image, 5, [(4, 40), (4, 20), (50, 40)])

    def test_invalid_inputs(self):
        for code in [0, 7, True, 3.0, "4"]:
            with self.assertRaises(ValueError):
                quantify(self.image, code, self.points)
        for image in [None, self.image[:, :0], self.image.astype(float), self.image[..., None]]:
            with self.assertRaises(ValueError):
                quantify(image, 3, self.points)
        with self.assertRaises(ValueError):
            quantify(self.image, 3, self.points, hand="unknown")
