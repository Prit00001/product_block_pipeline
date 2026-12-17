"""The perspective fit, without running OCR."""
import math
import unittest

import cv2
import numpy as np

from semantic import flatten_transform


def fanned(count=14, w=900, h=1500):
    """Text lines on a plane seen at an angle: slope grows down the page."""
    segments = []
    for i in range(count):
        y = 120 + i*90
        angle = math.radians(-6.4 + 0.0102*y)
        d = np.array([math.cos(angle), math.sin(angle)])
        segments.append((np.array([w/2, float(y)]), d))
    return segments, w, h


def angles_after(H, segments):
    ends = np.array([[p, p+d*40] for p, d in segments], dtype=float).reshape(-1, 1, 2)
    moved = cv2.perspectiveTransform(ends, H).reshape(-1, 2, 2)
    step = moved[:, 1]-moved[:, 0]
    return np.degrees(np.arctan2(step[:, 1], step[:, 0]))


class FlattenTests(unittest.TestCase):
    def test_fanned_lines_become_parallel_and_level(self):
        segments, w, h = fanned()
        before = np.degrees([math.atan2(d[1], d[0]) for _, d in segments])
        self.assertGreater(before.std(), 2.0)
        H = flatten_transform(segments, w, h)
        self.assertIsNotNone(H)
        after = angles_after(H, segments)
        self.assertLess(after.std(), 0.2)
        self.assertLess(abs(float(np.median(after))), 0.2)

    def test_square_on_page_is_left_alone(self):
        segments = [(np.array([450., 120.+i*90]), np.array([1., 0.])) for i in range(14)]
        self.assertIsNone(flatten_transform(segments, 900, 1500))

    def test_too_few_lines_to_fit(self):
        segments, w, h = fanned(count=4)
        self.assertIsNone(flatten_transform(segments, w, h))


if __name__ == '__main__':
    unittest.main()
