"""The perspective fit, without running OCR."""
import math
import unittest
from pathlib import Path

import cv2
import numpy as np

import semantic
from semantic import flatten_transform, survives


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


class SurvivesTests(unittest.TestCase):
    def test_a_warp_that_empties_the_canvas_is_refused(self):
        before = np.full((200, 300, 3), 255, np.uint8)
        before[40:160, 40:260] = 0
        blank = np.full((400, 600, 3), 255, np.uint8)
        blank[0:4, 0:30] = 0
        self.assertFalse(survives(before, blank))
        self.assertTrue(survives(before, before.copy()))


class DeskewChoiceTests(unittest.TestCase):
    """The flatten is kept only if the reader does at least as well on it."""

    def run_with(self, original_reads, flat_reads):
        from PIL import Image
        photo = Image.new('RGB', (40, 30), 'white')
        warped = np.zeros((30, 40, 3), np.uint8)
        saved = semantic.rectify, semantic.readable, semantic.UNBEND
        semantic.rectify = lambda rgb: warped
        semantic.readable = lambda rgb: flat_reads if rgb is warped else original_reads
        semantic.UNBEND = Path('/nonexistent')
        try:
            return semantic.deskew(photo) is photo
        finally:
            semantic.rectify, semantic.readable, semantic.UNBEND = saved

    def test_worse_flatten_is_refused(self):
        self.assertTrue(self.run_with(original_reads=100, flat_reads=20))

    def test_equal_or_better_flatten_is_kept(self):
        self.assertFalse(self.run_with(original_reads=100, flat_reads=100))
        self.assertFalse(self.run_with(original_reads=100, flat_reads=300))


class UnbendChoiceTests(unittest.TestCase):
    """A curved label is unbent only where the reader clearly does better."""

    def run_with(self, original_reads, bent_reads):
        from PIL import Image
        photo = Image.new('RGB', (40, 30), 'white')
        bent = np.zeros((30, 40, 3), np.uint8)
        saved = semantic.rectify, semantic.readable, semantic.unbend, semantic.UNBEND
        semantic.rectify = lambda rgb: rgb
        semantic.unbend = lambda rgb: bent
        semantic.readable = lambda rgb: bent_reads if rgb is bent else original_reads
        semantic.UNBEND = Path(__file__)  # any file that exists
        try:
            return semantic.deskew(photo) is photo
        finally:
            semantic.rectify, semantic.readable, semantic.unbend, semantic.UNBEND = saved

    def test_clearly_better_is_kept(self):
        self.assertFalse(self.run_with(original_reads=100, bent_reads=130))

    def test_worse_or_barely_better_is_refused(self):
        self.assertTrue(self.run_with(original_reads=100, bent_reads=40))
        self.assertTrue(self.run_with(original_reads=100, bent_reads=103))

    def test_a_failing_unbend_keeps_the_photograph(self):
        from PIL import Image
        photo = Image.new('RGB', (40, 30), 'white')
        saved = semantic.rectify, semantic.unbend, semantic.UNBEND
        def boom(rgb): raise RuntimeError('no model')
        semantic.rectify = lambda rgb: rgb; semantic.unbend = boom; semantic.UNBEND = Path(__file__)
        try:
            self.assertIs(semantic.deskew(photo), photo)
        finally:
            semantic.rectify, semantic.unbend, semantic.UNBEND = saved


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


@unittest.skipUnless(__import__('os').path.exists('/System/Library/Fonts/Supplemental/Arial.ttf'), 'needs Arial')
class SidewaysTests(unittest.TestCase):
    def test_a_label_turned_on_its_side_is_turned_back(self):
        from PIL import Image, ImageDraw, ImageFont
        from semantic import quarter_turns
        font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 30)
        page = Image.new('RGB', (900, 700), 'white')
        draw = ImageDraw.Draw(page)
        for i, text in enumerate(['Keep out of reach of children', 'Store in a cool dry place', 'Take two capsules daily',
                                  'Ingredients: rice flour, gelatin', 'Do not exceed the stated dose', 'Suitable for vegetarians'] * 2):
            draw.text((40, 30 + i*52), text, fill='black', font=font)
        self.assertEqual(quarter_turns(np.asarray(page)), 0)
        self.assertEqual(quarter_turns(np.asarray(page.rotate(-90, expand=True))), 270)
        self.assertEqual(quarter_turns(np.asarray(page.rotate(90, expand=True))), 90)
