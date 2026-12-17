"""Where the reader fails, the block is the one the layout model found."""
import unittest

import numpy as np
from PIL import Image

from semantic import reread


def region(box, kind='text'):
    return (box, kind, .9)


def line(text, box):
    return dict(box=box, text=text, score=.9)


class RereadTests(unittest.TestCase):

    page = Image.fromarray(np.full((300, 400, 3), 255, dtype=np.uint8))

    def test_a_region_already_read_is_left_alone(self):
        """Nothing is read twice: the reader had this one the first time."""
        regions = [region([10, 10, 300, 60])]
        lines = [line('INGREDIENTS: WATER, GLYCERIN.', [20, 20, 280, 50])]
        self.assertEqual(reread(self.page, regions, lines), [])

    def test_only_text_regions_are_read_again(self):
        """A picture holds no words, however empty it comes back."""
        self.assertEqual(reread(self.page, [region([10, 10, 300, 60], 'image')], []), [])

    def test_a_sliver_is_not_read_again(self):
        """Too few pixels to hold a word even enlarged."""
        self.assertEqual(reread(self.page, [region([10, 10, 25, 60])], []), [])
        self.assertEqual(reread(self.page, [region([10, 10, 300, 15])], []), [])

    def test_a_blank_region_yields_nothing(self):
        """An empty region read again is still empty, and that is not an error."""
        self.assertEqual(reread(self.page, [region([10, 10, 300, 100])], []), [])
