"""Panels of a label shot side by side."""
import unittest
from unittest import mock

import numpy as np
from PIL import Image

import semantic


def sheet(gap_colour=255, panel_colour=30, width=300, widths=(90, 90, 90)):
    """Dark panels with printed texture on a flat sheet, a gap between each."""
    rgb = np.full((200, width, 3), 255, np.uint8)
    x = 5
    for i, pw in enumerate(widths):
        rgb[30:170, x:x+pw] = panel_colour
        rgb[40:160:6, x+5:x+pw-5] = 200   # text lines, so the panel is not flat
        x += pw+8
    rgb[:, :] = np.where(rgb == 255, gap_colour, rgb)
    return rgb


class PanelTests(unittest.TestCase):
    def test_three_faces_are_three_panels_and_never_cross_a_gap(self):
        spans = semantic.panels(sheet())
        self.assertEqual(len(spans), 3)
        gaps = [(spans[i][1], spans[i+1][0]) for i in range(2)]
        for (a, b), edge in zip(gaps, (95, 193)):
            self.assertLessEqual(a, edge); self.assertGreaterEqual(b, edge)

    def test_one_face_is_left_whole(self):
        self.assertEqual(semantic.panels(sheet(widths=(250,))), [(0, 300)])

    def test_empty_space_inside_a_table_is_not_a_gap(self):
        # Two columns of print on white with a blank strip between them: no edges.
        rgb = np.full((200, 300, 3), 255, np.uint8)
        rgb[20:180:8, 10:120] = 0
        rgb[20:180:8, 180:290] = 0
        self.assertEqual(semantic.panels(rgb), [(0, 300)])

    def test_each_panel_is_read_alone_and_boxes_return_to_the_photograph(self):
        img = Image.fromarray(sheet())
        seen = []
        def read(crop, use_vlm=True):
            seen.append(crop.size)
            return [dict(box=[1, 2, 11, 12], label='Other text')]
        with mock.patch.object(semantic, 'detect_panel', read):
            blocks = semantic.detect(img, use_vlm=False)
        self.assertEqual(len(seen), 3)
        self.assertTrue(all(w < 120 for w, _ in seen))
        xs = [b['box'][0] for b in blocks]
        self.assertEqual(xs, sorted(xs))
        self.assertGreater(xs[2], 190)


if __name__ == '__main__':
    unittest.main()
