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
        line = lambda x, r: dict(box=[x, 50, r, 60], text='t', score=.9)
        lines = [line(10, 60), line(110, 160), line(210, 260)]
        seen = []
        def read(crop, use_vlm=True, lines=None):
            seen.append((crop.size, [l['box'] for l in lines]))
            return [dict(box=list(lines[0]['box']), label='Other text')]
        with mock.patch.object(semantic, 'recognize', lambda rgb: lines), \
             mock.patch.object(semantic, 'detect_panel', read):
            blocks = semantic.detect(img, use_vlm=False)
        self.assertEqual(len(seen), 3)
        self.assertTrue(all(w < 120 for (w, _), _ in seen))
        # each panel sees its own line, shifted to its own corner
        self.assertTrue(all(len(b) == 1 and b[0][0] < 60 for _, b in seen))
        self.assertEqual([b['box'][0] for b in blocks], [10, 110, 210])


def faces(ground=None):
    """Two faces side by side with print on each and a stamp across the join."""
    rgb = np.full((300, 600, 3), 235, np.uint8)
    rgb[:, :290] = (200, 190, 50) if ground is None else ground
    rgb[:, 290:] = 235
    boxes = [[20, 30+i*25, 220, 45+i*25] for i in range(8)]
    boxes += [[340, 30+i*25, 560, 45+i*25] for i in range(8)]
    boxes += [[230, 130, 380, 160]]
    return rgb, boxes


class FaceCutTests(unittest.TestCase):
    def test_faces_with_no_flat_gap_are_cut_where_the_background_changes(self):
        rgb, boxes = faces()
        cuts = semantic.face_cuts(rgb, boxes)
        self.assertEqual(len(cuts), 1)
        self.assertTrue(250 <= cuts[0] <= 330)
        self.assertEqual(len(semantic.panels(rgb, boxes)), 2)

    def test_two_columns_on_one_ground_are_not_faces(self):
        # A table's names and amounts: the same ground either side of the blank band.
        rgb, boxes = faces(ground=235)
        self.assertEqual(semantic.face_cuts(rgb, boxes), [])
        self.assertEqual(semantic.panels(rgb, boxes), [(0, 600)])

    def test_a_line_laid_across_the_join_goes_to_one_panel_clipped(self):
        rgb, boxes = faces()
        seen = []
        read = lambda crop, use_vlm=True, lines=None: seen.append([l['box'] for l in lines]) or []
        lines = [dict(box=b, text='t', score=.9) for b in boxes]
        with mock.patch.object(semantic, 'recognize', lambda r: lines), \
             mock.patch.object(semantic, 'detect_panel', read):
            semantic.detect(Image.fromarray(rgb), use_vlm=False)
        # the stamp (230-380) is mostly right of the cut, so the right panel has it
        self.assertEqual([len(b) for b in seen], [8, 9])
        self.assertTrue(all(0 <= box[0] and box[2] <= 300 for panel in seen for box in panel))


class EdgeTests(unittest.TestCase):
    def test_a_block_run_out_to_the_panel_edge_is_pulled_back_to_its_print(self):
        rgb, boxes = faces()
        lines = [dict(box=b, text='t', score=.9) for b in boxes]
        # the layout model stretched one region across each whole panel
        read = lambda crop, use_vlm=True, lines=None: [dict(box=[0, 20, crop.width, 250], label='Other text')]
        with mock.patch.object(semantic, 'recognize', lambda r: lines), \
             mock.patch.object(semantic, 'detect_panel', read):
            blocks = semantic.detect(Image.fromarray(rgb), use_vlm=False)
        left, right = sorted(blocks, key=lambda b: b['box'][0])
        self.assertEqual((left['box'][0], left['box'][2]), (20, 220))
        # the stamp laid over the join is clipped to the right panel; it does not drag the edge back to the cut
        self.assertEqual((right['box'][0], right['box'][2]), (340, 560))


class OneBoxTests(unittest.TestCase):
    def test_a_table_box_swallows_its_rows_and_notes_but_not_other_sections(self):
        table = dict(label='Composition table', box=[60, 430, 610, 700])
        rows = [dict(label='Composition row', box=[70, 460, 280, 480]),
                dict(label='Composition row', box=[70, 480, 600, 560]),
                dict(label='Other text', box=[70, 670, 480, 695])]
        other = [dict(label='Ingredients', box=[70, 520, 500, 550]),
                 dict(label='Directions', box=[60, 340, 440, 420])]
        kept = semantic.one_box_per_table([table, *rows, *other])
        self.assertEqual([b['label'] for b in kept], ['Composition table', 'Ingredients', 'Directions'])

    def test_rows_with_no_table_around_them_stay(self):
        rows = [dict(label='Composition row', box=[70, 460, 280, 480])]
        self.assertEqual(semantic.one_box_per_table(rows), rows)


if __name__ == '__main__':
    unittest.main()
