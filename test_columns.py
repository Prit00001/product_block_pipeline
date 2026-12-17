import numpy as np
"""A figure printed beside a row is that row's amount."""
import unittest

from semantic import widen_tables, ruled_rows


def line(text, x, y, r, d):
    return dict(box=[x, y, r, d], text=text, score=.9)


def table(x, y, r, d):
    return dict(box=[x, y, r, d], text='', label='Composition table')


class WidenTests(unittest.TestCase):
    def test_an_amounts_column_just_outside_is_taken_in(self):
        """The panel the layout model finds is often narrower than the printed one."""
        panel = table(254, 341, 595, 732)
        lines = [line('Thiamin', 259, 380, 400, 400),
                 line('1.4 mg', 450, 380, 520, 400),
                 line('100', 648, 380, 696, 400),
                 line('100', 648, 420, 696, 440)]
        widen_tables([panel], lines, [])
        self.assertEqual(panel['box'][2], 696)

    def test_a_barcode_beside_the_panel_is_left_alone(self):
        """Digits sit beside a panel without belonging to it."""
        panel = table(254, 341, 595, 732)
        lines = [line('8', 785, 445, 800, 470),
                 line('9', 785, 480, 800, 505),
                 line('0', 785, 515, 800, 540)]
        widen_tables([panel], lines, [])
        self.assertEqual(panel['box'][2], 595)

    def test_a_region_already_claimed_is_not_taken(self):
        panel = table(254, 341, 595, 732)
        lines = [line('100', 620, 380, 660, 400), line('100', 620, 420, 660, 440)]
        widen_tables([panel], lines, [dict(box=[610, 370, 680, 450])])
        self.assertEqual(panel['box'][2], 595)

    def test_words_beside_a_panel_are_not_amounts(self):
        panel = table(254, 341, 595, 732)
        lines = [line('Storage:', 620, 380, 690, 400),
                 line('Keep cool', 620, 420, 690, 440)]
        widen_tables([panel], lines, [])
        self.assertEqual(panel['box'][2], 595)


if __name__ == '__main__':
    unittest.main()


class RuledRowTests(unittest.TestCase):
    """A row of a drawn table is one block, its label and all."""

    @staticmethod
    def ruled(rules, height=300, width=400):
        """A white panel with a dark rule drawn across it at each y."""
        page = np.full((height, width), 255, dtype=np.uint8)
        for y in rules:
            page[y:y + 2, :] = 20
        return page

    def test_a_row_is_one_block(self):
        page = self.ruled([10, 100, 200])
        lines = [line('Quantity', 20, 30, 120, 50),
                 line('30 Capsules', 200, 30, 330, 50),
                 line('Ingredients', 20, 120, 130, 140),
                 line('Rhodiola Rosea', 200, 120, 350, 140),
                 line('Dang Gui, Mu Dan Pi, Dan Shen.', 200, 160, 380, 180)]
        rows = ruled_rows(page, [0, 0, 400, 300], lines)
        self.assertEqual(len(rows), 2)
        # The printed row: the full width of the table, rule to rule.
        self.assertEqual(rows[0]['box'], [0, 11, 400, 100])
        self.assertIn('Quantity', rows[0]['text'])
        self.assertIn('30 Capsules', rows[0]['text'])
        # The second row keeps its label and both lines printed beside it.
        self.assertIn('Ingredients', rows[1]['text'])
        self.assertIn('Dang Gui', rows[1]['text'])

    def test_a_gap_inside_a_row_does_not_split_it(self):
        """The widest gap on this panel is inside a row, not between rows."""
        page = self.ruled([10, 200, 290])
        lines = [line('A. Rhodiola', 200, 20, 330, 40),
                 line('Tension Headache Remedy', 200, 150, 380, 170),
                 line('Capsules: take 3 a day.', 200, 230, 380, 250)]
        rows = ruled_rows(page, [0, 0, 400, 300], lines)
        self.assertEqual(len(rows), 2)
        self.assertIn('A. Rhodiola', rows[0]['text'])
        self.assertIn('Tension Headache Remedy', rows[0]['text'])

    def test_a_panel_with_no_rules_is_left_alone(self):
        page = np.full((300, 400), 255, dtype=np.uint8)
        lines = [line('Niacin (B3) 16mg', 20, 30, 300, 50),
                 line('Biotin 50ug 100', 20, 60, 300, 80)]
        self.assertEqual(ruled_rows(page, [0, 0, 400, 300], lines), [])
