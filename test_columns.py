"""A figure printed beside a row is that row's amount."""
import unittest

from semantic import widen_tables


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
