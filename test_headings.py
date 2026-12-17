"""A heading belongs with the text it introduces."""
import unittest

from semantic import fold_headings


def line(text, top, bottom, left=100, right=700):
    return {'box': [left, top, right, bottom], 'text': text, 'score': .95}


class FoldTests(unittest.TestCase):
    def regions_for(self, kinds):
        return [(box, kind, .9) for box, kind in kinds]

    def test_heading_joins_the_paragraph_under_it(self):
        lines = [line('SUGGESTED USE:', 10, 40, 300, 500),
                 line('For adults, take 1 capsule once or twice a day.', 45, 90)]
        regions = self.regions_for([([290, 5, 510, 42], 'paragraph_title'),
                                    ([90, 43, 710, 95], 'text')])
        folded = fold_headings(regions, lines)
        self.assertEqual(len(folded), 1)
        self.assertEqual(folded[0][0], [90, 5, 710, 95])
        self.assertEqual(folded[0][1], 'text')

    def test_a_heading_does_not_swallow_another_heading(self):
        lines = [line('Food Supplement Capsules', 10, 40, 300, 500),
                 line('CAUTION:', 60, 90, 300, 500),
                 line('Do not exceed the recommended dose.', 95, 140)]
        regions = self.regions_for([([290, 5, 510, 42], 'paragraph_title'),
                                    ([290, 55, 510, 92], 'paragraph_title'),
                                    ([90, 93, 710, 145], 'text')])
        folded = fold_headings(regions, lines)
        self.assertEqual(len(folded), 2)
        self.assertEqual(folded[0][0], [290, 5, 510, 42])
        self.assertEqual(folded[1][0], [90, 55, 710, 145])

    def test_a_panel_keeps_its_own_title(self):
        """A paragraph above a table must not claim the table's title."""
        lines = [line('Packing material: glass bottle', 10, 40),
                 line('Nutrition Facts', 120, 150, 200, 600)]
        regions = self.regions_for([([90, 5, 710, 45], 'text'),
                                    ([190, 115, 610, 155], 'paragraph_title')])
        folded = fold_headings(regions, lines)
        self.assertEqual(len(folded), 2)

    def test_a_line_that_announces_nothing_is_left_alone(self):
        lines = [line('www.multi-mite.co.uk', 10, 40, 300, 500),
                 line('3c Hopewell House, Wootton Bassett', 45, 90)]
        regions = self.regions_for([([290, 5, 510, 42], 'text'),
                                    ([90, 43, 710, 95], 'text')])
        self.assertEqual(len(fold_headings(regions, lines)), 2)

    def test_a_panel_is_not_a_heading(self):
        """A table's own header row reads like a heading; it must not act as one.

        Joining a region to the one below takes the lower region's class, so a
        panel that introduces something stops being a panel.
        """
        lines = [line('Amount Per Serving', 10, 40),
                 line('Protein 0 g', 45, 75)]
        regions = self.regions_for([([90, 5, 710, 42], 'table'),
                                    ([90, 43, 710, 80], 'text')])
        folded = fold_headings(regions, lines)
        self.assertEqual(len(folded), 2)
        self.assertEqual(folded[0][1], 'table')

    def test_body_text_that_reads_like_a_heading_is_still_a_body(self):
        lines = [line('CAUTION:', 10, 40, 300, 500),
                 line('Do not exceed the stated dose.', 45, 90)]
        regions = self.regions_for([([290, 5, 510, 42], 'paragraph_title'),
                                    ([90, 43, 710, 95], 'text')])
        self.assertEqual(len(fold_headings(regions, lines)), 1)

    def test_a_distant_paragraph_is_not_claimed(self):
        lines = [line('CAUTION:', 10, 40, 300, 500),
                 line('An unrelated paragraph far below.', 400, 440)]
        regions = self.regions_for([([290, 5, 510, 42], 'paragraph_title'),
                                    ([90, 395, 710, 445], 'text')])
        self.assertEqual(len(fold_headings(regions, lines)), 2)


if __name__ == '__main__':
    unittest.main()
