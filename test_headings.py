"""A heading belongs with the text it introduces."""
import unittest

from semantic import fold_headings, orphan_headings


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

    def test_a_heading_takes_every_paragraph_of_its_section(self):
        """A section is the heading and all of it, not its first sentence."""
        lines = [line('EFFICACY:', 10, 28, 300, 500),
                 line('It removes dead and dry skin from your foot.', 32, 60),
                 line('It also improves vitality during the dry season.', 62, 90)]
        regions = self.regions_for([([290, 5, 510, 30], 'paragraph_title'),
                                    ([90, 31, 710, 61], 'text'),
                                    ([90, 61, 710, 92], 'text')])
        folded = fold_headings(regions, lines, 760, 760)
        self.assertEqual(len(folded), 1)
        self.assertEqual(folded[0][0], [90, 5, 710, 92])

    def test_a_heading_takes_both_columns_of_its_list(self):
        """Six cautions printed in two columns are one section."""
        lines = [line('CAUTIONS:', 10, 28, 100, 200),
                 line('1. For external use only.', 32, 50, 100, 300),
                 line('2. Do not use on sunburnt skin.', 32, 50, 320, 600)]
        regions = self.regions_for([([95, 5, 205, 30], 'paragraph_title'),
                                    ([95, 31, 305, 52], 'text'),
                                    ([315, 31, 605, 52], 'text')])
        folded = fold_headings(regions, lines, 760, 760)
        self.assertEqual(len(folded), 1)
        self.assertEqual(folded[0][0], [95, 5, 605, 52])

    def test_a_section_ends_at_a_labelled_line(self):
        """"Telephone:" opens something of its own, whatever class it has."""
        lines = [line('CAUTIONS:', 10, 28, 100, 200),
                 line('Always consult your doctor.', 32, 50),
                 line('Telephone:', 54, 72, 100, 200)]
        regions = self.regions_for([([95, 5, 205, 30], 'paragraph_title'),
                                    ([95, 31, 705, 52], 'text'),
                                    ([95, 53, 205, 74], 'text')])
        folded = fold_headings(regions, lines, 760, 760)
        self.assertEqual(len(folded), 2)

    def test_a_label_followed_by_its_own_text_is_not_a_heading(self):
        """"Adults and children over 16 years:" heads the dose, in one region.

        The colon ends a label, not a section, when the region goes on to
        carry the text the label introduces.
        """
        lines = [line('Dosage', 10, 28, 100, 200),
                 line('Adults and children over 16 years:', 32, 50),
                 line('1 to 3 tablets every 4 hours.', 52, 70),
                 line('Elderly: a lower dose is advised.', 72, 90)]
        regions = self.regions_for([([95, 5, 205, 30], 'paragraph_title'),
                                    ([95, 31, 705, 92], 'text')])
        folded = fold_headings(regions, lines, 760, 760)
        self.assertEqual(len(folded), 1)
        self.assertEqual(folded[0][0], [95, 5, 705, 92])

    def test_a_title_the_model_marked_is_a_heading(self):
        """"4. Possible side effects" ends in no colon and names nothing."""
        lines = [line('4. Possible side effects', 10, 28, 100, 300),
                 line('Like all medicines, this one can cause side effects.', 32, 50)]
        regions = self.regions_for([([95, 5, 305, 30], 'paragraph_title'),
                                    ([95, 31, 705, 52], 'text')])
        self.assertEqual(len(fold_headings(regions, lines, 760, 760)), 1)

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

    def test_a_heading_outside_every_region_still_joins_its_text(self):
        # Printed on the photograph's top edge, "Instructions for use:" got
        # no region of its own; the paragraph under it did.
        lines = [line('Instructions for use:', 1, 25, 715, 980),
                 line('Test on small patch of skin prior to use to determine', 30, 60, 713, 1497),
                 line('sensitivity or irritability. Apply as needed.', 62, 92, 713, 1497),
                 line('moisturize and soothe skin after shaving.', 94, 122, 713, 1300),
                 line('www.example.com', 690, 716, 713, 900)]
        found = self.regions_for([([706, 28, 1500, 123], 'text'), ([700, 688, 910, 717], 'footer')])
        orphans = orphan_headings(found, lines)
        self.assertEqual([o[0] for o in orphans], [[715, 1, 980, 25]])
        folded = [r for r in fold_headings(found + orphans, lines) if r not in orphans]
        self.assertEqual([r[0] for r in folded], [[706, 1, 1500, 123], [700, 688, 910, 717]])

    def test_a_stray_heading_with_nothing_under_it_is_dropped(self):
        lines = [line('Manufactured for:', 1, 25), line('Body text here.', 200, 230)]
        found = self.regions_for([([90, 195, 710, 235], 'text')])
        orphans = orphan_headings(found, lines)
        self.assertEqual(len(orphans), 1)
        folded = [r for r in fold_headings(found + orphans, lines) if r not in orphans]
        self.assertEqual(folded, found)


if __name__ == '__main__':
    unittest.main()
