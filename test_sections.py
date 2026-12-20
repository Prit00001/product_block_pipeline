import unittest

from ingredients import ingredient_spans
from sections import borderless_tables, medicine_sections, table_rows


def line(text, x, y, width, height=16):
    return {'box': [x, y, x+width, y+height], 'text': text}


class SectionTests(unittest.TestCase):
    def test_heading_gap_and_allergen_boundary(self):
        lines = [
            line('Ingredients:', 20, 10, 80),
            line('Water, starch,', 20, 56, 160),
            line('salt and flavouring', 21, 76, 150),
            line('For allergens, see ingredients in bold.', 20, 96, 210),
        ]
        (ingredients, ids), = ingredient_spans(lines)
        self.assertEqual(ids, {0, 1, 2})
        self.assertEqual(ingredients['box'], [20, 10, 180, 92])
        self.assertEqual(medicine_sections(lines)[0][0]['label'], 'Allergens')

    def test_medicine_sections_remain_distinct(self):
        lines = [
            line('Active ingredient: 1 ml', 20, 10, 160),
            line('solution contains 0.5 mg', 20, 29, 155),
            line('Excipients:', 20, 48, 85),
            line('Purified water', 21, 67, 135),
            line('Marketing Authorisation Holder:', 20, 85, 200),
            line('Example Ltd.', 20, 104, 80),
            line('PL 00129/0133', 20, 123, 100),
        ]
        self.assertEqual(
            [(b['label'], ids) for b, ids in ingredient_spans(lines) + medicine_sections(lines)],
            [('Active ingredients', {0, 1}), ('Excipients', {2, 3}),
             ('Authorisation holder', {4, 5}), ('Licence number', {6})],
        )

    def test_borderless_table_includes_both_columns_and_footnote(self):
        lines = [line('Nutritional', 20, 10, 88), line('Information', 20, 27, 90)]
        for index, name in enumerate(('Energy', 'Protein', 'Salt')):
            y = 44 + 18*index
            lines += [line(name, 20, y, 100), line('20g', 170, y, 45), line('10g', 245, y, 45)]
        lines += [line('Nutrient Reference Value', 20, 105, 175), line('Storage: keep cool', 20, 130, 175)]
        (table, ids), = borderless_tables(lines)
        self.assertEqual(table['box'], [20, 10, 290, 121])
        self.assertEqual(ids, set(range(12)))

    def test_two_row_table_keeps_reference_marks_and_both_footnotes(self):
        lines = [
            line('Nutritional Information:', 20, 10, 160),
            line('Serving size: 1 capsule', 20, 28, 160),
            line('Amount per serving', 160, 48, 112),
            line('%NRV*', 280, 48, 55),
            line('Panax Ginseng 10:1 Extract', 20, 67, 166),
            line('300 mg', 206, 67, 55),
            line('**', 315, 67, 20),
            line('Ginkgo Leaf 50:1 Extract', 20, 93, 166),
            line('60 mg', 206, 93, 55),
            line('**', 315, 93, 20),
            line('*NRV = Nutrient Reference Value', 20, 116, 210),
            line('** Nutrient Reference Value Not Established', 20, 135, 257),
            line('Ingredients: Panax Ginseng Extract', 20, 165, 205),
        ]
        (table,ids), = borderless_tables(lines)
        self.assertEqual(ids,set(range(12)))
        self.assertEqual(table['box'],[20,10,335,151])


if __name__ == '__main__':
    unittest.main()


class CentredHeadingTests(unittest.TestCase):
    """The Amazon_248 panel: a centred title above rows that start to its left."""

    def panel(self):
        return [
            line('Nutritional Information', 595, 270, 490, 40),
            line('Serving Size: 1 Softgel', 210, 345, 310, 30),
            line('Servings per Container: 180', 210, 386, 390, 30),
            line('Amount Per Serving', 212, 448, 310, 30),
            line('NRV*', 1335, 440, 80, 30),
            line('Evening Primrose Oil', 212, 505, 310, 30),
            line('1000mg', 1170, 505, 95, 30),
            line('Providing', 212, 556, 130, 30),
            line('Omega-6', 218, 602, 145, 30),
            line('101mg', 1163, 602, 90, 30),
            line('(as Gamma Linolenic Acid)', 218, 638, 370, 30),
            line('Omega-9 (as Oleic Acid)', 218, 684, 350, 30),
            line('256mg', 1163, 684, 95, 30),
            line('Omega-6 (as Linolenic Acid)', 218, 733, 410, 30),
            line('503mg', 1163, 733, 95, 30),
            line('*Nutrient Reference Value tNRV not established', 207, 793, 580, 30),
        ]

    def test_centred_heading_still_finds_the_whole_panel(self):
        lines = self.panel()
        (table, ids), = borderless_tables(lines)
        self.assertEqual(ids, set(range(len(lines))))
        self.assertEqual(table['box'], [207, 270, 1415, 823])

    def test_panel_splits_into_serving_row_and_note_sections(self):
        lines = self.panel()
        (_, ids), = borderless_tables(lines)
        rows = table_rows([lines[i] for i in sorted(ids)])
        self.assertEqual([r['box'] for r in rows], [
            [210, 345, 600, 416],    # serving strip
            [212, 440, 1415, 535],   # Amount Per Serving + first measured row
            [212, 556, 1258, 763],   # Providing section, wrapped lines included
            [207, 793, 787, 823],    # footnote
        ])
        self.assertIn('1000mg', rows[1]['text'])
        self.assertIn('(as Gamma Linolenic Acid)', rows[2]['text'])
        self.assertTrue(all(r['label'] == 'Composition row' for r in rows))

    def test_wrapped_line_does_not_open_a_section(self):
        lines = self.panel()
        (_, ids), = borderless_tables(lines)
        rows = table_rows([lines[i] for i in sorted(ids)])
        self.assertEqual(len(rows), 4)


class PackLineTests(unittest.TestCase):
    """"Dietary supplement" is its own box, apart from the capsule count."""

    def test_dietary_supplement_stays_apart_from_count(self):
        from layout import layout
        lines = [line('DIETARY SUPPLEMENT', 20, 10, 200), line('30 CAPSULES', 20, 32, 200)]
        blocks = layout(lines, [], 400, 600)
        self.assertEqual([b['text'] for b in blocks], ['DIETARY SUPPLEMENT', '30 CAPSULES'])


class HeadingSplitTests(unittest.TestCase):
    """A line break alone must not open a block; a new heading must."""

    def test_new_heading_opens_a_block_and_a_wrap_does_not(self):
        from semantic import sections_within
        members = [
            line('Packing material:glass bottle,', 20, 10, 300),
            line('Innerbackingmaterial:polyethylene+polypropylene', 20, 30, 420),
            line('Customercenter:82-31-533-3453', 20, 50, 300),
        ]
        parts = sections_within(members)
        self.assertEqual([label for _, label in parts],
                         ['Pack description', 'Contact'])
        self.assertEqual([len(part) for part, _ in parts], [2, 1])

    def test_unlabelled_wraps_stay_with_their_heading(self):
        from semantic import sections_within
        members = [
            line('Precaution for intake :Those with diathesis such as', 20, 10, 430),
            line('allergy should check the ingredients before taking.', 20, 30, 430),
            line('need to be careful in taking.', 20, 50, 250),
        ]
        parts = sections_within(members)
        self.assertEqual(len(parts), 1)
        self.assertEqual(parts[0][1], 'Warnings')
