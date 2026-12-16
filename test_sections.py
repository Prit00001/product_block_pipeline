import unittest

from ingredients import ingredient_spans
from sections import borderless_tables, medicine_sections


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
