"""The product's name is the big print near the top, and nothing else."""
import unittest

from semantic import name_the_product

HEIGHT = 1000


def line(x, y, r, d):
    return dict(box=[x, y, r, d], text='x', score=.9)


def block(text, box, label='Other text', **extra):
    return dict(text=text, box=box, label=label, **extra)


def body():
    """Ordinary text lines, 20 px tall, so the median is 20."""
    return [line(0, 400 + i * 30, 300, 420 + i * 30) for i in range(9)]


class NameTests(unittest.TestCase):
    def test_big_print_near_the_top_is_the_product_name(self):
        b = block('MARINE COLLAGEN', [100, 60, 600, 130])
        name_the_product([b], body() + [line(100, 60, 600, 130)], HEIGHT)
        self.assertEqual(b['label'], 'Product name')

    def test_ordinary_text_near_the_top_is_not(self):
        b = block('a line of small print', [100, 60, 600, 80])
        name_the_product([b], body() + [line(100, 60, 600, 80)], HEIGHT)
        self.assertEqual(b['label'], 'Other text')

    def test_big_print_low_down_is_not(self):
        """A label's name is printed at the top; large text below is something else."""
        b = block('STORE IN A COOL DRY PLACE', [100, 800, 600, 870])
        name_the_product([b], body() + [line(100, 800, 600, 870)], HEIGHT)
        self.assertEqual(b['label'], 'Other text')

    def test_a_block_that_already_has_a_label_keeps_it(self):
        b = block('CAUTION: do not exceed', [100, 60, 600, 130], label='Warnings')
        name_the_product([b], body() + [line(100, 60, 600, 130)], HEIGHT)
        self.assertEqual(b['label'], 'Warnings')

    def test_a_long_passage_is_not_a_name(self):
        text = 'This product is not intended to diagnose, treat, cure or prevent any disease whatsoever'
        b = block(text, [100, 60, 600, 130])
        name_the_product([b], body() + [line(100, 60, 600, 130)], HEIGHT)
        self.assertEqual(b['label'], 'Other text')

    def test_a_panel_is_never_renamed(self):
        b = block('NUTRITION', [100, 60, 600, 130], container=True)
        name_the_product([b], body() + [line(100, 60, 600, 130)], HEIGHT)
        self.assertEqual(b['label'], 'Other text')

    def test_no_lines_at_all_is_harmless(self):
        b = block('MAGNESIUM', [100, 60, 600, 130])
        self.assertEqual(name_the_product([b], [], HEIGHT)[0]['label'], 'Other text')


if __name__ == '__main__':
    unittest.main()
