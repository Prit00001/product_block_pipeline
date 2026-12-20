import asyncio, json, tempfile, unittest
from pathlib import Path
from unittest import mock
from PIL import Image
import app, semantic
from feedback import apply_examples, text_key


def boxes(xs):
    return [[[a, 0], [b, 0], [b, 14], [a, 14]] for a, b in xs]


class Spacing(unittest.TestCase):
    def test_wide_gap_is_a_word_break(self):
        # "years", "and", "older": letters 2px apart, the words 9px apart.
        xs, x = [], 0
        for word in ('years', 'and', 'older'):
            for _ in word:
                xs.append((x, x + 6)); x += 8
            x += 7
        self.assertEqual(semantic.spaced('yearsandolder', list('yearsandolder'), boxes(xs), 14),
                         'years and older')

    def test_a_line_already_spaced_is_trusted(self):
        # A loose gap inside a word of a line the reader spaced normally.
        chars = list('In structions')
        xs = [(0, 2), (4, 10), (12, 12), (14, 20), (22, 26), (28, 32), (34, 40), (42, 48),
              (50, 54), (56, 58), (60, 66), (75, 81), (83, 89)]
        self.assertEqual(semantic.spaced('Instructions for use:', None, None, 24), 'Instructions for use:')
        self.assertEqual(semantic.spaced('Instructions for', list('Instructions for'),
                                         boxes([(i * 8, i * 8 + 4) for i in range(16)]), 14),
                         'Instructions for')

    def test_spaces_are_never_removed_only_collapsed(self):
        text = 'Rub  on   the'
        self.assertEqual(semantic.spaced(text, None, None, 14), 'Rub on the')

    def test_punctuation_run_into_a_word(self):
        self.assertEqual(semantic.spaced('oil,Beeswax', None, None, 14), 'oil, Beeswax')
        self.assertEqual(semantic.spaced('layer.Cover', None, None, 14), 'layer. Cover')
        # Not inside a number or an address.
        self.assertEqual(semantic.spaced('1,000 info.us@herbion.com', None, None, 14),
                         '1,000 info.us@herbion.com')

    def test_saved_corrections_still_match_spaced_text(self):
        # An example saved when the reader ran words together must still
        # apply to the same block read with its spaces back.
        block = dict(box=[0, 0, 100, 40], label='Directions', text='Adults and children 2 years and older')
        example = dict(before=[dict(box=[0, 0, 1, 1], label='Directions',
                                    key=text_key('Adultsand children2yearsandolder'))],
                       after=[dict(box=[0, 0, .5, 1], label='Directions')])
        out, applied = apply_examples([block], (100, 40), [example],
                                       lambda: [dict(box=[0, 0, 40, 30], text='x')])
        self.assertEqual(applied, 1)


class ImageEdits(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.key = 'a' * 32
        self.dir = Path(self.tmp.name) / self.key
        self.dir.mkdir()
        self.id = 'b' * 32
        Image.new('RGB', (200, 100), 'white').save(self.dir / (self.id + '.png'))
        (self.dir / (self.id + '.json')).write_text(json.dumps(dict(
            id=self.id, name='x.png', width=200, height=100, mode='layout', state='ready',
            reviewed=True, blocks=[dict(label='Other text', text='old', box=[60, 30, 80, 40])])))
        patches = [mock.patch.object(app, 'DATA', Path(self.tmp.name)),
                   mock.patch.object(app, 'detect', lambda im, use_vlm: [dict(label='Other text', text='new', box=[0, 0, 5, 5])]),
                   mock.patch.object(app, 'learn', lambda im, b, d, e=None: (b, 0))]
        for p in patches:
            p.start(); self.addCleanup(p.stop)
        self.addCleanup(self.tmp.cleanup)

    def call(self, endpoint, body):
        # The endpoints read only the workspace header and the JSON body.
        class Request:
            headers = {'x-block-workspace': self.key}
            cookies = {}
            async def json(_):
                return body
        try:
            return 200, asyncio.run(endpoint(self.id, Request()))
        except app.HTTPException as e:
            return e.status_code, None

    def post(self, body):
        return self.call(app.edit_image, body)

    def test_boxes_move_with_the_picture_and_reset_restores_both(self):
        code, r = self.post(dict(crop=[50, 20, 150, 80]))
        self.assertEqual(code, 200)
        self.assertEqual((r['width'], r['height']), (100, 60))
        self.assertEqual(r['blocks'], [dict(label='Other text', text='old', box=[10, 10, 30, 20])])
        self.assertTrue(r['reviewed'])
        self.assertTrue((self.dir / (self.id + '.orig.png')).exists())
        # Turned clockwise on the cropped picture, then enlarged.
        r = self.post(dict(rotate=90))[1]
        self.assertEqual((r['width'], r['blocks'][0]['box']), (60, [40, 10, 50, 30]))
        r = self.post(dict(upscale=2))[1]
        self.assertEqual((r['width'], r['blocks'][0]['box']), (120, [80, 20, 100, 60]))
        r = self.post(dict(reset=True))[1]
        self.assertEqual((r['width'], r['height']), (200, 100))
        self.assertEqual(r['blocks'][0]['box'], [60, 30, 80, 40])
        self.assertNotIn('edits', r)
        self.assertFalse((self.dir / (self.id + '.orig.png')).exists())
        self.assertFalse((self.dir / (self.id + '.orig.json')).exists())

    def test_finding_blocks_again_is_asked_for(self):
        r = self.post(dict(contrast=True, reannotate=True))[1]
        self.assertEqual(r['blocks'][0]['text'], 'new')
        self.assertNotIn('reviewed', r)

    def test_bad_edits_are_refused(self):
        self.assertEqual(self.post(dict(crop=[0, 0, 500, 50]))[0], 422)
        self.assertEqual(self.post(dict(rotate=45))[0], 422)
        self.assertEqual(self.post({})[0], 422)
        self.assertEqual(self.post(dict(reset=True))[0], 409)

    def test_read_box_reads_only_inside_it(self):
        with mock.patch.object(app, 'read_region', lambda im, box, poly=None: {'text': 'x', 'size': im.size, 'box': box, 'poly': poly}):
            code, r = self.call(app.read_box, {'box': [10, 10, 60, 40]})
            self.assertEqual(r['box'], [10, 10, 60, 40])
            self.assertIsNone(r['poly'])
            # An outline is read through its own box, and must lie inside the image.
            code, r = self.call(app.read_box, {'poly': [[10, 10], [60, 10], [30, 40]]})
            self.assertEqual((r['box'], r['poly']), ([10, 10, 60, 40], [[10, 10], [60, 10], [30, 40]]))
            self.assertEqual(self.call(app.read_box, {'poly': [[10, 10], [60, 10]]})[0], 422)
        self.assertEqual(self.call(app.read_box, {'box': [10, 10, 5, 40]})[0], 422)

    def test_edit_backups_are_not_listed_and_removal_clears_everything(self):
        self.post(dict(crop=[50, 20, 150, 80]))
        class Request:
            headers = {'x-block-workspace': self.key}
            cookies = {}
        # The Reset backup X.orig.json shares the id and must not appear as a second image.
        self.assertEqual([r['id'] for r in app.listing(Request(), summary=True)['items']], [self.id])
        self.assertEqual(app.remove_images(Request(), batch='c' * 32), {'removed': 0})
        self.assertEqual(app.remove_images(Request()), {'removed': 1})
        self.assertEqual(list(self.dir.iterdir()), [])
        with self.assertRaises(app.HTTPException):
            app.remove_images(Request(), batch='nope')


if __name__ == '__main__':
    unittest.main()


@unittest.skipUnless(semantic.EN_READER.exists() and Path('/System/Library/Fonts/Supplemental/Arial.ttf').exists(), 'English reader not converted, or no Arial font')
class EnglishReader(unittest.TestCase):
    def test_reads_word_spaces_on_a_line_that_fills_the_input(self):
        import cv2, numpy as np
        from PIL import ImageDraw, ImageFont
        line = Image.new('RGB', (900, 48), 'white')
        ImageDraw.Draw(line).text((6, 6), 'Keep out of reach and sight of children. Store in a cool dry place',
                                  font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 30), fill='black')
        (text, score), = semantic.reader().text_rec([cv2.cvtColor(np.asarray(line), cv2.COLOR_RGB2BGR)])[0]
        self.assertIn('out of reach and sight of children', text)
