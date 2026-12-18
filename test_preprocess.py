"""Manual preprocessing: each option does one thing, in a fixed order."""
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageFilter

import semantic
from semantic import preprocess


def picture(w=40, h=20, colour=(255, 255, 255)):
    return Image.new('RGB', (w, h), colour)


class PreprocessTests(unittest.TestCase):

    def test_defaults_flatten_and_nothing_else(self):
        """What upload always did: the flatten, no other change."""
        with mock.patch.object(semantic, 'deskew', side_effect=lambda i: i) as flat:
            out = preprocess(picture())
        flat.assert_called_once()
        self.assertEqual(out.size, (40, 20))

    def test_flatten_can_be_turned_off(self):
        with mock.patch.object(semantic, 'deskew') as flat:
            preprocess(picture(), flatten=False)
        flat.assert_not_called()

    def test_rotate_turns_clockwise(self):
        """A mark at the top left goes to the top right after 90 degrees."""
        im = picture(40, 20)
        im.putpixel((0, 0), (255, 0, 0))
        out = preprocess(im, flatten=False, rotate=90)
        self.assertEqual(out.size, (20, 40))
        self.assertEqual(out.getpixel((19, 0)), (255, 0, 0))

    def test_rotate_half_a_turn_keeps_the_size(self):
        im = picture(40, 20)
        im.putpixel((0, 0), (255, 0, 0))
        out = preprocess(im, flatten=False, rotate=180)
        self.assertEqual(out.size, (40, 20))
        self.assertEqual(out.getpixel((39, 19)), (255, 0, 0))

    def test_rotation_comes_before_the_flatten(self):
        """The flatten has to see the label upright."""
        seen = []
        with mock.patch.object(semantic, 'deskew',
                               side_effect=lambda i: seen.append(i.size) or i):
            preprocess(picture(40, 20), rotate=90)
        self.assertEqual(seen, [(20, 40)])

    def test_enlarge_scales_both_sides(self):
        self.assertEqual(preprocess(picture(), flatten=False, upscale=3).size, (120, 60))

    def test_enlarge_stops_at_the_upload_limit(self):
        with mock.patch.object(semantic, 'MAX_PIXELS', 10_000):
            out = preprocess(picture(100, 50), flatten=False, upscale=3)
        self.assertLessEqual(out.width * out.height, 10_000)
        self.assertGreater(out.width, 100)

    def test_contrast_widens_a_flat_range(self):
        ramp = np.tile(np.linspace(100, 150, 50, dtype=np.uint8), (20, 1))
        im = Image.fromarray(np.stack([ramp] * 3, axis=-1))
        out = np.asarray(preprocess(im, flatten=False, contrast=True))
        self.assertGreater(int(out.max()) - int(out.min()), 150 - 100 + 100)

    def test_sharpen_steepens_an_edge(self):
        edge = np.zeros((20, 40, 3), dtype=np.uint8)
        edge[:, 20:] = 255
        soft = Image.fromarray(edge).filter(ImageFilter.GaussianBlur(2))
        before = np.abs(np.diff(np.asarray(soft)[10, :, 0].astype(int))).max()
        after = np.abs(np.diff(np.asarray(preprocess(soft, flatten=False, sharpen=True))[10, :, 0].astype(int))).max()
        self.assertGreater(after, before)


if __name__ == '__main__':
    unittest.main()
