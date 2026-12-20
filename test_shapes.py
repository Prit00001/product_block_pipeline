import unittest
import numpy as np
from PIL import Image
from fastapi import HTTPException
import app,semantic

class ShapeTests(unittest.TestCase):
    def test_a_shape_needs_three_points_inside_the_image(self):
        self.assertEqual(app.valid_poly([[0,0],[10,0],[5,8]],20,20),[[0,0],[10,0],[5,8]])
        for bad in ([[0,0],[5,5]],[[0,0],[30,0],[5,8]],[[0,0],[5,5],[10,10]],[[0,0],[1.5,0],[5,8]],'x'):
            with self.assertRaises(HTTPException): app.valid_poly(bad,20,20)

    def test_box_is_the_box_around_the_shape(self):
        self.assertEqual(app.bounds([[3,9],[10,2],[6,12]]),[3,2,10,12])

    def test_shape_turns_and_scales_with_the_picture(self):
        b=dict(label='Other text',text='',box=[0,0,10,10],poly=[[0,0],[10,0],[0,10]])
        out=app.carried([b],None,90,(20,10),(10,20))
        # turned clockwise: (x,y) -> (H-y,x) with H=10
        self.assertEqual(out[0]['poly'],[[10,0],[10,10],[0,0]])
        self.assertEqual(out[0]['box'],[0,0,10,10])
        out=app.carried([b],[0,0,5,5],0,(20,10),(10,10))
        self.assertEqual(out[0]['poly'],[[0,0],[10,0],[0,10]])  # clamped to the crop, then scaled 2x
        plain=app.carried([dict(b,poly=None)],None,0,(20,10),(20,10))
        self.assertNotIn('poly',plain[0])

    def test_words_outside_the_outline_are_not_read(self):
        from PIL import ImageDraw,ImageFont
        try: font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',40)
        except OSError: self.skipTest('no Arial')
        im=Image.new('RGB',(600,200),'white'); d=ImageDraw.Draw(im)
        d.text((10,60),'LEFT SIDE',fill='black',font=font); d.text((330,60),'RIGHT SIDE',fill='black',font=font)
        poly=[[0,0],[300,0],[300,200],[0,200]]
        text=semantic.read_region(im,[0,0,300,200],poly)['text']
        self.assertIn('LEFT',text.upper()); self.assertNotIn('RIGHT',text.upper())
        # a triangle that cuts through the left words keeps only what is inside it
        tri=[[0,0],[0,200],[100,200]]
        full=semantic.read_region(im,[0,0,300,200],poly)['text']
        cut=semantic.read_region(im,[0,0,100,200],tri)['text']
        self.assertNotEqual(full,cut)

if __name__=='__main__': unittest.main()
