import unittest

from feedback import apply_examples, correction_examples


def block(label, box, text):
    return dict(label=label,box=box,text=text)


class FeedbackTests(unittest.TestCase):
    def test_merge_transfers_to_new_image_and_keeps_its_text(self):
        before=[block('Ingredients',[10,10,70,22],'Ingredients:'),
                block('Other text',[10,32,100,58],'Water, glycerin 5 mg and mint.')]
        after=[block('Ingredients',[10,10,100,58],'Ingredients: Water, glycerin 5 mg and mint.')]
        samples=correction_examples(before,after,(120,80))
        target=[block('Ingredients',[20,20,140,44],'Ingredients:'),
                block('Other text',[20,64,200,116],'Water, glycerin 7 mg and mint.')]
        result,count=apply_examples(target,(240,160),samples,lambda:[])
        self.assertEqual(count,1)
        self.assertEqual(result,[block('Ingredients',[20,20,200,116],'Ingredients:\nWater, glycerin 7 mg and mint.')])

    def test_text_or_layout_mismatch_keeps_prediction(self):
        old=block('Other text',[10,10,100,30],'For allergens, see ingredients in bold.')
        samples=correction_examples([old],[dict(old,label='Allergens')],(120,80))
        for candidate in [dict(old,box=[10,40,100,65]),dict(old,text='Take two tablets with food in the morning.')]:
            self.assertEqual(apply_examples([candidate],(120,80),samples,lambda:[]),([candidate],0))

    def test_split_uses_destination_ocr(self):
        old=block('Other text',[10,10,100,50],'Active ingredient 2 mg\nExcipients: water.')
        new=[block('Active ingredients',[10,10,100,29],''),
             block('Excipients',[10,30,100,50],'')]
        samples=correction_examples([old],new,(120,80))
        candidate=dict(old,text='Active ingredient 4 mg\nExcipients: water.')
        lines=[dict(new[0],text='Active ingredient 4 mg'),dict(new[1],text='Excipients: water.')]
        result,count=apply_examples([candidate],(120,80),samples,lambda:lines)
        self.assertEqual(count,1)
        self.assertEqual(result,lines)

    def test_deletion_cannot_remove_boxes_on_other_images(self):
        old=block('Other text',[10,10,100,30],'Some crucial information.')
        self.assertEqual(correction_examples([old],[],(120,80)),[])


if __name__=='__main__':
    unittest.main()
