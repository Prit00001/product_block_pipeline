import io, json, tempfile, unittest, zipfile
from pathlib import Path
from unittest import mock
import app
from test_export_all import record, A

class ExportZipTests(unittest.TestCase):
    def test_one_json_per_image_named_after_it(self):
        with tempfile.TemporaryDirectory() as root:
            data=Path(root)
            record(data/A, 'Amazon_1.jpg')
            record(data/A, '03/Amazon_1.jpg')                 # same picture name twice: suffixed
            record(data/A, 'Amazon_2.png')
            record(data/A, 'Amazon_3.jpg', state='queued')   # not finished: left out
            request=mock.Mock(headers={'x-block-workspace':A}, cookies={})
            with mock.patch.object(app, 'DATA', data):
                response=app.export_zip(request)
        archive=zipfile.ZipFile(io.BytesIO(response.body))
        self.assertEqual(sorted(archive.namelist()),
                         ['annotations/Amazon_1 (2).json','annotations/Amazon_1.json','annotations/Amazon_2.json'])
        self.assertEqual(json.loads(archive.read('annotations/Amazon_2.json')),
                         {'Amazon_2.png':[{'box':[0,0,5,5],'text':'Amazon_2.png'}]})

if __name__ == '__main__':
    unittest.main()
