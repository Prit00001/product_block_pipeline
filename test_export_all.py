import json, tempfile, unittest
from pathlib import Path
from unittest import mock
import app

A='a'*32; B='b'*32

import hashlib

def record(directory, name, state='ready'):
    directory.mkdir(parents=True, exist_ok=True)
    # Stored records have hex ids; the file name is only the label.
    i=hashlib.md5(name.encode()).hexdigest()
    app.save(directory/(i+'.json'), dict(id=i, name=name, width=10, height=10, state=state,
                                          blocks=[dict(box=[0,0,5,5], label='Other text', text=name)]))

class ExportAllTests(unittest.TestCase):
    def test_every_completed_image_across_workspaces_and_nothing_else(self):
        with tempfile.TemporaryDirectory() as root:
            data=Path(root)
            record(data/A, 'Amazon_1.jpg')
            record(data/A, 'Amazon_2.jpg', state='queued')   # not finished: left out
            record(data/B, '03/Ebid_9.jpg')
            record(data/'not-a-workspace', 'stray.jpg')       # not a workspace: ignored
            with mock.patch.object(app, 'DATA', data):
                response = app.export_everything()
                written = json.loads(Path(response.path).read_text())
        self.assertEqual(sorted(written), ['03/Ebid_9.jpg', 'Amazon_1.jpg'])
        self.assertEqual(response.filename, 'all-annotations.json')

if __name__ == '__main__':
    unittest.main()
