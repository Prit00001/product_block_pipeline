"""Turn a Label Studio export into the COCO dataset PaddleX trains on.

The boxes carry no labels, so every one becomes the same class. That is not a
loss: what the model has to learn here is where a block begins and ends, which
is the part the hand-written rules get wrong, and the label is decided
afterwards from the text by layout.py.
"""
import argparse
import collections
import json
import pathlib
import random
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from evaluate import index_images, load_labelstudio, locate  # noqa: E402

CLASS = 'block'
SMALLEST = 4  # a box thinner than this is a slip of the mouse, not a block


def coco(records, start=1):
    images, annotations, next_id = [], [], start
    for image_id, (name, width, height, boxes) in enumerate(records, 1):
        images.append({'id': image_id, 'file_name': name,
                       'width': width, 'height': height})
        for box in boxes:
            x0, y0, x1, y1 = box
            annotations.append({'id': next_id, 'image_id': image_id,
                                'category_id': 1, 'iscrowd': 0,
                                'bbox': [x0, y0, x1-x0, y1-y0],
                                'area': (x1-x0)*(y1-y0)})
            next_id += 1
    return {'images': images, 'annotations': annotations,
            'categories': [{'id': 1, 'name': CLASS}]}


def gather(annotations, images):
    from PIL import Image, ImageOps
    drawn, turned = load_labelstudio(annotations)
    known = index_images(images)
    records, missing, dropped = [], [], 0
    for name, boxes in drawn.items():
        found = locate(name, known)
        if found is None:
            missing.append(name)
            continue
        with Image.open(found) as raw:
            picture = ImageOps.exif_transpose(raw)
            width, height = picture.size
        kept = []
        for x0, y0, x1, y1 in boxes:
            # Clamp to the page: a box dragged past the edge is still a block.
            x0, y0 = max(0, min(x0, width)), max(0, min(y0, height))
            x1, y1 = max(0, min(x1, width)), max(0, min(y1, height))
            if x1-x0 >= SMALLEST and y1-y0 >= SMALLEST:
                kept.append([x0, y0, x1, y1])
            else:
                dropped += 1
        if kept:
            records.append((found, width, height, kept))
    return records, {'rotated': turned, 'missing': missing, 'tiny': dropped}


def build(annotations, images, out, holdout=.15, seed=0):
    records, notes = gather(annotations, images)
    if not records:
        raise SystemExit('no annotated image was found; check the images folder')
    random.Random(seed).shuffle(records)
    cut = max(1, int(len(records)*holdout))
    if cut >= len(records):
        raise SystemExit(f'{len(records)} annotated image(s) is too few to hold '
                         f'any back; a run with nothing to train on wastes hours')
    parts = {'val': records[:cut], 'train': records[cut:]}
    root = pathlib.Path(out)
    (root/'images').mkdir(parents=True, exist_ok=True)
    (root/'annotations').mkdir(parents=True, exist_ok=True)
    counts = collections.Counter()
    for split, chosen in parts.items():
        named = []
        for source, width, height, boxes in chosen:
            target = root/'images'/source.name
            if not target.exists():
                shutil.copy2(source, target)
            named.append((source.name, width, height, boxes))
            counts[split+' boxes'] += len(boxes)
        counts[split+' images'] = len(chosen)
        (root/'annotations'/f'instances_{split}.json').write_text(
            json.dumps(coco(named)))
    return counts, notes


def self_check():
    out = coco([('a.jpg', 100, 200, [[10, 20, 40, 60]])])
    assert out['images'] == [{'id': 1, 'file_name': 'a.jpg',
                              'width': 100, 'height': 200}]
    only = out['annotations'][0]
    assert only['bbox'] == [10, 20, 30, 40] and only['area'] == 1200
    assert out['categories'][0]['name'] == CLASS
    print('self-check ok')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotations', nargs='?')
    parser.add_argument('images', nargs='?')
    parser.add_argument('--out', default=str(pathlib.Path(__file__).parent/'dataset'))
    parser.add_argument('--holdout', type=float, default=.15)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check or not args.annotations:
        self_check()
    else:
        counts, notes = build(args.annotations, args.images, args.out, args.holdout)
        for key in sorted(counts):
            print(f'{key:<14} {counts[key]}')
        if notes['rotated']:
            print(f"skipped {notes['rotated']} rotated boxes")
        if notes['tiny']:
            print(f"skipped {notes['tiny']} boxes under {SMALLEST}px")
        if notes['missing']:
            print(f"{len(notes['missing'])} images not found, "
                  f"first: {notes['missing'][:3]}")
        print(f"dataset written to {args.out}")
