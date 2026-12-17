"""Score the pipeline's grouping against hand-drawn boxes.

The annotations carry no labels, so this measures the one thing they can
measure: where a block begins and ends. Two failures matter and neither
shows up in a plain IoU score. A panel returned as six fragments is
shattered, and six panels returned as one are merged; both can sit at the
same average overlap as a clean result.
"""
import argparse
import collections
import json
import pathlib
import re
import sys

CONTAINED = .7   # a prediction this far inside a drawn box belongs to it
MATCHED = .5     # IoU at which a prediction counts as that box


def overlap(a, b):
    wide = min(a[2], b[2])-max(a[0], b[0])
    tall = min(a[3], b[3])-max(a[1], b[1])
    return wide*tall if wide > 0 and tall > 0 else 0


def area(box):
    return max(0, box[2]-box[0])*max(0, box[3]-box[1])


def iou(a, b):
    both = overlap(a, b)
    return both/(area(a)+area(b)-both) if both else 0.


def covered(box, host):
    """Fraction of box that host contains."""
    return overlap(box, host)/area(box) if area(box) else 0.


def load_labelstudio(path):
    """Drawn boxes per image basename, in that image's own pixels.

    Label Studio writes x, y, width and height as percentages of the image
    it was drawn on, so each one needs its own original_width to become
    pixels. A rotated box is skipped: this pipeline has no way to express it.
    """
    raw = json.loads(pathlib.Path(path).read_text())
    if isinstance(raw, dict):
        raw = raw.get('annotations') or raw.get('tasks') or [raw]
    drawn, turned = collections.OrderedDict(), 0
    for task in raw:
        source = (task.get('data') or {}).get('image') or task.get('image') or ''
        name = pathlib.PurePosixPath(str(source).split('?')[0]).name
        results = []
        for block in task.get('annotations') or task.get('completions') or []:
            results.extend(block.get('result') or [])
        results.extend(task.get('result') or [])
        boxes = []
        for item in results:
            value = item.get('value') or {}
            if not {'x', 'y', 'width', 'height'} <= value.keys():
                continue
            if value.get('rotation'):
                turned += 1
                continue
            w, h = item.get('original_width'), item.get('original_height')
            if not w or not h:
                continue
            left, top = value['x']*w/100., value['y']*h/100.
            boxes.append([round(left), round(top),
                          round(left+value['width']*w/100.),
                          round(top+value['height']*h/100.)])
        if name and boxes:
            drawn.setdefault(name, []).extend(boxes)
    return drawn, turned


def compare(truth, predicted):
    """How the predicted boxes stand against the drawn ones, for one image."""
    hit = sum(any(iou(drawn, guess) >= MATCHED for guess in predicted)
              for drawn in truth)
    shattered = sum(sum(covered(guess, drawn) >= CONTAINED
                        for guess in predicted) > 1 for drawn in truth)
    merged = sum(sum(covered(drawn, guess) >= CONTAINED
                     for drawn in truth) > 1 for guess in predicted)
    return {'drawn': len(truth), 'predicted': len(predicted), 'hit': hit,
            'shattered': shattered, 'merged': merged}


def report(totals, images):
    drawn, predicted = totals['drawn'], totals['predicted']
    lines = [f"images            {images}",
             f"boxes drawn       {drawn}",
             f"blocks predicted  {predicted}"]
    if drawn:
        lines += [f"matched at IoU {MATCHED:g}  {totals['hit']}/{drawn}"
                  f"  ({totals['hit']/drawn:.1%} recall)",
                  f"shattered         {totals['shattered']}"
                  f"  ({totals['shattered']/drawn:.1%} of drawn boxes came back in pieces)"]
    if predicted:
        lines.append(f"merged            {totals['merged']}"
                     f"  ({totals['merged']/predicted:.1%} of blocks swallowed two drawn boxes)")
    return '\n'.join(lines)


PREFIXED = re.compile(r'^[0-9a-f]{6,}-(?=.)', re.I)


def index_images(folder):
    """Every image under folder, reachable by name and by unprefixed name.

    Label Studio renames what it stores, putting a hash in front of the file
    it was given ("9af2c1-front.jpg"), so the export rarely names the file
    sitting on disk. Walk the folder once: a thousand annotations would
    otherwise be a thousand walks.
    """
    known = {}
    for path in pathlib.Path(folder).rglob('*'):
        if path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp', '.bmp'):
            known.setdefault(path.name, path)
            bare = PREFIXED.sub('', path.name)
            if bare != path.name:
                known.setdefault(bare, path)
    return known


def locate(name, known):
    return known.get(name) or known.get(PREFIXED.sub('', name))


def run(annotations, images, limit=None, deskew=False):
    from PIL import Image, ImageOps
    import semantic
    drawn, turned = load_labelstudio(annotations)
    if turned:
        print(f"skipped {turned} rotated boxes", file=sys.stderr)
    known = index_images(images)
    totals, seen, missing = collections.Counter(), 0, []
    for name, truth in list(drawn.items())[:limit]:
        found = locate(name, known)
        if found is None:
            missing.append(name)
            continue
        picture = ImageOps.exif_transpose(Image.open(found)).convert('RGB')
        if deskew:
            picture = semantic.deskew(picture)
        blocks = semantic.detect(picture, use_vlm=False)
        totals.update(compare(truth, [b['box'] for b in blocks]))
        seen += 1
        print(f"  {name}: {totals['hit']}/{totals['drawn']} so far", file=sys.stderr)
    if missing:
        print(f"{len(missing)} images not found, first: {missing[:3]}", file=sys.stderr)
    return report(totals, seen)


def self_check():
    """One drawn panel, three predictions inside it: shattered, not matched."""
    panel = [0, 0, 100, 100]
    pieces = [[0, 0, 100, 30], [0, 32, 100, 62], [0, 64, 100, 100]]
    assert compare([panel], pieces) == {'drawn': 1, 'predicted': 3, 'hit': 0,
                                        'shattered': 1, 'merged': 0}
    assert compare([panel], [[2, 2, 98, 98]])['hit'] == 1
    halves = [[0, 0, 100, 48], [0, 52, 100, 100]]
    assert compare(halves, [panel]) == {'drawn': 2, 'predicted': 1, 'hit': 0,
                                        'shattered': 0, 'merged': 1}
    assert locate('9af2c1-front.jpg', {'front.jpg': 'p'}) == 'p'
    assert locate('front.jpg', {'9af2c1-front.jpg': 'p', 'front.jpg': 'p'}) == 'p'
    assert locate('missing.jpg', {'front.jpg': 'p'}) is None
    print('self-check ok')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotations', nargs='?', help='Label Studio JSON export')
    parser.add_argument('images', nargs='?', help='folder holding the images')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--deskew', action='store_true',
                        help='flatten first; drawn boxes must then be in flattened pixels too')
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check or not args.annotations:
        self_check()
    else:
        print(run(args.annotations, args.images, args.limit, args.deskew))
