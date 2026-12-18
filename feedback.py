"""Transfer saved corrections to strongly matching OCR and layouts."""
from difflib import SequenceMatcher
import re

from detector import bounds


def area(box):
    x, y, r, d = box
    return max(0, r-x) * max(0, d-y)


def overlap(a, b):
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def normalized(box, size):
    return [round(v/size[i%2], 5) for i, v in enumerate(box)]


def text_key(text):
    tokens = re.findall(r'[a-z]+|\d+(?:[.,]\d+)?', text.lower())
    return ' '.join('#' if t[0].isdigit() else t for t in tokens)


def correction_examples(before, after, size):
    """Record just changed overlapping groups, including merges and splits."""
    before = [{k:b[k] for k in ('box','label','text')} for b in before]
    after = [{k:b[k] for k in ('box','label','text')} for b in after]
    remaining = before.copy()
    changed = []
    for block in after:
        if block in remaining:
            remaining.remove(block)
        else:
            changed.append(block)
    examples = []
    while remaining and changed:
        originals = [remaining.pop()]
        edits = []
        while True:
            added = [b for b in changed if any(overlap(a['box'], b['box']) >= .55*min(area(a['box']),area(b['box'])) for a in originals)]
            if not added:
                break
            edits.extend(added)
            changed = [b for b in changed if b not in added]
            linked = [a for a in remaining if any(overlap(a['box'], b['box']) >= .55*min(area(a['box']),area(b['box'])) for b in edits)]
            originals.extend(linked)
            remaining = [a for a in remaining if a not in linked]
        keys = [text_key(b['text']) for b in originals]
        if not edits or not all(keys) or sum(len(k) for k in keys)<10:
            continue
        if len(originals)>12 or len(edits)>12:
            continue
        examples.append({
            'before':[dict(box=normalized(b['box'],size),label=b['label'],key=k) for b,k in zip(originals,keys)],
            'after':[dict(box=normalized(b['box'],size),label=b['label']) for b in edits],
        })
    return examples


def mapped_box(box, source, target, size):
    result=[]
    for i,v in enumerate(box):
        axis=i%2
        span=source[axis+2]-source[axis]
        if span<=0:
            return None
        proportion=(v-source[axis])/span
        value=target[axis]+proportion*(target[axis+2]-target[axis])
        result.append(max(0,min(size[axis],round(value))))
    return result if area(result)>0 else None


def assign_text(lines, boxes):
    texts=[[] for _ in boxes]
    for line in lines:
        cover=[overlap(line['box'],box) for box in boxes]
        best=max(range(len(boxes)),key=cover.__getitem__)
        if cover[best] >= .66*area(line['box']):
            texts[best].append(line.get('spaced',line['text']))
    return ['\n'.join(group) for group in texts]


def apply_examples(blocks, size, examples, read_lines):
    """Apply close matches once; keep uncertain or competing blocks intact."""
    result=list(blocks)
    features=[(normalized(b['box'],size),text_key(b['text'])) for b in blocks]
    used=set()
    applied=0
    lines=None
    for example in examples:
        ids=[]
        for pattern in example['before']:
            choices=[]
            for i,b in enumerate(blocks):
                if i in used or i in ids or b['label']!=pattern['label']:
                    continue
                box,key=features[i]
                # Compare without spaces: the reader's spacing changed (r10
                # puts back the word gaps it dropped), and examples saved
                # before that must still match the same print.
                key,known=key.replace(' ',''),pattern['key'].replace(' ','')
                shared=overlap(box,pattern['box'])
                iou=shared/(area(box)+area(pattern['box'])-shared) if shared else 0
                if iou<.75 or abs(len(key)-len(known))>.18*max(len(key),len(known)):
                    continue
                similarity=SequenceMatcher(None,key,known,autojunk=False).ratio()
                if similarity>=.90:
                    choices.append((iou*similarity,i))
            choices.sort(reverse=True)
            if not choices or (len(choices)>1 and choices[0][0]-choices[1][0]<.08):
                break
            ids.append(choices[0][1])
        if len(ids)!=len(example['before']):
            continue
        source=bounds([b['box'] for b in example['before']])
        originals=[blocks[i] for i in ids]
        target=bounds([b['box'] for b in originals])
        boxes=[mapped_box(b['box'], source, target, size) for b in example['after']]
        if not all(boxes) or any(
            overlap(a,b['box'])>.2*min(area(a),area(b['box']))
            for a in boxes for b in result
            if not b.get('container') and all(b is not original for original in originals)
        ):
            continue
        if len(boxes)==1 and overlap(boxes[0],target)>=.95*max(area(target),area(boxes[0])):
            texts=['\n'.join(b['text'] for b in sorted(originals,key=lambda b:(b['box'][1],b['box'][0])))]
        else:
            if lines is None:
                lines=read_lines()
            texts=assign_text(lines,boxes)
            if not all(texts):
                continue
        result=[b for b in result if all(b is not original for original in originals)]
        result.extend(dict(box=box,label=b['label'],text=text) for box,b,text in zip(boxes,example['after'],texts))
        used.update(ids)
        applied+=1
    return sorted(result,key=lambda b:(b['box'][1],b['box'][0])),applied
