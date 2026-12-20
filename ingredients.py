"""Recover wrapped ingredient paragraphs from spatially adjacent OCR lines."""
import re
from detector import bounds

HEADINGS = (
    ('Active ingredients', re.compile(r'^\W*active\s*ingredients?\s*(?:w\s*/\s*w\s*)?(?:[:：]|$)', re.I)),
    ('Excipients', re.compile(r'^\W*(?:excipients?|inactive\s*ingredients?)\s*(?:[:：]|$)', re.I)),
    ('Ingredients', re.compile(r'^\W*(?:(?:other|full)\s*)?ingredients?\s*(?:[:：]|$)', re.I)),
)
HOLDER = re.compile(r'^\W*(?:marketing\s*authori[sz]ation\b|traditional\s*herbal\s*registration\s*holder)', re.I)
LICENCE = re.compile(r'^\W*(?:PL\s*\d{4,6}\s*/\s*\d{3,5}|THR\s*(?:No\.?\s*)?\d+\s*/\s*\d+)', re.I)

def ingredient_label(text):
    return next((label for label, pattern in HEADINGS if pattern.match(text)), None)

STOP = re.compile(
    r'^\W*(?:for\s*allergens?|allergen(?:s|\s*(?:advice|information|warning))?\b'
    r'|allergy\s*advice|peas\s*are\s*legumes\b|may\s*contain|contains\s*:|suggested\s*use|recommended\s*(?:use|intake|dose)'
    r'|directions|method\s*of\s*(?:intake|use)|precaution|important\s*information|packing\s*material|customer\s*cent|warning|caution|storage|store\s*in|keep\s*out|nutrition(?:al)?\s*(?:facts|information|$)'
    r'|supplement\s*facts|product\s*information|typical\s*(?:values|per)|amount\s*per|serving\s*size'
    r'|total\s*weight|this\s*product\s*does\s*not\s*contain|free\s*from|nrv\s*[=≠:]|[*†‡]?\s*nutrient\s*reference\s*value|this\s*pack\s*contains|best\s*before|expiry|manufactured|distributed|net\s*(?:weight|wt))', re.I
)

def ingredient_spans(lines):
    groups = []
    candidates = sorted(enumerate(lines), key=lambda pair: pair[1]['box'][1])
    for anchor, line in enumerate(lines):
        label = ingredient_label(line['text'])
        if label is None:
            continue
        left, top, right, bottom = line['box']
        height = bottom - top
        if height <= 0:
            continue
        ids = [anchor]
        previous = line['box']
        standalone = any(pattern.fullmatch(line['text'].strip()) for _, pattern in HEADINGS)
        center = (left + right) / 2
        centered_body = False
        ended = False
        for i, candidate in candidates:
            x, y, r, d = candidate['box']
            if y <= top + height * .45 or y <= previous[1] + height * .4:
                continue
            first = len(ids) == 1
            previous_left, previous_top, previous_right, previous_bottom = previous
            aligned = abs(x - (left if first else previous_left)) <= max(height * 1.8, (right-left) * .12)
            centered = abs((x+r)/2-center) <= max(height, (r-x)*.12)
            if not aligned and not (standalone and centered and (centered_body or first and r-x>=right-left)):
                continue
            gap = y - previous_bottom
            normal_gap = max(height, previous_bottom - previous_top) * .85
            heading_gap = first and standalone and gap <= height * 2.4
            if gap > normal_gap and not heading_gap:
                break
            if (ingredient_label(candidate['text']) or STOP.match(candidate['text'])
                    or HOLDER.match(candidate['text']) or LICENCE.match(candidate['text'])):
                break
            if d-y > height*(2.2 if standalone else 1.65):
                break
            # A full stop ends the list only if a new sentence follows. A label
            # printed in lower case lists its parts one after another
            # ("... rapeseed oil." then "salt & vinegar corn hoops (26%): ..."),
            # and the next sentence there starts with a capital.
            # ponytail: a capital after the stop is the only test
            if ended and not candidate['text'].lstrip()[:1].islower():
                break
            if first:
                centered_body = centered and not aligned
            ids.append(i)
            previous = candidate['box']
            if candidate['text'].rstrip().endswith(('.', '。')) and not candidate['text'].rstrip().endswith(('mg.', 'g.')):
                ended = True
        members = [lines[i] for i in ids]
        if len(members) > 1:
            x, y, r, d = bounds([m['box'] for m in members])
            for i, line in candidates:
                a, b, c, e = line['box']
                if i in ids or ingredient_label(line['text']) or STOP.match(line['text']) or HOLDER.match(line['text']) or LICENCE.match(line['text']):
                    continue
                # OCR may return one printed row as several fragments.
                if x-height*.25 <= a and c <= r+height*.25 and y <= b and e <= d:
                    if any(min(e,m['box'][3])-max(b,m['box'][1]) >= .45*(e-b) for m in members[1:]):
                        ids.append(i)
            members = sorted((lines[i] for i in ids), key=lambda m: (m['box'][1],m['box'][0]))
        groups.append((dict(label=label,box=bounds([m['box'] for m in members]),text='\n'.join(m['text'] for m in members)), set(ids)))
    return groups
