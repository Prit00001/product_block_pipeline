"""Recognize printed boundaries that should survive model grouping."""
import re
from detector import bounds
from ingredients import HOLDER, LICENCE, STOP, ingredient_label

TABLE_HEADING = re.compile(r'^[^A-Za-z]*(?:nutrition(?:al)?(?:\s*(?:facts|information|info))?|supplement\s*facts|typical\s*values|product\s*information)\s*[:：]?$', re.I)
VALUE = re.compile(r'\d\s*(?:kcal|kj|mg|[µμu]g|mcg|g\b|%)', re.I)
FOOTNOTE = re.compile(r'(?:nutrient\s*reference\s*value|daily\s*value|(?:no\s*)?NRV\s*(?:not|established|=))', re.I)
ALLERGEN = re.compile(r'^\W*(?:peas\s*are\s*legumes|for\s*allergens?|allergy\s*advice|allergen\s*(?:information|advice)|may\s*contain)', re.I)

COLUMN_HEADER = re.compile(r'amount\s*per\s*(?:serving|dose|portion)|%?\s*(?:NRV|DV)\s*[*†‡]?\s*$|typical\s*per', re.I)
COLUMN_MARK = re.compile(r'^[\s*†‡–—-]+$')

def borderless_tables(lines):
    """Keep measured rows, column headers and contiguous notes in one region."""
    found = []
    ordered = sorted(enumerate(lines), key=lambda pair: pair[1]['box'][1])
    for start, heading in enumerate(lines):
        if not TABLE_HEADING.fullmatch(heading['text'].strip()):
            continue
        left, top, _, bottom = heading['box']
        height = bottom-top
        panel = [(start, heading)]
        amounts = []
        has_columns = False
        in_notes = False
        previous_bottom = bottom
        for i, line in ordered:
            x,y,r,d = line['box']
            if i == start or y < top-height*.4:
                continue
            if y-previous_bottom > height*1.7:
                break
            text = line['text']
            if FOOTNOTE.search(text) and amounts:
                panel.append((i,line))
                previous_bottom=max(previous_bottom,d)
                in_notes=True
                continue
            if in_notes:
                break
            column = COLUMN_HEADER.search(text)
            if ingredient_label(text) or HOLDER.match(text) or LICENCE.match(text) or (
                    STOP.match(text) and not column and not re.match(r'^\W*serving\s*size',text,re.I)):
                break
            has_columns |= bool(column)
            if VALUE.search(text) and not column:
                amounts.append((x,y,r,d))
            panel.append((i,line))
            previous_bottom=max(previous_bottom,d)
        minimum = 2 if has_columns else 5
        spread = height*.65 if has_columns else height*2
        if len(amounts)<minimum or max(b[1] for b in amounts)-min(b[1] for b in amounts)<spread:
            continue
        measured_right=max([b[2] for b in amounts]+[l['box'][2] for _,l in panel if COLUMN_HEADER.search(l['text'])])
        panel=[(i,line) for i,line in panel if line['box'][0]<measured_right or (
            COLUMN_MARK.fullmatch(line['text']) and line['box'][2]<=measured_right+height*.6)]
        box=bounds([line['box'] for _,line in panel])
        ids={i for i,_ in panel}
        if not any(ids & existing for _,existing in found):
            found.append((dict(label='Composition table',box=box,text='\n'.join(l['text'] for _,l in panel)),ids))
    return found

def allergen_sections(lines):
    groups = []
    used = set()
    ordered = sorted(enumerate(lines), key=lambda pair: pair[1]['box'][1])
    for i, line in ordered:
        if i in used or not ALLERGEN.match(line['text']):
            continue
        members = [(i, line)]
        x, y, r, bottom = line['box']
        height = bottom-y
        if re.match(r'^\W*(?:peas\s*are\s*legumes|allergy\s*advice|allergen\s*(?:information|advice))', line['text'], re.I):
            for j, candidate in ordered:
                a,b,c,d = candidate['box']
                if j in used or b<=y+height*.6:
                    continue
                aligned = abs(a-x)<=height or abs((a+c)-(x+r))<=2*height
                if not aligned:
                    continue
                may_contain = re.match(r'^\W*may\s*contain',candidate['text'],re.I)
                if b-bottom>height*.8 or ingredient_label(candidate['text']) or (STOP.match(candidate['text']) and not may_contain):
                    break
                if members[-1][1]['text'].rstrip().endswith('.') and not may_contain:
                    break
                members.append((j,candidate))
                bottom=max(bottom,d)
        ids={j for j,_ in members}
        used.update(ids)
        groups.append((dict(label='Allergens',box=bounds([m['box'] for _,m in members]),text='\n'.join(m['text'] for _,m in members)),ids))
    return groups


def medicine_identity(lines, sections):
    """Split a prominently printed medicine name from its adjacent logo and formulation."""
    active = next((b for b,_ in sections if b['label']=='Active ingredients'), None)
    if not active:
        return []
    above = [(i,line) for i,line in enumerate(lines) if line['box'][3] <= active['box'][1]]
    if len(above) < 4:
        return []
    title_id, title = max(above, key=lambda pair: pair[1]['box'][3]-pair[1]['box'][1])
    x,y,r,d = title['box']
    height = d-y
    if len(title['text'].split())>5 or len(title['text'])>45:
        return []
    formulation = [(i,line) for i,line in above if i!=title_id
                   and line['box'][1]>=d-height*.2
                   and abs(line['box'][0]-x)<=height*.4]
    formulation.sort(key=lambda pair: pair[1]['box'][1])
    if len(formulation)<2 or height<1.4*max(l['box'][3]-l['box'][1] for _,l in formulation):
        return []
    text='\n'.join(l['text'] for _,l in formulation)
    if not re.search(r'nasal\s*spray|solution|suspension|(?:eye|ear)\s*drops|tablets|capsules',text,re.I):
        return []
    if formulation[0][1]['box'][1]-d>height*.55:
        return []
    result=[
        (dict(title,label='Product name'),{title_id}),
        (dict(label='Formulation',box=bounds([l['box'] for _,l in formulation]),text=text),{i for i,_ in formulation}),
    ]
    for i,line in above:
        a,b,c,e=line['box']
        if c<=x and y<=b<=d and e<=d+height*.2 and re.fullmatch(r'[A-Z][A-Z .&-]{2,19}',line['text']):
            result.append((dict(line,label='Brand'),{i}))
    return result


def medicine_sections(lines):
    groups=[]
    for i,line in enumerate(lines):
        text=line['text']
        label=None
        members=[(i,line)]
        if HOLDER.match(text):
            label='Authorisation holder'
            left,top,_,bottom=line['box']
            height=bottom-top
            for j,candidate in sorted(enumerate(lines),key=lambda pair:pair[1]['box'][1]):
                x,y,_,d=candidate['box']
                if y<=top+height*.5 or abs(x-left)>height*1.2:
                    continue
                if y-bottom>height or LICENCE.match(candidate['text']) or STOP.match(candidate['text']) or ingredient_label(candidate['text']):
                    break
                members.append((j,candidate))
                bottom=max(bottom,d)
        elif LICENCE.match(text):
            label='Licence number'
        if label:
            groups.append((dict(label=label,box=bounds([m['box'] for _,m in members]),text='\n'.join(m['text'] for _,m in members)),{j for j,_ in members}))
    return groups + allergen_sections(lines)


# A printed table row may be several OCR fragments spread across the column
# gutter, so rows are rebuilt from vertical overlap rather than from x.
SERVING = re.compile(r'^\W*servings?\s*(?:size|per\s*container)', re.I)
# ponytail: a wrapped row continues in lower case or in brackets, a sub-heading
# is capitalised. Latin-script labels only; add a row-pitch rule if a batch needs it.
CONTINUATION = re.compile(r'^[\s(\[]*[a-z]')


def _bands(members):
    """Cluster a panel's lines into printed rows by vertical overlap."""
    bands = []
    for line in sorted(members, key=lambda l: (l['box'][1], l['box'][0])):
        _, y, _, d = line['box']
        for band in bands:
            _, b, _, e = band['box']
            if min(d, e) - max(y, b) >= .45 * min(d-y, e-b):
                band['lines'].append(line)
                band['box'] = bounds([band['box'], line['box']])
                break
        else:
            bands.append(dict(box=list(line['box']), lines=[line]))
    for band in bands:
        band['lines'].sort(key=lambda l: l['box'][0])
        band['text'] = ' '.join(l['text'] for l in band['lines'])
    return bands


def table_rows(members):
    """Split a composition panel into its serving, row and note sections."""
    bands = _bands(members)
    kinds = []
    for band in bands:
        text = band['text']
        if TABLE_HEADING.fullmatch(text.strip()):
            kinds.append('title')
        elif FOOTNOTE.search(text) or COLUMN_MARK.fullmatch(text.strip()):
            kinds.append('note')
        elif SERVING.match(text):
            kinds.append('serving')
        elif COLUMN_HEADER.search(text):
            kinds.append('columns')
        elif VALUE.search(text):
            kinds.append('values')
        else:
            kinds.append('label')
    groups = []
    for i, (band, kind) in enumerate(zip(bands, kinds)):
        if kind == 'title':
            continue
        following = next((k for k in kinds[i+1:] if k != 'note'), None)
        starts = (not groups
                  or kind in ('columns', 'note')
                  or (kind == 'serving') != (groups[-1]['kind'] == 'serving')
                  or (kind == 'label' and following == 'values' and groups[-1]['filled']
                      and not CONTINUATION.match(band['text'])))
        if starts and not (kind == 'note' and groups and groups[-1]['kind'] == 'note'):
            groups.append(dict(kind=kind, box=list(band['box']), lines=list(band['lines']),
                               filled=kind == 'values'))
        else:
            groups[-1]['box'] = bounds([groups[-1]['box'], band['box']])
            groups[-1]['lines'].extend(band['lines'])
            groups[-1]['filled'] |= kind == 'values'
    return [dict(label='Composition row', box=g['box'],
                 text='\n'.join(l['text'] for l in
                                sorted(g['lines'], key=lambda l: (l['box'][1], l['box'][0]))))
            for g in groups]
