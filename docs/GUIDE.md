# Block Studio: a guide you can be questioned on

This is written to be read start to finish. It explains what the project does,
why each model was chosen, what the alternatives were, and then exactly how
every model works inside. Plain language, no assumed background.

If you only remember one sentence: **Block Studio turns a photograph of a
product label into a list of labelled boxes of text, using four small models
that each do one job, and the hardest part was not the models but the glue
between them.**

---

# Part 1 — The pipeline

## 1.1 What problem are we solving

Someone photographs a supplement bottle. We must produce, automatically:

```
[ box (20,17,277,72),  "Sambucol",            label: Product name ]
[ box (23,124,255,159),"Immuno Forte ...",    label: Benefit claims ]
[ box (30,736,417,771),"Nutritional Info...", label: Composition table ]
```

Each **block** is a rectangle plus the text inside it plus what kind of
information it is. A person then checks the result in a browser and fixes what
is wrong, and the corrected set is exported as JSON.

Why it is hard: a label is not a scanned page. It is curved around a bottle,
photographed at an angle, glossy, sometimes sideways, sometimes three faces of
a carton in one shot, with print from 4 pt to 40 pt mixed together.

## 1.2 The whole pipeline in order

```
 PHOTO
   │
   ├─ 1. Decode, fix EXIF rotation, flatten transparency onto white
   │
   ├─ 2. Is it sideways?         quarter_turns()      uses the DETECTOR
   │        rotate 0 / 90 / 180 / 270
   │
   ├─ 3. Is it tilted?           rectify()            pure maths, no model
   │        flatten the perspective
   │
   ├─ 4. Is it curved?           unbend()             uses UVDoc
   │        straighten the bottle
   │
   ├─ 5. Keep whichever of raw / flat / unbent READS best   deskew()
   │        ── this image is now saved; every box refers to it ──
   │
   ├─ 6. Read all the text       recognize()          DETECTOR + RECOGNIZER
   │        → a list of lines: box, text, confidence
   │
   ├─ 7. Two products side by side?   panels()        uses the DETECTOR's boxes
   │        cut the picture into faces, handle each on its own
   │
   ├─ 8. Where are the printed regions?  layout_regions()   LAYOUT MODEL
   │        → table here, heading there, picture there
   │
   ├─ 9. Group lines into blocks and name them    group()
   │        headings join their paragraphs, tables stay whole,
   │        rules in sections.py / layout.py assign the label
   │
   ├─ 10. Apply corrections learned from images a human already fixed
   │
   └─ BLOCKS  →  shown in the browser  →  corrected by a person  →  JSON
```

Steps 2, 4, 6 and 8 use models. Everything else is ordinary code.

## 1.3 The four models

| # | Model | Size | Job |
|---|---|---|---|
| 1 | **PP-OCRv4 detection** (DBNet) | 4.7 MB | Finds *where* each line of print is |
| 2 | **English PP-OCRv5 mobile recognition** | 7.9 MB | Reads *what* one line says |
| 3 | **PP-DocLayoutV3** | 130 MB | Finds printed *regions*: table, heading, picture |
| 4 | **UVDoc** | 31.7 MB | Straightens a curved surface |

All four are ONNX files run by ONNX Runtime on the CPU. There is no GPU, no
cloud, no API key. A fifth model, a small vision-language model, is optional
and off by default.

**The single most important distinction in this whole project:**

> **Detection** = *where is the text?* (gives boxes, no words)
> **Recognition** = *what does this one line say?* (gives words, needs a box)

They are two different models. Nearly every design decision below follows from
being able to call them separately.

---

# Part 2 — Why these models, and what else we could have used

## 2.1 The three real candidates

| | **RapidOCR** (chosen) | **EasyOCR** | **Tesseract** |
|---|---|---|---|
| Who makes it | Community port of Baidu's PaddleOCR | JaidedAI | Google, originally HP, since 1985 |
| Runtime | ONNX Runtime | PyTorch | C++ binary |
| Install size | ~50 MB | ~2.5 GB with PyTorch | ~100 MB |
| Detection model | DBNet | CRAFT | Its own, classical |
| Recognition | CRNN / SVTR, CTC | CRNN, CTC | LSTM, since v4 |
| Can you swap one part? | **Yes** | Not easily | No |
| Built for | Photographs and documents | Photographs | **Scanned pages** |

## 2.2 How they actually performed

Tested on 40 images taken by rule from the `03` folder (every 23rd of 923
sorted by name, so the sample cannot be accused of being hand-picked). Full
numbers and a per-image table are in `PIPELINE.md`.

| Engine | Valid words read | Junk | Images where it read almost nothing |
|---|---:|---:|---:|
| **Block Studio (everything)** | **4,616** | 16% | **0** |
| Our reader alone, no preprocessing | 4,388 | 16% | 0 |
| Stock RapidOCR, untouched | 2,316 | 39% | 4 |
| EasyOCR | 3,976 | 26% | 1 |
| Tesseract (sparse-text mode) | 4,014 | 19% | 4 |

**What each one does wrong:**

* **Tesseract** assumes a flat scanned page. On a photograph of a bottle it
  frequently returns almost nothing: 2 words on one two-bottle photo, 0 on
  another, 6 on a carton with a colour gradient. Its automatic page layout also
  merges neighbouring columns into one overlapping box, which actively damages
  the grouping stage that comes next. It is the fastest by far (0.5 s) and on a
  flat, clean, well-lit label it is perfectly good. Our images are not that.
* **EasyOCR** reads nearly everything but **guesses**. A quarter of what it
  outputs is not a word. Worse for us, most of its boxes come back below 60%
  confidence, so a reviewer cannot sort by confidence to find what needs
  checking, which is exactly how our review page is designed to be used. It
  also needs PyTorch, the single largest dependency we would have had.
* **Stock RapidOCR** — see below, this is the interesting one.

## 2.3 The important comparison: stock RapidOCR versus ours

We build *on* RapidOCR, so this measures our own contribution.

| | Valid words | Junk | **Characters read** |
|---|---:|---:|---:|
| Stock RapidOCR | 2,316 | 39% | 35,279 |
| Ours | 4,616 | 16% | **38,286** |

Twice the words. **But look at the last column**: stock recognises almost the
same amount of ink. It is not half-blind. Its word count collapses because
RapidOCR ships the **Chinese** recognition model by default, and that model
does not print spaces between English words:

| Stock RapidOCR | Ours |
|---|---|
| `ServingSize1VegetableCapsule` | `Serving Size 1 Vegetable Capsule` |
| `Youcan alsoreportsideeffectsdirectlyvia theYellowCard` | `You can also report side effects directly via the Yellow Card` |
| `TurmericRhizomePowder,GreenTeaLeafPowder,` | `Turmeric Rhizome Powder, Green Tea Leaf Powder,` |

Glued text is useless to us even when every letter is right, because every rule
downstream matches **words**: `ingredients:`, `best before`, `per 100 g`.
`IngredientsVitaminC` matches nothing.

Being fair about it: we tested how much of stock's junk is only missing spaces.
32% of it. Correcting for that, stock still has **1,013 genuine misreads
against our 654**.

## 2.4 So why RapidOCR

One reason above all others:

> **RapidOCR lets you keep its detector and replace its recogniser.**

Its detector is excellent, genuinely state of the art, and we have not touched
it. Its default recogniser is simply the wrong one for English labels, and
RapidOCR takes `rec_model_path` as a constructor argument, so swapping it was
one line. That swap is worth about 2,000 words, the biggest single improvement
in the project.

EasyOCR and Tesseract are each one call that does everything. None of our six
adaptations would have been possible with either.

Secondary reasons: ONNX Runtime only (no PyTorch, no GPU, starts in a second),
the three stages are separately callable, and it is permissively licensed.

## 2.5 Why RapidLayout for the layout model

OCR gives you lines. It cannot tell you that eleven of those lines are one
nutrition table. Two ways to decide:

* **From geometry and text** — gaps, alignment, keywords. This is `layout.py`.
* **From the picture** — a model trained to find printed regions.

We do both, model first, because rules cannot see a printed frame around a
table or tell a caption from a heading.

`rapid_layout` was chosen because:

1. **Same runtime.** ONNX Runtime is already loaded. The alternative,
   PaddleOCR's own layout stack, needs PaddlePaddle: about a gigabyte. That is
   why `training/` has its own separate virtual environment.
2. **Twelve models behind one interface**, swappable with one constant.
3. **PP-DocLayoutV3 returns the classes we need**: `table`, `paragraph_title`,
   `text`, `image`, `seal`, `header`, `footer` and 18 more. The alternatives
   trained on PubLayNet return academic-paper classes that do not map to
   product labels.
4. **It is allowed to fail.** If it throws, we catch it and fall back to the
   text-only rules. It improves grouping; it is never required.

---

# Part 3 — How each model works, A to Z

This is the part to read twice.

## 3.0 Background: what a neural network is doing here

Every model here is a function: numbers in, numbers out. An image is a grid of
pixels, each with three numbers (red, green, blue) from 0 to 255. Before any
model sees it, the image is **normalised**: divided by 255 and shifted so the
values sit roughly between -1 and 1, because networks train better on small
numbers centred on zero.

A **convolution** slides a small window (say 3x3) over the image and computes a
weighted sum at every position. Early layers learn edges, later layers learn
shapes, and deep layers learn "this looks like printed text". A network is
dozens of these stacked up. **Training** means showing it millions of examples
with known answers and nudging the weights until its output matches. We do not
train any of these; we use them already trained, frozen into an ONNX file.

**ONNX** is just a file format for a trained network: the structure plus the
weights. **ONNX Runtime** is the program that executes it. The advantage is
that it is one small library that runs any of them, with no PyTorch or
PaddlePaddle.

---

## 3.1 Model 1 — The text detector (DBNet, PP-OCRv4, 4.7 MB)

**Job:** take the whole photograph, return a quadrilateral around every line of
print. It never reads a single letter.

**Verified facts about our file:** `ch_PP-OCRv4_det_infer.onnx`, 4.7 MB, input
`[batch, 3, height, width]`, output **`[batch, 1, height, width]`** — a
single-channel image the same size as the input. That single channel is the
giveaway that it is a DBNet: the output *is* the text-probability map. Its
settings in RapidOCR's config are `thresh 0.3`, `box_thresh 0.5`,
`unclip_ratio 1.6`, `limit_side_len 736`.

### How it works, step by step

1. **Resize.** The image is scaled so its longest side is at most **736 px**
   and both sides are multiples of 32 (the network downsamples by 32, so the
   arithmetic must divide evenly). Note how small that is: detection runs on a
   thumbnail, which is why it is cheap enough to use three separate times.
2. **Backbone.** A small convolutional network (MobileNet-class) runs over it,
   producing feature maps at 1/4, 1/8, 1/16 and 1/32 of the original size.
   Small maps see the big picture; large maps keep fine detail.
3. **Feature pyramid.** Those four are upsampled and added together, so the
   final map has both context and detail.
4. **Probability map.** One final convolution produces **one number per pixel,
   between 0 and 1**: *how likely is this pixel to be inside some text?* This
   is the `[batch, 1, H, W]` output. If you displayed it, you would see white
   blobs shaped like the words.
5. **Binarise.** Every pixel above **0.3** becomes 1, the rest 0. Now you have
   white blobs on black.
6. **Find contours.** Classical OpenCV: trace the outline of each blob.
7. **Score each blob.** Average the probability inside it; drop blobs scoring
   below **0.5** (`box_thresh`). This removes faint noise.
8. **Unclip.** Here is the clever part. Those blobs are *deliberately shrunk*
   during training, so that two lines printed close together produce two
   separate blobs instead of merging into one. At inference each blob is
   therefore **expanded back outwards** by a ratio of **1.6** using polygon
   offsetting, to recover the true text boundary.
9. **Output.** Four corner points per line, in original image coordinates.

### Why it is called "Differentiable Binarization"

Step 5, the threshold, is normally a hard cut: `if p > 0.3`. A hard cut has no
gradient, so you cannot train through it. DBNet replaces it during training
with a smooth approximation, `1 / (1 + e^(-k(P - T)))`, where the network also
predicts the threshold `T` per pixel. Because that function is differentiable,
the threshold itself is learned rather than guessed. At inference time you do
not need it any more, which is why our exported file has only the probability
map output. **That is the entire contribution of the DBNet paper, and it is
worth knowing: it made text detection both more accurate and faster.**

### Why this matters for us

Separating detection from recognition is what lets us use the detector *alone*,
three times, for things that have nothing to do with reading:

* deciding whether the photo is sideways (are the boxes tall or wide?),
* finding the gap between two cartons (where is there no box?),
* measuring how much text a region contains.

Running recognition for those would cost ten times as much for no benefit.

---

## 3.2 Model 2 — The text recogniser (PP-OCRv5 English, 7.9 MB)

**Job:** given one cropped line of print, return the string and a confidence.

**Verified facts about our file:** input `[batch, 3, 48, width]` — **the height
is fixed at 48 pixels**, the width varies. Output `[batch, time_steps, 438]`.
The stock Chinese model's output is `[batch, time_steps, 6625]`.

Those two numbers, 438 and 6625, explain most of this project.

### How it works, step by step

1. **Crop and straighten.** The quadrilateral from the detector is
   perspective-warped into an upright rectangle.
2. **Resize to height 48**, keeping the aspect ratio (the configured shape is
   literally `[3, 48, 320]`: 3 colours, 48 tall, 320 wide by default), so a long line becomes a
   long thin strip. Lines are then padded to a common width so a batch can run
   together.
3. **Backbone.** Convolutions reduce the strip to a sequence of **frames**
   reading left to right. Think of it as slicing the line into roughly 1/8
   -width vertical slivers; each sliver becomes one feature vector. A line
   160 px wide gives about 40 frames.
4. **Sequence modelling.** The frames pass through a module that lets each
   frame see its neighbours — historically an LSTM, in PP-OCRv4/v5 a
   transformer-style block (SVTR). This is what lets it use context: an `l`
   next to other letters in `milk` is read as `l`, not `1`.
5. **Classify each frame.** A final layer gives, for every frame, a probability
   over the whole character set **plus one extra symbol called blank**. That is
   the `438` (our key file lists 436 characters; blank and space make 438) or
   `6625` (the Chinese set). All these numbers are read straight off the ONNX
   files with `onnxruntime`, so you can verify them yourself.
6. **CTC decoding.** See below.
7. **Confidence** is the mean of the winning probability across the frames that
   produced characters.

### CTC, explained properly

The problem: the network outputs, say, 40 frames, but the line says `MILK`,
4 characters. Nobody told the network which frame is which letter. **CTC
(Connectionist Temporal Classification)** solves this alignment problem.

The trick is the **blank** symbol. The network is free to output something like:

```
frames:  _ _ M M M _ I I _ L L L L _ _ K K _ _
```

Decoding is two rules, in this order:

1. **Collapse runs of the same character:** `_ _ M _ I _ L _ _ K _` → `M I L K`
2. **Delete the blanks:** → `MILK`

The blank is what makes double letters possible. `LL` in `HELLO` is emitted as
`L _ L`, so that the collapse rule does not merge them into one `L`.

During training, CTC computes the probability of *every possible alignment*
that would decode to the correct string, and maximises their total. That is why
no per-character labels are needed — only the line's text. At inference we use
**greedy decoding**: take the highest-probability symbol at each frame, then
apply the two rules. It is fast and, for printed text, almost always right.

### Now: why the stock model glues English words together

The space character is just another symbol in the output layer. For the network
to produce a space, it must choose "space" as the winner for a run of frames.

The default model is `ch_PP-OCRv4_rec`, trained overwhelmingly on **Chinese**,
which is written **without spaces between words**. In its training data, a run
of blank-looking pixels between characters almost never corresponded to a space
symbol. So the model learned, correctly for its data, to almost never predict
space. Point it at `Serving Size 1 Vegetable Capsule` and it faithfully reads
every letter and emits no spaces: `ServingSize1VegetableCapsule`.

The characters are right. The words are gone. And every rule in our pipeline
matches words.

The fix is not a hack, it is the right model: `en_PP-OCRv5_mobile_rec`, trained
on English, where spaces carry meaning. Its 438-symbol output is an English
character set rather than thousands of Chinese glyphs, which also makes it
**smaller (7.9 MB versus 10.9 MB) and more accurate on Latin text**, because
all its capacity is spent on the alphabet we care about.

### Two problems we had to fix ourselves

**(a) The ONNX conversion truncates long lines.** After converting to ONNX, a
line that filled the model's input width lost its end. The recogniser decides
its input width from a `max_wh_ratio` (width-to-height ratio) computed per
batch. Our fix, in `reader()`:

```python
rec.resize_norm_img = lambda img, ratio: resize(img, 2 * ratio)
rec.postprocess_op  = lambda preds, boxes=False, **kw: decode(
        preds, boxes, **{**kw, 'max_wh_ratio': 2 * kw['max_wh_ratio']})
```

Every line is padded with blank space to **twice** the width it asked for, so
nothing sits against the edge, and the decoder is told the same doubled ratio
so the character positions it reports still land on the right pixels. No
retraining, two lines of code.

**(b) Putting spaces back for the old reader.** If the English model is absent,
the pipeline falls back to the Chinese one, and then it asks the recogniser for
**per-character boxes** (`return_word_box=True`) and infers the spaces itself,
in `spaced()`: measure the gap between consecutive character boxes, compare it
to the typical character width on that line, and insert a space where the gap
is clearly wider. Wide letters like `m`, `W`, `O` are allowed a bigger gap
before it counts. This took glued lines from 270 to 42 across the test set.

---

## 3.3 Model 3 — The layout model (PP-DocLayoutV3, 130 MB)

**Job:** look at the whole page as a picture and return boxes saying *this is a
table, this is a heading, this is a photo*. It does not read text.

**Verified facts about our file:** inputs `image [1, 3, 800, 800]`, plus
`im_shape` and `scale_factor`; output `[N, 7]`; **25 classes**: `abstract,
algorithm, aside_text, chart, content, display_formula, doc_title,
figure_title, footer, footer_image, footnote, formula_number, header,
header_image, image, inline_formula, number, paragraph_title, reference,
reference_content, seal, table, text, vertical_text, vision_footnote`.

### How it works

This is an ordinary **object detector**, the same family of model as one that
finds cars and pedestrians — only the training data is document pages and the
classes are document parts.

1. The image is resized to exactly 800x800 and normalised.
2. A backbone produces feature maps.
3. A detection head proposes many candidate boxes, each with a class and a
   score. (The `im_shape` and `scale_factor` inputs are PaddleDetection's
   convention for mapping the results back to the original resolution, and are
   characteristic of the transformer-style DETR detectors.)
4. Overlapping duplicates are removed and everything below the confidence
   threshold is dropped.
5. Each surviving row of the `[N, 7]` output is one region: class, score, and
   four coordinates.

### How we use it, and the two decisions worth defending

**Threshold 0.4, deliberately low.** A spurious region costs us almost nothing,
because the next stage intersects every region with the OCR lines and an empty
region is discarded. A *missed* region costs a whole block. So we accept false
positives to avoid false negatives. Configurable via `BLOCK_LAYOUT_CONF`.

**We treat its output as advice, not truth.** Three examples from `group()`:

* If a region it found contains no OCR lines at all, and more than half the
  text regions are like that, we conclude the print was too small for the
  reader, crop those regions and **re-read them enlarged 4x**.
* If it stretches a region out to the edge of a panel, we pull the block back
  to the actual extent of the print inside it.
* If it throws any exception, we catch it, log a warning, and carry on with
  text-geometry rules alone.

### Why not just use rules

Because a rule cannot see ink. The printed frame around a nutrition table, the
difference between a heading and the first line of a paragraph, a logo versus a
word — these are visual facts. Equally, the model alone is not enough: it has
no idea that "Store below 25°C" is *storage information*. **The model finds the
shapes; the rules in `sections.py` and `detector.py` name them.**

---

## 3.4 Model 4 — UVDoc, the un-bender (31.7 MB)

**Job:** take a photograph of a curved or crumpled document and return a
flattened version.

**Verified facts:** input `[batch, 3, H, W]`, output `[batch, 3, H, W]` — an
image in, an image out.

### How it works

The network does not paint a new picture. It predicts a **warping grid**: for
every position in the output, which position in the input should be sampled
from. Then a standard `grid_sample` operation moves the pixels. Learning *where
the pixels should go* is far easier and far safer than learning to generate
pixels, because no text can be invented — it can only be moved.

It was trained on photographs of documents that were physically bent and
crumpled, each paired with the known flat ground truth, so it learned the
typical shapes paper takes.

### How we use it, and the honest caveat

UVDoc is trained on **paper**. A supplement bottle is not paper. So we never
trust it blindly. In `deskew()`:

```
read the original          → count the characters we are ≥85% sure of
read the flattened version → same count
read the unbent version    → same count
keep the flattening only if it is at least as good
keep the unbending only if it is at least 5% better
```

That 5% margin exists because the unbend is sometimes catastrophic. On one
image at the wrong resolution, characters read fell from 2,025 to 170. We also
found it matters hugely what size you give it: at 712 px it often destroyed the
image, at 1280 px it usually helped, so 1280 is fixed in the code.

**Result on the 20 hardest images: 22,460 characters read before, 25,158 after.
12 images improved, 0 got worse** — because anything that did not improve was
thrown away by the check above. It costs about 0.2 seconds.

This is the pattern worth taking away: *a model that is usually right is safe
to use if you can cheaply check whether it was right this time.*

---

## 3.5 The optional fifth model: Qwen2.5-VL-3B

A small vision-language model that can be run locally. If it is running, the
pipeline sends it the image plus the OCR lines and asks for groupings as JSON,
constrained to our label list. If it is absent, times out, or errors, grouping
falls back to rules automatically.

**It is off in normal use, and everything above works without it.** It is
documented here because the code mentions it and a mentor may ask: we built the
fallback first and made the model optional, so a missing or slow model can
never break annotation.

---

# Part 4 — The parts that are not models

Roughly half the value of this project is ordinary code. Be ready for this
question: *"so you just plugged in some models?"* No.

## 4.1 Deciding a photo is sideways (`quarter_turns`)

Run the **detector only**. If most of the biggest boxes are taller than wide,
the text runs vertically, so the picture is on its side. To tell left from
right, take a dozen of the largest crops, read them rotated one way and the
other, and compare total confidence-weighted characters. Pick a rotation only
if one side wins by 25% (or 50% for upside-down). **If unsure, do nothing** — a
wrong rotation destroys an image, a missed one merely leaves it as it was.
Tested on 80 rotations, 80 correct.

## 4.2 Flattening perspective (`rectify`) — no model at all

Pure geometry. Lines of text printed parallel on a flat surface stay parallel
in reality, but in a photograph taken at an angle they converge towards a
**vanishing point**.

1. Take all the detected line boxes and fit each one's direction.
2. Each line, extended, passes through the vanishing point. With many lines you
   have an over-determined system; solve it by least squares for the point.
3. Build the perspective transform (homography) that sends that point back to
   infinity. That makes the lines parallel again.
4. Rotate out the remaining shared tilt, using the median line angle.
5. Apply it, with guards: if fewer than 8 lines, do nothing. If the lines are
   already nearly parallel, do nothing (the maths is unstable). If the result
   would be more than 2.2x bigger, or the image is bigger than 8000 px, or the
   result reads worse, throw it away.

The guards matter: without them, 48 of 1,861 uploads came out as a sliver of
label on a blank canvas.

## 4.3 Splitting side-by-side products (`panels`, `face_cuts`)

A photo of two cartons must not produce blocks that span both. Two detectors:

* **Flat gap:** a run of columns that is one flat colour top to bottom, at
  least 1.5% of the width, with print on both sides.
* **Face cut**, when there is no gap: find a vertical band with **no print**,
  with a decent amount of text on each side, where the **background colour
  changes sharply** across the band — which is what the edge of a carton or the
  curve of a bottle looks like.

That last condition is the whole trick. The whitespace between a nutrient's
name and its amount also has no print — but the background is the same colour
on both sides, so it is not a cut. That is how we avoid separating a nutrient
from its quantity.

Lines lying across a cut (a watermark, a headline) go to whichever panel holds
most of them, rather than being dropped.

## 4.4 Grouping into blocks (`group`) — the real complexity

In order: lock in sections found by rule (ingredient lists, medicine sections);
fold a heading into the paragraph beneath it; find tables, preferring a printed
frame if there is one; widen a table to swallow an amounts column just outside
it; cut tables into rows; turn remaining regions into blocks; let any leftover
loose lines be grouped by geometry in `layout.py`.

Two rules come from the client's own annotation standard and are worth quoting:
**a heading and the text it introduces are one box**, and **a nutrient's name
and its amount are one box**.

## 4.5 Learning from corrections (`feedback.py`)

When a reviewer fixes an image, we record what changed as a before/after
example. We then try to apply those examples to other, unreviewed images — but
only on a strong match: same label, 75% box overlap, 90% text similarity, and
no competing candidate within a small margin. If the match is at all ambiguous,
we leave the block alone. Being conservative matters: a wrong automatic change
is worse than no change, because the reviewer may not notice it.

---

# Part 5 — Questions you are likely to be asked

**"Why not just use a large vision model / GPT to read the whole label?"**
Three reasons. It needs a GPU or an API, so the tool stops being something that
runs on a laptop. Label data is commercially sensitive and we do not send it
anywhere. And a language model will happily *invent* plausible ingredient text,
which is the one failure mode we cannot accept in a dataset used for
annotation. We do support an optional local VLM, with rules as the fallback.

**"Why four small models instead of one big one?"**
Each can be checked and replaced on its own. We proved that by replacing the
recogniser and doubling our word count without touching anything else. One
large model would have to be retrained to fix the same problem.

**"What is the single biggest improvement you made?"**
Replacing the Chinese recogniser with the English one: 2,316 valid words to
roughly 4,400, before any other change.

**"How do you know your numbers are not cherry-picked?"**
The 40 test images are chosen by a rule in code, `names[::23][:40]`, every file
name is published in the documentation, the scripts are in `docs/benchmark/`,
and we publish the images where we lose as well as the ones where we win.

**"What is the weakness of your evaluation?"**
It has no ground truth. We score by counting how many output tokens are real
dictionary words, which is a proxy. It penalises brand names, and it penalises
missing spaces heavily — which is why we report the raw character count beside
it, and why we measured that 32% of stock RapidOCR's "junk" is only missing
spaces. A proper evaluation needs a few hundred hand-typed labels.

**"What would you do next, with more time or a GPU?"**
Fine-tune the layout model on our own reviewed boxes — the training stack is
already in `training/` and needs about 200 reviewed images, which we do not yet
have. And build a real ground-truth test set to replace the dictionary proxy.

**"Why is it slow — 11 seconds an image?"**
Because it runs the detector, the recogniser on every line, the layout model,
and often reads the image three times to pick the best preprocessing. It is
deliberate: annotation runs once per image in a background queue, while the
reviewer's time spent fixing bad boxes is the expensive resource.

**"What happens if a model file is missing?"**
Each one degrades rather than crashes. No English recogniser: fall back to the
Chinese one plus our space-inference code. No UVDoc: skip unbending. Layout
model throws: fall back to geometric rules. No VLM: rules. There is no single
point of failure.

---

# Part 6 — Glossary

| Term | Meaning |
|---|---|
| **OCR** | Optical Character Recognition: turning pictures of text into text |
| **Detection** | Finding *where* text is. Returns boxes, no words |
| **Recognition** | Reading *what* one cropped line says |
| **DBNet** | The detection architecture: predicts a per-pixel text probability map, with a learned threshold |
| **CTC** | The decoding scheme that lets a network output text without being told which frame is which letter, using a `blank` symbol |
| **Blank** | CTC's extra symbol; separates repeated letters and fills gaps |
| **Charset / keys** | The characters a recogniser can output. Our English file lists 436, giving 438 output symbols with blank and space; the Chinese model has 6,625 |
| **Confidence** | The model's own probability for what it returned, 0 to 1 |
| **ONNX** | A portable file format for a trained network |
| **ONNX Runtime** | The library that executes an ONNX file. CPU here |
| **Homography** | A 3x3 matrix describing a perspective transform between two views of a flat surface |
| **Vanishing point** | Where parallel lines appear to meet in a perspective image |
| **IoU** | Intersection over Union: overlap of two boxes divided by their combined area. 1 is identical |
| **NMS** | Non-Maximum Suppression: discarding overlapping duplicate detections |
| **Block** | Our unit of output: a box, its text, and a label |
| **Panel / face** | One side of a product, when several appear in one photo |

---

For the exact code paths, file formats, API routes and the full per-image
benchmark table, see `PIPELINE.md` in this folder.
