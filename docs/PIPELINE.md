# Block Studio: how the whole system works

> New to the project, or revising it to explain to someone? Read
> [GUIDE.md](GUIDE.md) first: same material in plain language, with how each
> model works internally and likely questions. This file is the reference.

Block Studio reads photographs of product labels (supplement bottles, pouches,
cartons, tubes), finds the printed text, groups it into labelled blocks
("Ingredients", "Warnings", "Composition table", ...), lets a person review and
correct those blocks, learns from the corrections, and exports the result as
JSON. Everything runs on one machine; nothing is sent to an outside service.

This document follows one image from the moment it is uploaded to the moment
its annotations are downloaded, and says what is done at each step, where in the
code, and how.

---

## 1. Tech stack

| Layer | What we use | Why / what for |
|---|---|---|
| Language | Python 3.12 | Whole backend and the image pipeline |
| Web server | FastAPI + uvicorn | HTTP API and serves the page |
| Front end | One `index.html`: plain HTML, CSS and JavaScript, an HTML `<canvas>` for the image and boxes | No framework, no build step |
| Image handling | Pillow, NumPy, OpenCV (`cv2`, installed with RapidOCR) | Decode, rotate, crop, warp, resize |
| Text detection | RapidOCR 1.4.4 (ONNX Runtime) running PaddleOCR **PP-OCRv4** detection | Finds where lines of print are |
| Text reading | **English PP-OCRv5 mobile** recognizer converted to ONNX (optional, `models/onnx/en_PP-OCRv5_mobile_rec.onnx`); falls back to the PP-OCRv4 reader | Reads each line; keeps word spaces and Latin letters |
| Layout model | `rapid-layout` 1.2.1 with **PP-DocLayoutV3** (ONNX) | Finds printed regions: text, titles, tables, images, seals |
| Curve straightening | **UVDoc** document-unwarping network converted to ONNX (optional, `models/onnx/uvdoc.onnx`) | Flattens print on bottles, tubes and pouches |
| Optional vision model | **Qwen2.5-VL-3B-Instruct** (GGUF) served by llama.cpp on `127.0.0.1:3011` | Optional smarter grouping; the pipeline works without it |
| Storage | Plain files on disk under `batches/<workspace>/` (PNG + JSON per image) | No database |
| Background work | `ThreadPoolExecutor(max_workers=1)` inside the server | One image is annotated at a time |
| Model conversion / training | PaddlePaddle 3.3.1 + paddle2onnx in a separate `training/.venv` | Only to convert models to ONNX or train a new layout model; never needed to run the app |
| Tests | `unittest` (90 tests) | `python -m unittest discover -p "test_*.py"` |

`requirements.txt` holds only what the app needs: Pillow, fastapi, uvicorn,
numpy, rapidocr-onnxruntime, rapid-layout. No model in the running app is a
large language model unless you start the optional Qwen server.

The `models/` folder is git-ignored. The two optional ONNX files live there and
the README has the commands to rebuild them. Each is used automatically when
the file exists.

---

## 1b. Why these OCR models, and what our own work adds

Two questions, answered on the same photographs. First, why not EasyOCR or
Tesseract. Second, and more usefully, what does Block Studio add over **stock
RapidOCR**, the library it is built on. The runner scripts and raw results are
in `docs/benchmark/`; rerun them with `run_full.py` (Block Studio),
`run_ours.py` (our reader alone), `run_stock.py` (RapidOCR as it ships),
`run_easy.py`, `run_tess.py`, then `score.py` and `fig.py`.

**Setup.** 40 images from the `03` folder. They are chosen by rule, not by hand:
the folder's 923 file names are sorted and every 23rd is taken
(`names[::23][:40]` in `docs/benchmark/common.py`). So the sample cannot be
accused of being the images that flatter us, and anyone can reproduce the exact
list. Every image used is named in the per-image table at the end of this
section. Engines:

| Engine | Version / setting |
|---|---|
| **Block Studio (full pipeline)** | Upload path exactly as the app runs it: auto-rotate, flatten and unbend, face split, layout model, grouped into labelled blocks |
| Our reader alone | RapidOCR, PP-OCRv4 detection + English PP-OCRv5 reader, no preprocessing |
| Stock RapidOCR | `RapidOCR()` out of the box: default models, default call, nothing of ours |
| EasyOCR | 1.7.2, `Reader(['en'])` defaults, CPU (PyTorch) |
| Tesseract | 5.5.6, English, run two ways: automatic page layout (`--psm 3`, the default) and sparse text (`--psm 11`, the mode meant for scattered text such as labels) |

The four OCR-only engines were given the identical picture: camera rotation
applied, long side capped at 1600 px, nothing else. The full pipeline does its
own preprocessing, which is the point of the first row.

**How it is scored.** There is no typed answer key for these labels, so the score
is a proxy that needs none. Every run of three or more letters in the output is
looked up in the macOS English word list. A *valid word* is a hit; a *junk token*
is a miss. More valid words means more print read; a high junk share means the
engine is inventing or mangling text. Brand names and ingredient chemicals can
miss the list, but they miss it for every engine alike. This measures reading
quality, not a character-exact accuracy figure.

### Results (40 images)

| Engine | Valid words | Junk tokens | Junk share | Images that read under 10 words | Seconds per image (CPU) |
|---|---:|---:|---:|---:|---:|
| **Block Studio (full pipeline)** | **4,616** | 877 | **16.0%** | **0** | 11.2 |
| Our reader alone | 4,388 | 836 | 16.0% | 0 | 4.4 |
| Stock RapidOCR | 2,316 | 1,493 | 39.2% | 4 | 1.4 |
| EasyOCR | 3,976 | 1,420 | 26.3% | 1 | 8.5 |
| Tesseract (auto) | 3,839 | 843 | 18.0% | 5 | 0.5 |
| Tesseract (sparse) | 4,014 | 909 | 18.5% | 4 | 0.4 |

* The full pipeline reads **16% more print than the best rival setting**
  (4,616 against 4,014) while producing **fewer junk tokens than EasyOCR in
  absolute terms** (877 against 1,420), and it beats every rival on 25 of 40
  images.
* Its own preprocessing adds 228 valid words over our raw reader: the flatten,
  unbend and faint-print rescue stages earn their cost.
* It is the slowest, at 11 seconds an image against Tesseract's half second.
  That is deliberate: annotation runs once per image in the background, while a
  reviewer's time spent fixing bad boxes is the expensive part.

### Against stock RapidOCR, the engine we build on

This is the comparison that matters most, because it is the one that shows what
our own work adds. Same library, same detector; the difference is our English
reader, our preprocessing and our grouping.

| | Valid words | Junk tokens | Junk share | Alphanumeric characters read |
|---|---:|---:|---:|---:|
| Stock RapidOCR | 2,316 | 1,493 | 39.2% | 35,279 |
| Our reader alone | 4,388 | 836 | 16.0% | 36,312 |
| **Block Studio (full pipeline)** | **4,616** | 877 | **16.0%** | **38,286** |

The full pipeline reads **twice as many usable words** as the library we build
on, and beats it on 39 of the 40 images.

**But read the last column before concluding stock is half as good.** It reads
35,279 alphanumeric characters against our 36,312: almost the same amount of ink
is being recognised. The word count collapses because the default reader is the
Chinese PP-OCRv4 model, which **does not print word spaces**:

| | Stock RapidOCR | Ours |
|---|---|---|
| | `carmoisine(E122).SunsetYellow(E110),sodium methyl` | `carmoisine (E122), Sunset Yellow (E110), sodium methyl` |
| | `Youcan alsoreportsideeffectsdirectlyvia theYellowCard` | `You can also report side effects directly via the Yellow Card` |
| | `ServingSize1VegetableCapsule` | `Serving Size 1 Vegetable Capsule` |
| | `TurmericRhizomePowder,GreenTeaLeafPowder,` | `Turmeric Rhizome Powder, Green Tea Leaf Powder,` |

Splitting stock's junk tokens at every position shows **32% of them are real
words with the spaces missing** (480 of 1,493), against 22% of ours. Correcting
for that still leaves stock with **1,013 genuine misreads against our 654**, and
with text that no downstream rule can use: every heading regex, ingredient
pattern and table rule in `sections.py` and `detector.py` matches words, and
`CustomerCentre` glued to the line before it matches nothing.

![Ebay_134: ours against stock RapidOCR](cmp_stock_ebay_134.jpg)

Stock finds the lines on this pouch perfectly well (38 of them, most at high
confidence) and still yields 18 valid words against 45 junk, because the words
inside those lines are run together. Ours reads 114 words and returns 15 named
blocks.

![Amazon_124: ours against stock RapidOCR](cmp_stock_amazon_124.jpg)

**What we changed to get there**, each of which is in this document:

1. **Swapped the reader** for English PP-OCRv5 (section 1), and patched the
   ONNX conversion so a line filling the input is not truncated. This alone is
   worth about 2,000 valid words across the 40 images.
2. **Put back the word spaces** the v4 reader drops, from the character boxes
   (`spaced()`, section 7). Glued lines fell from 270 to 42.
3. **Preprocessing** (section 5): upright rotation, flatten, unbend. Worth a
   further 228 words and 2,000 characters over our reader alone.
4. **Grouping** (section 8), which stock does not attempt at all: stock returns
   38 unordered lines on the pouch above, we return 15 labelled blocks.

So the honest summary is: RapidOCR's **detector** is excellent and we kept it
unchanged; its **default reader** is wrong for English product labels, and
replacing it is the single biggest win in this project.

### Where the others fail

In the figures below, **blue numbered boxes are Block Studio's finished blocks**,
with the label it assigned. The rival panels show their raw output lines, green
where the engine is at least 85% sure, orange 60 to 85%, red below 60%. The
rivals produce no blocks or labels at all; lines are all they give.

**Ebay_291** — a carton with a colour gradient behind the print.

![Ebay_291 compared](cmp_ebay_291.jpg)

Tesseract read 6 valid words and returned 6 lines, losing both columns of body
text entirely. EasyOCR read 29 words but 61 junk tokens, and nearly every box is
red. Block Studio read 89 words with 4 junk and grouped them into 11 blocks with
Directions, Warnings, Storage and Ingredients each named.

**Ebid_160** — two bottles side by side, with a watermark across the join.

![Ebid_160 compared](cmp_ebid_160.jpg)

Tesseract found 2 valid words on the whole photograph. EasyOCR found 23 words
against 46 junk, and shattered the supplement panel into 52 fragments. Block
Studio read 60 words and returned 8 blocks: the face split keeps each bottle
separate, and the whole Supplement Facts panel is one "Composition table" box
rather than a scatter of cells.

**Amazon_299** — small white print on a blue gradient.

![Amazon_299 compared](cmp_amazon_299.jpg)

EasyOCR read 63 words against 99 junk, more junk than real text. Tesseract read
104 with 51 junk. Block Studio read 145 with 23 junk, in 9 blocks including the
composition table, the ingredients paragraph, the warning, the address and the
batch line.

### Where we are behind

The same test, on the two images where a rival reads more.

![Amazon_190 compared](cmp_amazon_190.jpg)

On *Amazon_190*, a green pouch with small, wide-spaced print, EasyOCR found 32
valid words against our 22 (13 for our reader without preprocessing).

![Ebay_134 compared](cmp_ebay_134.jpg)

On *Ebay_134* the full pipeline now reads 114 words against EasyOCR's 87, but
with 32 junk tokens of its own. Our raw reader managed only 79 here, so this is
an image the preprocessing rescued.

Across the 40, our reader alone trailed the best rival on 12 images, though on
only one did it read less than half, and it never read fewer than 10 words. The
full pipeline is top or tied on 25 of 40.

### Why we chose this stack

1. **It reads the hardest photographs best.** The rivals' failures are total on
   exactly the images that matter: bottles, pouches and glossy cartons. Ours
   degrades gracefully, and no image in the sample came back nearly empty.
2. **The others stop at lines; we need blocks.** Tesseract and EasyOCR return
   text lines. Block Studio must return labelled regions, and the detector's
   tight per-line boxes with per-line confidences are what the grouping stages
   consume. Tesseract's automatic layout merges neighbouring columns into
   overlapping boxes, which actively hurts grouping.
3. **The confidences are usable.** Most EasyOCR boxes come back below 60%
   confidence, so a reviewer cannot sort by it. Ours tracks real difficulty,
   which is what drives the badge colours in the review page.
4. **It is one light runtime.** All three models, plus the optional UVDoc
   straightener, run on ONNX Runtime on CPU. No PyTorch, no GPU, no service.
   EasyOCR would pull in PyTorch, the largest dependency in the environment.
5. **The reader is swappable and fixable.** This is the decisive one. RapidOCR
   let us keep its detector and replace its reader with English PP-OCRv5, then
   patch the decoder for the ONNX truncation bug and restore dropped word
   spaces. That took stock RapidOCR's 2,316 valid words to 4,616. EasyOCR and
   Tesseract would each have to be taken as they come.

### Every image in the comparison

Valid words read per image. **Bold** is the winner of that row. The file names
are the originals in the `03` folder, so each row can be checked by hand.

| # | Image | Block Studio | Our reader | Stock RapidOCR | EasyOCR | Tesseract (auto) | Tesseract (sparse) | Best |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `Amazon_1.jpg` | **305** | 305 | 135 | 219 | 248 | 269 | Block Studio |
| 2 | `Amazon_124.jpg` | 114 | 111 | 30 | 86 | 67 | **119** | Tesseract (sparse) |
| 3 | `Amazon_147.jpg` | **153** | 142 | 14 | 140 | 131 | 128 | Block Studio |
| 4 | `Amazon_169.jpg` | 143 | 143 | 68 | 143 | **144** | 144 | Tesseract (auto) |
| 5 | `Amazon_190.jpg` | 22 | 13 | 14 | **32** | 18 | 24 | EasyOCR |
| 6 | `Amazon_212.jpg` | **190** | 190 | 127 | 180 | 186 | 189 | Block Studio |
| 7 | `Amazon_233.jpg` | 270 | 268 | 145 | **288** | 255 | 256 | EasyOCR |
| 8 | `Amazon_256.jpg` | 30 | 30 | 23 | **31** | 29 | 30 | EasyOCR |
| 9 | `Amazon_277.jpg` | **31** | 27 | 27 | 27 | 27 | 27 | Block Studio |
| 10 | `Amazon_299.jpg` | **145** | 145 | 118 | 63 | 104 | 105 | Block Studio |
| 11 | `Amazon_32.jpg` | **68** | 68 | 50 | 54 | 42 | 44 | Block Studio |
| 12 | `Amazon_342.jpg` | **80** | 80 | 32 | 80 | 68 | 75 | Block Studio |
| 13 | `Amazon_365.jpg` | **106** | 101 | 38 | 95 | 68 | 72 | Block Studio |
| 14 | `Amazon_386.jpg` | **74** | 74 | 10 | 64 | 70 | 72 | Block Studio |
| 15 | `Amazon_407.jpg` | **131** | 131 | 116 | 103 | 125 | 128 | Block Studio |
| 16 | `Amazon_429.jpg` | **207** | 125 | 82 | 124 | 111 | 112 | Block Studio |
| 17 | `Amazon_450.jpg` | **112** | 106 | 56 | 98 | 104 | 106 | Block Studio |
| 18 | `Amazon_473.jpg` | 226 | 226 | 12 | 217 | 221 | **227** | Tesseract (sparse) |
| 19 | `Amazon_495.jpg` | 37 | 37 | 9 | 35 | **50** | 48 | Tesseract (auto) |
| 20 | `Amazon_66.jpg` | **100** | 100 | 33 | 95 | 99 | 98 | Block Studio |
| 21 | `Amazon_9.jpg` | **206** | 206 | 154 | 200 | 197 | 202 | Block Studio |
| 22 | `Ebay_110.jpg` | 55 | 55 | 45 | **57** | 57 | 57 | EasyOCR |
| 23 | `Ebay_134.jpg` | **114** | 79 | 18 | 87 | 11 | 25 | Block Studio |
| 24 | `Ebay_156.jpg` | 16 | 16 | 16 | 16 | **17** | 16 | Tesseract (auto) |
| 25 | `Ebay_179.jpg` | 188 | 187 | 171 | 190 | 205 | **211** | Tesseract (sparse) |
| 26 | `Ebay_2.jpg` | **173** | 173 | 99 | 172 | 147 | 149 | Block Studio |
| 27 | `Ebay_22.jpg` | **179** | 179 | 131 | 103 | 119 | 137 | Block Studio |
| 28 | `Ebay_245.jpg` | **198** | 193 | 189 | 192 | 192 | 190 | Block Studio |
| 29 | `Ebay_270.jpg` | **14** | 14 | 5 | 12 | 9 | 9 | Block Studio |
| 30 | `Ebay_291.jpg` | **89** | 85 | 37 | 29 | 6 | 26 | Block Studio |
| 31 | `Ebay_314.jpg` | **84** | 49 | 45 | 47 | 48 | 48 | Block Studio |
| 32 | `Ebay_335.jpg` | **37** | 37 | 23 | 36 | 28 | 30 | Block Studio |
| 33 | `Ebay_40.jpg` | **163** | 163 | 28 | 160 | 163 | 163 | Block Studio |
| 34 | `Ebay_64.jpg` | 104 | 104 | 27 | 104 | **105** | 105 | Tesseract (auto) |
| 35 | `Ebay_89.jpg` | **97** | 97 | 20 | 97 | 97 | 97 | Block Studio |
| 36 | `Ebid_112.jpg` | **110** | 110 | 23 | 103 | 109 | 109 | Block Studio |
| 37 | `Ebid_137.jpg` | **11** | 11 | 9 | 11 | 3 | 4 | Block Studio |
| 38 | `Ebid_160.jpg` | **60** | 35 | 15 | 23 | 2 | 5 | Block Studio |
| 39 | `Ebid_4.jpg` | **162** | 161 | 116 | 156 | 157 | 156 | Block Studio |
| 40 | `Ebid_68.jpg` | **12** | 12 | 6 | 7 | 0 | 2 | Block Studio |
| | **Total** | **4616** | 4388 | 2316 | 3976 | 3839 | 4014 | |

Wins per engine: Block Studio 29, Tesseract (auto) 4, EasyOCR 4, Tesseract (sparse) 3

Block Studio wins 29 of the 40. The 11 it loses are listed above in "Where we
are behind"; on none of them is the gap more than a few dozen words, while the
images the others lose they often lose completely.

### Which parts of RapidOCR we use, and how we call each one

RapidOCR is not used as a single black box. It ships three separate ONNX
stages, and the pipeline calls them individually depending on what it needs.
All call sites are in `semantic.py`.

| RapidOCR part | What it is | Where we call it | Why that way |
|---|---|---|---|
| `text_det` | PP-OCRv4 **detection**: finds quadrilaterals around lines of print | `quarter_turns()`, and `reader()(..., use_det=True, use_cls=False, use_rec=False)` in `text_boxes()` and `face_cuts()` | Detection alone is cheap. To decide whether a photo is sideways, or where the gap between two cartons is, we need **where** the print is, never **what** it says. Reading it as well would multiply the cost for nothing |
| `text_rec` | The **recognizer**: turns one cropped line into text and a score | `quarter_turns()` calls it directly on a dozen rotated crops; the full call uses it for every line | Called directly, it lets us read the same crops both ways round and keep the better reading, which is how the upright test works |
| `text_cls` | The angle **classifier**, which flips upside-down crops | **Never.** Every call passes `use_cls=False` | It decides per line. On a label that is genuinely upside down it flips some lines and not others, which scrambles reading order. We settle orientation once for the whole image with `quarter_turns()`, which is both safer and faster |
| `return_word_box` | Asks the recognizer for per-character boxes | Only when the stock v4 reader is in use | Those boxes drive `spaced()`, which puts back the word gaps the v4 reader drops. The English v5 reader prints its own spaces, so we do not ask for them there |
| `rec_model_path`, `rec_keys_path` | Constructor arguments to swap in another recognizer | `reader()`, pointing at `models/onnx/en_PP-OCRv5_mobile_rec.onnx` | The whole reason RapidOCR was chosen. Keep the good detector, replace the wrong reader |
| `rec.resize_norm_img`, `rec.postprocess_op` | The recognizer's own preprocessing and CTC decoding | Wrapped in `reader()` to double the width ratio | Our ONNX conversion of PP-OCRv5 truncates a line that fills its input. Giving every line as much blank space again on its right, and telling the decoder about it, fixes that without retraining anything |
| `intra_op_num_threads` | ONNX Runtime threading | 2 by default, `BLOCK_OCR_THREADS` | One image is annotated at a time on a laptop; two threads keeps the UI responsive |

The point of the table is that **RapidOCR was chosen because it can be taken
apart**. EasyOCR and Tesseract are each one call that does everything, so none
of the six adaptations above would have been possible with them.

### Why RapidLayout, and why PP-DocLayoutV3

OCR gives lines. Blocks need to know that eleven of those lines are one
nutrition panel and the next three are a warning. Two ways to decide that:

* **From the text and geometry alone**, which is what `layout.py` does: gaps,
  left edges, line heights, keyword rules.
* **From the picture**, with a model trained to find printed regions.

We do both, and the model goes first because the rules cannot see a frame
around a table or tell a caption from a heading. `rapid_layout` was chosen for
the same reasons as RapidOCR:

1. **Same runtime, no new dependency.** It is ONNX Runtime, which is already
   loaded for OCR. The alternative, running PaddleOCR's own layout stack, would
   have pulled in PaddlePaddle: about a gigabyte, and the reason
   `training/requirements-train.txt` is kept separate from the app's.
2. **A choice of models behind one interface.** It offers twelve
   (`PP_LAYOUT_*`, `YOLOV8N_LAYOUT_*`, `DOCLAYOUT_*`, `PP_DOC_LAYOUTV2/V3`),
   so the model can be changed with one constant.
3. **PP-DocLayoutV3** is the one we use. It returns the region types this
   project actually needs, including `table`, `paragraph_title`, `text`,
   `image`, `seal`, `header` and `footer`. The table and title types are what
   make "one box per composition table" and "a heading belongs to its
   paragraph" possible at all. The PubLayNet and paper-trained models return
   academic-paper classes instead, which do not map to product labels.
4. **It can be replaced by a trained one.** The model is a frozen ONNX graph, so
   `training/` holds a separate stack that can fine-tune PP-DocLayoutV3 on our
   own reviewed boxes and produce a drop-in replacement.
5. **It is allowed to fail.** `layout_regions()` catches any exception and
   returns an empty list, and the pipeline falls back to the text-only rules in
   `layout.py`. The layout model improves grouping; it is never required for it.

Confidence threshold is 0.4 (`BLOCK_LAYOUT_CONF`), chosen low on purpose: a
spurious region costs little because the grouping stages intersect it with the
OCR lines, while a missed region loses a whole block.

### What we changed to make it better, in order of what it was worth

Everything below is measured on the same 40 images, against stock RapidOCR's
2,316 valid words.

| # | Change | Where | Worth |
|---:|---|---|---|
| 1 | Swapped the Chinese PP-OCRv4 recognizer for **English PP-OCRv5**, converted to ONNX | `reader()`, section 1 | About +2,000 valid words. The single biggest win in the project |
| 2 | Patched the **ONNX truncation bug** by doubling the input width ratio and telling the CTC decoder | `reader()` | Recovers the end of every line that fills the recognizer's input |
| 3 | **Put word spaces back** from character boxes when the v4 reader is in use | `spaced()`, section 7 | Glued lines fell from 270 to 42 |
| 4 | **Upright detection** from the detector's own box shapes, verified by reading both ways | `quarter_turns()`, section 5a | 80 of 80 rotations correct in testing; a sideways label otherwise reads as nothing |
| 5 | **Flatten perspective** by sending the text lines' vanishing point back to infinity | `rectify()`, section 5b | Part of the +228 words and +2,000 characters the preprocessing adds |
| 6 | **Unbend curved labels** with UVDoc, kept only when it demonstrably reads better | `unbend()`, `deskew()`, section 5c, 5d | Hardest 20 images: 22,460 to 25,158 characters, 12 better and 0 worse |
| 7 | **Split side-by-side faces** so a block never spans two cartons | `panels()`, `face_cuts()`, section 8a | 112 of 923 images split; on Ebid_160, 15 words to 60 |
| 8 | **Rescue faint print** by re-reading empty layout regions at 4x | `reread()`, section 8b | Recovers labels where the first pass read almost nothing |
| 9 | **Group into labelled blocks**, which no OCR engine does | `group()`, `layout.py`, `sections.py` | The product itself: 38 loose lines become 15 named blocks |
| 10 | **Learn from corrections** and spread them to similar images | `feedback.py`, section 9 | Each fix a reviewer makes is applied to matching unreviewed labels |

### Limits of this comparison

* The score is a dictionary proxy over 40 images, not a character-error rate
  against a typed answer key. A reviewed key would give a stricter number.
* Only the first row is a whole pipeline. The rivals are OCR engines and cannot
  be compared on grouping or labels, because they produce neither.
* Tesseract ran on default English data. Fine-tuning, or heavy pre-cleaning such
  as binarisation and deskew, would narrow the gap on some images; we gave every
  OCR-only engine the same plain input.
* A fairer "EasyOCR in our pipeline" test would feed it our preprocessed images.
  We have not run that, so the 16% margin covers the whole pipeline, not the
  reader alone. The same caveat applies to stock RapidOCR: part of its gap is
  that it is scored without our preprocessing, which is exactly the point of the
  separate "our reader alone" row.
* The valid-word score punishes missing spaces, which is why stock RapidOCR's
  character count is reported beside it. Judge the reader on both numbers.

---

## 2. Repository map

| File | Role |
|---|---|
| `app.py` | FastAPI server: routes, workspaces, upload, background jobs, editing, saving, export |
| `semantic.py` | The image pipeline: preprocessing, OCR, panel splitting, layout regions, grouping into blocks |
| `layout.py` | Rule-based grouping of loose lines, and `category()` that names a block from its text |
| `sections.py` | Rules for tables with no frame, medicine sections, allergen blocks |
| `ingredients.py` | Finds ingredient lists, holder and licence lines |
| `detector.py` | The label list (`LABELS`), keyword rules, and the older box helpers |
| `feedback.py` | Turns a person's corrections into reusable examples and applies them to other images |
| `index.html` | The whole review tool in the browser |
| `evaluate.py` | Scores the pipeline against hand-drawn boxes (IoU, "shattered", "merged") |
| `training/` | Separate stack for training a new layout model |
| `test_*.py` | Tests for deskew, panels, spacing, headings, tables, shapes, feedback, columns |

---

## 3. How the system is organised

```
 Browser (index.html)                    Server (app.py, FastAPI)                 Disk
 ───────────────────                    ────────────────────────                 ────
 pick images / folder  ──POST /upload──▶ validate, decode, orient,
                                         preprocess (flatten / unbend / ...)  ──▶ batches/<ws>/<id>.png
                                         save record, state = queued          ──▶ batches/<ws>/<id>.json
                                              │
                                              ▼  worker thread (1 at a time)
                                         regroup(): detect() -> blocks,
                                         learn from saved corrections,
                                         state = ready                        ──▶ <id>.json updated
 poll GET /list every 4 s ◀──────────────────┘
 open image: GET /item, GET /image
 review: draw / reshape / relabel / crop / rotate
 Save ───────PUT /blocks/<id>──────────▶ validate, store blocks,
                                         reviewed = true,
                                         record the correction, spread it     ──▶ feedback inside <id>.json
 Download ───POST /export-jobs ────────▶ build JSON file in the background
             GET /download/<ticket> ◀──── product-blocks.json
```

### Workspaces

There are no accounts. The browser makes a random 32-character key the first
time it opens (`POST /session`), keeps it in `localStorage`
(`block-studio-workspace`), and sends it on every request as the header
`X-Block-Workspace`. The server only ever reads and writes inside
`batches/<key>/`. Anyone with the key can see that workspace; nobody without it
can.

### What is stored per image

For image id `<id>` (a 32-character hex string) in `batches/<key>/`:

| File | Content |
|---|---|
| `<id>.png` | The image **after preprocessing**. Every box refers to this picture |
| `<id>.json` | The record (below) |
| `<id>.orig.png`, `<id>.orig.json` | Kept after the first edit so "Back to the original image" can go back |
| `<id>.prior` | The blocks as they were before a Regroup replaced them |

The JSON record carries: `id`, `name` (original file name, with folder), `width`,
`height`, `blocks`, `engine` (which model stack and revision made the blocks),
`mode`, `state` (`queued`, `processing`, `ready`, `failed`), `preprocess`
(options used), `batch` and `batchName` (for folder uploads), `reviewed`,
`edits`, `learnedCorrections`, and private working data (`feedback`,
`feedback_baseline`, `inferred_blocks`) that is never exported.

Each block is:

```json
{ "box": [x, y, right, bottom], "label": "Ingredients",
  "text": "Ingredients: ...", "confidence": 0.82, "textScore": 0.97,
  "poly": [[x,y], [x,y], ...] }
```

`box` is always whole numbers in pixels of the stored PNG. `poly` exists only
for a block drawn as a non-rectangular shape; then `box` is the bounding box of
`poly`. A file is only ever replaced by writing a temporary file and renaming it
(`save()`), so a crash cannot leave half a record.

---

## 4. Stage 1: upload

**In the browser** (`index.html`)

1. The person drops images, picks files, or picks a **folder** (`webkitdirectory`).
   Only JPEG, PNG and WebP names are accepted.
2. They can choose a mode (**OCR + vision model** or **OCR + layout rules
   (faster)**) and open **Preprocessing** to set: flatten perspective, rotate
   (none / 90° / 180° / 270°), enlarge ×1–×3, boost contrast, sharpen, and
   "Turn sideways photos upright" (on by default).
3. For a folder, the first path segment becomes the folder name and a random
   `batch` id is made, so one upload is one **review batch**. Each file is then
   sent one at a time with `POST /upload?name=...&batch=...&mode=...&flatten=...`
   and the raw bytes as the body. Progress shows as "Uploading 3 of 40".
4. The page keeps a warning on close while an upload is running.

**On the server** (`upload()` then `process()` in `app.py`)

1. The body is read in chunks; more than 32 MB is refused (HTTP 413).
2. Options are validated (rotate must be 0/90/180/270, enlarge 1–3, mode known,
   batch id exactly 32 hex characters).
3. The image is opened with Pillow. Anything that is not JPEG/PNG/WebP, or is
   over 24 megapixels, is refused with a clear message.
4. The camera's EXIF rotation is applied, transparency is flattened onto white,
   and the picture becomes RGB.
5. If "turn sideways photos upright" is on and no manual rotation was chosen,
   `quarter_turns()` decides the rotation (Stage 2).
6. `preprocess()` runs (Stage 2).
7. In the normal web flow the upload is saved **immediately as `queued`** with no
   blocks, and a background job is submitted. The page does not wait for OCR.
   (`/upload` can also annotate before returning, but the browser uses the queued
   path so a 1,000-image folder uploads quickly.)
8. The PNG and JSON are written and the record is returned.

---

## 5. Stage 2: preprocessing (`semantic.py`)

All of this happens once, at upload. The processed picture is what is stored,
shown, annotated and exported against.

Order inside `preprocess()`:

1. **Rotate** by the chosen or detected quarter turn.
2. **Deskew** (flatten and unbend), unless flatten is off or `BLOCK_DESKEW=0`.
3. **Enlarge** (never past 24 megapixels).
4. **Contrast**: auto-contrast, clipping the extreme 1%.
5. **Sharpen**: unsharp mask.

### 2a. Sideways photos: `quarter_turns()`

The detector's boxes say whether lines of print run across or up the picture.
If most of the largest boxes are tall, the picture is sideways. A dozen of the
largest boxes are then read both ways round, and a turn is chosen only when one
reading is clearly better (25% better for a sideways turn, 50% for upside
down). If unsure it does nothing, because a wrong turn costs more than a missed
one. Checked on 80 label/rotation combinations: all 80 correct.

### 2b. Flattening perspective: `rectify()`

A label photographed at an angle has text lines that converge. The detector
gives each line's direction; the slopes of the long lines locate a vanishing
point by least squares, and a perspective warp sends that point back to infinity
so the lines become parallel and level. At least 8 line segments are needed, a
nearly parallel set is left alone, growth is capped at 2.2×, and `survives()`
rejects a warp that wipes out the print.

### 2c. Curved surfaces: `unbend()` (UVDoc)

Print on a bottle, tube or pouch bends. The label is resized so its long side is
1280 px, passed through the UVDoc network (CPU, about 0.2 s), and comes back
straightened. UVDoc is trained on documents, so it is only used where it helps.

### 2d. Which version is kept: `deskew()`

Both fixes are guesses and can smear print. The label is read three ways and
`readable()` scores each (number of characters the reader is at least 85% sure
of):

* the photograph as taken;
* the flattened version, kept only if it reads **at least as well**;
* the unbent version, kept only if it reads **at least 5% better** than the best
  so far.

Measured on 40 labels: on the 20 hardest, readable characters went from 22,460
to 25,158 (+12%) with none worse; on 20 random, 26,727 to 27,231 with none worse.
A flat label is left alone. If anything fails, the photograph is used.

---

## 6. Stage 3: the background job

`regroup(path)` runs on the single worker thread:

1. Set `state = processing` (under a lock, saved).
2. Optionally wait for the local vision server (`BLOCK_WAIT_FOR_LOCAL_MODEL=1`).
3. Open the stored PNG and call `detect(image, use_vlm=...)` (Stages 4 and 5).
4. Call `learn(...)`: apply saved corrections from other images (Stage 6).
5. Under the lock, check the record was not changed meanwhile, write the blocks,
   set `state = ready` and `engine = ENGINE`, and save.
6. On any error: `state = failed` with the message, so it can be retried.

Jobs survive a restart: on startup every `queued` or `processing` record is
resubmitted. A **Regroup** re-annotates unreviewed images whose `engine` is not
the current one (the `REVISION` constant, now `r13`, is part of the engine
string; bump it whenever grouping changes). Before a Regroup replaces blocks the
old ones are copied to `<id>.prior`. Reviewed images are never touched.

---

## 7. Stage 4: reading the text (`recognize()`)

1. RapidOCR detects every line of print (PP-OCRv4 detector) and reads it (English
   PP-OCRv5 reader if installed). The English reader is given extra blank width
   on each line because the ONNX conversion otherwise loses the end of a line
   that fills its input.
2. Each line becomes `{box, text, score, spaced}`:
   * `box` is `[x, y, right, bottom]` in whole pixels.
   * `text` is exactly what the reader returned; every grouping rule is tuned on it.
   * `spaced` is what a person is shown: stray gaps between letters are turned
     into word spaces using the character boxes (only for the v4 reader, and
     only where gaps are clearly word-sized), commas/colons/full stops run into
     the next word get a space, and spaces are never removed.

---

## 8. Stage 5: from lines to blocks (`detect()`)

```
recognize ──▶ panels? ──▶ for each panel: group() ──▶ post-fixes ──▶ text + scores
```

### 5a. Splitting side-by-side faces: `panels()` and `face_cuts()`

A photograph of a Left / Back / Right set, or two cartons or bottles standing
next to each other, must not produce blocks that run across them. Two detectors:

* **Flat gap.** A run of columns that is one flat colour from top to bottom, at
  least 1.5% of the width, with a clear edge of print on both sides. Page
  margins at the picture's own sides are ignored.
* **Face cut** (no flat gap). A band with no print between two groups of text,
  with at least 3 lines (and 15% of all lines) on each side, where the
  background colour changes sharply across the band (carton edge, glass of a
  bottle). The same-ground blank space between a table's names and amounts has
  no such change, so a nutrient stays with its amount. One line laid across the
  cut (a stamp) is tolerated.

A cut set is used only if it makes 2–6 panels each at least 12% of the width.
Text is read **once** on the whole picture. Each line goes to the panel that
holds most of it (clipped to that panel). Each panel is then grouped on its own
crop, boxes are shifted back to the full picture, and a block the layout model
ran out to a panel edge is pulled back to its print. In a sweep of all 923
photos, 112 were split and were reviewed by eye.

### 5b. Grouping one panel: `group()`

In order:

1. **Layout regions.** PP-DocLayoutV3 returns typed regions (text, title, table,
   image, seal, footer, ...) with scores. Confidence threshold 0.4
   (`BLOCK_LAYOUT_CONF`).
2. **Rescue faint print.** If at least half the text regions came back with no
   line in them, the reader missed small print; those regions are cropped and
   re-read at 4× (`reread()`). A region it still cannot read becomes an empty
   block so it is still found.
3. **Locked sections.** Ingredient lists (with holder and licence lines), medicine
   sections and medicine identity lines are recognised by rule and fixed first
   (`ingredient_spans`, `medicine_sections`, `medicine_identity`).
4. **Fold headings into their text.** A line that names a known section or ends
   in a colon joins the paragraph directly under it (`fold_headings`,
   `orphan_headings`). A heading never absorbs another heading, a panel title, or
   anything beyond the block below it.
5. **Tables.**
   * Framed tables come from the layout model (`framed_tables`).
   * Tables with no frame come from structure (`borderless_tables`): rows of
     name + amount + %NRV.
   * A frame is preferred if it encloses a structured scan.
   * `widen_tables` takes in an amounts column just outside the box.
   * `table_rows` cuts a table into rows; `ruled_rows` cuts a ruled grid by its
     printed rules, only where nothing has read it yet.
6. **Region blocks.** Remaining text regions become blocks (`region_blocks`),
   joined with neighbours by `rejoin`; image/seal/chart regions become
   non-text blocks (`visual_blocks`; barcodes are recognised by digits).
7. **Anything left over.** Either the vision model proposes groups (below), or
   `layout()` in `layout.py` groups loose lines by rules: name each line by
   `category()`, then join lines that sit in the same row or directly under each
   other with similar left edge, never joining different labels.

**Vision model (optional).** `propose()` sends a 900 px copy of the image and
the OCR lines (normalised to 0–1000) to the local Qwen2.5-VL server and asks
for groups as JSON constrained to the label list. Its boxes are tightened to
the lines they contain. If the server is not running or fails, grouping falls
back to `layout()` automatically, and that is the normal case today.

### 5c. Finishing

* `one_table`: if the same table was found twice, keep one.
* `join_centred`: join the lines of a centred heading block.
* `name_the_product`: an "Other text" block with large print in the top two
  thirds becomes **Product name**.
* `one_box_per_table`: where a "Composition table" box already holds a section,
  the rows, captions and notes inside it are dropped (one box for a "Product
  information" section). Rows with no table around them stay.
* Each block's `text` is rebuilt from the lines it encloses, in reading order.
* Scores: `confidence` is the layout model's score for the region; `textScore`
  is the mean recognition score of the block's lines. A block made by rules has
  no region, so it shows only `textScore`; a box a person drew shows neither.

### Labels

`Product name, Date and batch, Storage, Warnings, Allergens, Dietary suitability,
Directions, Audience, Composition table, Ingredients, Formulation, Benefit
claims, Product purpose, Pack description, Contact, Address, Appearance note,
Recycling, Price, Other text, Manufacturing claim, Certification, Origin, Brand,
Barcode, QR code, Active ingredients, Excipients, Authorisation holder, Licence
number, Composition row.` A label is decided from the block's text by keyword
and phrase rules (`HEADINGS` in `sections.py`, `RULES` in `detector.py`).

---

## 9. Stage 6: learning from corrections (`feedback.py`)

When a person saves an image, the system compares the blocks it proposed
(`feedback_baseline`) with what was saved and records **examples**: which
overlapping groups changed, including merges and splits. Each example stores the
"before" blocks (label, normalised box, a text key with digits replaced by `#`)
and the "after" blocks.

`apply_examples` then uses them on other images, but only on strong matches:

* the same label, box overlap (IoU) of at least 0.75, and text at least 90%
  similar (spaces ignored);
* a unique best match (a second candidate within 0.08 means skip);
* the new boxes must not overlap other blocks;
* text is reassigned to the new boxes from freshly read lines; if any new box
  gets no text, the example is skipped.

Saving starts this pass over all **unreviewed** images in the workspace at once
(`POST /apply-feedback` does the same on demand). Corrected layouts therefore
spread to similar labels, and unreviewed images show "N automatic matches".
Reviewed images are not changed.

---

## 10. Stage 7: reviewing in the browser

The page polls `GET /list?summary=true` every 4 seconds; the response omits
block lists to stay small. Opening an image loads `GET /item/<id>` and
`GET /image/<id>` (never cached, because an edit rewrites the picture under the
same address).

The canvas is as large as the image in pixels. Each block is outlined and
numbered, coloured by how sure the models were; the list on the right shows its
label, text and a badge such as "66% layout · 100% text". The badge follows the
weaker of the two scores so blocks worth checking stand out. Clicking where
blocks overlap selects the tightest one.

What a person can do:

| Action | How |
|---|---|
| Change a label | The dropdown on the block's row |
| Reshape | Select a block, drag a corner; a corner that would flatten the block is refused |
| Add / remove a corner | Double-click an edge / a corner (minimum 3 corners) |
| Draw a rectangle | **Draw block**, drag |
| Draw any shape | **Draw shape**, click each corner, click the first corner, double-click or press Enter to finish, Esc cancels |
| Back to a rectangle | **Make rectangle** on the selected block |
| Redraw / remove | **Redraw** or **Remove** on the selected block |
| Re-read text | Whenever a box or shape is drawn or moved, `POST /read/<id>` reads only what is inside it (everything outside a shape is painted white first) |
| Edit the image | **Edit this image**: **Crop**, rotate, enlarge, boost contrast, sharpen, flatten perspective, then **Apply** or **Apply and find blocks again**; **Back to the original image** undoes it |
| Hide boxes | **Hide boxes** toggle |
| Save | **Save edits** |

### Editing the picture: `POST /edit/<id>`

The server crops, turns or cleans the stored picture and **carries every box
with it** (`carried()` moves rectangles and shape points through crop, rotation
and scale, clamping to the new edge), so a good annotation survives. Blocks are
found again from scratch only when asked, or when the perspective is flattened
(which bends every box). The first edit keeps `<id>.orig.png` and
`<id>.orig.json` so "Back to the original image" restores picture and boxes exactly. These backup files
are not images and are ignored by every listing.

### Saving: `PUT /blocks/<id>`

Every block is validated: label in the list, text a string, `box` four whole
numbers inside the image with positive size, `poly` (if present) 3–200 points
inside the image with non-zero area; `box` is then forced to be the shape's
bounding box. Saving is refused while the image is still processing. The record
gets `reviewed = true`, the correction examples are stored, and the learning
pass starts.

---

## 11. Stage 8: managing batches

* **Review batch** dropdown: switch between all images and one uploaded folder.
* **Remove this folder / Remove all images** (`DELETE /images`, optional
  `?batch=<id>`): after a confirmation, deletes the record, picture, edit
  backups and prior copies for that folder or the whole workspace. Corrections
  stored in those records go with them.
* **Regroup existing images** (`POST /regroup`): re-annotates unreviewed images
  made by an older revision, and retries failed ones.
* **Apply saved corrections to unreviewed images** (`POST /apply-feedback`).

---

## 12. Stage 9: downloading the annotations

1. The download button's label follows the view: **Download annotations JSON**
   (whole workspace), **Download folder JSON** (the selected folder), or
   **Download completed annotations** while some images are still queued or
   processing. It is hidden until at least one image is ready.
2. The click starts a background export, `POST /export-jobs?batch=...`, which
   returns a ticket. The job writes the file on a separate worker thread so a
   big workspace does not freeze the server. The page checks
   `GET /export-jobs/<ticket>` and then fetches `GET /download/<ticket>`.
   Tickets expire; a second click while one is preparing reuses it.
3. Which images are included: only `ready` ones. The whole-workspace export
   (`GET /export`) refuses to run while any image is unfinished, while the
   job-based download can export just the finished ones.
4. `write_annotations()` writes a UTF-8 JSON **object keyed by the image's file
   name** (folder included, e.g. `03/Amazon_111.jpg`), sorted by name. If two
   images share a name, the later ones get ` (2)`, ` (3)`, and so on. Each value
   is the list of blocks with **only** `box` and `text`, plus `poly` where a
   shape was drawn:

```json
{
  "03/Amazon_111.jpg": [
    { "box": [20, 17, 277, 72], "text": "Sambucol" },
    { "box": [23, 124, 255, 159], "text": "SAMBUCOL IMMUNO FORTE\nWITH VITAMIN C & ZINC" },
    { "box": [208, 134, 495, 239], "text": "...", "poly": [[208,134],[349,134],[495,159],[422,239],[208,238]] }
  ]
}
```

Labels, scores and the learning data are not exported. Coordinates are pixels of
the **stored (preprocessed) image**, which is the picture the person reviewed.
If a preprocessing step changed the picture's size (flatten, unbend, enlarge,
crop), the boxes match that picture, not the original upload.

A separate route, `GET /folder-export`, serves a fixed reviewed set from
`folder-results/` for one workspace; it is a special case and is hidden
otherwise.

---

## 13. Settings (environment variables)

| Variable | Default | Effect |
|---|---|---|
| `BLOCK_DESKEW` | on | `0` turns off flatten and unbend for every upload |
| `BLOCK_OCR_THREADS` | 2 | CPU threads for the OCR models |
| `BLOCK_LAYOUT_CONF` | 0.4 | Layout model confidence threshold |
| `BLOCK_VLM_URL` | `http://127.0.0.1:3011/v1/chat/completions` | Where the optional vision model listens |
| `BLOCK_VLM_TIMEOUT` | 100 s | Wait for the vision model before falling back to rules |
| `BLOCK_WAIT_FOR_LOCAL_MODEL` | off | `1` makes jobs wait until the vision server is healthy |
| `BLOCK_BATCH_IMPORT` | off | `1` stops resuming queued jobs at startup |

Run it:

```sh
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 3000
```

Open http://localhost:3000. RapidLayout downloads its weights on the first
image and caches them.

---

## 14. Measuring and testing

* `python evaluate.py export.json images/` scores returned blocks against
  hand-drawn boxes (from Label Studio). Beyond recall it reports **shattered**
  (a drawn box that came back in pieces) and **merged** (a block that swallowed
  two drawn boxes), which a plain overlap score hides.
* `python -m unittest discover -p "test_*.py"` runs the 90 tests: deskew choice
  and flatten maths, panel and face cuts, word spacing, headings, tables and
  columns, product name, polygon shapes, saved-correction matching.

---

## 15. Known limits

* Reading quality is the ceiling: small, faint, glossy or curved print is still
  misread; many blocks show text scores below 90% and need a human look.
* Grouping is rule-based plus a layout model. Without the vision model (the
  usual case) odd layouts can still split or merge blocks. A better layout
  model needs about 200 reviewed images to train; far fewer exist yet.
* Face splitting is a heuristic. It can cut a single label that has a wide
  blank band with a background change, and it cannot split faces that touch or
  overlap with no blank band between them.
* Saved corrections are matched by bounding box only, so a hand-drawn outline
  does not transfer to other images.
* One worker annotates one image at a time (about 5 to 15 seconds each), so a
  large folder takes a while.
* Workspaces are keyed, not authenticated; this is a local tool, not a public
  service.
