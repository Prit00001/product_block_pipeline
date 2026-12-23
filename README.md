# Block Studio

**Photograph a product label. Get back every piece of printed information as a clean, labelled, reviewable block, entirely on your own machine.**

Block Studio turns raw photos of supplement bottles, pouches, cartons and tubes into structured annotations: *Product name*, *Ingredients*, *Composition table*, *Warnings*, *Directions*, *Allergens*, *Barcode* and 24 more. It straightens bent and tilted labels, reads small print that off-the-shelf OCR misses, splits photos of several product faces into separate panels, groups the text the way a human would, lets a reviewer fix anything in the browser, **learns from every fix**, and exports one JSON per image.

No cloud. No API keys. No GPU. Every model runs on CPU through ONNX Runtime.

| | Block Studio | Best off-the-shelf rival |
|---|---:|---:|
| Usable words read (40 test labels) | **4,616** | 4,014 (Tesseract, sparse mode) |
| Junk share of output | **16.0%** | 18.5% |
| Labels where it read almost nothing | **0 of 40** | 4 of 40 |
| Gain over stock RapidOCR, the library it is built on | **2× the usable words**, better on 39 of 40 labels | |
| Output | **Labelled blocks** | Loose lines of text |

> Full method, per-image results and the scripts to reproduce them: [`docs/PIPELINE.md`](docs/PIPELINE.md#1b-why-these-ocr-models-and-what-our-own-work-adds) and [`docs/benchmark/`](docs/benchmark/).

---

## Contents

1. [What it does](#what-it-does)
2. [The pipeline at a glance (level 1)](#the-pipeline-at-a-glance-level-1)
3. [The pipeline in detail (level 2)](#the-pipeline-in-detail-level-2)
4. [Inside RapidOCR, and what we changed](#inside-rapidocr-and-what-we-changed)
5. [Inside RapidLayout](#inside-rapidlayout)
6. [Inside PP-DocLayoutV3, the document layout model](#inside-pp-doclayoutv3-the-document-layout-model)
7. [From lines to labelled blocks](#from-lines-to-labelled-blocks)
8. [Learning from corrections](#learning-from-corrections)
9. [How we beat the alternatives](#how-we-beat-the-alternatives)
10. [Tech stack](#tech-stack)
11. [Local setup](#local-setup)
12. [Using it](#using-it)
13. [Export format](#export-format)
14. [API](#api)
15. [Settings](#settings)
16. [Repository map](#repository-map)
17. [Measuring and testing](#measuring-and-testing)
18. [Known limits](#known-limits)

---

## What it does

```mermaid
flowchart LR
    U(["Reviewer"]) -- "photos or a whole folder" --> BS["Block Studio<br/>one local server"]
    BS -- "labelled blocks on the photo" --> U
    U -- "fixes, redraws, saves" --> BS
    BS -- "one JSON per image as a zip,<br/>or one combined JSON" --> OUT[("Annotations")]
    BS <-. "optional" .-> Q["Qwen2.5-VL-3B<br/>local llama.cpp"]
```

1. **Upload** single photos or an entire folder. Uploads are queued on disk and survive a server restart.
2. **Fix the picture.** Sideways photos are turned upright, angled shots are flattened, curved bottles are unbent, and only the version that *reads best* is kept.
3. **Read the text** with a detector we kept from RapidOCR and an English reader we swapped in.
4. **Split multi-face photos** (left / back / right panels, two cartons side by side) so a block never spans two faces.
5. **Find regions** with a document layout model, rescue faint print, and **group lines into labelled blocks** with rules built for product labels.
6. **Review** in the browser: select, redraw, relabel, delete, draw new boxes (rectangles or polygons). A box you draw is read from the picture on the spot.
7. **Learn.** Each save becomes a correction example that is applied straight away to similar unreviewed labels.
8. **Export** a zip with one `<image>.json` per photo, or a single combined JSON.

---

## The pipeline at a glance (level 1)

```mermaid
flowchart LR
    A["1. Upload"] --> B["2. Preprocess<br/>rotate · flatten · unbend"]
    B --> C["3. Queue<br/>background worker"]
    C --> D["4. Read text<br/>RapidOCR"]
    D --> E["5. Split faces<br/>panels"]
    E --> F["6. Layout + grouping<br/>PP-DocLayoutV3 + rules"]
    F --> G["7. Apply learned<br/>corrections"]
    G --> H["8. Review<br/>in browser"]
    H -- "save" --> I["9. Learn"]
    I -. "spreads to unreviewed images" .-> G
    H --> J["10. Export JSON / zip"]
```

---

## The pipeline in detail (level 2)

Every box below is a real function; file names are in the headings.

```mermaid
flowchart TB
    subgraph S1["1 · Upload · app.py"]
        direction TB
        U1["POST /upload<br/>JPEG · PNG · WebP, up to 32 MB and 24 MP"] --> U2["camera EXIF rotation applied"]
        U2 --> U3["record id.json written<br/>state = queued"]
    end

    subgraph S2["2 · Preprocess · semantic.py preprocess()"]
        direction TB
        P1["quarter_turns()<br/>detector box shapes say: sideways?<br/>read a dozen crops both ways, keep a clear winner"] --> P2a & P2b & P2c
        P2a["photo as taken"]
        P2b["rectify()<br/>vanishing point from text-line slopes<br/>perspective warp, growth capped at 2.2x"]
        P2c["unbend()<br/>UVDoc ONNX at 1280 px"]
        P2a & P2b & P2c --> P2["deskew(): score each with readable()<br/>characters read at 85%+ confidence"]
        P2 --> P3["flat kept if it reads at least as well<br/>unbent kept only if 5%+ better"]
        P3 --> P4["enlarge up to 24 MP · auto-contrast 1% · unsharp mask"]
    end

    subgraph S3["3 · Background job · app.py regroup()"]
        direction TB
        Q1["ThreadPoolExecutor, 1 worker<br/>state = processing"] --> Q2["queued and running jobs<br/>resume after a restart"]
    end

    subgraph S4["4 · Read · semantic.py recognize()"]
        direction TB
        R1["PP-OCRv4 DB detector<br/>a quadrilateral per line"] --> R2["English PP-OCRv5 recognizer<br/>width-ratio patch x2"]
        R2 --> R3["spaced(): put back word gaps<br/>for the v4 fallback reader"]
        R3 --> R4["lines: box · text · score"]
    end

    subgraph S5["5 · Split faces · semantic.py panels()"]
        direction TB
        F1["flat gap: one-colour column 1.5%+ wide<br/>with print on both sides"] --> F3
        F2["face_cuts(): print-free band<br/>where the background colour jumps"] --> F3
        F3{"2 to 6 panels,<br/>each 12%+ wide?"}
        F3 -- "yes" --> F4["each line goes to the panel holding most of it<br/>each panel grouped on its own crop"]
        F3 -- "no" --> F5["whole image is one panel"]
    end

    subgraph S6["6 · Group one panel · semantic.py group()"]
        direction TB
        G1["layout_regions()<br/>PP-DocLayoutV3, confidence 0.4+"] --> G2["reread(): faint print<br/>empty regions re-read at 4x"]
        G2 --> G3["locked sections<br/>ingredients · medicine · licence"]
        G3 --> G4["fold_headings()<br/>heading + its paragraph = 1 block"]
        G4 --> G5["tables<br/>framed · borderless · widen · rows · ruled"]
        G5 --> G6["region_blocks() + visual_blocks()<br/>images · seals · barcodes"]
        G6 --> G7{"vision model<br/>running?"}
        G7 -- "yes" --> G8["propose(): Qwen2.5-VL<br/>groups the leftovers as JSON"]
        G7 -- "no, or it fails" --> G9["layout.py rules<br/>rows, left edges, gaps, labels"]
    end

    subgraph S7["7 · Finish · semantic.py detect()"]
        direction TB
        D1["one_table · join_centred"] --> D2["name_the_product()"]
        D2 --> D3["one_box_per_table()"]
        D3 --> D4["text rebuilt in reading order<br/>confidence + textScore"]
        D4 --> D5["feedback.apply_examples()<br/>IoU 0.75+, text 90%+ alike"]
    end

    subgraph S8["8 · Review and export · index.html + app.py"]
        direction TB
        V1["canvas: select · redraw · relabel · polygon<br/>POST /read reads a drawn box"] --> V2["PUT /blocks/id<br/>reviewed = true"]
        V2 --> V3["record correction examples<br/>start a feedback pass"]
        V1 --> V4["GET /export-zip<br/>one Amazon_1.json per image"]
        V1 --> V5["POST /export-jobs<br/>one combined JSON"]
    end

    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8
    V3 -. "spreads to similar labels" .-> D5
```

### What is stored

```mermaid
flowchart LR
    K["browser localStorage<br/>32-hex workspace key"] -- "X-Block-Workspace header" --> W
    subgraph W["batches / workspace key /"]
        A["id.png<br/>processed picture"]
        B["id.json<br/>blocks · state · engine · batch"]
        C["id.orig.png and .json<br/>kept before the first edit, for Reset"]
        D["id.prior<br/>blocks before a Regroup"]
    end
```

No database. One folder per browser workspace, one PNG and one JSON per image, every write atomic (`tempfile` + `os.replace`).

---

## Inside RapidOCR, and what we changed

RapidOCR packages PaddleOCR's models as three separate ONNX stages. **We do not use it as a black box.** We call each stage on its own, keep the excellent detector, skip the classifier, and replace the reader. Green boxes are ours.

```mermaid
flowchart TB
    IMG["label image<br/>H x W x 3"] --> DPRE

    subgraph DET["Stage 1 · Text detection: PP-OCRv4 det, 4.7 MB, DBNet"]
        direction TB
        DPRE["resize so the short side is 736+ px<br/>multiple of 32 · normalise"] --> DNET["CNN backbone + FPN neck<br/>Differentiable Binarization head"]
        DNET --> DMAP["probability map, 1 x H x W<br/>is this pixel text?"]
        DMAP --> DB1["binarise at 0.3"]
        DB1 --> DB2["find contours"]
        DB2 --> DB3["keep if mean score is 0.5+"]
        DB3 --> DB4["unclip by 1.6x, Vatti offset<br/>regrow the shrunk text kernel"]
        DB4 --> DB5["min-area rectangle<br/>= 4-point box per line"]
    end

    subgraph CLS["Stage 2 · Angle classifier, 0.6 MB"]
        C1["flips single upside-down lines"]
    end

    subgraph REC["Stage 3 · Recognition"]
        direction TB
        RC1["perspective-crop each box<br/>turn tall crops"] --> RC2["resize to height 48<br/>width by aspect ratio"]
        RC2 --> RC3["OURS: pad width ratio x2<br/>fixes ONNX truncation of long lines"]
        RC3 --> RC4["OURS: English PP-OCRv5 mobile rec, 7.9 MB<br/>PP-LCNet backbone + SVTR neck"]
        RC4 --> RC5["per-column softmax over 438 symbols<br/>436 characters + space + CTC blank"]
        RC5 --> RC6["CTC greedy decode<br/>argmax, collapse repeats, drop blanks"]
        RC6 --> RC7["text + mean confidence"]
    end

    DB5 --> RC1
    DB5 -.-> C1
    C1 -. "SKIPPED: use_cls=False everywhere" .-> RC1
    RC7 --> OUT["lines: box · text · score"]

    classDef ours fill:#d8f3dc,stroke:#2d6a4f,color:#081c15;
    classDef skipped fill:#eeeeee,stroke:#999999,color:#777777,stroke-dasharray: 4 3;
    class RC3,RC4 ours;
    class C1 skipped;
```

**How we use each part, and why:**

| RapidOCR part | Stock behaviour | What Block Studio does | Why |
|---|---|---|---|
| Detector (`text_det`) | Run together with reading | Also run **alone** (`use_rec=False`) for orientation and face splitting | Rotation and panel cuts only need *where* the print is; reading it too would multiply the cost |
| Classifier (`text_cls`) | Flips each line on its own | **Never used** | Flipping line by line scrambles reading order on a truly upside-down label. `quarter_turns()` settles orientation once for the whole image: **80 of 80** test rotations correct |
| Recognizer (`text_rec`) | Chinese PP-OCRv4, 6,625 symbols, **prints no word spaces** | Swapped for **English PP-OCRv5** through `rec_model_path` | The single biggest win: about **+2,000 usable words** on the 40-label benchmark |
| `resize_norm_img` + CTC decoder | Fixed width ratio | **Width ratio doubled**, decoder told | Our ONNX export of v5 cut off any line that filled its input; fixed without retraining |
| `return_word_box` | Off | On for the v4 fallback, feeding `spaced()` | Restores the word gaps v4 drops: glued lines **270 → 42** |
| Threads | ONNX default | `BLOCK_OCR_THREADS` (2) | Keeps the review UI responsive on a laptop |

Stock RapidOCR actually *sees* almost as much ink as we do (35,279 characters against our 36,312). It loses because the default reader glues words: `Youcan alsoreportsideeffectsdirectlyvia theYellowCard`. Every downstream rule matches words, so glued text is useless text. **That is why RapidOCR was chosen: it is the only engine here that can be taken apart.** EasyOCR and Tesseract are one call each; none of the changes above would have been possible with them.

---

## Inside RapidLayout

OCR gives lines. Blocks need to know that eleven of those lines are one nutrition panel and the next three are a warning. RapidLayout runs a document layout model that finds those regions from the picture itself.

```mermaid
flowchart TB
    IN["RGB panel crop"] --> A1

    subgraph PRE["Pre-process · PPDocLayoutPreProcess"]
        direction TB
        A1["bicubic resize to 800 x 800"] --> A2["scale pixels to 0..1"]
        A2 --> A3["HWC to CHW, add batch axis"]
        A3 --> A4["im_shape + scale_factor<br/>to map boxes back"]
    end

    A4 --> ORT["ONNX Runtime session<br/>pp_doc_layoutv3.onnx · 130.5 MB · CPU"]
    ORT --> RAW["raw outputs<br/>N x 7: class · score · x1 y1 x2 y2 · order<br/>+ a 200 x 200 mask per region"]
    RAW --> B1

    subgraph POST["Post-process · PPDocLayoutPostProcess"]
        direction TB
        B1["drop score below threshold<br/>ours: 0.4"] --> B2["class-aware NMS<br/>IoU 0.6 same class · 0.98 across classes"]
        B2 --> B3["drop a box covering the whole image<br/>82 to 93% of its area"]
        B3 --> B4["resolve boxes nested in boxes"]
        B4 --> B5["sort by predicted reading order"]
    end

    B5 --> OUT["typed regions<br/>text · paragraph_title · table · image · seal · header · footer ..."]
    OUT --> USE["layout_regions() in semantic.py<br/>any failure gives an empty list, and text-only rules take over"]
```

**Why RapidLayout:**

1. **Zero new runtime.** It is ONNX Runtime, already loaded for OCR. PaddleOCR's own layout stack would have pulled in PaddlePaddle, about a gigabyte.
2. **Twelve models behind one interface** (`PP_LAYOUT_*`, `YOLOV8N_LAYOUT_*`, `DOCLAYOUT_*`, `PP_DOC_LAYOUTV2/V3`). Switching is one constant.
3. **It is allowed to fail.** If the model is missing or errors, `layout_regions()` returns nothing and `layout.py` groups from text geometry alone. The model makes grouping better; it is never required.
4. **Low threshold on purpose (0.4).** A spurious region costs nothing, because it is intersected with real OCR lines. A missed region loses a whole block.

---

## Inside PP-DocLayoutV3, the document layout model

PP-DocLayoutV3 is PaddlePaddle's newest general layout model: a DETR-family transformer detector that predicts every region of a page in one pass, with no anchors and no hand-tuned box priors, plus a mask and a reading-order index for each region.

```mermaid
flowchart LR
    I["image<br/>3 x 800 x 800"] --> BB["CNN backbone<br/>multi-scale feature maps"]
    BB --> EN["hybrid encoder<br/>attention within a scale,<br/>fusion across scales"]
    EN --> QS["query selection<br/>top-scoring encoder features<br/>become object queries"]
    QS --> DE["transformer decoder<br/>queries attend to the image,<br/>refined layer by layer"]
    DE --> H1["class head<br/>25 region types"]
    DE --> H2["box head<br/>x1 y1 x2 y2"]
    DE --> H3["mask head<br/>200 x 200 per region<br/>follows tilted text"]
    DE --> H4["order head<br/>reading-order index"]
    H1 & H2 & H3 & H4 --> O["N x 7 regions + masks"]
```

**Why this model and not the others in RapidLayout:**

| What a product label needs | PP-DocLayoutV3 | Paper / PubLayNet models |
|---|---|---|
| A **table** class, for composition panels | ✅ `table` | ✅ trained on academic tables |
| A **heading** class distinct from body text | ✅ `paragraph_title`, `doc_title` | partial |
| **Seals, logos, images** (certifications, icons) | ✅ `seal`, `image`, `header_image`, `footer_image` | ❌ |
| **Vertical text** on the side of a box | ✅ `vertical_text` | ❌ |
| Tilted or curved print | ✅ a mask per region | ❌ boxes only |
| Reading order | ✅ predicted | ❌ |

All 25 classes: `abstract, algorithm, aside_text, chart, content, display_formula, doc_title, figure_title, footer, footer_image, footnote, formula_number, header, header_image, image, inline_formula, number, paragraph_title, reference, reference_content, seal, table, text, vertical_text, vision_footnote`.

Because it is a frozen ONNX graph, [`training/`](training/) holds a separate PaddlePaddle stack to **fine-tune PP-DocLayoutV3 on our own reviewed boxes** and drop the result in place.

---

## From lines to labelled blocks

This is the part no OCR engine does at all. Stock RapidOCR returns **38 loose lines** for a supplement pouch; Block Studio returns **15 named blocks**.

```mermaid
flowchart TB
    L["OCR lines in this panel"] --> R["layout regions"]
    R --> F{"half or more of the text<br/>regions came back empty?"}
    F -- "yes: faint print" --> RR["reread() at 4x"] --> LK
    F -- "no" --> LK["lock rule-based sections first<br/>Ingredients · Active ingredients · Excipients ·<br/>Authorisation holder · Licence number"]
    LK --> HD["fold headings into the paragraph below<br/>Directions: + its text = one block"]
    HD --> T1 & T2
    subgraph TABLES["Composition tables"]
        direction TB
        T1["framed_tables()<br/>the layout model's table"] --> T3
        T2["borderless_tables()<br/>rows of name + amount + %NRV"] --> T3
        T3["widen_tables()<br/>take in an amounts column just outside"] --> T4["table_rows() · ruled_rows()"]
    end
    T4 --> RB["region_blocks() + rejoin()"]
    RB --> VB["visual_blocks()<br/>images · seals · barcodes by their digits"]
    VB --> LO["leftover lines"]
    LO --> V{"Qwen2.5-VL<br/>server up?"}
    V -- "yes" --> Q["propose(): image + lines in, JSON groups out<br/>boxes tightened to their lines"]
    V -- "no, bad JSON or timeout" --> LY["layout.py<br/>same row or stacked, similar left edge,<br/>never join two different labels"]
    Q & LY --> FIN["one_box_per_table · name_the_product ·<br/>text in reading order · scores"]
```

**Rules that make the output look hand-drawn:**

- **A heading and the text it introduces are one box.** Never a lonely "Directions:" box above its paragraph.
- **A nutrient's name and its amount are one box.** Never a column of names next to a column of figures.
- **One box per composition table.** If a *Composition table* box already holds a section, its inner rows are not boxed again.
- **A block never crosses a panel edge.** Side-by-side faces are grouped separately.

**31 labels**, decided from each block's text by keyword and phrase rules (`HEADINGS` in `sections.py`, `RULES` in `detector.py`): Product name, Date and batch, Storage, Warnings, Allergens, Dietary suitability, Directions, Audience, Composition table, Ingredients, Formulation, Benefit claims, Product purpose, Pack description, Contact, Address, Appearance note, Recycling, Price, Other text, Manufacturing claim, Certification, Origin, Brand, Barcode, QR code, Active ingredients, Excipients, Authorisation holder, Licence number, Composition row.

Every block carries two scores: `confidence` (the layout model's score for its region) and `textScore` (mean recognition score of its lines). The UI outlines the weaker of the two, so the blocks worth checking stand out.

---

## Learning from corrections

A reviewer's fix should only have to be made once.

```mermaid
sequenceDiagram
    actor R as Reviewer
    participant UI as Browser
    participant API as app.py
    participant FB as feedback.py
    participant W as Worker

    R->>UI: redraw, merge, split, relabel
    R->>UI: Save
    UI->>API: PUT /blocks/{id}
    API->>FB: compare proposed and saved blocks
    FB-->>API: correction examples (before group to after group)
    API->>W: start a feedback pass on this workspace
    loop every unreviewed image
        W->>FB: apply_examples(image)
        Note over FB: same label, IoU 0.75+,<br/>text 90%+ alike, a unique best match<br/>(runner-up within 0.08 means skip)
        FB-->>W: corrected blocks
    end
    W-->>UI: list refreshes with fixes applied
```

Boundary changes, labels, merges and splits transfer. Reviewed images are never touched. No model weights are retrained; the rules are exact and auditable.

---

## How we beat the alternatives

40 labels chosen **by rule, not by hand** (every 23rd file of a 923-photo folder, `names[::23][:40]`), so anyone can reproduce the exact set. Score: every run of 3+ letters is checked against an English word list. A hit is a valid word, a miss is junk.

| Engine | Valid words | Junk | Junk share | Labels under 10 words | Sec / image |
|---|---:|---:|---:|---:|---:|
| **Block Studio (full pipeline)** | **4,616** | 877 | **16.0%** | **0** | 11.2 |
| Our reader alone | 4,388 | 836 | 16.0% | 0 | 4.4 |
| Stock RapidOCR | 2,316 | 1,493 | 39.2% | 4 | 1.4 |
| EasyOCR 1.7.2 | 3,976 | 1,420 | 26.3% | 1 | 8.5 |
| Tesseract 5.5.6 (auto) | 3,839 | 843 | 18.0% | 5 | 0.5 |
| Tesseract 5.5.6 (sparse) | 4,014 | 909 | 18.5% | 4 | 0.4 |

- **16% more usable text than the best rival**, with fewer junk tokens than EasyOCR in absolute terms.
- **2× the usable words of stock RapidOCR**, better on 39 of 40 labels.
- **Never blanks out.** Every rival had labels where it read almost nothing; Block Studio had none.
- **Slower on purpose.** 11 s per image runs once in the background; a reviewer's minutes fixing bad boxes are what actually cost money.

**What each improvement was worth** (against stock RapidOCR's 2,316 words):

| # | Change | Worth |
|---:|---|---|
| 1 | English PP-OCRv5 reader in place of the Chinese v4 reader | about +2,000 words, the biggest single win |
| 2 | ONNX truncation fix (width ratio ×2) | the end of every long line recovered |
| 3 | Word spaces restored from character boxes | glued lines 270 → 42 |
| 4 | Upright detection from box shapes | 80 / 80 rotations correct |
| 5 | Perspective flatten from the text-line vanishing point | part of +228 words over the raw reader |
| 6 | UVDoc unbending, kept only when it reads better | hardest 20 labels: 22,460 → 25,158 characters (+12%), none worse |
| 7 | Side-by-side face splitting | 112 of 923 photos split; Ebid_160: 15 words → 60 |
| 8 | Faint-print re-read at 4× | rescues labels the first pass barely read |
| 9 | Grouping into labelled blocks | 38 loose lines → 15 named blocks |
| 10 | Learning from corrections | each fix spreads to matching labels |

![Block Studio against stock RapidOCR on Ebay_134](docs/cmp_stock_ebay_134.jpg)

*Left: Block Studio's numbered, labelled blocks. Right: stock RapidOCR's raw lines. Same detector, same pouch: 114 words in 15 blocks against 18 words.*

![Block Studio against EasyOCR and Tesseract on Ebid_160](docs/cmp_ebid_160.jpg)

More side-by-sides: [Amazon_124](docs/cmp_stock_amazon_124.jpg) · [Ebay_291](docs/cmp_ebay_291.jpg) · [Amazon_299](docs/cmp_amazon_299.jpg) · [Amazon_190](docs/cmp_amazon_190.jpg) · [Ebay_134](docs/cmp_ebay_134.jpg)

---

## Tech stack

```mermaid
flowchart TB
    subgraph FE["Front end"]
        H["index.html<br/>plain HTML · CSS · JS · canvas<br/>no framework, no build step"]
    end
    subgraph BE["Back end · Python 3.12"]
        API["FastAPI + uvicorn"]
        IMG["Pillow · NumPy · OpenCV"]
        WK["ThreadPoolExecutor<br/>1 background worker"]
    end
    subgraph ML["Models · ONNX Runtime on CPU"]
        M1["PP-OCRv4 det · 4.7 MB"]
        M2["English PP-OCRv5 rec · 7.9 MB"]
        M3["PP-DocLayoutV3 · 130.5 MB"]
        M4["UVDoc · 31.7 MB"]
    end
    subgraph OPT["Optional"]
        V["Qwen2.5-VL-3B-Instruct GGUF<br/>llama.cpp on port 3011"]
    end
    ST[("batches/ on disk<br/>PNG + JSON")]
    H <--> API
    API --> WK --> ML
    WK -.-> OPT
    API <--> ST
```

| Layer | Choice | Why |
|---|---|---|
| Server | FastAPI + uvicorn | Small, typed, one process |
| UI | One HTML file | Nothing to build, nothing to install |
| OCR | RapidOCR 1.4.4 (ONNX) | Fast on CPU, **and every stage can be swapped** |
| Reader | English PP-OCRv5 mobile | Prints word spaces, reads Latin letters properly |
| Layout | rapid-layout 1.2.1 + PP-DocLayoutV3 | Label-friendly classes, masks, reading order, no PaddlePaddle at runtime |
| Unwarping | UVDoc | Small neural unwarper, about 0.2 s per label |
| Vision LLM | Qwen2.5-VL-3B (optional) | Smarter grouping when available, never required |
| Storage | Files | No database to run or migrate |
| Tests | `unittest` | 92 tests, no framework |

`requirements.txt` holds only what the running app needs: Pillow, fastapi, uvicorn, numpy, rapidocr-onnxruntime, rapid-layout.

---

## Local setup

Use Python 3.12. From the project directory:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 3000
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Open http://localhost:3000 and choose **OCR + layout rules (faster)**. RapidLayout downloads its ONNX weights on the first image and caches them.

### English text reader (recommended)

The default reader is trained mostly on Chinese. It glues English words together (`Keepoutofreach`), misreads letters and outputs Chinese punctuation. Converted once, the English PP-OCRv5 reader is used automatically when `models/onnx/en_PP-OCRv5_mobile_rec.onnx` exists:

```bash
python3.12 -m venv training/.venv
training/.venv/bin/python -m pip install paddlepaddle==3.3.1 paddle2onnx huggingface_hub
training/.venv/bin/hf download PaddlePaddle/en_PP-OCRv5_mobile_rec --local-dir models/en_PP-OCRv5_mobile_rec
training/.venv/bin/paddle2onnx --model_dir models/en_PP-OCRv5_mobile_rec --model_filename inference.json --params_filename inference.pdiparams --save_file models/onnx/en_PP-OCRv5_mobile_rec.onnx --opset_version 14
training/.venv/bin/python -c "import yaml; c=yaml.safe_load(open('models/en_PP-OCRv5_mobile_rec/inference.yml'))['PostProcess']['character_dict']; open('models/onnx/en_PP-OCRv5_mobile_rec_keys.txt','w').write('\n'.join(map(str,c))+'\n')"
```

### Curved labels (optional)

UVDoc, a small document-unwarping network (not a language model), straightens print on bottles, tubes and pouches. It is used automatically when `models/onnx/uvdoc.onnx` exists, and only where it reads better.

```bash
training/.venv/bin/hf download PaddlePaddle/UVDoc --local-dir models/UVDoc
training/.venv/bin/paddle2onnx --model_dir models/UVDoc --model_filename inference.json --params_filename inference.pdiparams --save_file models/onnx/uvdoc.onnx --opset_version 16
```

### Optional vision model

Download the Q4_K_M model and the Q8_0 multimodal projector from https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF, install a multimodal llama.cpp build (tested with b13361), run it in a separate terminal and choose **OCR + vision model**:

    llama-server -m Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf --mmproj mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf --alias Qwen2.5-VL-3B-Instruct --host 127.0.0.1 --port 3011 -c 8192 -np 1 -t 4 --image-max-tokens 768

Set `BLOCK_VLM_URL` to use a different local Qwen server. If it times out or returns invalid output, the layout rules take over.

---

## Using it

- **Upload** images or **Select folder**. Each folder becomes its own review batch; switch with **Review batch**. Leave the tab open until uploads finish; processing then continues on the server and resumes after a restart.
- **Review.** Clicking inside nested blocks selects the tightest one. Choose a block number to redraw, relabel or remove it, or draw a new one. Save before exporting.
- **Regroup** reprocesses eligible images from their stored pixels and retries failed ones. Edited and reviewed images are kept; previous annotations are backed up to `<id>.prior`.
- **Apply saved corrections** re-runs the learned examples over unreviewed images (saving already does this automatically).
- **Remove folder / Remove all images** clears a batch or the whole workspace.
- **Download:**
  - **Download folder (one JSON per image)**: a zip whose `annotations/` folder holds `Amazon_1.json`, `Amazon_2.json`, … each named after its picture.
  - **Download annotations JSON**: one combined file for the workspace or the selected batch.
  - **Download JSON for all workspaces**: everything on this server in one file.

---

## Export format

Each per-image file, and each entry of the combined file, maps the image name to its blocks:

```json
{
 "Amazon_1.jpg": [
  { "box": [20, 17, 277, 72], "text": "Sambucol" },
  { "box": [31, 402, 512, 690], "text": "Ingredients: ...", "poly": [[31, 410], [512, 402], [512, 690], [31, 690]] }
 ]
}
```

- `box` is `[left, top, right, bottom]` in the stored, flattened image's pixels (served by `/image/{id}`); right and bottom are exclusive.
- `poly` appears only when a block was drawn as a polygon.
- A composition panel is exported as the whole panel *and* its row sections, so those boxes overlap.
- Duplicate image names get a suffix: `Amazon_1 (2).json`.

---

## API

| Method | Path | Does |
|---|---|---|
| `POST` | `/session` | Open or create the browser's workspace |
| `POST` | `/upload` | Store and queue one image |
| `GET` | `/list` | Images and their states in this workspace |
| `GET` | `/item/{id}` · `/image/{id}` | One record · its processed picture |
| `POST` | `/read/{id}` | Read the text inside a box drawn by hand |
| `POST` | `/edit/{id}` | Crop, turn or clean up a stored picture; boxes move with it |
| `PUT` | `/blocks/{id}` | Save reviewed blocks and learn from them |
| `POST` | `/regroup` · `/apply-feedback` | Re-annotate eligible images · apply saved corrections |
| `DELETE` | `/images` | Remove one folder (`?batch=`) or the whole workspace |
| `GET` | `/export` | Combined JSON for the workspace |
| `GET` | `/export-zip` | Zip with one JSON per image (`?batch=` for one folder) |
| `POST` / `GET` | `/export-jobs`, `/export-jobs/{ticket}`, `/download/{ticket}` | Combined JSON built in the background for large batches |
| `GET` | `/export-all` | Every completed image in every workspace on this server |

Every request carries the workspace key in `X-Block-Workspace`. `/export-all` does not check it, so keep the server on `127.0.0.1` unless you add authentication.

---

## Settings

| Variable | Default | Effect |
|---|---|---|
| `BLOCK_DESKEW` | on | `0` keeps the original pixels (no flatten or unbend) |
| `BLOCK_OCR_THREADS` | 2 | ONNX Runtime threads for OCR |
| `BLOCK_LAYOUT_CONF` | 0.4 | Layout-model confidence threshold |
| `BLOCK_VLM_URL` | `http://127.0.0.1:3011/v1/chat/completions` | Local Qwen endpoint |
| `BLOCK_VLM_TIMEOUT` | 100 | Seconds before falling back to layout rules |
| `BLOCK_WAIT_FOR_LOCAL_MODEL` | off | Wait for the Qwen server before each job |

---

## Repository map

| Path | What lives there |
|---|---|
| `app.py` | FastAPI server: upload, queue, workspaces, review, feedback trigger, export |
| `semantic.py` | Preprocessing, OCR, face splitting, layout model, grouping, finishing |
| `layout.py` | Text-geometry grouping when no region or model covers the lines |
| `sections.py` | Heading vocabulary and section rules |
| `ingredients.py` | Ingredient and medicine section detection |
| `detector.py` | Label rules for block text |
| `feedback.py` | Correction examples and how they are applied |
| `evaluate.py` | Score grouping against hand-drawn Label Studio boxes |
| `index.html` | The whole review UI |
| `training/` | Separate stack to convert models and fine-tune PP-DocLayoutV3 |
| `docs/PIPELINE.md` | Stage-by-stage technical write-up |
| `docs/benchmark/` | Reproducible OCR comparison scripts and results |
| `test_*.py` | Unit tests |

---

## Measuring and testing

```sh
python -m unittest discover -p "test_*.py"
```

`evaluate.py` scores the pipeline's blocks against boxes drawn by hand and exported from Label Studio:

```sh
python evaluate.py export.json images/
```

Beyond recall it reports two failures a reader actually notices: **shattered** (a drawn box that came back in pieces) and **merged** (one returned block that swallowed two drawn boxes). Boxes drawn on the original photos are scored without flattening; pass `--deskew` only when they were drawn on flattened images.

---

## Known limits

- **Speed:** about 11 s per image on CPU, by design; batches run in the background.
- **Language:** tuned for English labels; other scripts read less well.
- **Very small or blurred print** can still be missed even after the 4× re-read.
- **Labels** come from keyword rules, so an unusual heading may land in *Other text*.
- **The benchmark is a proxy** (dictionary hits, not a typed ground truth); brand names and chemicals miss the word list for every engine alike.
- **`/export-all` has no authentication:** keep the server on localhost.
