# Block Studio

Upload images or a folder. The server flattens each label it receives: text lines printed parallel on a flat face converge once the face is photographed at an angle, so their own slopes locate the vanishing point, and sending it back to infinity makes the lines level again. A square-on photograph is left untouched. The flattened image is what the server stores, shows and measures, so a block's box can sit tight against sloping print. Set BLOCK_DESKEW=0 to keep the original pixels instead. A single background worker runs PaddleOCR PP-OCRv4 text detection and the English PP-OCRv5 reader (PP-OCRv4 when it is not installed) through RapidOCR/ONNX, locates composition panels with the RapidLayout PP-DocLayoutV3 document model and with measured rows, and groups printed ingredient and medicine sections before sending remaining regions to Qwen2.5-VL-3B-Instruct. A composition panel is kept as one block and also split into its serving, measured-row and footnote sections, which are nested inside it. The ingredient checks keep headings with wrapped lists across blank spacing, and preserve distinct allergen, active ingredient, excipient, authorisation holder and licence sections. If Qwen times out or returns invalid output, OCR layout grouping supplies the remaining boxes. Qwen assigns adjacent lines to information blocks. The app grounds text groups in the original OCR coordinates and allows visual boxes for icons. Low-resolution print, curved packaging and multilingual text may require manual corrections.

## Local setup
Use Python 3.12. From the project directory, run:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 3000
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Open http://localhost:3000 and choose **OCR + layout rules (faster)** to use PaddleOCR directly. RapidLayout downloads its ONNX weights on the first image and caches them.

### English text reader (recommended)

The default text reader is trained mostly on Chinese. It glues English words together (`Keepoutofreach`), misreads letters and outputs Chinese punctuation. The English PP-OCRv5 reader fixes most of this. Converted once, it is used automatically when `models/onnx/en_PP-OCRv5_mobile_rec.onnx` exists:

```bash
python3.12 -m venv training/.venv
training/.venv/bin/python -m pip install paddlepaddle==3.3.1 paddle2onnx huggingface_hub
training/.venv/bin/hf download PaddlePaddle/en_PP-OCRv5_mobile_rec --local-dir models/en_PP-OCRv5_mobile_rec
training/.venv/bin/paddle2onnx --model_dir models/en_PP-OCRv5_mobile_rec --model_filename inference.json --params_filename inference.pdiparams --save_file models/onnx/en_PP-OCRv5_mobile_rec.onnx --opset_version 14
training/.venv/bin/python -c "import yaml; c=yaml.safe_load(open('models/en_PP-OCRv5_mobile_rec/inference.yml'))['PostProcess']['character_dict']; open('models/onnx/en_PP-OCRv5_mobile_rec_keys.txt','w').write('\n'.join(map(str,c))+'\n')"
```

### Curved labels (optional)

Print on a bottle, tube or pouch bends, and the reader loses it. UVDoc, a small document-unwarping network (not a language model), straightens it. Converted once, it is used automatically when `models/onnx/uvdoc.onnx` exists. Each upload is read as photographed, flattened and unbent, and the version the reader reads best is kept, so a flat label is left alone. On 20 hard labels it read 12% more characters and was never worse.

```bash
training/.venv/bin/hf download PaddlePaddle/UVDoc --local-dir models/UVDoc
training/.venv/bin/paddle2onnx --model_dir models/UVDoc --model_filename inference.json --params_filename inference.pdiparams --save_file models/onnx/uvdoc.onnx --opset_version 16
```

### Optional vision model

Download the Q4_K_M model and Q8_0 multimodal projector from https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF. Install a multimodal llama.cpp build (tested with b13361). Run the model server in a separate terminal and choose **OCR + vision model** in Block Studio.

    llama-server -m Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf --mmproj mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf --alias Qwen2.5-VL-3B-Instruct --host 127.0.0.1 --port 3011 -c 8192 -np 1 -t 4 --image-max-tokens 768

Open http://localhost:3000. Both OCR and model inference run locally. If using a different local Qwen server, set BLOCK_VLM_URL to its chat completions URL. The ZIP contains application source. Weights and runtime dependencies are installed separately.

## Processing and review
Keep the tab open until uploads finish. Queued images continue on the server and queued or in-progress jobs resume when the server restarts. The same browser workspace shows progress after a refresh. Regroup existing images reprocesses eligible images from their stored pixels and retries failed images. Edited and reviewed annotations are retained. Previous eligible annotations are backed up to the image's .prior file.

Clicking inside nested blocks selects the tightest one. Choose a block number to redraw or remove it, or draw a new one. Save edits before export. The download is a UTF-8 JSON object keyed by image filename. Duplicate filenames receive a numeric suffix. Each image maps to an array of blocks containing only `box` and `text`. A composition panel is exported both as the whole panel and as its row sections, so those boxes overlap and their text appears twice. Coordinates use `[left, top, right, bottom]` in the stored, flattened image's pixels, which `/image/{id}` serves. Right and bottom edges are exclusive. Redrawing a box does not regenerate OCR text. JPEG, PNG and WebP uploads can be up to 32 MB and 24 megapixels each.

## Large batches and saved corrections
Folder uploads are queued on disk and each selection creates a separate review batch. Use Review batch to switch folders. Download folder JSON exports only the completed images in the selected folder and names the file after that folder. Leave the tab open until the files finish uploading. Processing continues after upload, and the queue resumes after the server restarts. OCR + vision model uses Qwen for remaining ambiguous regions and takes longer on CPU. OCR + layout rules processes those regions locally with faster layout rules. Both modes use the ingredient and table checks and saved correction examples. Download completed annotations builds a JSON snapshot on the server while the rest of the queue runs.

Saving changed blocks records overlapping before and after groups in the current workspace and immediately starts a pass over the unreviewed images in that workspace, so a hand-corrected layout spreads without pressing Apply saved corrections. Subsequent images reuse a correction only when the original labels, OCR text and normalized positions closely match. Boundary changes, labels, merges and splits can transfer. Split or resized boxes use OCR from the destination image when new text must be assigned. Standalone additions and deletions require review on each image. The app does not retrain the model weights. Apply saved corrections to unreviewed images checks completed images in the same workspace and preserves reviewed images.

A heading and the text it introduces are one block. A heading printed on its
own line comes back from the layout model as a region of its own, so the
regions are folded together first: a line that names a known section or ends
in a colon joins the paragraph directly beneath it. A heading never absorbs
another heading, never absorbs a panel's title, and never reaches past the
block below it.

Each block carries how sure the models were: `confidence` is the layout
model's score for the region it came from, and `textScore` the mean
recognition score of its text. A block the rules built has no region behind
it and shows only the text score; a box you drew yourself shows neither,
because nothing scored it. The list badge and the outline follow the weaker
of the two, so the blocks worth checking stand out.

## Measuring the grouping

`evaluate.py` scores the blocks this pipeline returns against boxes drawn by
hand and exported from Label Studio.

```
python evaluate.py export.json images/
```

The annotations need no labels. Two numbers matter beyond recall, because a
plain overlap score hides both: *shattered* counts drawn boxes that came back
in pieces, and *merged* counts returned blocks that swallowed two drawn boxes.
Those are the failures a reader notices.

Boxes drawn on the photographs as taken are in the original pixels, so the
score runs without flattening. Pass `--deskew` only when the boxes were drawn
on flattened images.
