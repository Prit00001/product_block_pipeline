# Training the layout model

The app reads a frozen ONNX graph, which cannot be trained. This folder holds
the separate stack that produces a new one.

Keep it separate. `requirements-train.txt` is about a gigabyte and the app
deploys from the repository's own `requirements.txt`; putting these there
breaks the deploy.

```bash
python3 -m venv training/.venv
training/.venv/bin/pip install -r training/requirements-train.txt
```

## Preparing the data

The annotations are boxes without labels, so every box trains one class,
`block`. That is the part the hand-written rules get wrong; which label a
block carries is still decided afterwards from its text by `layout.py`.

```bash
python training/prepare.py export.json images/ --out training/dataset
```

Writes COCO: `dataset/images/`, `dataset/annotations/instances_{train,val}.json`,
holding 15% back for validation.

## What a run costs

`PP-DocLayoutV3.yaml` ships with `epochs_iters: 100` and `device: gpu:0,1,2,3`:
it expects four GPUs. This machine has none, and PaddlePaddle on macOS is
CPU-only.

Measured here: 1.5s for one forward pass, so roughly 4.5s per image for a
training step.

| Images | Epochs | On this Mac |
|--------|--------|-------------|
| 850 | 10 | ~11 hours |
| 850 | 50 | ~53 hours |
| 850 | 100 (the default) | ~4.4 days |

A first run of ten epochs fits in a night. Anything beyond that wants a GPU.

## Afterwards

Export the trained weights back to ONNX (`paddlex --paddle2onnx`) and point
`semantic.layout_model` at the result. Score it with `evaluate.py` against the
baseline before trusting it.
