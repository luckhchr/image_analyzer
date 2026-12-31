# Retraining workspace (offline)

Refines **detection** (RF-DETR, Apache-2.0) and **segmentation**
(MobileSAM decoder, Apache-2.0) without touching the hosted frontend/backend.
Nothing here is installed in the runtime image — the only thing that leaves this
folder is an ONNX weight + a `class_names.json` sidecar that get published to the
artifact store and pulled into the Docker `model-fetch` stage (see
`config/models.lock.json`).

> **AGPL guard:** the scripts hard-fail if `ultralytics` is importable, because
> fine-tuning with AGPL tooling can taint weights you intend to ship under
> Apache-2.0. Use a clean venv from `requirements-training.txt`.

## Setup (NVIDIA box)

```bash
python -m venv training/venv
training/venv/bin/pip install -r training/requirements-training.txt
# optional, only for step 5 (SAM decoder):
#   git clone https://github.com/ChaoningZhang/MobileSAM && training/venv/bin/pip install -e MobileSAM
cp training/configs/dataset.example.yaml training/configs/dataset.yaml  # edit classes
```

## Cycle

| # | Script | What it does |
|---|--------|--------------|
| 1 | `1_export_refinements.py` | Uploads + `*.annotation.json` refined-mask sidecars → COCO `annotations.json` |
| 2 | `2_prelabel_sam.py` | Existing bboxes → MobileSAM pre-label polygons (correct, don't redraw) in CVAT/Label Studio |
| 3 | `3_baseline_eval.py` | mAP of the current RF-DETR weight on the golden val split (the stored baseline to beat) |
| 4 | `5_finetune_rfdetr.py` | Fine-tune RF-DETR on custom classes (GPU) |
| 5 | `5_refine_decoder.py` | Fine-tune MobileSAM **decoder only** for tighter masks (encoder frozen) |
| 6 | `6_export_onnx.py` | ONNX + `class_names.json`, updates `config/models.lock.json` sha256 |
| 7 | `7_validate.py` | Loads the ONNX through the **real** backend class, checks decode contract |

Example run:

```bash
V=training/venv/bin/python
$V training/scripts/1_export_refinements.py --config training/configs/dataset.yaml --uploads data/uploads
$V training/scripts/2_prelabel_sam.py --config training/configs/dataset.yaml \
     --encoder config/models/mobilenanosam/mobile_sam_image_encoder.onnx \
     --decoder config/models/mobilenanosam/mobile_sam_mask_decoder.onnx
# ...correct pre-labels in CVAT/Label Studio, re-export COCO over annotations.json...
$V training/scripts/3_baseline_eval.py --config training/configs/dataset.yaml \
     --rfdetr config/models/rfdetr/rf_detr.onnx   # store the baseline
$V training/scripts/5_finetune_rfdetr.py --config training/configs/dataset.yaml --epochs 60
$V training/scripts/6_export_onnx.py --kind detector --arch rfdetr \
     --base roboflow/rf-detr-medium \
     --ckpt training/datasets/<task>/exports/rfdetr/best.pt \
     --out config/models/rfdetr/rf_detr.onnx --update-manifest
$V training/scripts/7_validate.py --onnx config/models/rfdetr/rf_detr.onnx --config training/configs/dataset.yaml
$V training/scripts/3_baseline_eval.py --config training/configs/dataset.yaml \
     --rfdetr config/models/rfdetr/rf_detr.onnx   # must beat the stored baseline
```

## Shipping a weight

1. Publish `rf_detr.onnx` + `class_names.json` to the artifact store.
2. In `config/models.lock.json` set the entry's `url` (or `path` under
   `MODEL_ARTIFACT_BASE_URL`) — `sha256`/`class_names` are already set by step 6.
3. Rebuild: the `model-fetch` stage verifies the sha256 and bakes the weights.
4. No app-code change: the backend detector registry points at
   `config/models/rfdetr/rf_detr.onnx`.

## Data location & versioning

- Images and ONNX weights stay out of git (`training/datasets/`, `training/exports/`
  are ignored, plus the repo-wide `*.onnx`/`*.pt` rules).
- Version the COCO `annotations.json` + `dataset.yaml` (git or DVC); that, not the
  images, is the reproducible artifact.

## Open-vocabulary note

RF-DETR here is fine-tuned on a **fixed** custom class list — text prompts map to
those class names. True open-set text grounding (any noun) needs the RF-DETR
text/image variant and is a follow-on; the backend `_classes_for_prompt`
routes the prompt through the detector's own class list either way.
