#!/usr/bin/env python3
"""Step 6 — Export a fine-tuned checkpoint to ONNX + write the class sidecar.

Produces the exact artifact the backend TransformerDetector expects and updates
config/models.lock.json with the sha256 + relative path so the Docker model-fetch
stage can verify and pull it. Also writes class_names.json (label order from the
dataset config) next to the ONNX so prompt→class mapping matches training.

Two families:
   detector   --kind detector --arch rfdetr --ckpt <best.pt>
              → exports pred_boxes + logits (HF post_process is done in the
                backend decoder), input 1x3xHxW fixed.
   decoder    --kind decoder --ckpt <sam decoder model.pt>
              → reuses backend/scripts/export_models.py decoder export recipe on
                the fine-tuned weights (encoder is NOT re-exported).

Usage:
    python training/scripts/6_export_onnx.py --kind detector --arch rfdetr \
        --config training/configs/dataset.yaml \
        --ckpt training/datasets/<task>/exports/rfdetr/best.pt \
        --base roboflow/rf-detr-medium \
        --out config/models/rfdetr/rf_detr.onnx --update-manifest

Then publish the .onnx + class_names.json to the artifact store, and 3_baseline_eval
must confirm the new weight beats the stored baseline before shipping.
"""

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
import common  # noqa: E402


class _DetectorOnnxWrapper:
    """Export helper: returns (pred_boxes, logits) as plain tensors for ONNX.

    HF detection heads already emit normalized cxcywh pred_boxes and class
    logits; the backend's _decode_hf applies sigmoid + target-size scaling, so
    we expose the raw forward outputs (no post_process) to keep the graph simple.
    """

    def __init__(self, model):
        self.model = model

    def __call__(self, pixel_values):
        out = self.model(pixel_values=pixel_values)
        return out.pred_boxes, out.logits


def export_detector(args, classes):
    import torch
    from transformers import AutoModelForObjectDetection

    model = AutoModelForObjectDetection.from_pretrained(
        args.base, num_labels=len(classes), ignore_mismatched_sizes=True)
    state = torch.load(args.ckpt, map_location="cpu")
    state = state.get("model_state", state) if isinstance(state, dict) else state
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[6_export] loaded ckpt (missing={len(missing)} unexpected={len(unexpected)})")
    model.eval()

    wrapper = _DetectorOnnxWrapper(model)
    dummy = torch.randn(1, 3, args.imgsz, args.imgsz)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.onnx.export(
        wrapper, (dummy,), args.out,
        input_names=["pixel_values"], output_names=["pred_boxes", "logits"],
        dynamic_axes={"pixel_values": {0: "batch"},
                      "pred_boxes": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, do_constant_folding=True,
    )
    _write_sidecar(args.out, classes)
    return args.out


def _write_sidecar(onnx_path, classes):
    sidecar = os.path.join(os.path.dirname(os.path.abspath(onnx_path)), "class_names.json")
    with open(sidecar, "w", encoding="utf-8") as f:
        json.dump(classes, f, ensure_ascii=False, indent=2)
    print(f"[6_export] wrote {sidecar}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=["detector", "decoder"], required=True)
    ap.add_argument("--arch", choices=["rfdetr"], help="required for --kind detector")
    ap.add_argument("--base", help="HF base id used to rebuild the model graph")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=560)
    ap.add_argument("--allow-agpl", action="store_true")
    ap.add_argument("--update-manifest", action="store_true",
                    help="write sha256 + relative path into config/models.lock.json")
    args = ap.parse_args()

    common.refuse_agpl_tooling(args.allow_agpl)

    import yaml
    cfg = yaml.safe_load(open(args.config))
    classes = cfg["classes"]

    if args.kind == "detector":
        if not (args.arch and args.base):
            raise SystemExit("--kind detector requires --arch and --base")
        exported = export_detector(args, classes)
    else:
        exported = _export_decoder(args)

    if args.update_manifest:
        _update_manifest(args.out, classes)

    print(f"[6_export] NEXT: publish {exported} (+class_names.json) to the artifact store, "
          "re-run 3_baseline_eval against the baseline, then rebuild the image.")
    return 0


def _export_decoder(args):
    import subprocess
    export_models = os.path.join(_HERE, "..", "..", "backend", "scripts", "export_models.py")
    raise SystemExit(
        "decoder export reuses backend/scripts/export_models.py against the fine-tuned "
        "mobile_sam checkpoint.\nSet CHECKPOINT= your fine-tuned model.pt and run:\n"
        f"  python {export_models}\n"
        "(that script exports BOTH encoder+decoder; ship only the decoder.)"
    )


def _update_manifest(out_path, classes):
    manifest_path = os.path.join(_HERE, "..", "..", "config", "models.lock.json")
    manifest_path = os.path.abspath(manifest_path)
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    sha = common.sha256_file(out_path)
    target_file = os.path.basename(out_path)
    updated = False
    for entry in manifest.get("models", []):
        if entry.get("file") == target_file:
            entry["sha256"] = sha
            entry["class_names"] = classes
            updated = True
            print(f"[6_export] manifest '{entry['name']}' sha256 set to {sha[:12]}…")
    if not updated:
        print(f"[6_export] WARNING: no manifest entry for file '{target_file}' — add one manually")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    raise SystemExit(main())
