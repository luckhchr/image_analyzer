# Third-Party Licenses

Tracking of external assets, libraries, and models used by image_analyzer.
The project itself is released under the **EUPL-1.2** (see `LICENSE`).
Last updated: 2026-12-31.

> **Maintenance:** when adding a dependency, model, or third-party asset, add it to the
> correct section below. Licenses for the Python packages were read from the installed
> `*.dist-info/METADATA` in `venv/`; npm licenses from `node_modules/*/package.json`.
> Detector weights are not committed — they are pulled at Docker build time from the
> source pinned (and SHA-256 verified) in `config/models.lock.json`.

---

## 1. AI / ML Models

| Model | Origin | License | Files |
|---|---|---|---|
| RF-DETR medium (detector) | Roboflow (`roboflow/rf-detr`), pre-exported by `onnx-community/rfdetr_medium-ONNX` | Apache-2.0 | `config/models/rfdetr/rf_detr.onnx` (fetched at build; see manifest) |
| MobileSAM image encoder | Chaoning Zhang (`ChaoningZhang/MobileSAM`) | Apache-2.0 | `config/models/mobilenanosam/mobile_sam_image_encoder.onnx` |
| MobileSAM mask decoder | Chaoning Zhang (`ChaoningZhang/MobileSAM`) | Apache-2.0 | `config/models/mobilenanosam/mobile_sam_mask_decoder.onnx`, `config/models/nanosam/mobile_sam_mask_decoder.onnx` |
| ResNet-18 image encoder | FAIR / MobileSAM | Apache-2.0 | `config/models/nanosam/resnet18_image_encoder.onnx` (+ `.onnx.data`) |

> **License status:** the AGPL YOLO detector was removed entirely — code, weights
> (`config/models/yolo/`), and UI. Every model the app can load is permissive: RF-DETR
> (Apache-2.0), MobileSAM (Apache-2.0), onnxruntime (MIT), OpenCV (Apache-2.0). No AGPL
> weights or packages are installed in the Docker build or used at runtime. The offline
> `training/` workspace enforces the same via `training/common.py::refuse_agpl_tooling`.
> Detector/SAM weights are never committed to git (see `.gitignore`: `*.onnx`, `*.pt`,
> `*.data`).

## 2. Frontend (npm) — `frontend/`

| Package | Version | License | Purpose |
|---|---|---|---|
| react | 18.3.1 | MIT | UI framework |
| react-dom | 18.3.1 | MIT | DOM renderer |
| axios | 1.17.0 | MIT | HTTP client |
| i18next | 26.3.3 | MIT | i18n core |
| i18next-browser-languagedetector | 8.2.1 | MIT | language detection |
| react-i18next | 17.0.8 | MIT | React binding |
| zustand | 5.0.14 | MIT | state management |
| **lucide-react** | 1.48.0 | **ISC** | **UI icon set (Lucide, lucide.dev)** |

Build-time only (devDependencies, not shipped): vite 5.4.21 (MIT), typescript 5.9.3
(Apache-2.0), vitest 4.1.8 (MIT), jsdom 29.1.1 (MIT), @vitejs/plugin-react 4.7.0 (MIT),
@vitest/coverage-v8 4.1.8 (MIT), @testing-library/react 16.3.2 (MIT), plus their
transitive dependencies (MIT/Apache-2.0).

### Icon set note

All UI icons are from **Lucide** (https://lucide.dev), ISC license — free for commercial
use, no attribution required. Rendered monochrome via `currentColor`
(see `.ui-icon` in `frontend/src/App.css`).

## 3. Python runtime — `requirements.txt`

| Package | Version | License | Purpose |
|---|---|---|---|
| fastapi | 0.139.0 | MIT | API framework |
| uvicorn[standard] | 0.50.2 | BSD-3-Clause | ASGI server |
| python-multipart | 0.0.32 | BSD-3-Clause | form parsing |
| bcrypt | 5.0.0 | Apache-2.0 | password hashing |
| opencv-python-headless | 5.0.0.93 | Apache-2.0 | image processing |
| Pillow | 12.3.0 | Pillow License (BSD-based) | image I/O |
| numpy | 2.5.1 | BSD-3-Clause | arrays |
| onnxruntime | 1.20.0 | MIT | ONNX inference |
| pydantic | 2.13.4 | MIT | validation |
| pyyaml | 6.0.3 | MIT | config parsing |
| aiofiles | 25.1.0 | Apache-2.0 | async file I/O |
| jinja2 | 3.1.6 | BSD-3-Clause | HTML report templates |
| pytest | 9.1.1 | MIT | tests |
| pytest-asyncio | 1.4.0 | MIT | async tests |
| httpx | 0.28.1 | BSD-3-Clause | test client |

Build/export tooling used outside the runtime image (Docker `model-export` stage, the
offline `training/` workspace, and local development `venv/`s — none of it is committed
or shipped):

| Package | License | Used by |
|---|---|---|
| torch / torchvision | BSD-3-Clause | Docker `model-export` build stage + `training/` exports |
| mobile_sam | Apache-2.0 | MobileSAM ONNX export |
| timm | Apache-2.0 | mobile_sam dependency |
| onnx | MIT | model export/tooling |
| transformers / tokenizers / huggingface_hub | Apache-2.0 | mobile_sam deps + `training/` detector fine-tuning (RF-DETR) |

Development-only tooling (`requirements-dev.txt`, never installed in an image):

| Package | License | Used by |
|---|---|---|
| ruff | MIT | Python lint gate (`pyproject.toml` + `.pre-commit-config.yaml`) |
| pre-commit | MIT | commit-time hook runner |

> **Local environments:** if an older working `venv/` still contains `ultralytics` /
> `ultralytics-thop` (**AGPL-3.0**), uninstall them. They belong to the removed YOLO
> detector, are imported nowhere, and are not part of this repository, the Docker build,
> or the runtime.

Remaining transitive dependencies are MIT, BSD, Apache-2.0, or MPL-2.0 (check your own
`venv/lib/python3.12/site-packages/*.dist-info/METADATA`).

## 3b. Offline training workspace — `training/`

Not shipped in any image; listed for completeness. `training/requirements-training.txt`
is torch (BSD-3) + torchvision (BSD-3) + transformers (Apache-2.0) + accelerate (Apache-2.0)
+ timm (Apache-2.0) + opencv-python-headless (Apache-2.0) + onnx (MIT) + onnxruntime (MIT).
The RF-DETR checkpoint used as the fine-tune base is Apache-2.0.
**ultralytics is intentionally excluded** and the scripts abort if it is importable
(`training/common.py::refuse_agpl_tooling`).

## 4. Third-party content

| Asset | Location | License / status |
|---|---|---|
| IEC brown/green shade reference values | `config/classifications/IEC60350_*.json`, `backend/calibration/colorcheckers/iec60350_*.json` | Values re-typed for software use from **IEC SC 59K supporting documents** (IEC 60350-1 / IEC 63350 shade charts). **Copyright of the standards and supporting documents remains with the IEC**; no IEC document is redistributed here. Free source documents: https://iec.ch/sc59k/supportingdocuments — attribution and verification guidance in `documentation/IEC_63350_CLASSIFICATION.md`. |
| Standards/links only | `documentation/IEC_63350_CLASSIFICATION.md` | Project-written notes with attribution and links to the official IEC pages. No IEC text or tables reproduced. |
| X-Rite ColorChecker Classic reference values | `backend/calibration/colorcheckers/classic_24.json` | Published CIELAB values of the standard 24-patch chart, used for calibration. "ColorChecker" is an X-Rite trade name — referenced nominally only. |

Sample/test images, sample reports and measured LUT profiles from the development
process are **not** part of this repository (`examples/`, `config/luts/*.json`,
session report templates and `config/users.json` were removed/ignored before release).

---

## Commercial-use summary

- **Our code:** EUPL-1.2 (copyleft with a recognised compatibility list; see `LICENSE`).
- **Unencumbered (permissive):** all frontend libs, all Python runtime libs, SAM models
  (Apache-2.0), the RF-DETR detector (Apache-2.0), Lucide icons (ISC). The Docker
  runtime image contains only permissive inference code + weights.
- **Copyleft / restricted:** none in the codebase. The AGPL YOLO detector (code,
  weights, UI) was removed entirely in 2026-11; keep it that way.
- **Attribution obligation:** the IEC-derived shade values keep IEC copyright on the
  underlying standards — do not present them as our own, and do not add IEC document
  excerpts to this repository. Verify values against the edition your test procedure
  requires.
- **Fine-tuning hygiene:** keep `training/` free of AGPL tooling so produced weights
  inherit only the Apache-2.0 base-model license.
