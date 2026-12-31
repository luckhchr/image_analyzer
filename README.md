# Image Analyzer

A web-based image analysis workbench for **colour- and appearance-based performance
testing**, built around the workflows used in IEC cooking-appliance testing
(IEC 60350-1, IEC 63350) — but useful anywhere a camera has to produce trustworthy,
repeatable colour numbers.

Upload a picture (or point the app at a fixed rig), calibrate the camera against a
reference chart, detect the objects, lay down the measurement segments the standard
asks for, classify each segment against a shade chart, and export a traceable report.
Every step records what was done, with which LUT, which rules and which model, so a
result can be re-checked months later.

Frontend: React 18 + TypeScript. Backend: FastAPI + OpenCV, ONNX inference only
(no PyTorch needed at runtime).

## What it does

| Stage | Capabilities |
|---|---|
| **Acquisition** | File upload (JPG/PNG/BMP/TIFF), streaming/camera sources scaffolded |
| **Colour calibration** | Camera/image correction with a 3D LUT built from a reference chart (CIEDE2000-driven, IDW-interpolated). Charts are **pluggable**: X-Rite ColorChecker Classic, **IEC 60350 brown (14)** and **IEC 63350 / 60350-1 green (43)** shade charts, or your own target defined in the UI |
| **Object detection** | Colour thresholding (HSV/HSL, sRGB, CIELAB, CIELCh, Gray), Canny, watershed, manual ROI drawing (box / circle / polygon), **and AI detection with RF-DETR** |
| **AI segmentation** | **MobileSAM** point/box prompts and grounded (text-prompted) masks for exact object contours |
| **Segment evaluation** | Square grid, radial 13-segment, circle spot, diametral lines — in mm or px, with shrink/area filters |
| **Classification** | Rule-based shade classification in CIELCh with priorities, tolerances and overlay colouring; rule sets are editable at runtime |
| **Results** | Detection table, per-segment L\*/a\*/b\*/C\*/h° statistics, corrected values, heatmaps, histograms (numeric and per-shade), centre-of-mass analysis |
| **Reports** | HTML inspection reports from a template builder, CSV export, and a **data-package ZIP** with images, overlays, LUT chart and verified measurement data |
| **Traceability** | Per-session pipeline record: image hash, LUT identity and age, rule set, model, operator, verification of client-supplied values server-side |

## Built for people who work with IEC test tools

* **The shade charts are the rule base.** Brown shades 4–17 and the green shade grid
  (columns a–g, rows 1–7, D65 di:8° reference values) ship as editable rule sets, so
  classification output speaks the same language as the printed charts on the bench.
* **The calibration target is the chart you actually use.** Calibrate against the brown
  or green IEC chart instead of a photography ColorChecker, and the LUT is anchored on
  the colours the test method cares about. ΔE₀₀ per patch is reported so you can see
  whether the print and the rig are within the IEC tolerances.
* **Illumination and chart conditions are documented** in
  [`documentation/IEC_63350_CLASSIFICATION.md`](documentation/IEC_63350_CLASSIFICATION.md),
  including the printed-chart requirements (ISO 12647-7 / PS5, ΔE₀₀ ≤ 2.5 under D50 M1,
  di:8° verification per CIE 15).
* **The IEC documents are not shipped here.** The free SC 59K supporting documents are
  the authoritative source: <https://iec.ch/sc59k/supportingdocuments>. The reference
  values in this repository are re-typed for software use and carry IEC attribution;
  the standards themselves remain IEC copyright.

## Modular by design

Each stage is an interchangeable plug-in point rather than a fixed pipeline. Swap the
detection method per preset, keep the same evaluation and reporting chain:

```
acquisition ──> colour calibration (pluggable reference chart -> 3D LUT)
                      │
       threshold | canny | watershed | manual ROI | RF-DETR | MobileSAM
                      │
        segmentation (grid / radial-13 / circle spot / diametral)
                      │
        classification (editable CIELCh rule sets, e.g. IEC shades)
                      │
        statistics ──> reports / CSV / data package / traceability session
```

* **Models are ONNX and optional.** If a weight file is missing the app still starts:
  the detector slot is advertised as unavailable and that method is refused with a clear
  error until you drop the file in. Add a model by registering its path in
  `backend/analysis/detection/model_factory.py`.
* **Preset = full recipe.** Detection method and parameters, segmentation geometry, LUT,
  rule set, overlay and histogram settings are saved together, so a test setup is
  reproducible with one click.
* **Own your data.** Everything is JSON on disk (`config/`) plus uploaded images in
  `data/` — no database, no cloud, no telemetry.
* **Retrain offline.** `training/` is a self-contained workspace for fine-tuning RF-DETR
  on your own labelled images and exporting ONNX (it deliberately refuses AGPL tooling,
  so produced weights stay Apache-2.0).

## Requirements

* Python **3.12+**
* Node.js **18+**
* A modern browser
* Docker (optional, for container deployment)

## Run it locally

```bash
# 1. Backend
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python backend/main.py            # API on http://localhost:8000, docs on /docs

# 2. Frontend (second terminal)
cd frontend
npm install
npm run dev                       # UI on http://localhost:3000, /api proxied to :8000
```

Open **http://localhost:3000**.

### First login

The user store is `config/users.json`, which is intentionally **not** in the repository.
On the first authenticated request the backend creates it with a default account:

| User | Password |
|---|---|
| `admin` | `admin123` |

**Change this before the app is reachable by anyone else.** Create additional accounts
with `POST /api/v1/auth/users` (admin session required) or replace the bcrypt hash in
`config/users.json`. Sessions are signed with `AUTH_SECRET_KEY` — set it, otherwise a
restart invalidates existing logins.

### AI models (optional but recommended)

Weights are never committed. Everything is Apache-2.0 / MIT permissive and SHA-256
pinned in [`config/models.lock.json`](config/models.lock.json).

```bash
# RF-DETR detector (object detection)
python backend/scripts/fetch_models.py --manifest config/models.lock.json --out config/models

# MobileSAM (segmentation): ONNX export instructions in
python backend/scripts/download_models.py
```

Expected layout:

```
config/models/
├── rfdetr/        rf_detr.onnx (+ class_names.json for fine-tuned label spaces)
└── mobilenanosam/ mobile_sam_image_encoder.onnx, mobile_sam_mask_decoder.onnx
```

`GET /api/v1/analyze/ai/models` shows which models are actually loaded.

## Run it in Docker

```bash
cp .env.example .env       # adjust ports, CORS origins, MODEL_ARTIFACT_BASE_URL
docker compose up --build
```

* UI: `http://localhost:${FRONTEND_PORT:-80}` (nginx serving the built SPA)
* API: `http://localhost:${BACKEND_PORT:-8000}`
* The backend image exports the MobileSAM ONNX pair at build time and fetches the
  RF-DETR weights declared in `config/models.lock.json`, verifying each SHA-256.
* Uploaded images and generated data live in the `image-data` volume.
* `docker-compose.prod.yml` pulls pre-built images from a registry instead of building.

## Project layout

```
backend/            FastAPI service: acquire, calibrate, analyze, classify, reports
  api/              one router per stage, all mounted under /api/v1
  analysis/         detection: threshold, canny, watershed, RF-DETR, SAM, post-processing
  calibration/      CIEDE2000, 3D LUT build/apply, reference-chart definitions
  reports/          HTML templates, statistics, measurement verification, ZIP packages
frontend/src/       React + TypeScript SPA (workspace, overlays, i18n en/de)
config/             presets, classification rules, report templates, LUTs, model manifest
documentation/      IEC colour-classification notes and attribution
training/           offline fine-tuning/export workspace
```

More detail lives in [`PROJECT_DESCRIPTION.md`](PROJECT_DESCRIPTION.md) and
[`QUICKSTART.md`](QUICKSTART.md).

## Configuration and data

| Path | Contents |
|---|---|
| `config/preset_manifest.json`, `config/presets/` | Detection categories and presets (thresholds, segmentation, overlay) |
| `config/classifications/` | Editable CIELCh rule sets, including the IEC brown/green shades |
| `backend/calibration/colorcheckers/` | Reference-chart definitions (ColorChecker Classic, IEC brown 14, IEC green 43) |
| `config/luts/` | Saved 3D LUTs with metadata (chart type, ΔE₀₀, mm/px scale) |
| `config/report_templates/` | Report templates |
| `config/users.json` | Local user store (git-ignored, auto-created) |
| `data/` | Uploaded images and generated reports (git-ignored) |

## Third-party components

Runtime code and models are permissive only: RF-DETR and MobileSAM (Apache-2.0),
onnxruntime (MIT), OpenCV (Apache-2.0), FastAPI/uvicorn/NumPy/Pillow/Jinja2, React and
the Lucide icon set. The previous AGPL YOLO detector was removed from code, weights and
UI. See [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md).

## License

Copyright (c) 2026 luckhchr.

Licensed under the EUPL, Version 1.2 (the "Licence"); you may not use this work except
in compliance with the Licence. Obtain a copy of the Licence at
<https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:52017R0868> or from
<https://eupl.eu/1.2/en/>; [`LICENSE`](LICENSE) carries that identical text.
Unless required by applicable law or agreed to in writing, software distributed under
the Licence is distributed on an "AS IS" basis, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied. See the Licence for the specific language governing
permissions and limitations under the Licence.

Copyright of the IEC standards and IEC supporting documents remains with the IEC; the
shade reference values shipped here are attributed in
[`documentation/IEC_63350_CLASSIFICATION.md`](documentation/IEC_63350_CLASSIFICATION.md).
