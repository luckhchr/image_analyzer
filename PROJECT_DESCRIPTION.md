# Image Analyzer — Architecture & Status

A modular, web-based image analysis application for color segmentation, object detection, calibration, and per-segment evaluation with overlay visualization. Built with a React/TypeScript frontend communicating with a FastAPI + OpenCV backend via a structured API layer.

## Codebase Overview

| Layer | Files | Key Metrics |
|---|---|---|
| **Frontend (TypeScript)** | 104 `.ts`/`.tsx` files in `src/` | `ImageWorkspace.tsx`: ~2,250 lines (single active workspace); Vitest suites in `src/__tests__/`; Zustand stores + hooks |
| **Backend (Python)** | 62 `.py` files | 11 route modules; ~75 endpoints under `/api/v1` (implemented + scaffolded); pytest suite in `tests/` |

---

## Frontend Architecture

### ImageWorkspace (active — what `App.tsx` renders)

A self-contained workspace component (`frontend/src/components/workspace/ImageWorkspace.tsx`,
~2,250 lines) that manages its own state via React hooks and direct API calls, covering the
whole image analysis pipeline. Shared UI state (theme, user settings) lives in small Zustand
stores; overlays, tables and dialogs are separate components under `components/`.

> Historically this component was called `MVPWorkspace` and a second, store-driven
> `MainWorkspace` pipeline layout was planned. Neither name survives in the code: the
> workspace is simply `ImageWorkspace`, and the modular pipeline components that never
> shipped have been dropped. Splitting the workspace into smaller modules remains a
> refactor candidate, not a parallel implementation.

---

## TypeScript Frontend — Sub-Processes & Modules

### Core Pipeline (ImageWorkspace)

The active workspace orchestrates these sub-processes:

#### Image Acquisition
- File upload via drag-and-drop or file picker (JPEG, PNG, BMP, TIFF, WebP)
- Zoomable/pannable preview panel with hidden canvas for pixel sampling
- Live color tooltip on hover showing RGB/HSL/LAB/CIELCh values
- Creates traceability sessions on upload

#### Object Detection — Threshold-Based
Detects objects using color thresholding across 5 color spaces:

| Color Space | Channels | Range | Notes |
|---|---|---|---|
| **HSL** (default) | H, S, L | H: 0–360°, S/L: 0–100% | Frontend uses web ranges; backend converts to OpenCV HSV internally |
| **sRGB** | R, G, B | 0–255 per channel | Direct pixel value thresholding |
| **CIELAB** | L*, a*, b* | L*: 0–100, a*/b*: -128 to +127 | Perceptually uniform color space |
| **CIELCh** | L, C, h | L: 0–100, C: 0+, h: 0–360° | Cylindrical LAB; supports hue wrapping for dual-range detection |
| **Gray** | — | 0–255 | Grayscale thresholding |

Detection parameters:
- Lower/upper threshold inputs per channel
- Min/max area filtering (px²)
- ROI shrink factor with inverse mode (keeps outer ring instead of center)
- Side exclusion via camera geometry parameters (object height, camera height, offsets)

#### Manual ROI Drawing (`ManualROIEditor.tsx`)
When auto-detection isn't sufficient:

| Tool | Usage |
|---|---|
| **Box** | Click and drag to create rectangular ROI |
| **Circle** | Click center, drag radius for circular ROI |
| **Polygon** | Click points, double-click or click near first point to close (3+ vertices). Green snap indicator at closing range. Ctrl+Z undoes last vertex during drawing |
| **Select** | Click shape to select, drag body to move, drag handles to resize (scales from center), right-click to delete |

Multi-select: shift-click toggles selection, shift-drag draws box selector, `A` selects all. Group move/delete. Keyboard shortcuts: Escape cancels, Delete removes, Ctrl+Z/Y undo/redo placed shapes.

#### Color Calibration — 3D LUT (`ColorCheckerPanel.tsx`)
6-step wizard modal for X-Rite ColorChecker calibration:

| Step | Action |
|---|---|
| **1. Upload** | Select colorchecker type (e.g., classic_24), upload reference image |
| **2. Align Grid** | Draggable SVG grid points overlaid on image; corners warp whole grid, edges stretch rows/columns, inner points move freely (`DraggableGrid.tsx`) |
| **3. Sample Patches** | Sends grid to backend for flood-fill patch sampling, pixel-per-mm measurement, and Delta E00 report |
| **4. Report** | Pre-calibration per-patch LAB comparison with outlier detection |
| **5. Build LUT** | Constructs 16³ correction LUT via Inverse Distance Weighting interpolation; shows post-correction improvement |
| **6. Save & Done** | Saves named LUT to disk; lists all saved LUTs for loading in future sessions |

LUT applied to segment LAB values for accurate color correction across subsequent evaluations.

#### Segment Evaluation
Divides each detected ROI into segments and computes per-segment statistics from canvas pixel sampling:

| Segmentation Type | Description |
|---|---|
| **Square Grid** | Uniform rectangular grid across bounding box (configurable size in px or mm) |
| **Radial 13-Segment** | 1 center + 4 middle ring + 8 outer ring wedges via equal-area radial partitioning of contour |
| **Circle Spot** | PCA-based major axis detection; circles placed along long axis with configurable diameter/spacing/border offset |
| **Diametral Lines** | N scan lines at angular intervals, each subdivided into M square segments |

Per-segment metrics: mean + standard deviation in sRGB, HSL, CIELAB, and CIELCh. Chroma (C*) and Hue angle (h°) derived from a*/b*. Pixel count / area within segment. LUT-corrected LAB values when calibration is active. ROI masking supports outer contour inclusion and inner contour exclusion.

#### Classification Overlay
Configurable rules assign color overlays to segments based on conditions evaluated by a safe Pratt-parser expression evaluator (`evalCondition.ts`):

| Variable | Description | Example |
|---|---|---|
| `L*`, `a*`, `b*` | CIELAB channels | `L* > 50 && L* < 60` |
| `lab_l`, `lab_a`, `lab_b` | Same (alt naming) | — |
| `ch_c`, `ch_h` | Chroma, Hue angle | `ch_c > 20` |
| `rgb_r`, `rgb_g`, `rgb_b` | sRGB channels | `rgb_r > 200 && rgb_g < 50` |
| **Shade** | Named shade from loaded config | SC09 Brown Shades (14 classes) |

Expression evaluator supports: comparison (`>= <= > < == !=`), logical (`&& \|\|` with short-circuit), arithmetic (`+ - * /`), and parentheses grouping. No `eval()` — uses a safe Pratt parser. Overlay controls: mode toggle (avg RGB / classification), opacity slider, label on/off, configurable label variable.

#### Center of Mass
Computes geometric center vs weighted center of mass for each object based on selected metric (L*, a*, b*, Chroma, etc.). Renders as connected dots with distance annotation in px or mm.

#### Results Tables (`results/`)

| Component | Purpose |
|---|---|
| **DetectionTable** | All objects: ID, area (px/sq mm if calibrated), centroid coordinates |
| **EvaluationSegmentTable** | Per-segment: all color space averages + std devs, LUT-corrected columns, classification shade name. Info tooltips via `ThTip` component |
| **ComAnalysisTable** | Center-of-mass: geometric center vs weighted centroid, distance in px/mm |

#### Presets System
Save/load detection configurations organized by category (colors, materials, industrial). Each preset stores color space, thresholds, area filters, shrink factor, inverse mode, exclusion params, and evaluation defaults. Editable via `SavePresetDialog` modal with full settings summary.

#### Export
- PNG export: renders image + contours + segment overlays + labels on a canvas at full natural resolution
- Evaluation table data available for manual copy/export

---

### Frontend Module Inventory

#### API Layer (`api/`) — Typed service modules

| Module | Functions | Endpoints |
|---|---|---|
| **client.ts** | Axios instance + error interceptor (error -> toast) | Base URL config, centralized error handling |
| **acquire.ts** | `uploadImage()` | `POST /api/v1/acquire/upload` |
| **analyze.ts** | `detectByThreshold()`, `detectByPreset()` | `POST /api/v1/analyze/detect/threshold`, `/preset` |
| **presets.ts** | `getCategories()`, `getPresets()`, `savePreset()`, `updatePreset()`, `deletePreset()` | Full preset CRUD across categories |
| **classify.ts** | `getClassificationConfigs()`, `getClassificationConfig()`, `updateClassificationConfig()` | Classification rule config management |
| **calibrate.ts** | `getLuts()`, `getLut()`, `applyLut()`, `sampleColorChecker()`, `buildLut()`, `saveLut()` | Full LUT lifecycle: sample, build, apply, persist |

#### Utility Modules (`utils/`)

| Module | Functions | Purpose |
|---|---|---|
| **color.ts** | `rgbToHsl`, `rgbToLab`, `labToChroma`, `labToHue`, `rgbToCielch`, `labToRgb` | Full color space conversion pipeline with sRGB companding |
| **geometry.ts** | `isPointInPolygon`, `polygonArea`, `polygonCentroid`, `shrinkPolygon`, `collectRayIntersections`, `excludeSidesFromContour` | Computational geometry: ray casting, signed area, radial shrinking, perspective-aware side exclusion |
| **segmentation.ts** | `generateRadial13Segments`, `generateCircleSpotSegments`, `generateDiametralSegments` | Three segmentation strategies with PCA-based axis detection and equal-area partitioning |
| **statistics.ts** | `calculateMean`, `calculateStdDev` | Population mean and standard deviation for per-segment color stats |
| **evaluation.ts** | `getMetricValue`, `getSegmentCentroid`, `computeCentersOfMass`, `calculateSegmentStats`, `calculatePolygonSegmentStats` | Canvas pixel sampling engine with ROI masking (outer/inner contours) |
| **segmentFill.ts** | `computeSegmentFillColor()` | Classification-aware fill color computation for segment overlays |
| **roi.ts** | `circleToPolygon`, `computeBbox`, `finalizeShape`, `getResizeHandles`, `hitTestHandlesCss`, `resizeContourByHandle` | Manual shape manipulation: bounding boxes, handle hit testing, contour scaling |

#### State Management (`stores/`) — Zustand

| Store | Purpose |
|---|---|
| **workspaceStore** | Central workspace state: image/upload metadata, categories & presets, detection results, evaluation settings and segment stats, overlays, traceability/session info |
| **userSettingsStore** | Persisted user preferences (language, defaults) |
| **themeStore** | Light/dark theme provider |

#### Custom Hooks (`hooks/`)

| Hook | Purpose |
|---|---|
| **useImageUpload** | Upload flow, metadata capture, session creation |
| **useZoomPan** | Preview zoom/pan with wheel and drag handling |
| **usePixelSegmentation** | Pixel-level segmentation/heatmap computation on the hidden canvas |
| **useLutImageConversion** | LUT-corrected image retrieval and caching |
| **useDetection** | Detection calls per method (threshold, canny, watershed, AI detector, SAM) + post-processing |
| **usePresets** | Category/preset loading, preset save payload (prefixing backend IDs with the category) |
| **useClassification** | Evaluates priority-sorted classification rules against segment stats (with optional LUT correction) |
| **useEvaluationEngine** | Segment evaluation orchestration, per-segment stats, centre-of-mass |

#### Components (`components/`) — By Category

| Directory | Files | Purpose |
|---|---|---|
| **workspace/** | `ImageWorkspace.tsx`, `ManualROIEditor.tsx`, `overlays/` | Active workspace, manual shape drawing, and the overlay layer set (detection contours, segment fills, pixel heatmap, colour tooltips, evaluation progress, heatmap legend, preview toolbar) |
| **detection/** | `ThresholdControls`, `PresetBrowser`, `EvaluationTab`, `SavePresetDialog`, `ClassRulesEditor`, `SAMPromptControls`, `IntermediateMasksViewer`, `RunLabelTile` | Threshold UI, preset grid/browsing, evaluation config panel, preset/rule dialogs, SAM point/box/text prompts, intermediate mask inspection |
| **results/** | `DetectionTable`, `EvaluationSegmentTable`, `ComAnalysisTable`, `PixelStatsTable`, `HistogramChart`, `SegmentHistogramChart`, `ResultsTabContent` | Results display: detection list, per-segment detail, centre-of-mass analysis, pixel statistics, numeric and categorical (Shade) histograms |
| **calibration/** | `ColorCheckerPanel`, `DraggableGrid`, `TargetEditor` | Calibration wizard, SVG draggable point grid with CTM coordinate transforms, custom reference-target editor |
| **common/** | `ErrorBoundary`, `Toast`, `ThTip`, `LoginPage`, `UserProfile` | Error boundary, auto-dismiss toast system (success: 5s, error: 6s, info: 3.5s), table header tooltips, cookie login page, user menu |
| **reports/** | `ReportGenerator`, `TemplateBuilder`, `PreviewPanel`, `GroupingConfig` | Report generation with traceability data, template builder, WYSIWYG preview, grouping configuration |

#### Type Definitions (`types/`)

| File | Key Types |
|---|---|
| **analysis.ts** | `DetectionResult`, `EvaluationConfig`, `SegmentStats`, `ObjectEvaluation`, `ClassificationRule`, `ColorAnalysisResult` — core data models for detection, segmentation (4 types), per-segment colour stats in all spaces |
| **report.ts** | Report templates, sections, groups and preview models (incl. categorical/Shade histogram handling) |

#### Test Suite (`__tests__/`)

Vitest suites covering colour conversion, geometry, statistics, the safe classification
expression evaluator, toasts, CSV export, histogram aggregation, report grouping and
preview, shrink handling, preset payloads (incl. LUT/detection-order regressions),
surface evaluation, and the data-package API.

Run them with `cd frontend && npm test`.

---

## Python Backend — Endpoints & Modules

### API Surface: 76 endpoints across 11 routers

All routes mounted under `/api/v1/`.

| Router | Endpoints | Status | Functionality |
|---|---|---|---|
| **auth** | 5 | implemented | Cookie login/logout, login page, session status, admin-only user creation (bcrypt) |
| **acquire** (`/acquire`) | 5 | 3 impl / 2 stub | Upload with format validation + UUID naming, image streaming by filename, source listing; webcam/network stream start-stop are placeholders |
| **calibrate** (`/calibrate`) | 15 | implemented | Reference-chart CRUD, draft alignment, single/multi-chart patch sampling, auto-align, pixels-per-mm, ΔE₀₀ report, 3D LUT build (IDW, 16³), LUT apply to segments, LUT CRUD |
| **analyze** (`/analyze`) | 20 | implemented | Threshold detection (RGB/HSL/LAB/LCH/Gray) + preset detection, Canny, watershed, **SAM segmentation** (`/detect/sam`), **RF-DETR detection** (`/detect/objects`), model listing/`/ai/models` + cache clear, shape/hull post-processing, LUT-apply-to-image, preset CRUD by category, evaluation persistence |
| **classify** (`/classify`) | 4 | implemented | Classification rule-set CRUD (conditions, colours, opacities, priorities) |
| **reports** (`/reports`) | 12 | implemented | Report template CRUD, report sessions, HTML generation with server-side measurement verification, **data-package ZIP**, download + preview |
| **traceability** (`/traceability`) | 6 | partial | Session create/get/list, calibration & analysis linking, session export |
| **adjust** (`/adjust`) | 2 | stub | Brightness/contrast/gamma processing |
| **visualize** (`/visualize`) | 2 | stub | Server-side overlay/table generation |
| **statistics** (`/statistics`) | 2 | stub | Server-side distribution/classification (currently done in the frontend) |
| **storage** (`/storage`) | 3 | stub | Project save/load/export |

### Backend Module Inventory

#### Detection Engine (`analysis/detection/`)

All detectors share `base_detector.py` and are resolved through the `AIModelFactory`
registry (`model_factory.py`), which registers models only when their ONNX files exist —
missing weights make that method unavailable rather than breaking startup.

| Module | Purpose |
|---|---|
| **threshold_detector.py** | Configurable colour space (RGB/HSV/LAB/GRAY/LCH), multi-range thresholding, morphological operations, contour analysis, area filtering, ROI shrink factor, inverse shrink mode, HSL→HSV conversion helpers, contour shrinking and centroid from moments |
| **canny_detector.py** | Canny edge detection with blur/aperture/morphology controls |
| **watershed_detector.py** | Marker-based watershed segmentation |
| **transformer_detector.py** | **RF-DETR** object detector (ONNX, Apache-2.0); label space from `class_names.json` sidecar or COCO-80 |
| **onnx_segmenter.py / nanosam_detector.py** | **MobileSAM** point/box and grounded (text-prompted) segmentation |
| **postprocessing.py** | Shape filtering (circularity/solidity/extent) and convex-hull cleanup |
| **coco_classes.py** | COCO-80 label fallback when a detector has no fine-tuned label space |

#### Calibration Engine (`calibration/colorchecker_calibrator.py`)
- **CIEDE2000** implementation with G factor, chroma/hue weighting, rotation correction
- **3D LUT builder**: Inverse Distance Weighting interpolation over LAB space (resolution³ grid nodes)
- **LUT applier**: Trilinear interpolation for correcting individual LAB values
- **Patch measurement**: Flood-fill area analysis from center pixel with 4-connectivity; bounding box and min-area rectangle with rotation awareness
- **Pixels-per-mm**: IQR-based outlier filtering of patch areas, mean/stdev conversion factor
- **Circular sampling**: sRGB -> XYZ D65 -> CIELAB pipeline for patch color measurement

#### LUT Manager (`calibration/lut_manager.py`)
Singleton with CRUD operations on `config/luts/*.json`. Timestamps as IDs. Full metadata: checker type, user name, delta E00 summary.

#### Config Management (`config/`)

| Module | Purpose |
|---|---|
| **ConfigManager** (singleton) | Loads presets from `config/presets/*.json` by category. Provides unified preset lookup with `<category>_<id>` keys. Color space info and default settings accessors. Hot-reload per category. |
| **PresetManager** (singleton) | Disk-level CRUD for threshold presets: save/update/delete entries in category JSON files. Preset data includes evaluation defaults, camera geometry params, side exclusion config. |
| **ClassificationManager** (singleton) | Manages classification rule configs in `config/classifications/*.json`. Each config has rules with conditions expression, hex color, opacity, priority ordering. |

#### Acquisition (`acquire/`)

| Module | Purpose |
|---|---|
| **BaseImageSource** (abstract) | Contract for image sources: initialize, capture, stream start/stop, close. Required properties: `source_id`, `source_name`, `source_type`, `is_available`, `capabilities` |
| **SourceManager** | Registers sources by ID, sets active source, delegates capture/close across all registered sources |
| **FileSource** (concrete) | File upload implementation: accepts .jpg/.jpeg/.png/.bmp/.tiff, max 4096x4096. UUID-named files in `data/uploads/`. Stores image as BGR numpy array. No streaming support. |

#### Report Engine (`reports/`) — implemented

| Module | Purpose |
|---|---|
| **template_manager.py** | Report template CRUD in `config/report_templates/` |
| **session_manager.py** | Report sessions (grouping of runs) with operator identity from the authenticated session |
| **measurement_verify.py** | Server-side re-validation of client-supplied measurement data (image hash/dimensions, LUT identity and age, classification recomputation) so reports cannot be forged from the browser |
| **image_render.py** | Deterministic overlay/thumbnail/heatmap rendering for report images |
| **generators/pdf_generator.py** + `templates/html/default.html.j2` | HTML (print-to-PDF) report output with escaped client data |
| **statistics.py / csv_export.py** | Aggregation for report sections and CSV output |

#### Scaffolded modules (routes exist, implementation pending)

| Module | Purpose |
|---|---|
| **adjustment/** | Image enhancement: brightness, contrast, gamma adjustments with presets |
| **statistics/** | Server-side statistical evaluation of analysis results |
| **storage/** | Project persistence: save/load/export full project state |
| **visualize/** | Overlay rendering and table data serialization for backend-generated visuals |

---

## Technology Stack

| Layer | Tech | Details |
|---|---|---|
| **Frontend** | React 18 + TypeScript | Vite build, Zustand stores, HTML5 Canvas pixel sampling, SVG overlays, i18next (en/de), Vitest |
| **Backend** | Python 3.12+ | FastAPI 0.139, OpenCV 5.x, NumPy 2.x, Pillow 12.x, Pydantic v2 |
| **Deployment** | Docker + Nginx | Separate frontend/backend containers |

---

## Project Structure

```
image_analyzer/
├── frontend/src/                    # React + TypeScript SPA
│   ├── api/                         # Typed API modules: client, acquire, analyze, presets,
│   │                                #   classify, calibrate, auth, reports (+ index re-exports)
│   ├── classification/
│   │   └── evalCondition.ts         # Safe Pratt-parser expression evaluator (no eval)
│   ├── components/
│   │   ├── workspace/               # ImageWorkspace (active), ManualROIEditor, overlays/
│   │   ├── detection/               # ThresholdControls, PresetBrowser, EvaluationTab,
│   │   │                            #   SavePresetDialog, ClassRulesEditor, SAMPromptControls,
│   │   │                            #   IntermediateMasksViewer, RunLabelTile
│   │   ├── results/                 # DetectionTable, EvaluationSegmentTable, ComAnalysisTable,
│   │   │                            #   PixelStatsTable, HistogramChart, SegmentHistogramChart,
│   │   │                            #   ResultsTabContent
│   │   ├── calibration/             # ColorCheckerPanel, DraggableGrid, TargetEditor
│   │   ├── common/                  # ErrorBoundary, Toast, ThTip, LoginPage, UserProfile
│   │   └── reports/                 # ReportGenerator, TemplateBuilder, PreviewPanel, GroupingConfig
│   ├── hooks/                       # useImageUpload, useZoomPan, usePixelSegmentation,
│   │                                #   useLutImageConversion, useDetection, usePresets,
│   │                                #   useClassification, useEvaluationEngine
│   ├── stores/                      # workspaceStore (pipeline state), userSettingsStore, themeStore
│   ├── types/                       # analysis.ts (detection/segmentation/segment stats), report.ts
│   ├── utils/                       # color, geometry, segmentation, statistics, evaluation,
│   │                                #   surfaceEvaluation, pixelSegmentation, segmentFill, roi,
│   │                                #   histogram, colormap, csvExport, reportPreview,
│   │                                #   reportGrouping, shrink, canvasOverlay, crackDetection,
│   │                                #   markTruncated, presetPayload
│   ├── locales/{en,de}/             # i18n resources
│   └── __tests__/                   # Vitest suites
├── backend/                         # FastAPI server
│   ├── main.py                      # App bootstrap, CORS, auth middleware, lifespan, routes
│   ├── auth.py                      # Cookie sessions, bcrypt user store, roles
│   ├── api/                         # 11 routers, mounted under /api/v1/ by routes.py
│   │   ├── acquire_routes.py        # Upload, image streaming, sources (+ stream stubs)
│   │   ├── calibration_routes.py    # Chart CRUD, sampling, auto-align, LUT build/apply/CRUD
│   │   ├── analysis_routes.py       # Threshold/Canny/watershed/SAM/RF-DETR detection,
│   │   │                            #   post-processing, presets, evaluation persistence
│   │   ├── classification_routes.py # Rule-set CRUD
│   │   ├── report_routes.py         # Templates, sessions, HTML generation, data-package ZIP
│   │   ├── auth_routes.py           # Login page/endpoint, logout, status, user creation
│   │   ├── traceability_routes.py   # Session tracking and export (partial)
│   │   └── adjustment|statistics|storage|visualization_routes.py   # Scaffolded endpoints
│   ├── acquire/                     # BaseImageSource ABC, SourceManager, FileSource
│   ├── analysis/detection/          # model_factory registry + threshold, canny, watershed,
│   │                                #   transformer (RF-DETR), SAM (onnx_segmenter/nanosam),
│   │                                #   postprocessing, base_detector, coco_classes
│   ├── calibration/                 # CIEDE2000, 3D LUT build/apply, patch sampling, auto-align,
│   │   │                            #   lut_manager, colorcheckers/ (classic_24, iec60350_*)
│   ├── config/                      # ConfigManager, preset_manager, classification_manager, presets/
│   ├── reports/                     # Template/session managers, PDF+HTML generators, image_render,
│   │   │                            #   statistics, csv_export, measurement_verify (server-side
│   │   │                            #   re-validation of client-supplied measurement data)
│   ├── common/security.py           # Filename/path validation, allowed extensions
│   └── scripts/                     # download_models.py, export_models.py, fetch_models.py
├── config/                          # Shared configuration (JSON on disk)
│   ├── preset_manifest.json         # Category registry for multi-file preset loading
│   ├── presets/                     # Category preset files (colors, industrial)
│   ├── classifications/             # Classification rule sets (default, IEC brown/green shades)
│   ├── threshold_presets.json       # Legacy default presets + color space info
│   ├── report_templates/            # Report templates (default.json ships; tpl_* are local)
│   ├── models.lock.json             # SHA-256-pinned detector weights manifest
│   ├── models/                      # ONNX weights (git-ignored, fetched/exported)
│   ├── luts/                        # Saved 3D LUT profiles (git-ignored)
│   └── users.json                   # Local user store (git-ignored, auto-created)
├── documentation/                   # IEC colour-classification notes and attribution
├── training/                        # Offline fine-tuning/export workspace (no AGPL tooling)
├── scripts/                         # Development/simulation helpers (camera geometry, checks)
├── tests/                           # Backend pytest suite
├── data/                            # Uploads + generated reports (git-ignored)
├── Dockerfile.backend               # Model export + model fetch + uvicorn runtime stages
├── Dockerfile.frontend              # Vite build + nginx serving dist/
├── docker-compose.yml               # Local compose (build)
├── docker-compose.prod.yml          # Production compose (pre-built images)
├── nginx.conf                       # SPA + API reverse proxy
└── LICENSE                          # EUPL-1.2
```

## What's NOT Built Yet (Planned Future Phases)

- [ ] USB camera / MJPEG stream acquisition (WebRTC/MediaDevices API) — backend stubs exist
- [ ] Geometric calibration (lens distortion correction)
- [ ] Image adjustment pipeline (brightness/contrast/gamma) — backend `adjust` routes stubbed
- [ ] Server-side statistics endpoints — distributions/classification currently computed in the frontend
- [ ] Data persistence layer (SQLite for projects/results/history) — route structure exists
- [ ] Project save/load with full state restoration — storage routes stubbed
- [ ] Batch processing (multiple images at once)
- [ ] Backend overlay/table generation — `visualization_routes.py` stubbed
- [ ] Splitting `ImageWorkspace.tsx` into smaller modules (functional, not architectural, refactor)

Implemented since the earlier draft of this document: Canny/watershed edge detection,
AI detection (RF-DETR) and segmentation (MobileSAM), report generation with templates,
PDF/HTML output, CSV export and the data-package ZIP.

## Deployment

```bash
# Build containers locally
docker compose up --build
```

---

*This document reflects the actual codebase state. The single active frontend is
`ImageWorkspace`; test commands for both layers are listed in `QUICKSTART.md` and below.*

## Running the tests

```bash
# Backend
source venv/bin/activate
python -m pytest tests/ -v

# Frontend
cd frontend && npm test
```
