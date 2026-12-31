# Image Analyzer - Quick Start Guide

## Setup Instructions

### Prerequisites
- Python 3.12+
- Node.js 18+

### Backend Setup

```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the backend server
python backend/main.py
```

The API will be available at `http://localhost:8000`

API Documentation: `http://localhost:8000/docs`

### Frontend Setup

```bash
cd frontend

# Install dependencies
npm install

# Start development server
npm run dev
```

The UI will be available at `http://localhost:3000`

### First Login

`config/users.json` is not in the repository. On the first authenticated request the
backend creates it with the default account `admin` / `admin123`. Change it before the
app is reachable by others (create users via `POST /api/v1/auth/users`, set
`AUTH_SECRET_KEY` so sessions survive restarts).

### AI Models (optional)

Weights are not committed. Fetch the RF-DETR detector and export the MobileSAM pair:

```bash
python backend/scripts/fetch_models.py --manifest config/models.lock.json --out config/models
python backend/scripts/download_models.py   # shows the MobileSAM ONNX export steps
```

`docker compose up --build` does both automatically inside the build.

## Features

1. **File Upload** - Upload images (JPG, PNG, BMP, TIFF)
2. **Threshold Detection** - Detect objects using color thresholding
   - 5 color spaces: HSL, sRGB, CIELAB, CIELCh, Gray
   - Presets organized by category (colors, industrial)
   - Custom threshold controls with area filtering
3. **AI Detection & Segmentation** - RF-DETR object detection and MobileSAM
   point/box/text-prompted contours (ONNX, Apache-2.0 weights, optional)
4. **Manual ROI Drawing** - Box, circle, polygon tools with multi-select
5. **Color Calibration** - 3D LUT correction (CIEDE2000) from a pluggable reference
   chart: X-Rite ColorChecker Classic, IEC 60350 brown shades, IEC 60350/63350 green
   shades, or a custom target defined in the UI
6. **Segment Evaluation** - Square grid, radial 13-segment, circle spot, diametral lines
7. **Classification Overlay** - Configurable rules with safe expression evaluator
8. **Traceability** - Full processing pipeline tracking per image
9. **Visual Results** - Detections overlaid on image with export
10. **Data Tables** - Detection stats, per-segment color analysis, center-of-mass
11. **Reports** - HTML inspection reports from templates, CSV export, data-package ZIP

## API Endpoints

### Upload Image
```bash
POST /api/v1/acquire/upload
Content-Type: multipart/form-data

# Returns:
{
  "success": true,
  "filename": "...",
  "width": 1920,
  "height": 1080,
  "format": "JPG"
}
```

### Threshold Detection (Custom)
```bash
POST /api/v1/analyze/detect/threshold
Content-Type: application/json

{
  "image_path": "/path/to/image.jpg",
  "color_space": "hsv",
  "lower_threshold": [0, 100, 100],
  "upper_threshold": [15, 255, 255],
  "min_area": 100
}

# Returns:
{
  "success": true,
  "detections_count": 3,
  "detections": [
    {
      "object_id": "obj_0",
      "bounding_box": {"x": 100, "y": 200, "width": 50, "height": 60},
      "area": 3000,
      "confidence": 0.85
    }
  ]
}
```

### Threshold Detection (Preset)
```bash
POST /api/v1/analyze/detect/threshold/preset
Content-Type: application/json

{
  "image_path": "/path/to/image.jpg",
  "preset": "red"  // or "blue", "green"
}
```

## Testing with your own images

1. Start the backend server
2. Open `http://localhost:3000` in your browser and log in (first start: `admin` / `admin123`)
3. Upload an image with colored objects
4. Pick a preset or adjust custom thresholds, or use the AI detector/segmenter if the
   ONNX weights are in place
5. View detection results overlaid on the image

## Running Tests

```bash
# Backend
source venv/bin/activate
pip install -r requirements-dev.txt   # pytest + ruff + pre-commit
python -m pytest tests/ -v

# Frontend
cd frontend && npm test

# Frontend type check (no separate lint step: tsc is the static gate)
cd frontend && npx tsc --noEmit
```

## Commit-time checks

`requirements-dev.txt` installs the hooks declared in `.pre-commit-config.yaml`
(private-key / large-file / merge-conflict guards, JSON + YAML validity, whitespace
hygiene, and `ruff check` with the rule set in `pyproject.toml`). Enable them per clone:

```bash
source venv/bin/activate
pip install -r requirements-dev.txt
pre-commit install          # run once per clone
pre-commit run --all-files  # verify the whole tree on demand
```
