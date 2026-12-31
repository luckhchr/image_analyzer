"""
Tests for automatic color chart detection and alignment.

Synthesizes chart photos (dark card / white swatch cards, square or
circular patches, digits, rotation, perspective, noise, JPEG artifacts)
and verifies that auto_align_images recovers the patch centers,
orientation, and multi-chart grouping.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

backend_dir = Path(__file__).parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import cv2  # noqa: E402

from calibration.colorchecker_calibrator import ColorCheckerLoader  # noqa: E402
from calibration.auto_align import (  # noqa: E402
    _color_guided_align,
    _downscale,
    _filter_outlier_blobs,
    _fit_lattice,
    _image_lab,
    _load_image,
    _load_target,
    _orientation_transforms,
    auto_align_images,
)


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────


def lab_to_rgb(lab):
    L, a, b = lab
    fy = (L + 16) / 116
    fx = a / 500 + fy
    fz = fy - b / 200

    def finv(t):
        return t ** 3 if t ** 3 > 0.008856 else (t - 16 / 116) / 7.787

    x = finv(fx) * 0.95047
    y = finv(fy) * 1.0
    z = finv(fz) * 1.08883
    r = x * 3.2404542 + y * -1.5371385 + z * -0.4985314
    g = x * -0.9692660 + y * 1.8760108 + z * 0.0415560
    bl = x * 0.0556434 + y * -0.2040259 + z * 1.0572252

    def gam(c):
        c = max(0.0, min(1.0, c))
        v = 255 * (1.055 * c ** (1 / 2.4) - 0.055) if c > 0.0031308 else 255 * 12.92 * c
        return int(round(v))

    return (gam(bl), gam(g), gam(r))


def load_checker(checker_id):
    return ColorCheckerLoader.load(checker_id)


def checker_labs(checker_id):
    chk = load_checker(checker_id)
    labs = {}
    for p in chk["patches"]:
        labs[(p["row"], p["col"])] = tuple(p["lab"])
    return labs


def make_chart_image(
    rows,
    cols,
    labs,
    style,
    patch_w=120,
    gap=16,
    margin=26,
    card_border=14,
    card_color=(32, 32, 30),
    sheet_color=(250, 249, 246),
    shape="square",
    digits=False,
    hue_angles=None,
    blank_cells=None,
):
    """Draw a chart on a BGR canvas. Returns (chart_bgr, centers {(r,c): (x,y)})."""
    blank = {tuple(c) for c in (blank_cells or [])}
    cell_w = patch_w
    if style == "swatch":
        cell_h = int(patch_w * 1.7)
        swatch_h = int(cell_h * 0.42)
    else:
        cell_h = patch_w
        swatch_h = patch_w
    total_w = 2 * (margin + card_border) + cols * cell_w + (cols - 1) * gap
    total_h = 2 * (margin + card_border) + rows * cell_h + (rows - 1) * gap
    img = np.full((total_h, total_w, 3), card_color if style == "card" else sheet_color, np.uint8)

    ox = margin + card_border
    oy = margin + card_border
    if style == "swatch":
        cv2.rectangle(img, (4, 4), (total_w - 5, total_h - 5), (210, 210, 205), 2)

    centers = {}
    for r in range(rows):
        for c in range(cols):
            if (r, c) in blank:
                continue
            if (r, c) not in labs:
                continue
            x0 = ox + c * (cell_w + gap)
            y0 = oy + r * (cell_h + gap)
            color = lab_to_rgb(labs[(r, c)])
            if style == "card":
                cx = x0 + cell_w // 2
                cy = y0 + cell_h // 2
                if shape == "circle":
                    rad = min(cell_w, cell_h) // 2 - 4
                    cv2.circle(img, (cx, cy), rad, color, -1)
                else:
                    cv2.rectangle(img, (x0 + 3, y0 + 3), (x0 + cell_w - 4, y0 + cell_h - 4), color, -1)
                centers[(r, c)] = (cx, cy)
            else:
                sw_y0 = y0
                sw_y1 = y0 + swatch_h
                if shape == "circle":
                    cx = x0 + cell_w // 2
                    cy = (sw_y0 + sw_y1) // 2
                    rad = min(cell_w, swatch_h) // 2 - 4
                    cv2.circle(img, (cx, cy), rad, color, -1)
                    centers[(r, c)] = (cx, cy)
                else:
                    cv2.rectangle(img, (x0 + 2, sw_y0), (x0 + cell_w - 3, sw_y1 - 1), color, -1)
                    cv2.rectangle(img, (x0 + 2, sw_y0), (x0 + cell_w - 3, sw_y1 - 1), color, -1)
                    centers[(r, c)] = (x0 + cell_w // 2, (sw_y0 + sw_y1) // 2)
                if digits:
                    label = f"{r * cols + c + 1}"
                    fs = 0.55 * patch_w / 120
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
                    tx = x0 + (cell_w - tw) // 2
                    ty = y0 + int(cell_h * 0.62)
                    cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (30, 30, 30), 2)
                    cv2.circle(img, (x0 + cell_w // 2, y0 + cell_h - 14), 7, (190, 190, 185), 1)
    if hue_angles:
        fs = 0.5 * patch_w / 120
        for c, ang in enumerate(hue_angles):
            x0 = ox + c * (cell_w + gap)
            (tw, th), _ = cv2.getTextSize(f"{ang}°", cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
            cv2.putText(img, f"{ang}°", (x0 + (cell_w - tw) // 2, oy + rows * (cell_h + gap) + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, (30, 30, 30), 2)
    return img, centers


def render_to_canvas(chart, chart_centers, out, canvas_w=1500, canvas_h=1100, bg=(170, 160, 150),
                     rot_deg=0.0, persp=0.0, noise=1.5, jpeg_quality=92, seed=7):
    """Warp the chart into a canvas with rotation/perspective. Returns (path, gt_centers)."""
    h, w = chart.shape[:2]
    cx0, cy0 = w / 2, h / 2
    Mrot = cv2.getRotationMatrix2D((cx0, cy0), rot_deg, 1.0)
    pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    pts_r = pts @ Mrot[:, :2].T + Mrot[:, 2]
    center = np.array([canvas_w / 2, canvas_h / 2])
    half = np.array([w, h]) / 2
    out_pts = pts_r + (center - half)
    out_pts = out_pts.astype(np.float32)
    if persp:
        out_pts[0] += [-persp * w * 0.05, -persp * h * 0.045]
        out_pts[1] += [persp * w * 0.06, -persp * h * 0.05]
        out_pts[2] += [persp * w * 0.05, persp * h * 0.06]
        out_pts[3] += [-persp * w * 0.06, persp * h * 0.045]
    Hset = cv2.getPerspectiveTransform(pts_r.astype(np.float32), out_pts)
    R3 = np.array(
        [
            [Mrot[0, 0], Mrot[0, 1], Mrot[0, 2]],
            [Mrot[1, 0], Mrot[1, 1], Mrot[1, 2]],
            [0.0, 0.0, 1.0],
        ]
    )
    H = (Hset @ R3).astype(np.float32)
    canvas = np.full((canvas_h, canvas_w, 3), bg, np.uint8)
    warped = cv2.warpPerspective(chart, H, (canvas_w, canvas_h), borderValue=tuple(int(v) for v in bg))
    canvas = warped
    rng = np.random.default_rng(seed)
    noisy = np.clip(canvas.astype(np.float32) + rng.normal(0, noise, canvas.shape), 0, 255).astype(np.uint8)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), noisy, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    pts2 = np.array([[x, y] for (x, y) in chart_centers.values()], dtype=np.float64)
    hom = np.hstack([pts2, np.ones((len(pts2), 1))])
    proj = (H.astype(np.float64) @ hom.T).T
    gt = proj[:, :2] / proj[:, 2:3]
    gt_centers = {k: (float(v[0]), float(v[1])) for k, v in zip(chart_centers.keys(), gt)}
    return path, gt_centers


def get_points(result, checker_id):
    for t in result["targets"]:
        if t["checker_id"] == checker_id:
            return t
    pytest.fail(f"target {checker_id} missing from result: {result}")


def assert_centers_close(result, checker_id, gt_centers, tol=10.0):
    t = get_points(result, checker_id)
    assert t["status"] == "aligned", f"{checker_id}: {t}"
    pts = {p["row"] * 100 + p["col"]: (p["x"], p["y"]) for p in t["grid_points"]}
    assert len(pts) == len(gt_centers), f"expected {len(gt_centers)} points, got {len(pts)}"
    max_err = 0.0
    for (r, c), (gx, gy) in gt_centers.items():
        px, py = pts[r * 100 + c]
        err = float(np.hypot(px - gx, py - gy))
        max_err = max(max_err, err)
    assert max_err <= tol, f"{checker_id}: max center error {max_err:.1f}px > {tol}px"
    return t


# ──────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────


class TestSingleChart:
    def test_classic_dark_card_rotated(self, tmp_path):
        labs = checker_labs("classic_24")
        chart, centers = make_chart_image(4, 6, labs, style="card", card_color=(32, 32, 30))
        path, gt = render_to_canvas(chart, centers, out=tmp_path / 'a.jpg', rot_deg=8, persp=0.4, bg=(150, 140, 120))
        try:
            result = auto_align_images([str(path)], ["classic_24"])
            assert result["success"]
            t = assert_centers_close(result, "classic_24", gt, tol=12)
            assert t["diagnostics"]["orientation"] == "identity"
        finally:
            path.unlink(missing_ok=True)

    def test_classic_upside_down(self, tmp_path):
        labs = checker_labs("classic_24")
        chart, centers = make_chart_image(4, 6, labs, style="card", card_color=(32, 32, 30))
        path, gt = render_to_canvas(chart, centers, out=tmp_path / 'b.jpg', rot_deg=180, bg=(150, 140, 120))
        try:
            result = auto_align_images([str(path)], ["classic_24"])
            t = assert_centers_close(result, "classic_24", gt, tol=12)
            assert t["diagnostics"]["orientation"] == "rot180"
        finally:
            path.unlink(missing_ok=True)

    def test_classic_circular_patches(self, tmp_path):
        labs = checker_labs("classic_24")
        chart, centers = make_chart_image(4, 6, labs, style="card", shape="circle", card_color=(32, 32, 30))
        path, gt = render_to_canvas(chart, centers, out=tmp_path / 'c.jpg', rot_deg=-6, bg=(150, 140, 120))
        try:
            assert_centers_close(
                auto_align_images([str(path)], ["classic_24"]), "classic_24", gt, tol=12
            )
        finally:
            path.unlink(missing_ok=True)

    def test_classic_variable_spacing(self, tmp_path):
        labs = checker_labs("classic_24")
        chart, centers = make_chart_image(
            4, 6, labs, style="card", patch_w=110, gap=8, margin=30, card_color=(32, 32, 30)
        )
        h, w = chart.shape[:2]
        fracs = [0.16, 0.14, 0.18, 0.15, 0.17, 0.20]
        xs = [0]
        for f in fracs:
            xs.append(xs[-1] + int(w * f))
        xs[-1] = w
        stretched = np.zeros_like(chart)
        for c in range(6):
            x0, x1 = xs[c], xs[c + 1]
            sx0, sx1 = int(w * c / 6), int(w * (c + 1) / 6)
            stretched[:, x0:x1] = cv2.resize(chart[:, sx0:sx1], (x1 - x0, h))
        def remap_x(x):
            for c in range(6):
                a, b = int(w * c / 6), int(w * (c + 1) / 6)
                if a <= x < b:
                    return xs[c] + (x - a) * (xs[c + 1] - xs[c]) / (b - a)
            return x

        gt = {(r, c): (remap_x(x), y) for (r, c), (x, y) in centers.items()}
        path, gt = render_to_canvas(stretched, gt, out=tmp_path / 'd.jpg', rot_deg=5, bg=(150, 140, 120))
        try:
            assert_centers_close(
                auto_align_images([str(path)], ["classic_24"]), "classic_24", gt, tol=14
            )
        finally:
            path.unlink(missing_ok=True)

    def test_black_patch_interpolated(self, tmp_path):
        labs = checker_labs("classic_24")
        card = (30, 30, 30)
        chart, centers = make_chart_image(4, 6, labs, style="card", card_color=card)
        # paint the black patch (row 3, col 5) the same color as the card
        x0 = 26 + 14 + 5 * (120 + 16)
        y0 = 26 + 14 + 3 * (120 + 16)
        cv2.rectangle(chart, (x0 + 2, y0 + 2), (x0 + 118, y0 + 118), card, -1)
        path, gt = render_to_canvas(chart, centers, out=tmp_path / 'e.jpg', rot_deg=4, bg=(150, 140, 120))
        try:
            result = auto_align_images([str(path)], ["classic_24"])
            t = assert_centers_close(result, "classic_24", gt, tol=16)
            assert any(p["interpolated"] and p["row"] == 3 and p["col"] == 5 for p in t["grid_points"])
        finally:
            path.unlink(missing_ok=True)


class TestSwatchCards:
    def test_brown_card_straight(self, tmp_path):
        labs = checker_labs("iec60350_brown_14")
        chart, centers = make_chart_image(
            2, 7, labs, style="swatch", digits=True, sheet_color=(250, 249, 246),
            patch_w=130, gap=14, margin=24,
        )
        path, gt = render_to_canvas(chart, centers, out=tmp_path / 'f.jpg', rot_deg=3, bg=(140, 128, 112))
        try:
            result = auto_align_images([str(path)], ["iec60350_brown_14"])
            assert result["success"]
            t = assert_centers_close(result, "iec60350_brown_14", gt, tol=10)
            assert t["diagnostics"]["orientation"] == "identity"
        finally:
            path.unlink(missing_ok=True)

    def test_brown_rotated_90(self, tmp_path):
        labs = checker_labs("iec60350_brown_14")
        chart, centers = make_chart_image(
            2, 7, labs, style="swatch", digits=True, sheet_color=(250, 249, 246),
            patch_w=120, gap=14, margin=24,
        )
        path, gt = render_to_canvas(chart, centers, out=tmp_path / 'g.jpg', rot_deg=90, bg=(140, 128, 112))
        try:
            result = auto_align_images([str(path)], ["iec60350_brown_14"])
            t = assert_centers_close(result, "iec60350_brown_14", gt, tol=12)
            d = t["diagnostics"]
            assert d["orientation"].startswith("rot90") or d["theta_deg"] >= 85
        finally:
            path.unlink(missing_ok=True)

    def test_brown_rotated_45(self, tmp_path):
        labs = checker_labs("iec60350_brown_14")
        chart, centers = make_chart_image(
            2, 7, labs, style="swatch", digits=True, sheet_color=(250, 249, 246),
            patch_w=120, gap=14, margin=24,
        )
        path, gt = render_to_canvas(chart, centers, out=tmp_path / 'g45.jpg', rot_deg=45, bg=(140, 128, 112))
        try:
            result = auto_align_images([str(path)], ["iec60350_brown_14"])
            t = assert_centers_close(result, "iec60350_brown_14", gt, tol=14)
            d = t["diagnostics"]
            assert d["orientation"].startswith("rot90") or 40 <= d["theta_deg"] <= 50
        finally:
            path.unlink(missing_ok=True)

    def test_brown_rotated_135(self, tmp_path):
        labs = checker_labs("iec60350_brown_14")
        chart, centers = make_chart_image(
            2, 7, labs, style="swatch", digits=True, sheet_color=(250, 249, 246),
            patch_w=120, gap=14, margin=24,
        )
        path, gt = render_to_canvas(chart, centers, out=tmp_path / 'g135.jpg', rot_deg=135, bg=(140, 128, 112))
        try:
            result = auto_align_images([str(path)], ["iec60350_brown_14"])
            t = assert_centers_close(result, "iec60350_brown_14", gt, tol=14)
            assert t["diagnostics"]["orientation"].startswith("rot90")
        finally:
            path.unlink(missing_ok=True)

    def test_brown_rotated_270(self, tmp_path):
        labs = checker_labs("iec60350_brown_14")
        chart, centers = make_chart_image(
            2, 7, labs, style="swatch", digits=True, sheet_color=(250, 249, 246),
            patch_w=120, gap=14, margin=24,
        )
        path, gt = render_to_canvas(chart, centers, out=tmp_path / 'h.jpg', rot_deg=270, bg=(140, 128, 112))
        try:
            result = auto_align_images([str(path)], ["iec60350_brown_14"])
            t = assert_centers_close(result, "iec60350_brown_14", gt, tol=12)
            d = t["diagnostics"]
            assert d["orientation"].startswith("rot90") or d["theta_deg"] >= 85
        finally:
            path.unlink(missing_ok=True)

    def test_green_card_with_blanks_and_labels(self, tmp_path):
        chk = load_checker("iec60350_green_43")
        labs = checker_labs("iec60350_green_43")
        chart, centers = make_chart_image(
            7, 7, labs, style="swatch", digits=True,
            blank_cells=chk.get("blank_cells", []),
            hue_angles=chk.get("hue_angles_deg"),
            sheet_color=(250, 249, 246), patch_w=120, gap=12, margin=22,
        )
        path, gt = render_to_canvas(chart, centers, out=tmp_path / 'i.jpg', rot_deg=6, bg=(140, 128, 112), canvas_w=1700, canvas_h=1900)
        try:
            result = auto_align_images([str(path)], ["iec60350_green_43"])
            t = assert_centers_close(result, "iec60350_green_43", gt, tol=14)
            assert t["diagnostics"]["orientation"] == "identity"
        finally:
            path.unlink(missing_ok=True)

    def test_green_rotated_90(self, tmp_path):
        chk = load_checker("iec60350_green_43")
        labs = checker_labs("iec60350_green_43")
        chart, centers = make_chart_image(
            7, 7, labs, style="swatch", digits=True,
            blank_cells=chk.get("blank_cells", []),
            hue_angles=chk.get("hue_angles_deg"),
            sheet_color=(250, 249, 246), patch_w=100, gap=10, margin=20,
        )
        path, gt = render_to_canvas(chart, centers, out=tmp_path / 'j.jpg', rot_deg=90, bg=(140, 128, 112), canvas_w=1900, canvas_h=1700)
        try:
            result = auto_align_images([str(path)], ["iec60350_green_43"])
            t = assert_centers_close(result, "iec60350_green_43", gt, tol=14)
            d = t["diagnostics"]
            assert d["orientation"].startswith("rot90") or d["theta_deg"] >= 85
        finally:
            path.unlink(missing_ok=True)

    def test_circular_swatch_card(self, tmp_path):
        labs = checker_labs("iec60350_brown_14")
        chart, centers = make_chart_image(
            2, 7, labs, style="swatch", shape="circle", digits=True,
            sheet_color=(250, 249, 246), patch_w=120, gap=16, margin=24,
        )
        path, gt = render_to_canvas(chart, centers, out=tmp_path / 'k.jpg', rot_deg=-4, bg=(140, 128, 112))
        try:
            assert_centers_close(
                auto_align_images([str(path)], ["iec60350_brown_14"]),
                "iec60350_brown_14", gt, tol=12,
            )
        finally:
            path.unlink(missing_ok=True)

    def test_brown_card_global_color_shift(self, tmp_path):
        """A globally lightened (overexposed) brown card must still align with
        correct centres. The orientation score is robust to a global colour
        shift, so the fit is not rejected in favour of 'not found' — a real
        brown card photographed under bright/warm light sits well off the D65
        reference values."""
        labs = checker_labs("iec60350_brown_14")
        chart, centers = make_chart_image(
            2, 7, labs, style="swatch", digits=True, sheet_color=(250, 249, 246),
            patch_w=130, gap=14, margin=24,
        )
        over = np.clip(chart.astype(np.float32) * 1.16 + 20, 0, 255).astype(np.uint8)
        path, gt = render_to_canvas(over, centers, out=tmp_path / 'ox.jpg',
                                    rot_deg=0.0, persp=0.15, bg=(35, 33, 30),
                                    canvas_w=1500, canvas_h=1100)
        try:
            result = auto_align_images([str(path)], ["iec60350_brown_14"])
            assert result["success"]
            assert_centers_close(result, "iec60350_brown_14", gt, tol=14)
        finally:
            path.unlink(missing_ok=True)


class TestMultiChart:
    def test_two_charts_one_image(self, tmp_path):
        labs_c = checker_labs("classic_24")
        labs_b = checker_labs("iec60350_brown_14")
        chart_c, centers_c = make_chart_image(4, 6, labs_c, style="card", patch_w=100, gap=12, card_color=(32, 32, 30))
        chart_b, centers_b = make_chart_image(
            2, 7, labs_b, style="swatch", digits=True, patch_w=90, gap=12, margin=20
        )
        gap_between = 160
        total_w = 100 + chart_c.shape[1] + gap_between + chart_b.shape[1] + 100
        h = max(chart_c.shape[0], chart_b.shape[0]) + 2 * 120
        canvas = np.full((h, total_w, 3), (150, 140, 120), np.uint8)
        y0c = 120
        canvas[y0c:y0c + chart_c.shape[0], 100:100 + chart_c.shape[1]] = chart_c
        y0b = 120
        x0b = 100 + chart_c.shape[1] + gap_between
        canvas[y0b:y0b + chart_b.shape[0], x0b:x0b + chart_b.shape[1]] = chart_b
        rng = np.random.default_rng(11)
        canvas = np.clip(canvas.astype(np.float32) + rng.normal(0, 1.5, canvas.shape), 0, 255).astype(np.uint8)
        path = tmp_path / "dual.jpg"
        cv2.imwrite(str(path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        gt_c = {(r, c): (x + 100, y + y0c) for (r, c), (x, y) in centers_c.items()}
        gt_b = {(r, c): (x + x0b, y + y0b) for (r, c), (x, y) in centers_b.items()}
        result = auto_align_images([str(path)], ["classic_24", "iec60350_brown_14"])
        assert result["success"]
        assert_centers_close(result, "classic_24", gt_c, tol=12)
        assert_centers_close(result, "iec60350_brown_14", gt_b, tol=12)

    def test_brown_and_classic_on_white_surface(self, tmp_path):
        """A light-swatch (brown) card and a dark ColorChecker photographed
        together on a WHITE surface, so the white sheet of the brown card is
        nearly indistinguishable from the background. Both charts must still be
        located and aligned in the same frame.

        Regression context: on real photos of this layout the brown card came
        back 'not detected' whenever the ColorChecker was in frame (it aligned
        fine alone, and the green card co-located with the ColorChecker was
        unaffected). The colour-guided outlier case that this exposed is
        covered by ``TestLatticeOutliers``.
        """
        labs_c = checker_labs("classic_24")
        labs_b = checker_labs("iec60350_brown_14")
        chart_c, centers_c = make_chart_image(4, 6, labs_c, style="card", patch_w=100, gap=12, card_color=(32, 32, 30))
        chart_b, centers_b = make_chart_image(
            2, 7, labs_b, style="swatch", digits=True, patch_w=90, gap=12, margin=20,
            sheet_color=(250, 249, 246),
        )
        gap_between = 70
        total_w = 90 + chart_c.shape[1] + gap_between + chart_b.shape[1] + 90
        h = max(chart_c.shape[0], chart_b.shape[0]) + 2 * 90
        # White surface: the brown card's white sheet is nearly indistinguishable
        # from the background, reproducing the real-photo failure mode.
        canvas = np.full((h, total_w, 3), (251, 251, 250), np.uint8)
        y0c = 90
        canvas[y0c:y0c + chart_c.shape[0], 90:90 + chart_c.shape[1]] = chart_c
        y0b = 90
        x0b = 90 + chart_c.shape[1] + gap_between
        canvas[y0b:y0b + chart_b.shape[0], x0b:x0b + chart_b.shape[1]] = chart_b
        rng = np.random.default_rng(23)
        canvas = np.clip(canvas.astype(np.float32) + rng.normal(0, 1.5, canvas.shape), 0, 255).astype(np.uint8)
        path = tmp_path / "dual_white.jpg"
        cv2.imwrite(str(path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        gt_c = {(r, c): (x + 90, y + y0c) for (r, c), (x, y) in centers_c.items()}
        gt_b = {(r, c): (x + x0b, y + y0b) for (r, c), (x, y) in centers_b.items()}
        try:
            result = auto_align_images([str(path)], ["classic_24", "iec60350_brown_14"])
            assert result["success"]
            assert_centers_close(result, "classic_24", gt_c, tol=12)
            assert_centers_close(result, "iec60350_brown_14", gt_b, tol=12)
        finally:
            path.unlink(missing_ok=True)

    def test_two_charts_two_images(self, tmp_path):
        labs_c = checker_labs("classic_24")
        labs_b = checker_labs("iec60350_brown_14")
        chart_c, centers_c = make_chart_image(4, 6, labs_c, style="card", card_color=(32, 32, 30))
        chart_b, centers_b = make_chart_image(2, 7, labs_b, style="swatch", digits=True)
        path_c, gt_c = render_to_canvas(chart_c, centers_c, out=tmp_path / 'p1.jpg', rot_deg=5, bg=(150, 140, 120))
        path_b, gt_b = render_to_canvas(chart_b, centers_b, out=tmp_path / 'p2.jpg', rot_deg=-7, bg=(120, 130, 140))
        try:
            result = auto_align_images(
                [str(path_c), str(path_b)], ["classic_24", "iec60350_brown_14"]
            )
            assert result["success"]
            t_c = assert_centers_close(result, "classic_24", gt_c, tol=12)
            t_b = assert_centers_close(result, "iec60350_brown_14", gt_b, tol=12)
            assert t_c["image_index"] == 0
            assert t_b["image_index"] == 1
        finally:
            path_c.unlink(missing_ok=True)
            path_b.unlink(missing_ok=True)

    def test_selected_target_absent(self, tmp_path):
        labs_c = checker_labs("classic_24")
        chart, centers = make_chart_image(4, 6, labs_c, style="card", card_color=(32, 32, 30))
        path, _ = render_to_canvas(chart, centers, out=tmp_path / 'm.jpg', bg=(150, 140, 120))
        try:
            result = auto_align_images([str(path)], ["classic_24", "iec60350_green_43"])
            assert result["success"]
            assert get_points(result, "classic_24")["status"] == "aligned"
            assert get_points(result, "iec60350_green_43")["status"] == "not_found"
        finally:
            path.unlink(missing_ok=True)


class TestFailures:
    def test_no_chart(self, tmp_path):
        canvas = np.full((800, 1200, 3), (150, 140, 120), np.uint8)
        path = tmp_path / "empty.jpg"
        cv2.imwrite(str(path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        result = auto_align_images([str(path)], ["classic_24"])
        assert result["success"]
        assert get_points(result, "classic_24")["status"] == "not_found"

    def test_invalid_checker_id(self, tmp_path):
        canvas = np.full((800, 1200, 3), (150, 140, 120), np.uint8)
        path = tmp_path / "empty2.jpg"
        cv2.imwrite(str(path), canvas)
        result = auto_align_images([str(path)], ["does_not_exist"])
        assert result["success"] is False


# ──────────────────────────────────────────────────────────────
# Color-guided fallback (near-paper swatches, rotated card,
# a second chart in the same frame)
# ──────────────────────────────────────────────────────────────


def _make_green_dual_photo(tmp_path, name):
    """Green card rotated 90° on a white sheet that fills the frame, next to a
    dark multi-color distractor chart. Returns (path, gt_centers)."""
    chk = load_checker("iec60350_green_43")
    labs = checker_labs("iec60350_green_43")
    chart, centers = make_chart_image(
        7, 7, labs, style="swatch", digits=True,
        blank_cells=chk.get("blank_cells", []),
        hue_angles=chk.get("hue_angles_deg"),
        sheet_color=(252, 251, 249), patch_w=100, gap=10, margin=18,
        card_border=2, card_color=(252, 251, 249),
    )
    H, W = chart.shape[:2]
    chart_r = np.rot90(chart, k=1)  # (x, y) -> (y, W-1-x)
    h, w = chart_r.shape[:2]
    canvas = np.full((h + 120, w + 600, 3), (252, 251, 249), np.uint8)
    canvas[60:60 + h, 60:60 + w] = chart_r
    clabs = checker_labs("classic_24")
    dcard = np.full((h, 420, 3), (28, 28, 28), np.uint8)
    for i in range(24):
        rr, cc = divmod(i, 6)
        col = lab_to_rgb(clabs[(rr, cc)])
        y0 = 20 + rr * ((h - 40) // 6)
        x0 = 20 + cc * (400 // 6)
        cv2.rectangle(dcard, (x0, y0), (x0 + 400 // 6 - 8, y0 + (h - 40) // 6 - 8), col, -1)
    canvas[60:60 + h, 60 + w + 80:60 + w + 80 + 420] = dcard
    path = tmp_path / name
    cv2.imwrite(str(path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    gt = {(r, c): (y + 60, W - 1 - x + 60) for (r, c), (x, y) in centers.items()}
    return str(path), gt


class TestColorGuided:
    def test_direct_rotated_with_distractor(self, tmp_path):
        path, gt = _make_green_dual_photo(tmp_path, "cg1.jpg")
        try:
            small, scale = _downscale(_load_image(path), 2000)
            lab = _image_lab(small)
            target = _load_target("iec60350_green_43")
            fit = _color_guided_align(small, lab, target, 0)
            assert fit is not None, "color-guided alignment returned None"
            assert fit["orientation"].startswith("rot90")
            tmap = dict(_orientation_transforms(fit["shape"], target["rows"], target["cols"]))[
                fit["orientation"]
            ]
            max_err = 0.0
            for (r, c), (gx, gy) in gt.items():
                px, py = fit["centers"][tmap(r, c)]
                max_err = max(max_err, float(np.hypot(px - gx * scale, py - gy * scale)))
            assert max_err <= 8.0, f"max center error {max_err:.1f}px > 8px"
        finally:
            Path(path).unlink(missing_ok=True)

    def test_e2e_rotated_with_distractor(self, tmp_path):
        path, gt = _make_green_dual_photo(tmp_path, "cg2.jpg")
        try:
            result = auto_align_images([path], ["iec60350_green_43"])
            assert result["success"]
            t = assert_centers_close(result, "iec60350_green_43", gt, tol=10)
            assert t["diagnostics"]["orientation"].startswith("rot90")
        finally:
            Path(path).unlink(missing_ok=True)


# ──────────────────────────────────────────────────────────────
# Lattice-fit outlier rejection (a second chart in the same frame)
# ──────────────────────────────────────────────────────────────


class TestLatticeOutliers:
    """The lattice fit must ignore isolated blobs that belong to a *different*
    chart in the same frame. On real photos of a light-swatch (brown) card next
    to a dark ColorChecker on a white surface, the colour-guided fallback
    located all 14 brown swatches but also 2 ColorChecker swatches whose colour
    happens to match a brown reference. Those isolated outliers skewed the band
    split so the 2x7 fit collapsed (only 9 cells filled, residual ~1.6) and the
    brown card was reported 'not detected' even though it aligned on its own.
    """

    def _brown_grid_with_outliers(self):
        # Real-photo-like geometry: a 2x7 brown grid plus two isolated
        # ColorChecker swatches well clear of the grid.
        xs = [142, 271, 401, 530, 660, 790, 919]
        blobs = [{"x": x, "y": 232.0, "area": 14800, "w": 100, "h": 120} for x in xs]
        blobs += [{"x": x, "y": 787.0, "area": 14600, "w": 100, "h": 120} for x in xs]
        blobs.append({"x": 1522.0, "y": 1293.0, "area": 22121, "w": 120, "h": 150})
        blobs.append({"x": 1875.0, "y": 628.0, "area": 8897, "w": 110, "h": 140})
        return blobs

    def test_filter_drops_isolated_outliers(self):
        blobs = self._brown_grid_with_outliers()
        kept = _filter_outlier_blobs(blobs)
        assert len(kept) == 14, f"expected 14 inliers, kept {len(kept)}"
        kept_xy = {(round(b["x"]), round(b["y"])) for b in kept}
        assert (1522, 1293) not in kept_xy, "far outlier was not removed"
        assert (1875, 628) not in kept_xy, "far outlier was not removed"

    def test_fit_lattice_ignores_outliers(self):
        blobs = self._brown_grid_with_outliers()
        med = float(np.sqrt(14800))
        fit = _fit_lattice(blobs, 2, 7, 14, med)
        assert fit is not None, "lattice fit returned None"
        assert fit["n_filled"] == 14, f"only {fit['n_filled']}/14 cells filled"
        assert fit["residual"] < 0.1, f"residual {fit['residual']:.3f} too high"
