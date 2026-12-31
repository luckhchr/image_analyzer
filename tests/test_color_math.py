"""
Tests for the colorimetry used in calibration: CIEDE2000 and sRGB->CIELAB.

CIEDE2000 is validated against the official supplementary test data
(Sharma et al. 2005, "The CIEDE2000 Color-Difference Formula:
Implementation Notes, Supplementary Test Data, and Mathematical
Observations"), cross-checked with the colour-science reference
implementation.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

backend_dir = Path(__file__).parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import cv2  # noqa: E402

from calibration.colorchecker_calibrator import (  # noqa: E402
    cie_de2000,
    sample_patch_circular,
    apply_lut,
    apply_lut_to_image,
    build_lut_16c,
    measure_patch_extent,
)
from calibration.auto_align import _image_lab, _best_blob_per_cell  # noqa: E402


# Official CIEDE2000 test data: (lab1, lab2, expected dE00)
CIEDE2000_CASES = [
    ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
    ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((63.0129, 55.1989, 29.4867), (62.8187, 51.7091, 34.2053), 3.3527),
    ((61.2901, 80.2632, 19.1223), (61.4292, 77.2802, 24.5317), 2.6666),
    ((35.0831, -44.1164, 3.7554), (35.0232, -40.0716, 1.5406), 1.8706),
    ((22.7235, 20.0904, -46.6940), (23.0331, 14.9730, -42.5619), 2.0372),
    ((36.4612, 47.8586, 18.3852), (36.2715, 50.5065, 20.3426), 1.0732),
    ((90.8027, -2.0831, 1.4410), (91.1528, -1.6435, 0.0252), 1.4613),
    ((7.2221, 42.8486, 8.0331), (7.0208, 39.8551, 9.4566), 1.4969),
    ((5.5192, -4.2305, 5.2946), (5.2244, -3.2422, 4.1477), 1.4194),
    ((22.7235, 20.0904, -46.6940), (22.8510, 19.1223, -42.5619), 1.7256),
]


class TestCIEDE2000:
    @pytest.mark.parametrize(
        "lab1,lab2,expected",
        CIEDE2000_CASES,
        ids=[f"case{i + 1}" for i in range(len(CIEDE2000_CASES))],
    )
    def test_official_vectors(self, lab1, lab2, expected):
        assert cie_de2000(lab1, lab2) == pytest.approx(expected, abs=1e-3)

    def test_symmetry(self):
        for lab1, lab2, _ in CIEDE2000_CASES:
            assert cie_de2000(lab1, lab2) == pytest.approx(
                cie_de2000(lab2, lab1), abs=1e-12
            )

    def test_identical_zero(self):
        for lab, _, _ in CIEDE2000_CASES:
            assert cie_de2000(lab, lab) == pytest.approx(0.0, abs=1e-12)

    def test_pure_lightness_difference(self):
        # dE00 = dL / SL with Lbar = 55 -> SL = 1 + 0.015*25/sqrt(45)
        expected = 10.0 / (1 + 0.015 * 25 / np.sqrt(45))
        assert cie_de2000((50.0, 10.0, 10.0), (60.0, 10.0, 10.0)) == pytest.approx(
            expected, abs=1e-9
        )


def _rgb_image(rgb):
    img = np.zeros((20, 20, 3), dtype=np.uint8)
    img[:, :] = (rgb[2], rgb[1], rgb[0])  # BGR
    return img


class TestSrgbToLab:
    """sRGB -> XYZ(D65) -> CIELAB, validated against known values."""

    @pytest.mark.parametrize(
        "rgb,expected_lab",
        [
            ((255, 255, 255), (100.0, 0.0, 0.0)),
            ((0, 0, 0), (0.0, 0.0, 0.0)),
            ((128, 128, 128), (53.584, 0.0, 0.0)),
            ((255, 0, 0), (53.241, 80.093, 67.204)),
            # Value verified against an independent color picker (D65):
            ((46, 55, 43), (21.9, -6.6, 6.3)),
        ],
        ids=["white", "black", "midgray", "red", "dark-green"],
    )
    def test_sample_patch_circular(self, rgb, expected_lab):
        lab = sample_patch_circular(_rgb_image(rgb), 10, 10, 5)
        assert lab[0] == pytest.approx(expected_lab[0], abs=0.05)
        assert lab[1] == pytest.approx(expected_lab[1], abs=0.1)
        assert lab[2] == pytest.approx(expected_lab[2], abs=0.1)

    def test_image_lab_matches_sample(self):
        """_image_lab (detection path) and sample_patch_circular (sampling
        path) must agree on the same uniform color."""
        rng = np.random.default_rng(42)
        tile = 24
        img = np.zeros((6 * tile, 6 * tile, 3), dtype=np.uint8)
        for i in range(6):
            for j in range(6):
                color = rng.integers(0, 256, size=3)
                img[i * tile:(i + 1) * tile, j * tile:(j + 1) * tile] = color
        lab_vec = _image_lab(img)
        for (y, x) in [(tile // 2, tile // 2),
                       (3 * tile + tile // 2, 5 * tile + tile // 2),
                       (5 * tile + tile // 2, tile // 2)]:
            lab_sample = sample_patch_circular(img, x, y, tile // 3)
            assert lab_vec[y, x] == pytest.approx(lab_sample, abs=1e-3)

    def test_sampling_is_robust_to_edge_contamination(self):
        """A patch whose sample circle overflows must not drag the result
        toward the background: compare a tight sample on a two-tone image
        where the circle includes the background."""
        img = np.full((100, 100, 3), (250, 250, 250), dtype=np.uint8)  # white sheet
        cv2.rectangle(img, (40, 40), (60, 60), (43, 55, 46), -1)  # dark swatch
        tight = sample_patch_circular(img, 50, 50, 3)
        overflow = sample_patch_circular(img, 50, 50, 15)
        # Overflow sample must still be dominated by the swatch color,
        # i.e. its L* must stay far from the white-sheet L* (=100).
        assert tight[0] < 25.0
        assert overflow[0] < 45.0, f"overflow sample L*={overflow[0]:.1f} contaminated"


# ---------- apply_lut_to_image (vectorized whole-image LUT) ----------

def _make_test_lut(n=16):
    """A 16^3 LUT with a smooth, position-dependent delta field."""
    deltas = []
    for ii in range(n):
        for jj in range(n):
            for kk in range(n):
                deltas.append([
                    (ii / (n - 1) - 0.5) * 10.0,
                    (jj / (n - 1) - 0.5) * 8.0,
                    (kk / (n - 1) - 0.5) * 12.0,
                ])
    return {
        "resolution": n,
        "lab_range": {"L": [0, 100], "a": [-128, 127], "b": [-128, 127]},
        "deltas": deltas,
    }


class TestApplyLutToImage:
    def test_parity_with_scalar_apply_lut(self):
        """Per-pixel vectorized result must match the scalar apply_lut
        applied to each pixel's decoded CIE LAB value (uint8 rounding
        tolerance of 1 level)."""
        lut = _make_test_lut()
        rng = np.random.default_rng(42)
        bgr = rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
        out = apply_lut_to_image(bgr, lut)
        assert out.shape == bgr.shape and out.dtype == np.uint8

        lab_enc = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        max_diff = 0
        for y in range(0, 24, 7):
            for x in range(0, 32, 5):
                L = lab_enc[y, x, 0] * (100.0 / 255.0)
                a = lab_enc[y, x, 1] - 128.0
                b = lab_enc[y, x, 2] - 128.0
                cl, ca, cb = apply_lut((L, a, b), lut)
                expected_enc = np.rint(np.array([
                    min(100.0, max(0.0, cl)) * 255.0 / 100.0,
                    min(127.0, max(-128.0, ca)) + 128.0,
                    min(127.0, max(-128.0, cb)) + 128.0,
                ])).astype(np.uint8)
                expected = cv2.cvtColor(
                    np.full((1, 1, 3), expected_enc, dtype=np.uint8), cv2.COLOR_LAB2BGR
                )[0, 0]
                diff = int(np.max(np.abs(expected.astype(int) - out[y, x].astype(int))))
                max_diff = max(max_diff, diff)
        assert max_diff <= 1, f"vectorized/scalar mismatch up to {max_diff} levels"

    def test_zero_lut_matches_plain_lab_roundtrip(self):
        """An all-zero delta LUT must produce exactly the same pixels as a
        plain cv2 BGR -> LAB -> BGR round-trip (any BGR distance to the
        input is inherent to OpenCV's 8-bit LAB encoding, not to the LUT)."""
        n = 16
        lut = {
            "resolution": n,
            "lab_range": {"L": [0, 100], "a": [-128, 127], "b": [-128, 127]},
            "deltas": [[0.0, 0.0, 0.0]] * (n ** 3),
        }
        rng = np.random.default_rng(7)
        bgr = rng.integers(0, 256, size=(17, 19, 3), dtype=np.uint8)
        out = apply_lut_to_image(bgr, lut)
        ref = cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB), cv2.COLOR_LAB2BGR)
        assert int(np.max(np.abs(out.astype(int) - ref.astype(int)))) <= 1

    def test_delta_shifts_colors(self):
        """A constant +10 L* delta must raise the output L channel of a
        mid-gray pixel, not the other channels' hue."""
        n = 16
        lut = {
            "resolution": n,
            "lab_range": {"L": [0, 100], "a": [-128, 127], "b": [-128, 127]},
            "deltas": [[10.0, 0.0, 0.0]] * (n ** 3),
        }
        bgr = np.full((8, 8, 3), 128, dtype=np.uint8)
        out = apply_lut_to_image(bgr, lut)
        lab_before = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0, 0, 0]
        lab_after = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)[0, 0, 0]
        assert lab_after - lab_before >= 9  # +10 L* (uint8 L scale: 255/100)

    def test_rejects_non_3channel(self):
        with pytest.raises(ValueError):
            apply_lut_to_image(np.zeros((8, 8), dtype=np.uint8), _make_test_lut())


# ---------- build_lut_16c (vectorized IDW) ----------

def _reference_idw(measured, reference, resolution=16, power=2.0):
    """The original pure-Python node×pair IDW loop, kept as a parity oracle."""
    L_min, L_max = 0.0, 100.0
    a_min, a_max = -128.0, 127.0
    b_min, b_max = -128.0, 127.0
    grid = []
    for i in range(resolution):
        for j in range(resolution):
            for k in range(resolution):
                grid.append((
                    L_min + (L_max - L_min) * i / (resolution - 1),
                    a_min + (a_max - a_min) * j / (resolution - 1),
                    b_min + (b_max - b_min) * k / (resolution - 1),
                ))
    out = []
    for node in grid:
        node_arr = np.array(node)
        wsum = np.zeros(3)
        wtot = 0.0
        for m_lab, r_lab in zip(measured, reference):
            dist = float(np.sqrt(np.sum((np.array(m_lab) - node_arr) ** 2)))
            if dist < 1e-12:
                wsum = np.array(r_lab) - np.array(m_lab)
                wtot = float("inf")
                break
            w = 1.0 / (dist ** power)
            wsum += w * (np.array(r_lab) - np.array(m_lab))
            wtot += w
        if wtot > 0:
            wsum /= wtot
        out.append(wsum.tolist())
    return out


class TestBuildLut16c:
    def test_matches_scalar_reference(self):
        """Vectorized IDW must agree with the original loop (BLAS reorders the
        sum, so allow a tight relative tolerance, not bit equality)."""
        rng = np.random.default_rng(1234)
        measured = [tuple(map(float, p)) for p in
                    rng.uniform([0, -128, -128], [100, 127, 127], size=(9, 3))]
        reference = [tuple(map(float, p)) for p in
                     rng.uniform([0, -128, -128], [100, 127, 127], size=(9, 3))]
        got = build_lut_16c(measured, reference, resolution=8)
        want = _reference_idw(measured, reference, resolution=8)
        assert len(got["deltas"]) == 8 ** 3
        assert np.allclose(got["deltas"], want, rtol=1e-9, atol=1e-9)

    def test_exact_match_node_takes_pair_delta(self):
        """A grid node that coincides with a training point returns that pair's
        delta exactly, ignoring the other pairs."""
        # For resolution=5 the grid is:
        #   Li = [0, 25, 50, 75, 100]
        #   Aj = Bk = [-128, -64.25, -0.5, 63.25, 127]
        # Pick a measured point exactly on a node: (i=1, j=1, k=3)
        #   -> (Li[1], Aj[1], Bk[3]) = (25.0, -64.25, 63.25).
        measured = [(25.0, -64.25, 63.25), (10.0, 10.0, 10.0)]
        reference = [(30.0, -60.0, 60.0), (12.0, 9.0, 11.0)]
        lut = build_lut_16c(measured, reference, resolution=5)
        idx = 1 * 5 * 5 + 1 * 5 + 3
        # delta = reference[0] - measured[0] = (5.0, 4.25, -3.25)
        assert lut["deltas"][idx] == pytest.approx([5.0, 4.25, -3.25], abs=1e-12)

    def test_zero_pairs_all_zero(self):
        lut = build_lut_16c([], [], resolution=4)
        assert lut["n_training_pairs"] == 0
        assert all(d == [0.0, 0.0, 0.0] for d in lut["deltas"])

    def test_structure(self):
        measured = [(50.0, 10.0, 20.0)] * 3
        reference = [(52.0, 9.0, 21.0)] * 3
        lut = build_lut_16c(measured, reference, resolution=6)
        assert lut["resolution"] == 6
        assert lut["shape"] == [6, 6, 6]
        assert lut["n_training_pairs"] == 3
        assert lut["lab_range"] == {"L": [0.0, 100.0], "a": [-128.0, 127.0], "b": [-128.0, 127.0]}
        assert len(lut["deltas"]) == 6 ** 3


# ---------- _best_blob_per_cell (vectorized lattice cell fill) ----------

def _reference_best_blob_per_cell(row_lattice, col_lattice, row_id, col_id, areas, cols):
    """The original pure-Python loop, kept as a parity oracle."""
    cells = {}
    for i in range(len(areas)):
        cell = (int(row_lattice[row_id[i]]), int(col_lattice[col_id[i]]))
        if cell not in cells or areas[i] > cells[cell][1]:
            cells[cell] = (i, float(areas[i]))
    return cells


class TestBestBlobPerCell:
    def test_matches_reference_random(self):
        rng = np.random.default_rng(0)
        rows, cols = 4, 6
        n = 40
        row_id = rng.integers(0, rows, size=n)
        col_id = rng.integers(0, cols, size=n)
        areas = rng.uniform(100, 1000, size=n)
        got = _best_blob_per_cell(np.arange(rows), np.arange(cols), row_id, col_id, areas, cols)
        want = _reference_best_blob_per_cell(
            np.arange(rows), np.arange(cols), row_id, col_id, areas, cols
        )
        assert got == want

    def test_tie_keeps_earliest(self):
        """Equal-area blobs in the same cell: the earliest index wins."""
        row_lattice = np.array([0, 1])
        col_lattice = np.array([0, 1])
        row_id = np.array([0, 0, 1, 1])
        col_id = np.array([0, 0, 0, 1])
        areas = np.array([100.0, 100.0, 50.0, 200.0])  # tie in cell (0, 0)
        got = _best_blob_per_cell(row_lattice, col_lattice, row_id, col_id, areas, 2)
        assert got[(0, 0)] == (0, 100.0)
        assert got[(1, 0)] == (2, 50.0)
        assert got[(1, 1)] == (3, 200.0)

    def test_max_area_wins(self):
        row_lattice = np.array([0, 1])
        col_lattice = np.array([0, 1, 2])
        row_id = np.array([0, 0, 0])
        col_id = np.array([1, 1, 1])  # all three in cell (0, 1)
        areas = np.array([10.0, 300.0, 20.0])
        got = _best_blob_per_cell(row_lattice, col_lattice, row_id, col_id, areas, 3)
        assert got == {(0, 1): (1, 300.0)}


# ---------- measure_patch_extent (local-crop measurement) ----------

class TestMeasurePatchExtent:
    @pytest.fixture
    def chart(self):
        """Three distinct square patches on a light sheet, well separated."""
        img = np.full((600, 800, 3), 210, dtype=np.uint8)
        for cx, cy, rgb in [(200, 150, (60, 40, 200)),
                            (400, 150, (200, 60, 40)),
                            (400, 450, (40, 200, 60))]:
            img[cy - 60:cy + 60, cx - 60:cx + 60] = rgb
        return img

    def test_local_crop_matches_full_image(self, chart):
        """A patch fully inside the crop must measure identically to the
        full-image path (the legacy behaviour)."""
        for cx, cy in [(200, 150), (400, 150), (400, 450)]:
            full = measure_patch_extent(chart, cx, cy, 0.05, max_extent_px=None)
            roi = measure_patch_extent(chart, cx, cy, 0.05, max_extent_px=120)
            for key in ("area_px", "bbox", "min_area_rect", "centroid", "pixel_count"):
                assert roi[key] == full[key], f"{key} differs: {roi[key]} vs {full[key]}"

    def test_detects_patch(self, chart):
        m = measure_patch_extent(chart, 200, 150, 0.05, max_extent_px=120)
        assert m["area_px"] > 0
        assert m["bbox"]["width"] > 0 and m["bbox"]["height"] > 0
        # The patch is 120px wide, so the measured extent should be close.
        assert 90 < m["bbox"]["width"] < 150

    def test_out_of_bounds_is_empty(self, chart):
        m = measure_patch_extent(chart, -5, -5, 0.05)
        assert m["area_px"] == 0
        assert m["center_rgb"] == [0, 0, 0]
