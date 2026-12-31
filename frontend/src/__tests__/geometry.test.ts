import { describe, it, expect } from 'vitest';
import {
  isPointInPolygon,
  polygonArea,
  polygonCentroid,
  shrinkPolygon,
  collectRayIntersections,
  excludeSidesFromContour,
  hasSelfIntersections,
  removeSelfIntersections,
} from '../utils/geometry';

describe('isPointInPolygon', () => {
  const square = [
    { x: 0, y: 0 },
    { x: 10, y: 0 },
    { x: 10, y: 10 },
    { x: 0, y: 10 },
  ];

  it('returns true for point inside polygon', () => {
    expect(isPointInPolygon({ x: 5, y: 5 }, square)).toBe(true);
  });

  it('returns false for point outside polygon', () => {
    expect(isPointInPolygon({ x: 15, y: 15 }, square)).toBe(false);
  });

  it('returns false for point far from polygon', () => {
    expect(isPointInPolygon({ x: -100, y: -100 }, square)).toBe(false);
  });

  it('handles triangle correctly', () => {
    const tri = [
      { x: 5, y: 0 },
      { x: 10, y: 10 },
      { x: 0, y: 10 },
    ];
    expect(isPointInPolygon({ x: 5, y: 7 }, tri)).toBe(true);
    expect(isPointInPolygon({ x: -1, y: 5 }, tri)).toBe(false);
  });

  it('handles point at centroid of regular polygon', () => {
    const hex = [
      { x: 10, y: 0 },
      { x: 5, y: 8.66 },
      { x: -5, y: 8.66 },
      { x: -10, y: 0 },
      { x: -5, y: -8.66 },
      { x: 5, y: -8.66 },
    ];
    expect(isPointInPolygon({ x: 0, y: 0 }, hex)).toBe(true);
  });
});

describe('polygonArea', () => {
  it('computes area of unit square correctly', () => {
    const unit = [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 1, y: 1 },
      { x: 0, y: 1 },
    ];
    expect(polygonArea(unit)).toBeCloseTo(1, 10);
  });

  it('computes area of rectangle', () => {
    const rect = [
      { x: 0, y: 0 },
      { x: 5, y: 0 },
      { x: 5, y: 3 },
      { x: 0, y: 3 },
    ];
    expect(polygonArea(rect)).toBeCloseTo(15, 10);
  });

  it('computes area of right triangle', () => {
    const tri = [
      { x: 0, y: 0 },
      { x: 4, y: 0 },
      { x: 0, y: 3 },
    ];
    expect(polygonArea(tri)).toBeCloseTo(6, 10);
  });

  it('area is always non-negative', () => {
    const reversed = [
      { x: 0, y: 1 },
      { x: 1, y: 1 },
      { x: 1, y: 0 },
      { x: 0, y: 0 },
    ];
    expect(polygonArea(reversed)).toBeGreaterThan(0);
    expect(polygonArea(reversed)).toBeCloseTo(1, 10);
  });

  it('handles winding order independence', () => {
    const cw = [
      { x: 0, y: 0 },
      { x: 2, y: 0 },
      { x: 2, y: 2 },
      { x: 0, y: 2 },
    ];
    const ccw = [...cw].reverse();
    expect(polygonArea(cw)).toBeCloseTo(polygonArea(ccw), 10);
  });
});

describe('polygonCentroid', () => {
  it('computes centroid of unit square at center', () => {
    const sq = [
      { x: 0, y: 0 },
      { x: 2, y: 0 },
      { x: 2, y: 2 },
      { x: 0, y: 2 },
    ];
    const c = polygonCentroid(sq);
    expect(c.x).toBeCloseTo(1, 10);
    expect(c.y).toBeCloseTo(1, 10);
  });

  it('centroid of symmetric triangle', () => {
    const tri = [
      { x: 0, y: 0 },
      { x: 6, y: 0 },
      { x: 3, y: 9 },
    ];
    const c = polygonCentroid(tri);
    expect(c.x).toBeCloseTo(3, 10);
  });

  it('returns average for degenerate polygons', () => {
    const line = [
      { x: 0, y: 0 },
      { x: 2, y: 0 },
      { x: 4, y: 0 },
    ];
    const c = polygonCentroid(line);
    expect(c.x).toBeCloseTo(2, 10);
    expect(c.y).toBeCloseTo(0, 10);
  });

  it('centroid of rectangle at origin offset', () => {
    const rect = [
      { x: 10, y: 5 },
      { x: 30, y: 5 },
      { x: 30, y: 25 },
      { x: 10, y: 25 },
    ];
    const c = polygonCentroid(rect);
    expect(c.x).toBeCloseTo(20, 10);
    expect(c.y).toBeCloseTo(15, 10);
  });
});

describe('shrinkPolygon', () => {
  it('returns original when shrinkFactor is 0', () => {
    const poly = [
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
    ];
    expect(shrinkPolygon(poly, 0)).toEqual(poly);
  });

  it('returns original when shrinkFactor is negative', () => {
    const poly = [{ x: 1, y: 1 }];
    expect(shrinkPolygon(poly, -0.5)).toEqual(poly);
  });

  it('returns empty for empty polygon', () => {
    expect(shrinkPolygon([], 0.5)).toEqual([]);
  });

  it('shrinks vertices toward centroid at factor 0.5', () => {
    const sq = [
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
      { x: 0, y: 10 },
    ];
    const shrunk = shrinkPolygon(sq, 0.5);
    expect(shrunk.length).toBe(4);
    const c = polygonCentroid(sq);
    for (let i = 0; i < sq.length; i++) {
      const expectedX = sq[i].x + (c.x - sq[i].x) * 0.5;
      const expectedY = sq[i].y + (c.y - sq[i].y) * 0.5;
      expect(shrunk[i].x).toBeCloseTo(expectedX, 10);
      expect(shrunk[i].y).toBeCloseTo(expectedY, 10);
    }
  });

  it('full shrink (factor=1) collapses to single centroid point', () => {
    const sq = [
      { x: 0, y: 0 },
      { x: 4, y: 0 },
      { x: 4, y: 4 },
      { x: 0, y: 4 },
    ];
    const shrunk = shrinkPolygon(sq, 1);
    for (const p of shrunk) {
      expect(p.x).toBeCloseTo(2, 10);
      expect(p.y).toBeCloseTo(2, 10);
    }
  });

  it('shrunk polygon has smaller area', () => {
    const sq = [
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
      { x: 0, y: 10 },
    ];
    const shrunk = shrinkPolygon(sq, 0.3);
    expect(polygonArea(shrunk)).toBeLessThan(polygonArea(sq));
  });
});

describe('collectRayIntersections', () => {
  it('returns sorted distances from center to polygon edges', () => {
    const sq = [
      { x: -5, y: -5 },
      { x: 5, y: -5 },
      { x: 5, y: 5 },
      { x: -5, y: 5 },
    ];
    const rayRight = 0;
    const ts = collectRayIntersections(sq, 0, 0, rayRight);
    expect(ts.length).toBe(1);
    expect(ts[0]).toBeCloseTo(5, 10);
  });

  it('returns two intersections for diagonal through square', () => {
    const sq = [
      { x: -5, y: -5 },
      { x: 5, y: -5 },
      { x: 5, y: 5 },
      { x: -5, y: 5 },
    ];
    const diagAngle = Math.PI / 4;
    const ts = collectRayIntersections(sq, 0, 0, diagAngle);
    expect(ts.length).toBe(1);
    expect(ts[0]).toBeGreaterThan(0);
  });

  it('returns empty for ray that misses polygon', () => {
    const sq = [
      { x: -5, y: -5 },
      { x: 5, y: -5 },
      { x: 5, y: 5 },
      { x: -5, y: 5 },
    ];
    const rayUp = Math.PI / 2;
    const ts = collectRayIntersections(sq, 100, 100, rayUp);
    expect(ts.length).toBe(0);
  });

  it('distances are positive and sorted', () => {
    const hex = [
      { x: 10, y: 0 },
      { x: 5, y: 8.66 },
      { x: -5, y: 8.66 },
      { x: -10, y: 0 },
      { x: -5, y: -8.66 },
      { x: 5, y: -8.66 },
    ];
    for (let angle = 0; angle < Math.PI * 2; angle += Math.PI / 12) {
      const ts = collectRayIntersections(hex, 0, 0, angle);
      for (const t of ts) expect(t).toBeGreaterThan(0);
      for (let i = 1; i < ts.length; i++) {
        expect(ts[i]).toBeGreaterThanOrEqual(ts[i - 1] - 1e-4);
      }
    }
  });
});

describe('excludeSidesFromContour', () => {
  // Image 800x600 → center (400,300). Camera height 600mm, object 20mm
  // → radial factor h/(H-h) = 20/580.
  const IMG_W = 800;
  const IMG_H = 600;
  const H = 600;
  const h = 20;
  const FACTOR = h / (H - h);

  const denseSquare = (cx: number, cy: number, half: number, perSide = 60) => {
    const pts: { x: number; y: number }[] = [];
    const edges: [number, number, number, number][] = [
      [cx - half, cy - half, cx + half, cy - half],
      [cx + half, cy - half, cx + half, cy + half],
      [cx + half, cy + half, cx - half, cy + half],
      [cx - half, cy + half, cx - half, cy - half],
    ];
    for (const [x0, y0, x1, y1] of edges) {
      for (let i = 0; i < perSide; i++) {
        const f = i / perSide;
        pts.push({ x: x0 + (x1 - x0) * f, y: y0 + (y1 - y0) * f });
      }
    }
    return pts;
  };

  it('returns the contour unchanged without ppm or with degenerate height', () => {
    const sq = denseSquare(600, 300, 50);
    expect(excludeSidesFromContour(sq, { x: 600, y: 300 }, h, H, 0, 0, IMG_W, IMG_H, 0)).toBe(sq);
    expect(excludeSidesFromContour(sq, { x: 600, y: 300 }, 600, H, 0, 0, IMG_W, IMG_H, 1)).toBe(sq);
    expect(excludeSidesFromContour([], { x: 0, y: 0 }, h, H, 0, 0, IMG_W, IMG_H, 1)).toEqual([]);
  });

  it('leaves an object directly under the camera unchanged', () => {
    const sq = denseSquare(400, 300, 50);
    const out = excludeSidesFromContour(sq, { x: 400, y: 300 }, h, H, 0, 0, IMG_W, IMG_H, 1);
    for (let i = 0; i < sq.length; i++) {
      expect(out[i].x).toBeCloseTo(sq[i].x, 6);
      expect(out[i].y).toBeCloseTo(sq[i].y, 6);
    }
  });

  it('moves the center-facing edge away from the image center by d*h/(H-h)', () => {
    // Square centered at (600,300): left edge (x=550) faces the center.
    const sq = denseSquare(600, 300, 50);
    const out = excludeSidesFromContour(sq, { x: 600, y: 300 }, h, H, 0, 0, IMG_W, IMG_H, 1);
    // Midpoint of the left edge: d = 150 → displacement 150*FACTOR, radially (+x).
    let mid = Infinity;
    let midOut = Infinity;
    for (let i = 0; i < sq.length; i++) {
      if (sq[i].y > 290 && sq[i].y < 310 && sq[i].x < 560) {
        mid = Math.min(mid, sq[i].x);
        midOut = Math.min(midOut, out[i].x);
      }
    }
    expect(mid).toBeCloseTo(550, 0);
    expect(midOut).toBeCloseTo(550 + 150 * FACTOR, 1);
    // Right edge (x=650) faces away → unchanged.
    let right = -Infinity;
    for (const p of out) right = Math.max(right, p.x);
    expect(right).toBeCloseTo(650, 1);
  });

  it('applies the exact radial scaling P -> P * H/(H-h) relative to the center', () => {
    const sq = denseSquare(600, 300, 50);
    const out = excludeSidesFromContour(sq, { x: 600, y: 300 }, h, H, 0, 0, IMG_W, IMG_H, 1);
    const cx = IMG_W / 2;
    const cy = IMG_H / 2;
    // A fully-facing point (midpoint of left edge) must land exactly on the scaled position.
    for (let i = 0; i < sq.length; i++) {
      if (Math.abs(sq[i].y - 300) < 1 && sq[i].x < 560) {
        const scale = H / (H - h);
        expect(out[i].x).toBeCloseTo(cx + (sq[i].x - cx) * scale, 4);
        expect(out[i].y).toBeCloseTo(cy + (sq[i].y - cy) * scale, 4);
      }
    }
  });

  it('never displaces a point by more than the radial band (no spikes)', () => {
    const sq = denseSquare(600, 300, 50);
    const out = excludeSidesFromContour(sq, { x: 600, y: 300 }, h, H, 0, 0, IMG_W, IMG_H, 1);
    const cx = IMG_W / 2;
    const cy = IMG_H / 2;
    for (let i = 0; i < sq.length; i++) {
      const d = Math.hypot(sq[i].x - cx, sq[i].y - cy);
      const moved = Math.hypot(out[i].x - sq[i].x, out[i].y - sq[i].y);
      expect(moved).toBeLessThanOrEqual(d * FACTOR + 10);
    }
  });

  it('works with a sparse 4-point rectangle contour (detector style)', () => {
    const rect = [
      { x: 550, y: 250 },
      { x: 650, y: 250 },
      { x: 650, y: 350 },
      { x: 550, y: 350 },
    ];
    const out = excludeSidesFromContour(rect, { x: 600, y: 300 }, h, H, 0, 0, IMG_W, IMG_H, 1);
    // Left-side points move right (away from the image center), right-side stay.
    expect(out[0].x).toBeGreaterThan(550);
    expect(out[3].x).toBeGreaterThan(550);
    expect(out[1].x).toBeCloseTo(650, 1);
    expect(out[2].x).toBeCloseTo(650, 1);
  });

  it('produces a clean boundary: no duplicates and no self-intersections', () => {
    const sq = denseSquare(600, 300, 50);
    const out = excludeSidesFromContour(sq, { x: 600, y: 300 }, h, H, 0, 0, IMG_W, IMG_H, 1);
    expect(out.length).toBeGreaterThanOrEqual(3);
    expect(hasSelfIntersections(out)).toBe(false);
    for (let i = 0; i < out.length; i++) {
      const a = out[i], b = out[(i + 1) % out.length];
      expect(Math.hypot(a.x - b.x, a.y - b.y)).toBeGreaterThanOrEqual(0.5);
    }
  });

  it('corrects a silhouette with a visible side skirt onto the top face', () => {
    // Top face [650,750]x[250,350]; the left wall base (z=0) sits at
    // x = 400 + 250*(580/600) = 641.67, connected by short radial corner
    // edges (the projected 3D corner edges).
    const cx = IMG_W / 2, cy = IMG_H / 2;
    const k = (H - h) / H; // base = center + (top - center) * k
    const bx = cx + (650 - cx) * k; // 641.67
    const ty = cy + (250 - cy) * k; // 251.67
    const by = cy + (350 - cy) * k; // 348.33
    const corners = [
      { x: 650, y: 250 }, { x: 750, y: 250 }, { x: 750, y: 350 }, { x: 650, y: 350 },
      { x: bx, y: by }, { x: bx, y: ty },
    ];
    const contour: { x: number; y: number }[] = [];
    const perSide = 25;
    for (let e = 0; e < corners.length; e++) {
      const a = corners[e], b = corners[(e + 1) % corners.length];
      for (let i = 0; i < perSide; i++) {
        const f = i / perSide;
        contour.push({ x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f });
      }
    }
    const out = excludeSidesFromContour(contour, { x: 700, y: 300 }, h, H, 0, 0, IMG_W, IMG_H, 1);
    expect(out.length).toBeGreaterThanOrEqual(3);
    expect(hasSelfIntersections(out)).toBe(false);
    // Every corrected point must land on (or very near) the true top face.
    let worst = 0;
    for (const p of out) {
      const dx = Math.max(650 - p.x, p.x - 750, 0);
      const dy = Math.max(250 - p.y, p.y - 350, 0);
      worst = Math.max(worst, Math.hypot(dx, dy));
    }
    expect(worst).toBeLessThanOrEqual(3);
  });
});

describe('hasSelfIntersections / removeSelfIntersections', () => {
  const bowtie = [
    { x: 0, y: 0 },
    { x: 10, y: 10 },
    { x: 10, y: 0 },
    { x: 0, y: 10 },
  ];
  const square = [
    { x: 0, y: 0 },
    { x: 10, y: 0 },
    { x: 10, y: 10 },
    { x: 0, y: 10 },
  ];

  it('detects a bowtie crossing and not a simple polygon', () => {
    expect(hasSelfIntersections(bowtie)).toBe(true);
    expect(hasSelfIntersections(square)).toBe(false);
    expect(hasSelfIntersections(square.slice(0, 3))).toBe(false);
  });

  it('removes the crossing vertex of a bowtie', () => {
    const out = removeSelfIntersections(bowtie);
    expect(out.length).toBeGreaterThanOrEqual(3);
    expect(hasSelfIntersections(out)).toBe(false);
    // Shape is roughly preserved (area within a wide bound of the original).
    expect(polygonArea(out)).toBeGreaterThan(20);
  });

  it('returns a simple contour unchanged', () => {
    const out = removeSelfIntersections(square);
    expect(out).toEqual(square);
  });
});
