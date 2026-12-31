import { describe, it, expect } from 'vitest';
import { computeSurfaceBreakdown, evaluateSurfaceRegions } from '../utils/surfaceEvaluation';
import type { DetectionResult, EvaluationConfig } from '../types/analysis';

// 8x8 ROI: left half black (L*≈0), right half white (L*≈100). Contour = full
// bbox so every pixel is in-contour. Median L* ≈ 50, threshold ≈ 50 + delta,
// so the white half becomes crack and the black half stays normal-browned.
function makeSplitBuffer(w: number, h: number): Uint8ClampedArray {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const v = x >= w / 2 ? 255 : 0;
      data[i] = v;
      data[i + 1] = v;
      data[i + 2] = v;
      data[i + 3] = 255;
    }
  }
  return data;
}

describe('computeSurfaceBreakdown', () => {
  it('splits in-contour pixels into full / normal-browned / crack with scaled areas', () => {
    const w = 8, h = 8;
    const contour = [
      { x: 0, y: 0 }, { x: w, y: 0 }, { x: w, y: h }, { x: 0, y: h },
    ];
    const invScale = 2; // area scale factor = 4
    const res = computeSurfaceBreakdown(makeSplitBuffer(w, h), w, h, contour, 0, 0, 8, 1, invScale);

    expect(res.map(r => r.region)).toEqual(['full', 'normal_browned', 'crack']);

    const full = res[0];
    const baked = res[1];
    const crack = res[2];

    // All 64 in-contour pixels -> full area scaled by invScale².
    expect(full.area).toBe(w * h * invScale * invScale);
    // Both a bright (crack) and dark (baked) region exist.
    expect(crack.area).toBeGreaterThan(0);
    expect(baked.area).toBeGreaterThan(0);
    // Every in-contour pixel is exactly one of baked or crack.
    expect(full.area).toBe(baked.area + crack.area);
  });

  it('returns an empty breakdown for a degenerate bbox', () => {
    const res = computeSurfaceBreakdown(new Uint8ClampedArray(0), 0, 0, [], 0, 0, 8, 1, 1);
    expect(res).toEqual([]);
  });

  it('omits the crack region when no pixel exceeds the threshold', () => {
    // Uniform dark buffer -> nothing is brighter than median + delta.
    const w = 4, h = 4;
    const data = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      data[i * 4] = 10;
      data[i * 4 + 1] = 12;
      data[i * 4 + 2] = 14;
      data[i * 4 + 3] = 255;
    }
    const contour = [
      { x: 0, y: 0 }, { x: w, y: 0 }, { x: w, y: h }, { x: 0, y: h },
    ];
    const res = computeSurfaceBreakdown(data, w, h, contour, 0, 0, 8, 1, 1);
    expect(res.map(r => r.region)).toEqual(['full', 'normal_browned']);
    // full == baked (no crack pixels)
    expect(res[0].area).toBe(res[1].area);
  });
});

// Mock canvas whose getImageData slices a master split image (left dark / right
// bright), so per-cell reads return spatially-consistent pixels.
function makeMockCtx(masterW: number, masterH: number): CanvasRenderingContext2D {
  const master = new Uint8ClampedArray(masterW * masterH * 4);
  for (let y = 0; y < masterH; y++) {
    for (let x = 0; x < masterW; x++) {
      const i = (y * masterW + x) * 4;
      // Dark-majority split so the ROI median sits in the dark cluster and the
      // bright minority reads as "crack" (L* > median + delta).
      const v = x >= masterW * 0.6 ? 240 : 30;
      master[i] = v; master[i + 1] = v; master[i + 2] = v; master[i + 3] = 255;
    }
  }
  return {
    canvas: { width: masterW, height: masterH },
    getImageData(x: number, y: number, w: number, h: number) {
      const sx = Math.max(0, Math.floor(x));
      const sy = Math.max(0, Math.floor(y));
      const sw = Math.max(0, Math.min(w, masterW - sx));
      const sh = Math.max(0, Math.min(h, masterH - sy));
      const out = new Uint8ClampedArray(sw * sh * 4);
      for (let yy = 0; yy < sh; yy++) {
        for (let xx = 0; xx < sw; xx++) {
          const si = ((sy + yy) * masterW + (sx + xx)) * 4;
          const di = (yy * sw + xx) * 4;
          out[di] = master[si]; out[di + 1] = master[si + 1]; out[di + 2] = master[si + 2]; out[di + 3] = 255;
        }
      }
      return { data: out, width: sw, height: sh };
    },
  } as unknown as CanvasRenderingContext2D;
}

describe('evaluateSurfaceRegions', () => {
  it('returns non-empty crack + non-crack objects for a fractional (scaled) bbox in grid mode', async () => {
    const ctx = makeMockCtx(100, 80);
    // Fractional origin reproduces the scaled-canvas case that previously broke
    // integer region-array indexing and yielded zero segments.
    const bb = { x: 10.7, y: 5.3, width: 80, height: 60 };
    const det = {
      object_id: 'obj_0',
      bounding_box: bb,
      contour_points: [
        { x: bb.x, y: bb.y }, { x: bb.x + bb.width, y: bb.y },
        { x: bb.x + bb.width, y: bb.y + bb.height }, { x: bb.x, y: bb.y + bb.height },
      ],
    } as unknown as DetectionResult;

    const config = {
      segmentation_type: 'square_grid',
      segment_size: { width: 20, height: 20 },
      segment_size_unit: 'px',
      min_segment_area: 0,
      min_segment_mode: 'absolute',
      min_segment_percent: 0,
    } as EvaluationConfig;

    const objs = await evaluateSurfaceRegions(ctx, det, config, { activePixelsPerMm: 1 }, { delta: 8, minAreaPx: 500 }, 1);

    // Both regions must be present and carry segments (regression: was [] before).
    expect(objs.map(o => o.object_id)).toEqual(['obj_0_surface_non_crack', 'obj_0_surface_crack']);
    for (const o of objs) {
      expect(o.segments.length).toBeGreaterThan(0);
    }
    // The crack region is the brighter half -> higher mean L* than non-crack.
    const avgL = (o: { segments: any[] }) => o.segments.reduce((s, seg) => s + seg.avg_lab.l, 0) / o.segments.length;
    expect(avgL(objs[1])).toBeGreaterThan(avgL(objs[0]));
  });
});
