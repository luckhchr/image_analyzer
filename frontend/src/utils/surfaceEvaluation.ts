import type { SurfaceRegionStats, SurfaceRegionKind, DetectionResult, EvaluationConfig } from '../types/analysis';
import { rgbToHsl, rgbToLab, labToChroma, labToHue } from './color';
import { calculateMean, calculateStdDev } from './statistics';
import { computeCrackMask } from './crackDetection';
import { generateRadial13Segments, generateCircleSpotSegments } from './segmentation';
import { calculateSegmentStats, calculatePolygonSegmentStats } from './evaluation';
import { isPointInPolygon, polygonCentroid, collectRayIntersections } from './geometry';

type Pixel = [number, number, number];

/** Build the full stat set (avg + std for RGB / HSL / LAB / CIELCh) from pixels. */
function statsFromPixels(pixels: Pixel[], areaOriginal: number): SurfaceRegionStats | null {
  if (pixels.length === 0) return null;

  const r = pixels.map((p) => p[0]);
  const g = pixels.map((p) => p[1]);
  const b = pixels.map((p) => p[2]);

  const avgR = calculateMean(r);
  const avgG = calculateMean(g);
  const avgB = calculateMean(b);
  const stdR = calculateStdDev(r, avgR);
  const stdG = calculateStdDev(g, avgG);
  const stdB = calculateStdDev(b, avgB);

  const hslH: number[] = [], hslS: number[] = [], hslL: number[] = [];
  const labL: number[] = [], labA: number[] = [], labB: number[] = [];
  for (const [pr, pg, pb] of pixels) {
    const [h, s, l] = rgbToHsl(pr, pg, pb);
    hslH.push(h); hslS.push(s); hslL.push(l);
    const lab = rgbToLab(pr, pg, pb);
    labL.push(lab.l); labA.push(lab.a); labB.push(lab.b);
  }

  const meanHSL = { h: calculateMean(hslH), s: calculateMean(hslS), l: calculateMean(hslL) };
  const meanLAB = { l: calculateMean(labL), a: calculateMean(labA), b: calculateMean(labB) };
  const stdHSL = { h: calculateStdDev(hslH, meanHSL.h), s: calculateStdDev(hslS, meanHSL.s), l: calculateStdDev(hslL, meanHSL.l) };
  const stdLAB = { l: calculateStdDev(labL, meanLAB.l), a: calculateStdDev(labA, meanLAB.a), b: calculateStdDev(labB, meanLAB.b) };

  return {
    region: 'full', // overwritten by caller
    area: Math.round(areaOriginal),
    avg_rgb: { r: Math.round(avgR), g: Math.round(avgG), b: Math.round(avgB) },
    avg_hsl: { h: Math.round(meanHSL.h), s: Math.round(meanHSL.s), l: Math.round(meanHSL.l) },
    avg_lab: { l: Math.round(meanLAB.l * 10) / 10, a: Math.round(meanLAB.a * 10) / 10, b: Math.round(meanLAB.b * 10) / 10 },
    avg_cielch: { l: Math.round(meanLAB.l * 10) / 10, c: Math.round(labToChroma(meanLAB.a, meanLAB.b) * 10) / 10, h: Math.round(labToHue(meanLAB.a, meanLAB.b) * 10) / 10 },
    std_rgb: { r: Math.round(stdR * 100) / 100, g: Math.round(stdG * 100) / 100, b: Math.round(stdB * 100) / 100 },
    std_hsl: { h: Math.round(stdHSL.h * 100) / 100, s: Math.round(stdHSL.s * 100) / 100, l: Math.round(stdHSL.l * 100) / 100 },
    std_lab: { l: Math.round(stdLAB.l * 100) / 100, a: Math.round(stdLAB.a * 100) / 100, b: Math.round(stdLAB.b * 100) / 100 },
  };
}

/**
 * Evaluate the three surface regions of an ROI (full / normal-browned / crack).
 *
 * `data` is the pixel data for the ROI bounding box at the evaluation canvas
 * resolution. The crack mask is derived with the same relative rule as the
 * overlay (L* > per-ROI median + delta, denoised, kept regions >= minAreaPx),
 * then each in-contour pixel is bucketed: full = all, crack = masked, normal-
 * browned = the rest. Areas are returned in original-image px² (scaled by
 * invScale²). Empty regions are omitted (full always present when non-empty).
 */
export function computeSurfaceBreakdown(
  data: Uint8ClampedArray,
  bbW: number,
  bbH: number,
  contour: { x: number; y: number }[],
  bboxX: number,
  bboxY: number,
  delta: number,
  minAreaPxScaled: number,
  invScale: number,
): SurfaceRegionStats[] {
  if (bbW <= 0 || bbH <= 0) return [];

  const { mask, inContour } = computeCrackMask(data, bbW, bbH, contour, bboxX, bboxY, delta, minAreaPxScaled);

  const full: Pixel[] = [];
  const baked: Pixel[] = [];
  const crack: Pixel[] = [];

  for (let py = 0; py < bbH; py++) {
    for (let px = 0; px < bbW; px++) {
      const i = py * bbW + px;
      if (!inContour[i]) continue;
      const o = i * 4;
      const p: Pixel = [data[o], data[o + 1], data[o + 2]];
      full.push(p);
      if (mask[i]) crack.push(p);
      else baked.push(p);
    }
  }

  const areaScale = invScale * invScale;
  const regions: SurfaceRegionStats[] = [];

  const add = (kind: SurfaceRegionKind, pixels: Pixel[]) => {
    const stats = statsFromPixels(pixels, pixels.length * areaScale);
    if (stats) regions.push({ ...stats, region: kind });
  };

  add('full', full);
  add('normal_browned', baked);
  add('crack', crack);

  return regions;
}

/**
 * Evaluate the two surface sub-regions of a detection — **crack** and
 * **normal-minus-crack** — using the SAME active segmentation as the main
 * evaluation, but restricted to each region's pixels. (The "normal" whole-object
 * result is already produced by the main loop, so it is not repeated here.)
 * Returns one result object per non-empty region, in the same (scaled-canvas)
 * coordinate space as `det` — so the caller can push them into the results array
 * and let unscale/filter/LUT/classification/CoM treat them exactly like normal
 * objects. `scale` is the evaluation downscale factor; it rescales the crack
 * min-area to the reduced-resolution grid (matching the overlay).
 */
export async function evaluateSurfaceRegions(
  ctx: CanvasRenderingContext2D,
  det: DetectionResult,
  config: EvaluationConfig,
  calibration: { activePixelsPerMm: number },
  crackSettings: { delta: number; minAreaPx: number },
  scale: number,
): Promise<{ object_id: string; segments: any[] }[]> {
  const bbox = det.bounding_box;
  const contour = (det.contour_points && det.contour_points.length > 0) ? det.contour_points : [
    { x: bbox.x, y: bbox.y },
    { x: bbox.x + bbox.width, y: bbox.y },
    { x: bbox.x + bbox.width, y: bbox.y + bbox.height },
    { x: bbox.x, y: bbox.y + bbox.height },
  ];
  // Integer ROI origin/size aligned with the (possibly fractional) bbox used to
  // place grid cells, so mask indices line up with the pixels actually sampled.
  let bbX = Math.floor(bbox.x);
  let bbY = Math.floor(bbox.y);
  let bbW = Math.max(1, Math.ceil(bbox.width));
  let bbH = Math.max(1, Math.ceil(bbox.height));
  // Clamp to the canvas so getImageData never returns a shorter buffer than the
  // grid we tell computeCrackMask about (mirrors the overlay). Out-of-bounds reads
  // would yield NaN L* values and an empty crack mask.
  bbX = Math.max(0, Math.min(bbX, ctx.canvas.width - 1));
  bbY = Math.max(0, Math.min(bbY, ctx.canvas.height - 1));
  bbW = Math.min(bbW, ctx.canvas.width - bbX);
  bbH = Math.min(bbH, ctx.canvas.height - bbY);
  if (bbW <= 0 || bbH <= 0) return [];

  // Crack mask + in-contour flag over the ROI bbox (scaled-canvas space). The
  // min-area is rescaled to the reduced-resolution grid so cracks aren't dropped.
  const imageData = ctx.getImageData(bbX, bbY, bbW, bbH);
  const minAreaScaled = Math.max(1, Math.round(crackSettings.minAreaPx * scale * scale));
  const { mask: crackMask, inContour } = computeCrackMask(
    imageData.data, bbW, bbH, contour, bbX, bbY, crackSettings.delta, minAreaScaled,
  );

  // Run the active segmentation once per region, restricted to that region's pixels.
  const runSegmentation = async (mask: (px: number, py: number) => boolean): Promise<any[]> => {
    const segments: any[] = [];

    if (config.segmentation_type === 'radial_13') {
      const cx = det.centroid?.x ?? (bbox.x + bbox.width / 2);
      const cy = det.centroid?.y ?? (bbox.y + bbox.height / 2);
      const shrink = config.radial_shrink ?? 0.0;
      const polys = generateRadial13Segments(contour, cx, cy, shrink);
      let idx = 0;
      for (const poly of polys) {
        if (poly.length < 3) continue;
        segments.push(calculatePolygonSegmentStats(ctx, poly, idx++, det.object_id, undefined, mask));
      }

    } else if (config.segmentation_type === 'circle_spot') {
      const diameter = config.circle_diameter ?? 20;
      const spacingVal = config.circle_spacing ?? 50;
      const borderOffset = config.circle_border_offset ?? 20;
      const unit = (config.segment_size_unit === 'mm' && calibration.activePixelsPerMm > 0) ? 'mm' : 'px';
      const diameterPx = unit === 'mm' ? diameter * calibration.activePixelsPerMm : diameter;
      const spacingPx = unit === 'mm' ? spacingVal * calibration.activePixelsPerMm : spacingVal;
      const borderOffsetPx = unit === 'mm' ? borderOffset * calibration.activePixelsPerMm : borderOffset;
      const polys = generateCircleSpotSegments(contour, diameterPx / 2, spacingPx, borderOffsetPx);
      let idx = 0;
      for (const poly of polys) {
        if (poly.length < 3) continue;
        segments.push(calculatePolygonSegmentStats(ctx, poly, idx++, det.object_id, undefined, mask));
      }

    } else if (config.segmentation_type === 'diametral_line') {
      const innerRoi = det.inner_contour_points && det.inner_contour_points.length > 0 ? det.inner_contour_points : null;
      const lineCount = config.diametral_line_count ?? 12;
      const angleBetweenLines = config.diametral_angle ?? 15;
      const segsPerLine = config.diametral_segments_per_line ?? 128;
      const halfAngleRad = (angleBetweenLines * Math.PI) / 180;
      const center = polygonCentroid(contour);

      for (let li = 0; li < lineCount; li++) {
        const angle = li * halfAngleRad;
        const cosA = Math.cos(angle);
        const sinA = Math.sin(angle);
        const rayHits = collectRayIntersections(contour, center.x, center.y, angle);
        const oppositeHits = collectRayIntersections(contour, center.x, center.y, angle + Math.PI);
        if (rayHits.length === 0 || oppositeHits.length === 0) continue;

        const forwardT = Math.max(...rayHits);
        const backwardT = Math.max(...oppositeHits);
        const p1 = { x: center.x + forwardT * cosA, y: center.y + forwardT * sinA };
        const p2 = { x: center.x - backwardT * cosA, y: center.y - backwardT * sinA };
        const lineLen = Math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2);
        if (lineLen < 2) continue;

        const segSize = lineLen / segsPerLine;
        const perpX = -sinA;
        const perpY = cosA;
        for (let j = 0; j < segsPerLine; j++) {
          const t = (j + 0.5) / segsPerLine;
          const scx = p2.x + (p1.x - p2.x) * t;
          const scy = p2.y + (p1.y - p2.y) * t;
          const half = segSize / 2;
          const segPoly = [
            { x: scx - cosA * half + perpX * half, y: scy - sinA * half + perpY * half },
            { x: scx + cosA * half + perpX * half, y: scy + sinA * half + perpY * half },
            { x: scx + cosA * half - perpX * half, y: scy - sinA * half - perpY * half },
            { x: scx - cosA * half - perpX * half, y: scy - sinA * half - perpY * half },
          ];
          const stats = calculatePolygonSegmentStats(ctx, segPoly, j, `${det.object_id}_line_${li + 1}`, innerRoi, mask);
          if (stats) segments.push(stats);
        }
      }

    } else {
      // Square grid segmentation.
      const hasROI = det.contour_points && det.contour_points.length > 0;
      const roiPolygon = hasROI ? det.contour_points : null;
      const innerRoi = det.inner_contour_points && det.inner_contour_points.length > 0 ? det.inner_contour_points : null;
      const unit = (config.segment_size_unit === 'mm' && calibration.activePixelsPerMm > 0) ? 'mm' : 'px';
      const segWidthPx = unit === 'mm' ? config.segment_size.width * calibration.activePixelsPerMm : config.segment_size.width;
      const segHeightPx = unit === 'mm' ? config.segment_size.height * calibration.activePixelsPerMm : config.segment_size.height;
      const cols = Math.ceil(bbox.width / segWidthPx);
      const rows = Math.ceil(bbox.height / segHeightPx);
      if (cols === 0 || rows === 0) return [];

      const inRoi = (pt: { x: number; y: number }): boolean => {
        if (!hasROI || !roiPolygon) return true;
        if (!isPointInPolygon(pt, roiPolygon)) return false;
        if (innerRoi) return !isPointInPolygon(pt, innerRoi);
        return true;
      };

      let idx = 0;
      for (let row = 0; row < rows; row++) {
        for (let col = 0; col < cols; col++) {
          const segX = bbox.x + col * segWidthPx;
          const segY = bbox.y + row * segHeightPx;
          const aw = Math.min(segWidthPx, bbox.width - (col * segWidthPx));
          const ah = Math.min(segHeightPx, bbox.height - (row * segHeightPx));
          if (hasROI && roiPolygon) {
            const c = [
              { x: segX, y: segY }, { x: segX + aw, y: segY },
              { x: segX, y: segY + ah }, { x: segX + aw, y: segY + ah },
            ];
            const anyInside = inRoi({ x: segX + aw / 2, y: segY + ah / 2 }) || c.some((p) => inRoi(p));
            if (!anyInside) continue;
          }
          const stats = calculateSegmentStats(ctx, segX, segY, aw, ah, idx++, det.object_id, roiPolygon || undefined, innerRoi || undefined, segWidthPx * segHeightPx, mask);
          if (stats) segments.push(stats);
        }
      }
    }

    // Yield periodically so large grids don't block the UI across 3 regions.
    await new Promise((resolve) => setTimeout(resolve, 0));
    return segments;
  };

  const regionPredicates: [string, (i: number) => boolean][] = [
    ['non_crack', (i) => inContour[i] === 1 && crackMask[i] === 0],
    ['crack', (i) => crackMask[i] === 1],
  ];

  const objs: { object_id: string; segments: any[] }[] = [];
  for (const [region, pred] of regionPredicates) {
    const mask = (px: number, py: number): boolean => {
      // px/py arrive fractional (scaled bbox origin) — floor to the integer canvas
      // pixel that getImageData actually reads before indexing into the region arrays.
      const lx = Math.floor(px) - bbX;
      const ly = Math.floor(py) - bbY;
      if (lx < 0 || ly < 0 || lx >= bbW || ly >= bbH) return false;
      return pred(ly * bbW + lx);
    };
    const segs = await runSegmentation(mask);
    if (segs.length > 0) {
      objs.push({ object_id: `${det.object_id}_surface_${region}`, segments: segs });
    }
  }
  return objs;
}
