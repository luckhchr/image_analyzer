import type { SegmentStats, EvaluationResult, DetectionResult } from '../types/analysis';
import { rgbToHsl, rgbToLab, labToChroma, labToHue } from './color';
import { calculateMean, calculateStdDev } from './statistics';
import { isPointInPolygon, polygonArea } from './geometry';

function getMetricValue(segment: SegmentStats, metric: string): number {
  const seg = segment as any;
  const useCorrected = seg.corrected_lab;
  const lab = useCorrected ? seg.corrected_lab : segment.avg_lab;
  const hsl = segment.avg_hsl;

  switch (metric) {
    case 'L*': return lab.l;
    case 'a*': return lab.a;
    case 'b*': return lab.b;
    case 'C': return Math.sqrt(lab.a * lab.a + lab.b * lab.b);
    case 'h\u00b0': return (Math.atan2(lab.b, lab.a) * 180 / Math.PI + 360) % 360;
    case 'L': return hsl.l;
    default: return lab.l;
  }
}

function getSegmentCentroid(segment: SegmentStats): { x: number; y: number } {
  if (segment.polygon_points && segment.polygon_points.length > 0) {
    const pts = segment.polygon_points;
    return {
      x: pts.reduce((sum, p) => sum + p.x, 0) / pts.length,
      y: pts.reduce((sum, p) => sum + p.y, 0) / pts.length
    };
  }
  return {
    x: segment.x + segment.width / 2,
    y: segment.y + segment.height / 2
  };
}

export interface MinSegmentThreshold {
  /** 'absolute': area in px² of the original image. 'percent': % of nominal size. */
  mode: 'absolute' | 'percent';
  minAreaPx: number;
  /** 0–100. 0 = off. */
  minPercent: number;
}

/**
 * Whether a measured segment passes the min-size threshold.
 * Percent mode compares the measured (clipped) area against the segment's
 * nominal (unclipped, full defined size) area, so partially clipped edge
 * segments fall below it.
 */
export function passesMinSegmentThreshold(
  seg: { area: number; nominal_area?: number | null },
  threshold: MinSegmentThreshold,
): boolean {
  if (threshold.mode === 'percent') {
    if (threshold.minPercent <= 0) return true;
    const nominal = seg.nominal_area ?? 0;
    if (nominal <= 0) return true;
    return seg.area >= (threshold.minPercent / 100) * nominal;
  }
  if (threshold.minAreaPx <= 0) return true;
  return seg.area >= threshold.minAreaPx;
}

/**
 * Single choke point for min-segment filtering: drop failing segments and
 * any result left without segments. Areas must already be in the same
 * (original-image px²) space as the threshold.
 */
export function filterSmallSegments<T extends { segments: Array<{ area: number; nominal_area?: number | null }> }>(
  results: T[],
  threshold: MinSegmentThreshold,
): T[] {
  return results
    .map(r => ({ ...r, segments: r.segments.filter(s => passesMinSegmentThreshold(s, threshold)) }))
    .filter(r => r.segments.length > 0);
}

function computeCentersOfMass(
  results: EvaluationResult[],
  detections: DetectionResult[],
  metric: string
): EvaluationResult[] {
  return results.map(result => {
    const baseId = result.object_id.replace(/_line_\d+$/, '');
    const det = detections.find(d => d.object_id === baseId);
    if (!det || result.segments.length === 0) {
      return result;
    }

    const gc = det.centroid || {
      x: det.bounding_box.x + det.bounding_box.width / 2,
      y: det.bounding_box.y + det.bounding_box.height / 2
    };

    let sumX = 0, sumY = 0, sumW = 0;
    for (const seg of result.segments) {
      const centroid = getSegmentCentroid(seg);
      const value = getMetricValue(seg, metric);
      const area = seg.area > 0 ? seg.area : 1;
      sumX += centroid.x * value * area;
      sumY += centroid.y * value * area;
      sumW += value * area;
    }

    if (sumW === 0) {
      return result;
    }

    const com = { x: sumX / sumW, y: sumY / sumW };
    const distance = Math.sqrt((com.x - gc.x) ** 2 + (com.y - gc.y) ** 2);

    return {
      ...result,
      geometric_center: gc,
      center_of_mass: com,
      com_metric: metric,
      com_distance_px: distance
    };
  });
}

function calculateSegmentStats(
  ctx: CanvasRenderingContext2D,
  x: number, y: number, width: number, height: number,
  segmentIndex: number, objectId: string,
  roiPolygon?: { x: number; y: number }[] | null,
  innerRoiPolygon?: { x: number; y: number }[] | null,
  nominalArea?: number,
  mask?: (px: number, py: number) => boolean
): SegmentStats | null {
  const imageData = ctx.getImageData(x, y, width, height);
  const data = imageData.data;
  const hasROI = roiPolygon && roiPolygon.length > 0;
  const hasInner = innerRoiPolygon && innerRoiPolygon.length > 0;

  const isInRoi = (px: number, py: number): boolean => {
    if (!hasROI) return true;
    if (!isPointInPolygon({ x: px, y: py }, roiPolygon!)) return false;
    if (hasInner) return !isPointInPolygon({ x: px, y: py }, innerRoiPolygon!);
    return true;
  };

  const rgbValues: { r: number[], g: number[], b: number[] } = { r: [], g: [], b: [] };

  for (let i = 0; i < data.length; i += 4) {
    const px = x + (i / 4) % width;
    const py = y + Math.floor(i / 4 / width);
    if (!isInRoi(px, py)) continue;
    if (mask && !mask(px, py)) continue;
    rgbValues.r.push(data[i]);
    rgbValues.g.push(data[i + 1]);
    rgbValues.b.push(data[i + 2]);
  }

  const avgR = calculateMean(rgbValues.r);
  const avgG = calculateMean(rgbValues.g);
  const avgB = calculateMean(rgbValues.b);

  const stdR = calculateStdDev(rgbValues.r, avgR);
  const stdG = calculateStdDev(rgbValues.g, avgG);
  const stdB = calculateStdDev(rgbValues.b, avgB);

  const hslValues: { h: number[], s: number[], l: number[] } = { h: [], s: [], l: [] };
  const labValues: { l: number[], a: number[], b: number[] } = { l: [], a: [], b: [] };

  for (let i = 0; i < data.length; i += 4) {
    const px = x + (i / 4) % width;
    const py = y + Math.floor(i / 4 / width);
    if (!isInRoi(px, py)) continue;
    if (mask && !mask(px, py)) continue;
    const [h, s, l] = rgbToHsl(data[i], data[i + 1], data[i + 2]);
    hslValues.h.push(h);
    hslValues.s.push(s);
    hslValues.l.push(l);

    const labVal = rgbToLab(data[i], data[i + 1], data[i + 2]);
    labValues.l.push(labVal.l);
    labValues.a.push(labVal.a);
    labValues.b.push(labVal.b);
  }

  const meanHSL = {
    h: calculateMean(hslValues.h),
    s: calculateMean(hslValues.s),
    l: calculateMean(hslValues.l)
  };

  const meanLAB = {
    l: calculateMean(labValues.l),
    a: calculateMean(labValues.a),
    b: calculateMean(labValues.b)
  };

  const stdHSL = {
    h: calculateStdDev(hslValues.h, meanHSL.h),
    s: calculateStdDev(hslValues.s, meanHSL.s),
    l: calculateStdDev(hslValues.l, meanHSL.l)
  };

  const stdLAB = {
    l: calculateStdDev(labValues.l, meanLAB.l),
    a: calculateStdDev(labValues.a, meanLAB.a),
    b: calculateStdDev(labValues.b, meanLAB.b)
  };

  const validPixelCount = rgbValues.r.length;
  if (validPixelCount === 0) {
    return null;
  }

  return {
    segment_id: `${objectId}_seg_${segmentIndex}`,
    x, y, width, height,
    area: validPixelCount,
    nominal_area: nominalArea,
    avg_rgb: { r: Math.round(avgR), g: Math.round(avgG), b: Math.round(avgB) },
    avg_hsl: { h: Math.round(meanHSL.h), s: Math.round(meanHSL.s), l: Math.round(meanHSL.l) },
    avg_lab: { l: Math.round(meanLAB.l * 10) / 10, a: Math.round(meanLAB.a * 10) / 10, b: Math.round(meanLAB.b * 10) / 10 },
    avg_cielch: { l: Math.round(meanLAB.l * 10) / 10, c: Math.round(labToChroma(meanLAB.a, meanLAB.b) * 10) / 10, h: Math.round(labToHue(meanLAB.a, meanLAB.b) * 10) / 10 },
    std_rgb: { r: Math.round(stdR * 100) / 100, g: Math.round(stdG * 100) / 100, b: Math.round(stdB * 100) / 100 },
    std_hsl: { h: Math.round(stdHSL.h * 100) / 100, s: Math.round(stdHSL.s * 100) / 100, l: Math.round(stdHSL.l * 100) / 100 },
    std_lab: { l: Math.round(stdLAB.l * 100) / 100, a: Math.round(stdLAB.a * 100) / 100, b: Math.round(stdLAB.b * 100) / 100 }
  };
}

function calculatePolygonSegmentStats(
  ctx: CanvasRenderingContext2D,
  polygon: { x: number, y: number }[],
  segmentIndex: number, objectId: string,
  innerRoiPolygon?: { x: number, y: number }[] | null,
  mask?: (px: number, py: number) => boolean
): SegmentStats {
  const hasInner = innerRoiPolygon && innerRoiPolygon.length > 0;
  const bbX = Math.max(0, Math.floor(Math.min(...polygon.map(p => p.x))));
  const bbY = Math.max(0, Math.floor(Math.min(...polygon.map(p => p.y))));
  const bbW = Math.ceil(Math.max(...polygon.map(p => p.x))) - bbX;
  const bbH = Math.ceil(Math.max(...polygon.map(p => p.y))) - bbY;

  if (bbW <= 0 || bbH <= 0) {
    return {
      segment_id: `${objectId}_seg_${segmentIndex}`,
      x: bbX, y: bbY, width: 0, height: 0, area: 0,
      nominal_area: Math.round(polygonArea(polygon)),
      avg_rgb: { r: 0, g: 0, b: 0 },
      avg_hsl: { h: 0, s: 0, l: 0 },
      avg_lab: { l: 0, a: 0, b: 0 },
      avg_cielch: { l: 0, c: 0, h: 0 },
      std_rgb: { r: 0, g: 0, b: 0 },
      std_hsl: { h: 0, s: 0, l: 0 },
      std_lab: { l: 0, a: 0, b: 0 },
      polygon_points: polygon
    };
  }

  const imageData = ctx.getImageData(bbX, bbY, bbW, bbH);
  const data = imageData.data;

  const rgbValues: { r: number[], g: number[], b: number[] } = { r: [], g: [], b: [] };

  for (let py = 0; py < bbH; py++) {
    for (let px = 0; px < bbW; px++) {
      const idx = (py * bbW + px) * 4;
      const worldX = bbX + px;
      const worldY = bbY + py;
      if (!isPointInPolygon({ x: worldX, y: worldY }, polygon)) continue;
      if (hasInner && isPointInPolygon({ x: worldX, y: worldY }, innerRoiPolygon!)) continue;
      if (mask && !mask(worldX, worldY)) continue;
      rgbValues.r.push(data[idx]);
      rgbValues.g.push(data[idx + 1]);
      rgbValues.b.push(data[idx + 2]);
    }
  }

  if (rgbValues.r.length === 0) {
    return {
      segment_id: `${objectId}_seg_${segmentIndex}`,
      x: bbX, y: bbY, width: bbW, height: bbH, area: 0,
      nominal_area: Math.round(polygonArea(polygon)),
      avg_rgb: { r: 0, g: 0, b: 0 },
      avg_hsl: { h: 0, s: 0, l: 0 },
      avg_lab: { l: 0, a: 0, b: 0 },
      avg_cielch: { l: 0, c: 0, h: 0 },
      std_rgb: { r: 0, g: 0, b: 0 },
      std_hsl: { h: 0, s: 0, l: 0 },
      std_lab: { l: 0, a: 0, b: 0 },
      polygon_points: polygon
    };
  }

  const avgR = calculateMean(rgbValues.r);
  const avgG = calculateMean(rgbValues.g);
  const avgB = calculateMean(rgbValues.b);

  const stdR = calculateStdDev(rgbValues.r, avgR);
  const stdG = calculateStdDev(rgbValues.g, avgG);
  const stdB = calculateStdDev(rgbValues.b, avgB);

  const hslValues: { h: number[], s: number[], l: number[] } = { h: [], s: [], l: [] };
  const labValues: { l: number[], a: number[], b: number[] } = { l: [], a: [], b: [] };

  for (let i = 0; i < rgbValues.r.length; i++) {
    const [h, s, l] = rgbToHsl(rgbValues.r[i], rgbValues.g[i], rgbValues.b[i]);
    hslValues.h.push(h);
    hslValues.s.push(s);
    hslValues.l.push(l);
    const labVal = rgbToLab(rgbValues.r[i], rgbValues.g[i], rgbValues.b[i]);
    labValues.l.push(labVal.l);
    labValues.a.push(labVal.a);
    labValues.b.push(labVal.b);
  }

  const meanHSL = { h: calculateMean(hslValues.h), s: calculateMean(hslValues.s), l: calculateMean(hslValues.l) };
  const meanLAB = { l: calculateMean(labValues.l), a: calculateMean(labValues.a), b: calculateMean(labValues.b) };
  const stdHSL = { h: calculateStdDev(hslValues.h, meanHSL.h), s: calculateStdDev(hslValues.s, meanHSL.s), l: calculateStdDev(hslValues.l, meanHSL.l) };
  const stdLAB = { l: calculateStdDev(labValues.l, meanLAB.l), a: calculateStdDev(labValues.a, meanLAB.a), b: calculateStdDev(labValues.b, meanLAB.b) };

  return {
    segment_id: `${objectId}_seg_${segmentIndex}`,
    x: bbX, y: bbY, width: bbW, height: bbH,
    // Measured = ROI-clipped pixel count (parity with the server re-sampling);
    // nominal = full unclipped polygon size, for the min-size % threshold.
    area: rgbValues.r.length,
    nominal_area: Math.round(polygonArea(polygon)),
    avg_rgb: { r: Math.round(avgR), g: Math.round(avgG), b: Math.round(avgB) },
    avg_hsl: { h: Math.round(meanHSL.h), s: Math.round(meanHSL.s), l: Math.round(meanHSL.l) },
    avg_lab: { l: Math.round(meanLAB.l * 10) / 10, a: Math.round(meanLAB.a * 10) / 10, b: Math.round(meanLAB.b * 10) / 10 },
    avg_cielch: { l: Math.round(meanLAB.l * 10) / 10, c: Math.round(labToChroma(meanLAB.a, meanLAB.b) * 10) / 10, h: Math.round(labToHue(meanLAB.a, meanLAB.b) * 10) / 10 },
    std_rgb: { r: Math.round(stdR * 100) / 100, g: Math.round(stdG * 100) / 100, b: Math.round(stdB * 100) / 100 },
    std_hsl: { h: Math.round(stdHSL.h * 100) / 100, s: Math.round(stdHSL.s * 100) / 100, l: Math.round(stdHSL.l * 100) / 100 },
    std_lab: { l: Math.round(stdLAB.l * 100) / 100, a: Math.round(stdLAB.a * 100) / 100, b: Math.round(stdLAB.b * 100) / 100 },
    polygon_points: polygon
  };
}

export {
  getMetricValue,
  getSegmentCentroid,
  computeCentersOfMass,
  calculateSegmentStats,
  calculatePolygonSegmentStats
};
