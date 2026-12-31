import type { DetectionResult, ClassificationConfig, PixelSegmentationResult } from '../types/analysis';
import { rgbToLab, labToChroma, labToHue } from './color';
import { computeChannelStats } from './pixelStatistics';
import { isPointInPolygon } from './geometry';
import { buildEvalVars, evaluateCondition } from '../classification/evalCondition';
import { buildHistogram } from './histogram';

interface PixelData {
  r: number; g: number; b: number;
  lab_l: number; lab_a: number; lab_b: number;
  cielch_c: number; cielch_h: number;
}

function getMetricValue(metric: string, pixel: PixelData): number {
  switch (metric) {
    case 'L*': return pixel.lab_l;
    case 'a*': return pixel.lab_a;
    case 'b*': return pixel.lab_b;
    case 'C': return pixel.cielch_c;
    case 'h°': return pixel.cielch_h;
    case 'R': return pixel.r;
    case 'G': return pixel.g;
    case 'B': return pixel.b;
    default: return pixel.lab_l;
  }
}

function evalPixelClassification(
  lab: { l: number; a: number; b: number },
  rgb: { r: number; g: number; b: number },
  rules: ClassificationConfig['rules']
): string | null {
  if (!rules) return null;
  for (const rule of rules) {
    const vars = buildEvalVars(lab, rgb);
    if (evaluateCondition(rule.conditions, vars)) {
      return rule.name;
    }
  }
  return null;
}

interface ProgressCallback {
  (progress: number): void;
}

export async function runPixelAnalysis(
  ctx: CanvasRenderingContext2D,
  detections: DetectionResult[],
  classConfig: ClassificationConfig | null,
  metricVariable: string,
  binCount: number,
  onProgress?: ProgressCallback
): Promise<PixelSegmentationResult[]> {
  const results: PixelSegmentationResult[] = [];
  const totalDetections = detections.length;

  for (let detIdx = 0; detIdx < totalDetections; detIdx++) {
    const det = detections[detIdx];
    const contour = det.contour_points && det.contour_points.length > 0
      ? det.contour_points
      : [
          { x: det.bounding_box.x, y: det.bounding_box.y },
          { x: det.bounding_box.x + det.bounding_box.width, y: det.bounding_box.y },
          { x: det.bounding_box.x + det.bounding_box.width, y: det.bounding_box.y + det.bounding_box.height },
          { x: det.bounding_box.x, y: det.bounding_box.y + det.bounding_box.height },
        ];

    const bbX = Math.max(0, Math.floor(Math.min(...contour.map(p => p.x))));
    const bbY = Math.max(0, Math.floor(Math.min(...contour.map(p => p.y))));
    const bbW = Math.ceil(Math.max(...contour.map(p => p.x))) - bbX;
    const bbH = Math.ceil(Math.max(...contour.map(p => p.y))) - bbY;

    if (bbW <= 0 || bbH <= 0) continue;

    const imageData = ctx.getImageData(bbX, bbY, bbW, bbH);
    const data = imageData.data;

    const rValues: number[] = [];
    const gValues: number[] = [];
    const bValues: number[] = [];
    const labLValues: number[] = [];
    const labAValues: number[] = [];
    const labBValues: number[] = [];
    const cielchCValues: number[] = [];
    const cielchHValues: number[] = [];
    const metricValues: number[] = [];

    // Per-pixel classification map (0=unmatched, 1+=rule index) — stored in raster order of bounding box
    const classMapData: number[] = [];

    const classBreakdown: Record<string, number> = {};
    let totalMatchedPixels = 0;

    const rules = classConfig?.rules ?? null;
    const chunkSize = 5000;
    let processedInDet = 0;

    for (let py = 0; py < bbH; py++) {
      for (let px = 0; px < bbW; px++) {
        const idx = (py * bbW + px) * 4;
        const worldX = bbX + px;
        const worldY = bbY + py;

        if (!isPointInPolygon({ x: worldX, y: worldY }, contour)) {
          classMapData.push(0); // outside contour
          continue;
        }

        const r = data[idx];
        const g = data[idx + 1];
        const b = data[idx + 2];

        const lab = rgbToLab(r, g, b);
        const c = labToChroma(lab.a, lab.b);
        const h = labToHue(lab.a, lab.b);

        rValues.push(r);
        gValues.push(g);
        bValues.push(b);
        labLValues.push(lab.l);
        labAValues.push(lab.a);
        labBValues.push(lab.b);
        cielchCValues.push(c);
        cielchHValues.push(h);

        const pixel: PixelData = { r, g, b, lab_l: lab.l, lab_a: lab.a, lab_b: lab.b, cielch_c: c, cielch_h: h };
        metricValues.push(getMetricValue(metricVariable, pixel));

        let ruleIdx = 0;
        if (rules) {
          const matchedRule = evalPixelClassification(
            { l: lab.l, a: lab.a, b: lab.b },
            { r, g, b },
            rules
          );
          if (matchedRule) {
            // Find rule index (1-based)
            const ri = rules.findIndex(r => r.name === matchedRule);
            ruleIdx = ri >= 0 ? ri + 1 : 0;
            classBreakdown[matchedRule] = (classBreakdown[matchedRule] || 0) + 1;
            totalMatchedPixels++;
          }
        }
        classMapData.push(ruleIdx);

        processedInDet++;
        if (processedInDet % chunkSize === 0) {
          const progress = ((detIdx / totalDetections) + (processedInDet / (bbW * bbH)) / totalDetections) * 100;
          onProgress?.(Math.min(99, Math.round(progress)));
          await new Promise(resolve => setTimeout(resolve, 0));
        }
      }
    }

    const pixelCount = rValues.length;
    if (pixelCount === 0) continue;

    const histogram = buildHistogram(metricValues, binCount);

    const classificationBreakdown = rules && totalMatchedPixels > 0
      ? Object.entries(classBreakdown).map(([ruleName, count]) => ({
          ruleName,
          pixelCount: count,
          percentage: Math.round((count / totalMatchedPixels) * 10000) / 100,
        }))
      : undefined;

    results.push({
      objectId: det.object_id,
      pixelCount,
      rgb: {
        r: computeChannelStats(rValues),
        g: computeChannelStats(gValues),
        b: computeChannelStats(bValues),
      },
      lab: {
        l: computeChannelStats(labLValues),
        a: computeChannelStats(labAValues),
        b: computeChannelStats(labBValues),
      },
      cielch: {
        c: computeChannelStats(cielchCValues),
        h: computeChannelStats(cielchHValues),
      },
      histogram,
      classificationBreakdown,
      pixelClassificationMap: new Uint8Array(classMapData),
      classificationBBox: { x: bbX, y: bbY, width: bbW, height: bbH },
    });

    onProgress?.(Math.round(((detIdx + 1) / totalDetections) * 100));
    await new Promise(resolve => setTimeout(resolve, 0));
  }

  return results;
}
