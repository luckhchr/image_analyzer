import { useCallback, useRef } from 'react';
import type { DetectionResult } from '../types/analysis';
import { evaluateSurfaceRegions } from '../utils/surfaceEvaluation';
import { applyLut } from '../api';
import type { ApplyLutPayload } from '../api';
import { useWorkspaceStore } from '../stores/workspaceStore';
import {
  isPointInPolygon, polygonCentroid, collectRayIntersections
} from '../utils/geometry';
import {
  generateRadial13Segments, generateCircleSpotSegments
} from '../utils/segmentation';
import {
  computeCentersOfMass,
  calculateSegmentStats, calculatePolygonSegmentStats,
  filterSmallSegments
} from '../utils/evaluation';
import { buildEvalVars, evaluateCondition } from '../classification/evalCondition';
import type { ToastFn } from '../components/common/Toast';

function computeEvaluationScale(maxMp: number | null | undefined, naturalW: number, naturalH: number): number {
  if (maxMp == null || maxMp <= 0) return 1.0;
  const totalPixels = naturalW * naturalH;
  const targetPixels = maxMp * 1_000_000;
  if (targetPixels >= totalPixels) return 1.0;
  return Math.max(0.1, Math.sqrt(targetPixels / totalPixels));
}

function scaleDetection(det: DetectionResult, scale: number): DetectionResult {
  const bbox = det.bounding_box;
  const contourPoints = det.contour_points?.map(p => ({ x: p.x * scale, y: p.y * scale }));
  const innerContourPoints = det.inner_contour_points?.map(p => ({ x: p.x * scale, y: p.y * scale }));
  const centroid = det.centroid ? { x: det.centroid.x * scale, y: det.centroid.y * scale } : undefined;
  return {
    ...det,
    bounding_box: {
      x: bbox.x * scale,
      y: bbox.y * scale,
      width: bbox.width * scale,
      height: bbox.height * scale,
    },
    contour_points: contourPoints,
    inner_contour_points: innerContourPoints,
    centroid: centroid,
    area: det.area * scale * scale,
  };
}

function unscaleSegment(seg: any, invScale: number): any {
  // Area is a pixel count in scaled-canvas space: rescale by invScale² so the
  // final segment is fully in original-image space (geometry AND areas),
  // matching the server's re-sampling of the full-resolution image.
  const areaScale = invScale * invScale;
  const scaled = {
    ...seg,
    x: seg.x * invScale,
    y: seg.y * invScale,
    width: seg.width * invScale,
    height: seg.height * invScale,
    area: Math.round(seg.area * areaScale),
    nominal_area: seg.nominal_area != null ? Math.round(seg.nominal_area * areaScale) : undefined,
  };
  if (seg.polygon_points && seg.polygon_points.length > 0) {
    scaled.polygon_points = seg.polygon_points.map((p: { x: number; y: number }) => ({
      x: p.x * invScale,
      y: p.y * invScale,
    }));
  }
  return scaled;
}

function unscaleResults(results: any[], invScale: number): any[] {
  if (invScale === 1) return results;
  return results.map(r => ({
    ...r,
    segments: r.segments.map((s: any) => unscaleSegment(s, invScale)),
  }));
}

interface UseEvaluationEngineOptions {
  addToast: ToastFn;
  /** Ref to the hidden canvas for pixel sampling */
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
}

export function useEvaluationEngine({ addToast, canvasRef }: UseEvaluationEngineOptions) {
  const evalResultsRef = useRef(useWorkspaceStore.getState().evaluationResults);
  evalResultsRef.current = useWorkspaceStore.getState().evaluationResults;

  const handleRunEvaluation = useCallback(async () => {
    const store = useWorkspaceStore.getState();

    if (!store.uploadedImage || store.getActiveDetections().length === 0) {
      addToast('Please upload an image and detect or draw shapes first', 'error');
      return;
    }

    store.setIsEvaluating(true);
    store.setEvaluationProgress(0);

    const hiddenImg = document.querySelector('img[alt=""][class*="hidden"]') as HTMLImageElement | null;
    const canvas = canvasRef.current;

    if (!canvas || !hiddenImg) {
      setTimeout(() => handleRunEvaluation());
      return;
    }

    // Compute evaluation scale from config
    const evaluationConfig = store.evaluationConfig;
    const evalScale = computeEvaluationScale(evaluationConfig.evaluation_max_mp, hiddenImg.naturalWidth, hiddenImg.naturalHeight);
    const scaledW = Math.max(1, Math.floor(hiddenImg.naturalWidth * evalScale));
    const scaledH = Math.max(1, Math.floor(hiddenImg.naturalHeight * evalScale));

    // Redraw image to canvas before evaluation (at scaled resolution)
    canvas.width = scaledW;
    canvas.height = scaledH;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      addToast('Could not get canvas context', 'error');
      store.setIsEvaluating(false);
      return;
    }

    ctx.drawImage(hiddenImg, 0, 0, scaledW, scaledH);
    await new Promise<void>((resolve) => setTimeout(resolve, 10));

    // Ensure display dimensions are set
    if (store.displayDimensions.width === 0) {
      store.setDisplayDimensions({
        width: hiddenImg.naturalWidth,
        height: hiddenImg.naturalHeight
      });
      const rect = hiddenImg.getBoundingClientRect();
      store.setScaledDimensions({
        width: rect.width || hiddenImg.naturalWidth,
        height: rect.height || hiddenImg.naturalHeight
      });
    }

    const activeDetections = store.getActiveDetections();
    const calibration = store.calibration;
    const results: any[] = [];

    // Scale detections to match scaled canvas for evaluation
    const evalDetections = evalScale < 1.0 ? activeDetections.map(d => scaleDetection(d, evalScale)) : activeDetections;

    for (let detIndex = 0; detIndex < evalDetections.length; detIndex++) {
      const det = evalDetections[detIndex];
      const bbox = det.bounding_box;
      const segments: any[] = [];

      if (evaluationConfig.segmentation_type === 'radial_13') {
        const cx = det.centroid?.x ?? (bbox.x + bbox.width / 2);
        const cy = det.centroid?.y ?? (bbox.y + bbox.height / 2);
        const shrink = evaluationConfig.radial_shrink ?? 0.0;

        const contour = (det.contour_points && det.contour_points.length > 0)
          ? det.contour_points
          : [
              { x: bbox.x, y: bbox.y },
              { x: bbox.x + bbox.width, y: bbox.y },
              { x: bbox.x + bbox.width, y: bbox.y + bbox.height },
              { x: bbox.x, y: bbox.y + bbox.height }
            ];

        const polygonSegments = generateRadial13Segments(contour, cx, cy, shrink);
        let segmentIndex = 0;
        for (const poly of polygonSegments) {
          if (poly.length < 3) continue;
          const stats = calculatePolygonSegmentStats(ctx, poly, segmentIndex, det.object_id);
          segments.push(stats);
          segmentIndex++;
        }

      } else if (evaluationConfig.segmentation_type === 'circle_spot') {
        const contour = (det.contour_points && det.contour_points.length > 0)
          ? det.contour_points
          : [
              { x: bbox.x, y: bbox.y },
              { x: bbox.x + bbox.width, y: bbox.y },
              { x: bbox.x + bbox.width, y: bbox.y + bbox.height },
              { x: bbox.x, y: bbox.y + bbox.height }
            ];

        const diameter = evaluationConfig.circle_diameter ?? 20;
        const spacingVal = evaluationConfig.circle_spacing ?? 50;
        const borderOffset = evaluationConfig.circle_border_offset ?? 20;
        const effectiveCircleUnit = (evaluationConfig.segment_size_unit === 'mm' && calibration.activePixelsPerMm > 0) ? 'mm' : 'px';
        const diameterPx = effectiveCircleUnit === 'mm' ? diameter * calibration.activePixelsPerMm : diameter;
        const spacingPx = effectiveCircleUnit === 'mm' ? spacingVal * calibration.activePixelsPerMm : spacingVal;
        const borderOffsetPx = effectiveCircleUnit === 'mm' ? borderOffset * calibration.activePixelsPerMm : borderOffset;
        const radiusPx = diameterPx / 2;

        const circleSegments = generateCircleSpotSegments(contour, radiusPx, spacingPx, borderOffsetPx);
        let segmentIndex = 0;
        for (const poly of circleSegments) {
          if (poly.length < 3) continue;
          const stats = calculatePolygonSegmentStats(ctx, poly, segmentIndex, det.object_id);
          segments.push(stats);
          segmentIndex++;
        }

      } else if (evaluationConfig.segmentation_type === 'diametral_line') {
        const contour = (det.contour_points && det.contour_points.length > 0)
          ? det.contour_points
          : [
              { x: bbox.x, y: bbox.y },
              { x: bbox.x + bbox.width, y: bbox.y },
              { x: bbox.x + bbox.width, y: bbox.y + bbox.height },
              { x: bbox.x, y: bbox.y + bbox.height }
            ];

        const innerRoiPolygon = det.inner_contour_points && det.inner_contour_points.length > 0
          ? det.inner_contour_points : null;

        const lineCount = evaluationConfig.diametral_line_count ?? 12;
        const angleBetweenLines = evaluationConfig.diametral_angle ?? 15;
        const segsPerLine = evaluationConfig.diametral_segments_per_line ?? 128;

        const halfAngleRad = (angleBetweenLines * Math.PI) / 180;
        const center = polygonCentroid(contour);
        let totalDiamProcessed = 0;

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

          const lineSegs: any[] = [];
          for (let j = 0; j < segsPerLine; j++) {
            const t = (j + 0.5) / segsPerLine;
            const segCenterX = p2.x + (p1.x - p2.x) * t;
            const segCenterY = p2.y + (p1.y - p2.y) * t;

            const half = segSize / 2;
            const segPoly = [
              { x: segCenterX - cosA * half + perpX * half, y: segCenterY - sinA * half + perpY * half },
              { x: segCenterX + cosA * half + perpX * half, y: segCenterY + sinA * half + perpY * half },
              { x: segCenterX + cosA * half - perpX * half, y: segCenterY + sinA * half - perpY * half },
              { x: segCenterX - cosA * half - perpX * half, y: segCenterY - sinA * half - perpY * half }
            ];

            const stats = calculatePolygonSegmentStats(ctx, segPoly, j, `${det.object_id}_line_${li + 1}`, innerRoiPolygon);
            if (stats) lineSegs.push(stats);

            totalDiamProcessed++;
            if (totalDiamProcessed % 50 === 0) {
              store.setEvaluationProgress(Math.round((detIndex / activeDetections.length * 90) + (totalDiamProcessed / (lineCount * segsPerLine) * (90 / activeDetections.length))));
              await new Promise(resolve => setTimeout(resolve, 0));
            }
          }

          if (lineSegs.length > 0) {
            // No filtering here — the single min-size choke point runs after
            // unscale, uniformly, for every segmentation type.
            results.push({
              object_id: `${det.object_id}_line_${li + 1}`,
              segments: lineSegs
            });
          }
        }

       } else {
        // Square grid segmentation
        const hasROI = det.contour_points && det.contour_points.length > 0;
        const roiPolygon = hasROI ? det.contour_points : null;
        const innerRoiPolygon = det.inner_contour_points && det.inner_contour_points.length > 0
          ? det.inner_contour_points : null;

        const effectiveUnit = (evaluationConfig.segment_size_unit === 'mm' && calibration.activePixelsPerMm > 0) ? 'mm' : 'px';
        const segWidthPx = effectiveUnit === 'mm'
          ? evaluationConfig.segment_size.width * calibration.activePixelsPerMm
          : evaluationConfig.segment_size.width;
        const segHeightPx = effectiveUnit === 'mm'
          ? evaluationConfig.segment_size.height * calibration.activePixelsPerMm
          : evaluationConfig.segment_size.height;
        const cols = Math.ceil(bbox.width / segWidthPx);
        const rows = Math.ceil(bbox.height / segHeightPx);

        if (cols === 0 || rows === 0) continue;

        const isPointInRoi = (pt: { x: number; y: number }): boolean => {
          if (!hasROI || !roiPolygon) return true;
          const inOuter = isPointInPolygon(pt, roiPolygon);
          if (!inOuter) return false;
          if (innerRoiPolygon) {
            return !isPointInPolygon(pt, innerRoiPolygon);
          }
          return true;
        };

        let segmentIndex = 0;
        for (let row = 0; row < rows; row++) {
          for (let col = 0; col < cols; col++) {
            const segX = bbox.x + col * segWidthPx;
            const segY = bbox.y + row * segHeightPx;

            const actualWidth = Math.min(segWidthPx, bbox.width - (col * segWidthPx));
            const actualHeight = Math.min(segHeightPx, bbox.height - (row * segHeightPx));

            const segCenterX = segX + actualWidth / 2;
            const segCenterY = segY + actualHeight / 2;

            if (hasROI && roiPolygon) {
              const corners = [
                { x: segX, y: segY },
                { x: segX + actualWidth, y: segY },
                { x: segX, y: segY + actualHeight },
                { x: segX + actualWidth, y: segY + actualHeight }
              ];
              const anyInside = isPointInRoi({ x: segCenterX, y: segCenterY }) ||
                corners.some(c => isPointInRoi(c));
              if (!anyInside) continue;
            }

            // nominal = the full defined cell (w×h), not the bbox-truncated
            // actualWidth/actualHeight — truncated edge cells fall below it.
            const stats = calculateSegmentStats(ctx, segX, segY, actualWidth, actualHeight, segmentIndex, det.object_id, roiPolygon || undefined, innerRoiPolygon || undefined, segWidthPx * segHeightPx);
            if (stats) segments.push(stats);
            segmentIndex++;

            await new Promise(resolve => setTimeout(resolve, 0));
            if (segmentIndex % 10 === 0) {
              const objProgress = (detIndex / activeDetections.length) * 100;
              const segProgress = (segmentIndex / (rows * cols)) * (100 / activeDetections.length);
              store.setEvaluationProgress(Math.min(99, Math.round(objProgress + segProgress)));
            }
          }
        }
      }

      if (segments.length > 0) {
        results.push({
          object_id: det.object_id,
          segments
        });
      }

      // Surface sub-regions (crack + normal-minus-crack), each evaluated with the same
      // active segmentation — emitted as their own objects alongside the cake. The whole
      // "normal" object is already pushed above, so only these two are added here.
      if (store.crackDetection.enabled) {
        const regionObjs = await evaluateSurfaceRegions(ctx, det, evaluationConfig, calibration, store.crackDetection, evalScale);
        for (const o of regionObjs) results.push(o);
      }

      store.setEvaluationProgress(Math.round(Math.min(99, ((detIndex + 1) / activeDetections.length) * 100)));
      await new Promise(resolve => setTimeout(resolve, 0));
    }

    // Unscale segment coordinates + areas back to original resolution for
    // overlay rendering and so thresholds can be compared in px space.
    const invScale = 1 / evalScale;
    const unscaled = unscaleResults(results, invScale);

    // Single choke point: drop segments below the min-size threshold for ALL
    // segmentation types. Runs once, in original-image px space, so tables,
    // overlays, CoM, histogram, CSV and the report all reflect only kept
    // segments (the report only ever receives kept segments).
    const filteredResults = filterSmallSegments(unscaled, {
      mode: evaluationConfig.min_segment_mode ?? 'absolute',
      minAreaPx: evaluationConfig.min_segment_area ?? 0,
      minPercent: evaluationConfig.min_segment_percent ?? 0,
    });

    // Apply active LUT to segment LAB values. When the working image is
    // already LUT-converted, the sampled values ARE the corrected values:
    // skip the round-trip (it would double-correct) and just expose them as
    // corrected_lab so the "show corrected" display logic keeps working.
    if (calibration.applyLutToImage && filteredResults.length > 0) {
      for (const r of filteredResults) {
        for (const s of r.segments) {
          (s as any).corrected_lab = {
            l: Math.round(s.avg_lab.l * 10) / 10,
            a: Math.round(s.avg_lab.a * 10) / 10,
            b: Math.round(s.avg_lab.b * 10) / 10,
          };
        }
      }
    } else if (calibration.activeLutData && filteredResults.length > 0) {
      try {
        const payload: ApplyLutPayload = {
          lut_data: calibration.activeLutData as any,
          segment_labs: filteredResults.flatMap((r: any) => r.segments.map((s: any) => [s.avg_lab.l, s.avg_lab.a, s.avg_lab.b])),
        };
        const { data } = await applyLut(payload);
        if (data.success) {
          let idx = 0;
          for (const r of filteredResults) {
            for (const s of r.segments) {
              const corrected = data.corrected_labs[idx];
              if (corrected) {
                (s as any).corrected_lab = {
                  l: Math.round(corrected[0] * 10) / 10,
                  a: Math.round(corrected[1] * 10) / 10,
                  b: Math.round(corrected[2] * 10) / 10,
                };
              }
              idx++;
            }
          }
        }
      } catch { /* LUT application failed */ }
    }

    // Enrich segments with shade_name for classification mode
    const overlayMode = store.overlay.overlayMode;
    const classConfig = store.activeClassConfig;
    if (overlayMode === 'classification' && classConfig) {
      const sortedRules = [...classConfig.rules].sort((a, b) => a.priority - b.priority);
      for (const r of filteredResults) {
        for (const s of r.segments) {
          const lab = (s as any).corrected_lab || s.avg_lab;
          const vars = buildEvalVars(lab, s.avg_rgb);
          for (const rule of sortedRules) {
            if (evaluateCondition(rule.conditions, vars)) {
              (s as any).shade_name = rule.name;
              break;
            }
          }
        }
      }
    }

    const comMetric = store.overlay.comMetric;

    store.setEvaluationResults(computeCentersOfMass(filteredResults, activeDetections, comMetric));
    store.setIsEvaluating(false);
    store.setEvaluationProgress(100);

    return filteredResults;
  }, [canvasRef, addToast]);

  // Apply LUT to existing evaluation results
  const applyLutToSegments = useCallback(async (lutData: unknown) => {
    const store = useWorkspaceStore.getState();
    // When the working image is already LUT-converted, the sampled values ARE
    // the corrected values — re-applying the LUT would double-correct them.
    if (store.calibration.applyLutToImage) return;
    const results = store.evaluationResults;
    if (!results.length) return;

    try {
      const payload: ApplyLutPayload = {
        lut_data: lutData as any,
        segment_labs: results.flatMap((r: any) => r.segments.map((s: any) => [s.avg_lab.l, s.avg_lab.a, s.avg_lab.b])),
      };
      const { data } = await applyLut(payload);
      if (data.success) {
        let idx = 0;
        const updatedResults = results.map((r: any) => ({
          ...r,
          segments: r.segments.map((s: any) => {
            const corrected = data.corrected_labs[idx++];
            return corrected ? {
              ...s,
              corrected_lab: {
                l: Math.round(corrected[0] * 10) / 10,
                a: Math.round(corrected[1] * 10) / 10,
                b: Math.round(corrected[2] * 10) / 10,
              },
            } : s;
          }),
        }));
        store.setEvaluationResults(updatedResults);
      }
    } catch { /* ignore */ }
  }, []);

  return { handleRunEvaluation, applyLutToSegments };
}
