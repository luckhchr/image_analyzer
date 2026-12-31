import { useRef, useEffect } from 'react';
import type { DetectionResult, PixelSegmentationResult, ColormapMode, ClassificationConfig } from '../../../types/analysis';
import { isPointInPolygon } from '../../../utils/geometry';
import { rgbToLab, labToChroma, labToHue } from '../../../utils/color';
import { valueToColor } from '../../../utils/colormap';

interface PixelHeatmapOverlayProps {
  pixelResults: PixelSegmentationResult[];
  activeDetections: DetectionResult[];
  displayDimensions: { width: number; height: number };
  scaledDimensions: { width: number; height: number };
  metricVariable: string;
  colormapMode: ColormapMode;
  gradientColors?: { from: string; to: string };
  normalizedView: boolean;
  overlayOpacity: number;
  activeClassConfig: ClassificationConfig | null;
}

function getMetricValue(metric: string, r: number, g: number, b: number): number {
  const lab = rgbToLab(r, g, b);
  const c = labToChroma(lab.a, lab.b);
  const h = labToHue(lab.a, lab.b);
  switch (metric) {
    case 'L*': return lab.l;
    case 'a*': return lab.a;
    case 'b*': return lab.b;
    case 'C': return c;
    case 'h°': return h;
    case 'R': return r;
    case 'G': return g;
    case 'B': return b;
    default: return lab.l;
  }
}

function hexToRgb(hex: string): [number, number, number] {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return [r, g, b];
}

export function PixelHeatmapOverlay({
  pixelResults,
  activeDetections,
  displayDimensions,
  scaledDimensions,
  metricVariable,
  colormapMode,
  gradientColors,
  normalizedView,
  overlayOpacity,
  activeClassConfig,
}: PixelHeatmapOverlayProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (!canvasRef.current || pixelResults.length === 0 || activeDetections.length === 0) return;

    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    canvas.width = scaledDimensions.width;
    canvas.height = scaledDimensions.height;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const scaleX = scaledDimensions.width / displayDimensions.width;
    const scaleY = scaledDimensions.height / displayDimensions.height;
    const isShadeMode = metricVariable === 'Shade';

    // For Shade mode: build rule color map
    const ruleColors: Record<number, [number, number, number]> = {};
    if (isShadeMode && activeClassConfig) {
      for (let i = 0; i < activeClassConfig.rules.length; i++) {
        const rule = activeClassConfig.rules[i];
        ruleColors[i + 1] = hexToRgb(rule.color);
      }
    }

    let globalMin = Infinity;
    let globalMax = -Infinity;

    if (!isShadeMode) {
      for (const result of pixelResults) {
        const statsMap: Record<string, { min: number; max: number }> = {
          'L*': result.lab.l, 'a*': result.lab.a, 'b*': result.lab.b,
          'C': result.cielch.c, 'h°': result.cielch.h,
          'R': result.rgb.r, 'G': result.rgb.g, 'B': result.rgb.b,
        };
        const stats = statsMap[metricVariable];
        if (stats) {
          globalMin = Math.min(globalMin, stats.min);
          globalMax = Math.max(globalMax, stats.max);
        }
      }
    }

    if (!isShadeMode && (!isFinite(globalMin) || !isFinite(globalMax))) return;

    const hiddenImg = document.querySelector('img[alt=""][class*="hidden"]') as HTMLImageElement | null;
    if (!hiddenImg) return;

    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = displayDimensions.width;
    tempCanvas.height = displayDimensions.height;
    const tempCtx = tempCanvas.getContext('2d');
    if (!tempCtx) return;

    tempCtx.drawImage(hiddenImg, 0, 0);

    for (const det of activeDetections) {
      const contour = det.contour_points && det.contour_points.length > 0
        ? det.contour_points
        : [
            { x: det.bounding_box.x, y: det.bounding_box.y },
            { x: det.bounding_box.x + det.bounding_box.width, y: det.bounding_box.y },
            { x: det.bounding_box.x + det.bounding_box.width, y: det.bounding_box.y + det.bounding_box.height },
            { x: det.bounding_box.x, y: det.bounding_box.y + det.bounding_box.height },
          ];

      const bbX = Math.max(0, Math.floor(Math.min(...contour.map((p: { x: number }) => p.x))));
      const bbY = Math.max(0, Math.floor(Math.min(...contour.map((p: { y: number }) => p.y))));
      const bbW = Math.ceil(Math.max(...contour.map((p: { x: number }) => p.x))) - bbX;
      const bbH = Math.ceil(Math.max(...contour.map((p: { y: number }) => p.y))) - bbY;

      if (bbW <= 0 || bbH <= 0) continue;

      // Find matching pixel result for this detection
      const pixelResult = pixelResults.find(r => r.objectId === det.object_id);

      const outW = Math.ceil(bbW * scaleX);
      const outH = Math.ceil(bbH * scaleY);
      const outputData = ctx.createImageData(outW, outH);

      if (isShadeMode && pixelResult?.pixelClassificationMap && pixelResult.classificationBBox) {
        // Shade mode: use classification map directly
        const classMap = pixelResult.pixelClassificationMap;
        const cbb = pixelResult.classificationBBox;
        const stepX = cbb.width / outW;
        const stepY = cbb.height / outH;

        for (let oy = 0; oy < outH; oy++) {
          for (let ox = 0; ox < outW; ox++) {
            const px = Math.floor(ox * stepX);
            const py = Math.floor(oy * stepY);
            if (px >= cbb.width || py >= cbb.height) continue;

            const worldX = cbb.x + px;
            const worldY = cbb.y + py;
            if (!isPointInPolygon({ x: worldX, y: worldY }, contour)) continue;

            const mapIdx = py * cbb.width + px;
            const ruleIdx = classMap[mapIdx] || 0;

            let r2 = 0, g2 = 0, b2 = 0;
            if (ruleIdx > 0 && ruleColors[ruleIdx]) {
              [r2, g2, b2] = ruleColors[ruleIdx];
            } else {
              // Unmatched: dark gray
              r2 = 64; g2 = 64; b2 = 64;
            }

            const oi = (oy * outW + ox) * 4;
            outputData.data[oi] = r2;
            outputData.data[oi + 1] = g2;
            outputData.data[oi + 2] = b2;
            outputData.data[oi + 3] = Math.round(overlayOpacity * 255);
          }
        }
      } else {
        // Numeric metric mode: compute from image pixels
        const imageData = tempCtx.getImageData(bbX, bbY, bbW, bbH);
        const data = imageData.data;
        const stepX = bbW / outW;
        const stepY = bbH / outH;

        for (let oy = 0; oy < outH; oy++) {
          for (let ox = 0; ox < outW; ox++) {
            const px = Math.floor(ox * stepX);
            const py = Math.floor(oy * stepY);
            if (px >= bbW || py >= bbH) continue;

            const worldX = bbX + px;
            const worldY = bbY + py;
            if (!isPointInPolygon({ x: worldX, y: worldY }, contour)) continue;

            const idx = (py * bbW + px) * 4;
            const r2 = data[idx];
            const g2 = data[idx + 1];
            const b2 = data[idx + 2];

            const value = getMetricValue(metricVariable, r2, g2, b2);
            const color = valueToColor(value, globalMin, globalMax, colormapMode, normalizedView, gradientColors);

            const oi = (oy * outW + ox) * 4;
            outputData.data[oi] = parseInt(color.slice(1, 3), 16);
            outputData.data[oi + 1] = parseInt(color.slice(3, 5), 16);
            outputData.data[oi + 2] = parseInt(color.slice(5, 7), 16);
            outputData.data[oi + 3] = Math.round(overlayOpacity * 255);
          }
        }
      }

      ctx.save();
      ctx.beginPath();
      const firstPt = contour[0];
      ctx.moveTo(firstPt.x * scaleX, firstPt.y * scaleY);
      for (let i = 1; i < contour.length; i++) {
        ctx.lineTo(contour[i].x * scaleX, contour[i].y * scaleY);
      }
      ctx.closePath();
      ctx.clip();

      const img = new ImageData(
        new Uint8ClampedArray(outputData.data),
        outputData.width,
        outputData.height
      );
      ctx.putImageData(img, bbX * scaleX, bbY * scaleY);
      ctx.restore();
    }
  }, [pixelResults, activeDetections, displayDimensions, scaledDimensions, metricVariable, colormapMode, gradientColors, normalizedView, overlayOpacity, activeClassConfig]);

  if (pixelResults.length === 0) return null;

  return (
    <canvas
      ref={canvasRef}
      style={{
        position: 'absolute',
        left: 0,
        top: 0,
        width: `${scaledDimensions.width}px`,
        height: `${scaledDimensions.height}px`,
        pointerEvents: 'none',
      }}
    />
  );
}
