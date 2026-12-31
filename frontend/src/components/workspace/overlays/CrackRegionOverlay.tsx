import { useRef, useEffect } from 'react';
import type { DetectionResult } from '../../../types/analysis';
import { computeCrackMask } from '../../../utils/crackDetection';

interface CrackRegionOverlayProps {
  activeDetections: DetectionResult[];
  displayDimensions: { width: number; height: number };
  scaledDimensions: { width: number; height: number };
  delta: number;
  minAreaPx: number;
  overlayOpacity: number;
}

const CRACK_RGB = [255, 90, 0] as const;

/** Long-side cap (px) for the reduced-resolution computation grid. */
const TARGET_LONG_SIDE = 512;

function contourOf(det: DetectionResult): { x: number; y: number }[] {
  if (det.contour_points && det.contour_points.length > 0) return det.contour_points;
  const b = det.bounding_box;
  return [
    { x: b.x, y: b.y },
    { x: b.x + b.width, y: b.y },
    { x: b.x + b.width, y: b.y + b.height },
    { x: b.x, y: b.y + b.height },
  ];
}

export function CrackRegionOverlay({
  activeDetections,
  displayDimensions,
  scaledDimensions,
  delta,
  minAreaPx,
  overlayOpacity,
}: CrackRegionOverlayProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (activeDetections.length === 0) return;

    // Debounce so dragging Δ / min-area doesn't recompute on every tick.
    const timer = window.setTimeout(run, 80);
    return () => window.clearTimeout(timer);

    function run() {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      canvas.width = scaledDimensions.width;
      canvas.height = scaledDimensions.height;
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      if (displayDimensions.width <= 0 || displayDimensions.height <= 0) return;

      const scaleX = scaledDimensions.width / displayDimensions.width;
      const scaleY = scaledDimensions.height / displayDimensions.height;

      const hiddenImg = document.querySelector('img[alt=""][class*="hidden"]') as HTMLImageElement | null;
      if (!hiddenImg) return;

      // Downscale for computation: cap the largest ROI long side to ~512px. This
      // cuts pixel work by up to ~16x (speed) and makes the denoise kernel cover
      // more original pixels (smoother, more uniform regions). Areas are scaled
      // back up by 1/s^2 for reporting.
      let maxLong = 0;
      for (const det of activeDetections) {
        const c = contourOf(det);
        const w = Math.max(...c.map((p) => p.x)) - Math.min(...c.map((p) => p.x));
        const h = Math.max(...c.map((p) => p.y)) - Math.min(...c.map((p) => p.y));
        maxLong = Math.max(maxLong, w, h);
      }
      if (maxLong <= 0) return;
      const s = Math.min(1, TARGET_LONG_SIDE / maxLong);

      const tempCanvas = document.createElement('canvas');
      tempCanvas.width = Math.max(1, Math.round(displayDimensions.width * s));
      tempCanvas.height = Math.max(1, Math.round(displayDimensions.height * s));
      const tempCtx = tempCanvas.getContext('2d', { willReadFrequently: true });
      if (!tempCtx) return;
      tempCtx.drawImage(hiddenImg, 0, 0, tempCanvas.width, tempCanvas.height);

      const alpha = Math.round(overlayOpacity * 255);
      const minAreaReduced = Math.max(1, Math.round(minAreaPx * s * s));

      for (const det of activeDetections) {
        const contour = contourOf(det);

        // Full-res bbox (for rendering + area readout).
        const bbX = Math.max(0, Math.floor(Math.min(...contour.map((p) => p.x))));
        const bbY = Math.max(0, Math.floor(Math.min(...contour.map((p) => p.y))));
        const bbW = Math.ceil(Math.max(...contour.map((p) => p.x))) - bbX;
        const bbH = Math.ceil(Math.max(...contour.map((p) => p.y))) - bbY;
        if (bbW <= 0 || bbH <= 0) continue;

        // Reduced-res contour + bbox for computation.
        const rc = contour.map((p) => ({ x: p.x * s, y: p.y * s }));
        let rbbX = Math.max(0, Math.floor(Math.min(...rc.map((p) => p.x))));
        let rbbY = Math.max(0, Math.floor(Math.min(...rc.map((p) => p.y))));
        let rbbW = Math.ceil(Math.max(...rc.map((p) => p.x))) - rbbX;
        let rbbH = Math.ceil(Math.max(...rc.map((p) => p.y))) - rbbY;
        rbbW = Math.min(rbbW, tempCanvas.width - rbbX);
        rbbH = Math.min(rbbH, tempCanvas.height - rbbY);
        if (rbbW <= 0 || rbbH <= 0) continue;

        const imageData = tempCtx.getImageData(rbbX, rbbY, rbbW, rbbH);
        const { mask, totalCrackArea: reducedArea } = computeCrackMask(
          imageData.data, rbbW, rbbH, rc, rbbX, rbbY, delta, minAreaReduced,
        );

        // Scale the area back to original-image pixels.
        const totalCrackArea = Math.round(reducedArea / (s * s));
        if (totalCrackArea === 0) continue;

        // Render at full display resolution (same approach as the pixel heatmap
        // overlay) so edges are crisp and styling matches. The reduced-res mask is
        // only a lookup; nearest-sample it up to the display grid.
        const outW = Math.max(1, Math.ceil(bbW * scaleX));
        const outH = Math.max(1, Math.ceil(bbH * scaleY));
        const outputData = ctx.createImageData(outW, outH);
        const stepX = rbbW / outW;
        const stepY = rbbH / outH;
        for (let oy = 0; oy < outH; oy++) {
          for (let ox = 0; ox < outW; ox++) {
            const rx = Math.floor(ox * stepX);
            const ry = Math.floor(oy * stepY);
            if (rx >= rbbW || ry >= rbbH) continue;
            if (!mask[ry * rbbW + rx]) continue;
            const o = (oy * outW + ox) * 4;
            outputData.data[o] = CRACK_RGB[0];
            outputData.data[o + 1] = CRACK_RGB[1];
            outputData.data[o + 2] = CRACK_RGB[2];
            outputData.data[o + 3] = alpha;
          }
        }

        const regionCanvas = document.createElement('canvas');
        regionCanvas.width = outW;
        regionCanvas.height = outH;
        regionCanvas.getContext('2d')?.putImageData(outputData, 0, 0);

        ctx.save();
        ctx.beginPath();
        ctx.moveTo(contour[0].x * scaleX, contour[0].y * scaleY);
        for (let i = 1; i < contour.length; i++) {
          ctx.lineTo(contour[i].x * scaleX, contour[i].y * scaleY);
        }
        ctx.closePath();
        ctx.clip();
        // drawImage (not putImageData) so the contour clip is respected.
        ctx.drawImage(regionCanvas, bbX * scaleX, bbY * scaleY);
        ctx.restore();

        // Area readout near the top-left of the ROI (full / normal-browned / crack).
        const fullArea = Math.round(det.area);
        const bakedArea = Math.max(0, fullArea - totalCrackArea);
        const label = `full ${fullArea} · baked ${bakedArea} · crack ${totalCrackArea} px²`;
        const lx = bbX * scaleX;
        const ly = bbY * scaleY + 4;
        ctx.font = 'bold 13px sans-serif';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'top';
        const tw = ctx.measureText(label).width;
        ctx.fillStyle = 'rgba(0,0,0,0.7)';
        ctx.fillRect(lx - 4, ly - 2, tw + 8, 18);
        ctx.fillStyle = '#fff';
        ctx.fillText(label, lx, ly);
      }
    }
  }, [activeDetections, displayDimensions, scaledDimensions, delta, minAreaPx, overlayOpacity]);

  if (activeDetections.length === 0) return null;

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
