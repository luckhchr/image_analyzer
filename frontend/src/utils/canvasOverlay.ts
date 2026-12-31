import type { DetectionResult, EvaluationResult } from '../types/analysis';
import { computeSegmentFillColor } from './segmentFill';
import { rgbToHsl, labToChroma, labToHue } from './color';

export interface CanvasOverlayOptions {
  overlayMode: 'avg_rgb' | 'classification';
  overlayOpacity: number;
  showCorrected: boolean;
  hasLutData: boolean;
  getClassificationColor: (segment: any, correctedLab?: any) => { color: string; opacity: number } | null;
  getShadeName?: (segment: any, correctedLab?: any) => string | null;
}

export interface CanvasOverlayConfig {
  evaluations: EvaluationResult[];
  detections: DetectionResult[];
  scale: number;
  showLabels: boolean;
  overlayLabelVariable: string;
  activePixelsPerMm: number;
  segmentFillOptions: CanvasOverlayOptions;
}

/** Draw ROI path (contour or bounding box) onto canvas context */
export function drawRoiPath(ctx: CanvasRenderingContext2D, det: DetectionResult, scale: number = 1) {
  if (det.contour_points && det.contour_points.length > 0) {
    ctx.moveTo(det.contour_points[0].x * scale, det.contour_points[0].y * scale);
    for (let i = 1; i < det.contour_points.length; i++) {
      ctx.lineTo(det.contour_points[i].x * scale, det.contour_points[i].y * scale);
    }
    ctx.closePath();
  } else if (det.bounding_box) {
    const bb = det.bounding_box;
    ctx.rect(bb.x * scale, bb.y * scale, bb.width * scale, bb.height * scale);
  }
}

/** Format object label text from object_id */
export function formatObjectLabel(objectId: string): string {
  const baseObjId = objectId.replace(/_line_\d+$/, '');
  const objMatch = baseObjId.match(/^obj_(\d+)$/i);
  if (objMatch) {
    return `ID ${parseInt(objMatch[1], 10) + 1}`;
  }
  return baseObjId.replace(/_/g, ' ').trim();
}

/** Format segment label text based on overlayLabelVariable */
export function formatSegmentLabel(
  segment: any,
  overlayLabelVariable: string,
  showCorrected: boolean,
  hasLutData: boolean,
  getShadeName?: (segment: any, correctedLab?: any) => string | null
): string {
  const seg = segment as any;
  const useCorrected = showCorrected && hasLutData && seg.corrected_lab;
  const lab = useCorrected ? seg.corrected_lab : segment.avg_lab;

  let labelText: string;
  switch (overlayLabelVariable) {
    case 'R': labelText = `R:${segment.avg_rgb.r}`; break;
    case 'G': labelText = `G:${segment.avg_rgb.g}`; break;
    case 'B': labelText = `B:${segment.avg_rgb.b}`; break;
    case 'L*': labelText = `L*:${lab.l.toFixed(1)}`; break;
    case 'a*': labelText = `a*:${lab.a.toFixed(1)}`; break;
    case 'b*': labelText = `b*:${lab.b.toFixed(1)}`; break;
    case 'S': {
      const [, hslS] = rgbToHsl(segment.avg_rgb.r, segment.avg_rgb.g, segment.avg_rgb.b);
      labelText = `S:${hslS}`;
      break;
    }
    case 'H': {
      const [hslH] = rgbToHsl(segment.avg_rgb.r, segment.avg_rgb.g, segment.avg_rgb.b);
      labelText = `H:${hslH}`;
      break;
    }
    case 'C': labelText = `C:${labToChroma(lab.a, lab.b).toFixed(1)}`; break;
    case 'h°': labelText = `h°:${labToHue(lab.a, lab.b).toFixed(1)}`; break;
    case 'Shade': {
      const shade = getShadeName?.(segment, useCorrected ? seg.corrected_lab : undefined);
      labelText = shade || `L*:${lab.l.toFixed(1)}`;
      break;
    }
    default: labelText = `L*:${lab.l.toFixed(1)}`;
  }

  return labelText;
}

/** Draw segment polygon or rectangle onto canvas */
export function drawSegment(ctx: CanvasRenderingContext2D, segment: any, scale: number, segFill: string, showOutlines: boolean) {
  ctx.fillStyle = segFill;
  if (segment.polygon_points && segment.polygon_points.length > 0) {
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.7)';
    ctx.lineWidth = Math.max(1, scale);
    ctx.beginPath();
    ctx.moveTo(segment.polygon_points[0].x * scale, segment.polygon_points[0].y * scale);
    for (let i = 1; i < segment.polygon_points.length; i++) {
      ctx.lineTo(segment.polygon_points[i].x * scale, segment.polygon_points[i].y * scale);
    }
    ctx.closePath();
    ctx.fill();
    if (showOutlines) ctx.stroke();
  } else {
    const left = segment.x * scale;
    const top = segment.y * scale;
    const width = segment.width * scale;
    const height = segment.height * scale;
    ctx.fillRect(left, top, width, height);
    if (showOutlines) {
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.7)';
      ctx.lineWidth = Math.max(1, scale);
      ctx.strokeRect(left, top, width, height);
    }
  }
}

/** Draw all overlays (segments + labels) for evaluations onto canvas */
export function drawOverlays(
  ctx: CanvasRenderingContext2D,
  config: CanvasOverlayConfig,
  withLabels: boolean
) {
  const { evaluations, detections, scale, showLabels, overlayLabelVariable, segmentFillOptions } = config;

  if (evaluations.length === 0) return;

  evaluations.forEach((evalResult) => {
    const baseId = evalResult.object_id.replace(/_line_\d+$/, '');
    const det = detections.find(d => d.object_id === baseId);
    if (!det) return;

    ctx.save();

    // Draw object labels BEFORE clipping (so they appear outside ROI)
    if (withLabels && showLabels) {
      const objLabelText = formatObjectLabel(evalResult.object_id);
      let labelX: number, labelY: number;

      if (det.contour_points && det.contour_points.length > 0) {
        const pts = det.contour_points.map(p => ({ x: p.x * scale, y: p.y * scale }));
        labelX = Math.min(...pts.map(p => p.x));
        labelY = Math.min(...pts.map(p => p.y)) - 14 * scale;
      } else if (det.bounding_box) {
        labelX = det.bounding_box.x * scale;
        labelY = det.bounding_box.y * scale - 4;
      } else {
        labelX = 0;
        labelY = 0;
      }

      const objLabelFontSize = Math.max(8, Math.round(16 * scale));
      ctx.font = `bold ${objLabelFontSize}px sans-serif`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'bottom';
      ctx.strokeStyle = 'rgba(0,0,0,0.8)';
      ctx.lineWidth = 3;
      ctx.lineJoin = 'round';
      ctx.strokeText(objLabelText, labelX, labelY - 2);
      ctx.fillStyle = 'white';
      ctx.fillText(objLabelText, labelX, labelY - 2);
    }

    // Clip to ROI
    drawRoiPath(ctx, det, scale);
    ctx.clip('evenodd');

    // Draw segments
    evalResult.segments.forEach((segment) => {
      const segFill = computeSegmentFillColor(segment, segmentFillOptions);
      drawSegment(ctx, segment, scale, segFill, true);

      // Draw segment labels
      if (withLabels && showLabels) {
        const labelText = formatSegmentLabel(
          segment,
          overlayLabelVariable,
          segmentFillOptions.showCorrected,
          segmentFillOptions.hasLutData,
          segmentFillOptions.getShadeName
        );

        let labelX: number, labelY: number;
        if (segment.polygon_points && segment.polygon_points.length > 0) {
          const pts = segment.polygon_points as { x: number, y: number }[];
          const cx = pts.reduce((s, p) => s + p.x, 0) / pts.length;
          const cy = pts.reduce((s, p) => s + p.y, 0) / pts.length;
          labelX = cx * scale;
          labelY = cy * scale;
        } else {
          labelX = (segment.x + segment.width / 2) * scale;
          labelY = (segment.y + segment.height / 2) * scale;
        }

        const segLabelFontSize = Math.max(6, Math.round(10 * scale));
        ctx.font = `bold ${segLabelFontSize}px sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.strokeStyle = 'rgba(0,0,0,0.8)';
        ctx.lineWidth = 2;
        ctx.strokeText(labelText, labelX, labelY);
        ctx.fillStyle = 'white';
        ctx.fillText(labelText, labelX, labelY);
      }
    });

    ctx.restore();
  });
}
