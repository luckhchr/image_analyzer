import { DetectionResult } from '../types/analysis';
import { polygonArea, polygonCentroid } from './geometry';

export interface Point { x: number; y: number; }
export interface Bbox { x: number; y: number; width: number; height: number; }
export type HandleInfo = { x: number; y: number; cursor: string };

// Approximate a circle as a 128-point polygon
export function circleToPolygon(cx: number, cy: number, radius: number): Point[] {
  const pts: Point[] = [];
  for (let i = 0; i < 128; i++) {
    const angle = (2 * Math.PI * i) / 128;
    pts.push({ x: cx + radius * Math.cos(angle), y: cy + radius * Math.sin(angle) });
  }
  return pts;
}

// Compute tight AABB from polygon points
export function computeBbox(points: Point[]): Bbox {
  const xs = points.map(p => p.x);
  const ys = points.map(p => p.y);
  return { x: Math.min(...xs), y: Math.min(...ys), width: Math.max(...xs) - Math.min(...xs), height: Math.max(...ys) - Math.min(...ys) };
}

// Finalize a shape into a DetectionResult
let _shapeId = 0;
export function finalizeShape(contourPoints: Point[], _shapeIndex: number): DetectionResult | null {
  if (contourPoints.length < 3) return null;
  const bbox = computeBbox(contourPoints);
  if (bbox.width < 2 || bbox.height < 2) return null;
  const area = Math.round(polygonArea(contourPoints));
  const centroid = polygonCentroid(contourPoints);
  return {
    object_id: `manual_${Date.now()}_${++_shapeId}`,
    bounding_box: bbox,
    contour_points: contourPoints,
    centroid,
    area,
    confidence: 1.0,
  };
}

// Get 8 resize handles for a shape's bounding box
export function getResizeHandles(bbox: Bbox): HandleInfo[] {
  const { x, y, width: w, height: h } = bbox;
  return [
    { x, y, cursor: 'nwse-resize' },
    { x: x + w / 2, y, cursor: 'ns-resize' },
    { x: x + w, y, cursor: 'nesw-resize' },
    { x: x + w, y: y + h / 2, cursor: 'ew-resize' },
    { x: x + w, y: y + h, cursor: 'nwse-resize' },
    { x: x + w / 2, y: y + h, cursor: 'ns-resize' },
    { x, y: y + h, cursor: 'nesw-resize' },
    { x, y: y + h / 2, cursor: 'ew-resize' },
  ];
}

// Hit test resize handles (rendered CSS coords relative to image rect)
export function hitTestHandlesCss(
  cssX: number, cssY: number, bbox: Bbox, scaleX: number, scaleY: number, zoomLevel: number,
): number {
  const handles = getResizeHandles(bbox);
  const threshold = Math.max(6, 12 / zoomLevel);
  for (let i = 0; i < handles.length; i++) {
    if (Math.abs(cssX - handles[i].x * scaleX) <= threshold && Math.abs(cssY - handles[i].y * scaleY) <= threshold) return i;
  }
  return -1;
}

// Resize a shape's contour points based on handle drag (scales from center)
export function resizeContourByHandle(
  originalPoints: Point[],
  originalBbox: Bbox,
  handleIndex: number,
  dragDelta: { dx: number; dy: number },
): Point[] {
  const { dx, dy } = dragDelta;
  const { x: ox, y: oy, width: ow, height: oh } = originalBbox;
  const cx = ox + ow / 2, cy = oy + oh / 2;
  let nw = ow, nh = oh;

  switch (handleIndex) {
    case 0: nw -= 2 * dx; nh -= 2 * dy; break;
    case 1: nh -= 2 * dy; break;
    case 2: nw += 2 * dx; nh -= 2 * dy; break;
    case 3: nw += 2 * dx; break;
    case 4: nw += 2 * dx; nh += 2 * dy; break;
    case 5: nh += 2 * dy; break;
    case 6: nw -= 2 * dx; nh += 2 * dy; break;
    case 7: nw -= 2 * dx; break;
  }

  if (nw < 5 || nh < 5) return originalPoints;
  const sx = nw / ow, sy = nh / oh;
  return originalPoints.map(p => ({ x: cx + (p.x - cx) * sx, y: cy + (p.y - cy) * sy }));
}
