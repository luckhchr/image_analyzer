import { Point } from './geometry';
import { polygonCentroid, shrinkPolygon, collectRayIntersections } from './geometry';

// Generate 13 equal-area radial segments: 1 center + 4 middle + 8 outer
function generateRadial13Segments(
  contour: Point[],
  _fallbackCx: number, _fallbackCy: number,
  extraShrink: number
): Point[][] {
  const segments: Point[][] = [];
  const c = polygonCentroid(contour);
  const cx = c.x;
  const cy = c.y;

  // Area fractions: inner = 1/13, middle = 4/13, outer = 8/13
  const s1 = 1 - Math.sqrt(1 / 13);
  const s2 = 1 - Math.sqrt(5 / 13);

  const innerShrink = s1 + (1 - s1) * extraShrink;
  const middleShrink = s2 + (1 - s2) * extraShrink;
  const outerShrink = extraShrink;

  const innerPoly = shrinkPolygon(contour, innerShrink);
  const middlePoly = shrinkPolygon(contour, middleShrink);
  const outerPoly = shrinkPolygon(contour, outerShrink);

  if (innerPoly.length >= 3) {
    segments.push(innerPoly);
  }

  const buildRingSector = (
    inner: Point[],
    outer: Point[],
    startAngle: number,
    endAngle: number,
    nSamples: number
  ): Point[] => {
    const sector: Point[] = [];
    const angles: number[] = [];
    for (let i = 0; i <= nSamples; i++) {
      angles.push(startAngle + (endAngle - startAngle) * (i / nSamples));
    }

    const outerArc: Point[] = [];
    for (const a of angles) {
      const hits = collectRayIntersections(outer, cx, cy, a);
      if (hits.length > 0) {
        const t = Math.max(...hits);
        outerArc.push({ x: cx + t * Math.cos(a), y: cy + t * Math.sin(a) });
      }
    }

    const innerArc: Point[] = [];
    for (const a of angles) {
      const hits = collectRayIntersections(inner, cx, cy, a);
      if (hits.length > 0) {
        const t = Math.min(...hits);
        innerArc.push({ x: cx + t * Math.cos(a), y: cy + t * Math.sin(a) });
      }
    }

    if (outerArc.length < 2 || innerArc.length < 2) return sector;

    sector.push(...outerArc);
    for (let i = innerArc.length - 1; i >= 0; i--) sector.push(innerArc[i]);
    return sector;
  };

  // Segments 1-4: middle ring (4 wedges)
  for (let i = 0; i < 4; i++) {
    const startA = (2 * Math.PI * i) / 4;
    const endA = (2 * Math.PI * (i + 1)) / 4;
    const sector = buildRingSector(innerPoly, middlePoly, startA, endA, 24);
    if (sector.length >= 3) segments.push(sector);
  }

  // Segments 5-12: outer ring (8 wedges)
  for (let i = 0; i < 8; i++) {
    const startA = (2 * Math.PI * i) / 8;
    const endA = (2 * Math.PI * (i + 1)) / 8;
    const sector = buildRingSector(middlePoly, outerPoly, startA, endA, 24);
    if (sector.length >= 3) segments.push(sector);
  }

  return segments;
}

function generateCircleSpotSegments(
  contour: Point[],
  radius: number,
  spacing: number,
  borderOffset: number
): Point[][] {
  const segments: Point[][] = [];
  if (contour.length < 3 || radius <= 0) return segments;

  const centroid = polygonCentroid(contour);
  let covXX = 0, covXY = 0, covYY = 0;
  for (const p of contour) {
    const dx = p.x - centroid.x, dy = p.y - centroid.y;
    covXX += dx * dx;
    covXY += dx * dy;
    covYY += dy * dy;
  }
  const n = contour.length;
  covXX /= n; covXY /= n; covYY /= n;

  const trace = covXX + covYY;
  const det = covXX * covYY - covXY * covXY;
  const disc = trace * trace - 4 * det;
  const sqrtDisc = disc >= 0 ? Math.sqrt(disc) : 0;
  const lambda1 = (trace + sqrtDisc) / 2;

  let majorX: number, majorY: number;
  if (Math.abs(covXY) > 1e-12 || Math.abs(covXX - lambda1) > 1e-12) {
    majorX = covXY;
    majorY = lambda1 - covXX;
    const nm = Math.sqrt(majorX * majorX + majorY * majorY);
    if (nm > 1e-12) { majorX /= nm; majorY /= nm; }
  } else {
    majorX = 1; majorY = 0;
  }

  const minorX = -majorY;
  const minorY = majorX;

  let minProj = Infinity, maxProj = -Infinity;
  for (const p of contour) {
    const proj = (p.x - centroid.x) * majorX + (p.y - centroid.y) * majorY;
    if (proj < minProj) minProj = proj;
    if (proj > maxProj) maxProj = proj;
  }

  const makeCirclePoly = (cx: number, cy: number, r: number): Point[] => {
    const pts: Point[] = [];
    for (let i = 0; i < 36; i++) {
      const a = (2 * Math.PI * i) / 36;
      pts.push({ x: cx + r * Math.cos(a), y: cy + r * Math.sin(a) });
    }
    return pts;
  };

  const findCrossSection = (proj: number): { min: number; max: number; center: number } | null => {
    let minM = Infinity, maxM = -Infinity;
    let foundAny = false;

    const searchStep = Math.max(1, radius / 8);
    const searchRange = Math.max((maxProj - minProj) * 0.4, radius * 5);

    for (let offset = 0; offset <= searchRange; offset += searchStep) {
      for (const dir of [-1, 1]) {
        const m = offset * dir;
        const wx = centroid.x + proj * majorX + m * minorX;
        const wy = centroid.y + proj * majorY + m * minorY;
        if (isPointInPolygon({ x: wx, y: wy }, contour)) {
          if (m < minM) minM = m;
          if (m > maxM) maxM = m;
          foundAny = true;
        }
      }
    }

    if (!foundAny || maxM - minM < radius * 1.5) return null;

    const center = (minM + maxM) / 2;
    return { min: minM, max: maxM, center };
  };

  const circleFits = (cx: number, cy: number): boolean => {
    const testPts = makeCirclePoly(cx, cy, radius);
    let inside = 0;
    for (const pt of testPts) {
      if (isPointInPolygon(pt, contour)) inside++;
    }
    return inside >= 34;
  };

  const startProj = minProj + radius + borderOffset;
  const endProj = maxProj - radius - borderOffset;
  if (startProj >= endProj) return segments;

  let proj = startProj;
  const maxIter = 200;
  let iter = 0;

  while (proj <= endProj && iter < maxIter) {
    iter++;
    const cross = findCrossSection(proj);

    if (cross) {
      const cxC = centroid.x + proj * majorX + cross.center * minorX;
      const cyC = centroid.y + proj * majorY + cross.center * minorY;

      let placed = false;

      if (circleFits(cxC, cyC)) {
        segments.push(makeCirclePoly(cxC, cyC, radius));
        placed = true;
      } else {
        const shift = radius * 2;

        const mL = cross.center - shift;
        const cxL = centroid.x + proj * majorX + mL * minorX;
        const cyL = centroid.y + proj * majorY + mL * minorY;
        if (circleFits(cxL, cyL)) {
          segments.push(makeCirclePoly(cxL, cyL, radius));
          placed = true;
        }

        if (!placed) {
          const mH = cross.center + shift;
          const cxH = centroid.x + proj * majorX + mH * minorX;
          const cyH = centroid.y + proj * majorY + mH * minorY;
          if (circleFits(cxH, cyH)) {
            segments.push(makeCirclePoly(cxH, cyH, radius));
            placed = true;
          }
        }
      }

      if (!placed) {
        segments.push(makeCirclePoly(cxC, cyC, radius));
      }
    }

    proj += spacing;
  }

  return segments;
}

function generateDiametralSegments(
  contour: Point[],
  lineCount: number,
  angleBetweenLines: number,
  segmentsPerLine: number
): Point[][] {
  const segments: Point[][] = [];
  if (contour.length < 3 || lineCount < 1 || segmentsPerLine < 1) return segments;

  const center = polygonCentroid(contour);
  const halfAngle = (angleBetweenLines * Math.PI) / 180;

  for (let i = 0; i < lineCount; i++) {
    const angle = i * halfAngle;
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

    const segSize = lineLen / segmentsPerLine;

    const perpX = -sinA;
    const perpY = cosA;

    for (let j = 0; j < segmentsPerLine; j++) {
      const t = (j + 0.5) / segmentsPerLine;
      const segCenterX = p2.x + (p1.x - p2.x) * t;
      const segCenterY = p2.y + (p1.y - p2.y) * t;

      const half = segSize / 2;
      const segPoly = [
        { x: segCenterX - cosA * half + perpX * half, y: segCenterY - sinA * half + perpY * half },
        { x: segCenterX + cosA * half + perpX * half, y: segCenterY + sinA * half + perpY * half },
        { x: segCenterX + cosA * half - perpX * half, y: segCenterY + sinA * half - perpY * half },
        { x: segCenterX - cosA * half - perpX * half, y: segCenterY - sinA * half - perpY * half }
      ];
      segments.push(segPoly);
    }
  }

  return segments;
}

import { isPointInPolygon } from './geometry';

export {
  generateRadial13Segments,
  generateCircleSpotSegments,
  generateDiametralSegments
};
