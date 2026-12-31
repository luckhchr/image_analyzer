export interface Point {
  x: number;
  y: number;
}

function isPointInPolygon(point: Point, polygon: Point[]): boolean {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i].x, yi = polygon[i].y;
    const xj = polygon[j].x, yj = polygon[j].y;

    const intersect = ((yi > point.y) !== (yj > point.y))
        && (point.x < (xj - xi) * (point.y - yi) / (yj - yi) + xi);
    if (intersect) inside = !inside;
  }
  return inside;
}

function polygonArea(polygon: Point[]): number {
  let area = 0;
  const n = polygon.length;
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    area += polygon[i].x * polygon[j].y;
    area -= polygon[j].x * polygon[i].y;
  }
  return Math.abs(area) / 2;
}

function polygonCentroid(polygon: Point[]): Point {
  let cx = 0, cy = 0, area = 0;
  const n = polygon.length;
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    const cross = polygon[i].x * polygon[j].y - polygon[j].x * polygon[i].y;
    area += cross;
    cx += (polygon[i].x + polygon[j].x) * cross;
    cy += (polygon[i].y + polygon[j].y) * cross;
  }
  if (Math.abs(area) < 1e-12) {
    cx = polygon.reduce((s, p) => s + p.x, 0) / n;
    cy = polygon.reduce((s, p) => s + p.y, 0) / n;
    return { x: cx, y: cy };
  }
  area *= 0.5;
  cx /= (6 * area);
  cy /= (6 * area);
  return { x: cx, y: cy };
}

function shrinkPolygon(polygon: Point[], shrinkFactor: number): Point[] {
  if (shrinkFactor <= 0 || polygon.length === 0) return polygon;
  const c = polygonCentroid(polygon);
  return polygon.map(p => ({
    x: p.x + (c.x - p.x) * shrinkFactor,
    y: p.y + (c.y - p.y) * shrinkFactor
  }));
}

function collectRayIntersections(polygon: Point[], cx: number, cy: number, angle: number): number[] {
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const ts: number[] = [];

  for (let i = 0; i < polygon.length; i++) {
    const j = (i + 1) % polygon.length;
    const ax = polygon[i].x - cx;
    const ay = polygon[i].y - cy;
    const dx = polygon[j].x - polygon[i].x;
    const dy = polygon[j].y - polygon[i].y;

    const denom = dx * sin - dy * cos;
    if (Math.abs(denom) < 1e-12) continue;

    const t = (ay * dx - ax * dy) / denom;
    const u = (cos * ay - sin * ax) / denom;

    if (t > 1e-6 && u >= -1e-6 && u <= 1 + 1e-6) {
      ts.push(t);
    }
  }

  ts.sort((a, b) => a - b);
  return ts.filter((t, idx, arr) => idx === 0 || Math.abs(t - arr[idx - 1]) > 1e-4);
}

function segmentsCross(a: Point, b: Point, c: Point, d: Point): boolean {
  const orient = (px: number, py: number, qx: number, qy: number, rx: number, ry: number) =>
    (qx - px) * (ry - py) - (qy - py) * (rx - px);
  const o1 = orient(c.x, c.y, d.x, d.y, a.x, a.y);
  const o2 = orient(c.x, c.y, d.x, d.y, b.x, b.y);
  const o3 = orient(a.x, a.y, b.x, b.y, c.x, c.y);
  const o4 = orient(a.x, a.y, b.x, b.y, d.x, d.y);
  return ((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) &&
         ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0));
}

// True if the (closed) contour crosses itself. Crossings in a corrected
// contour are local, so only nearby segment pairs are checked.
function hasSelfIntersections(pts: Point[]): boolean {
  const n = pts.length;
  if (n < 4) return false;
  const W = Math.min(40, n - 2);
  for (let i = 0; i < n; i++) {
    const a = pts[i], b = pts[(i + 1) % n];
    for (let k = 2; k <= W; k++) {
      const j = (i + k) % n;
      if (segmentsCross(a, b, pts[j], pts[(j + 1) % n])) return true;
    }
  }
  return false;
}

// Remove vertices until the contour is simple (never crosses itself). Each
// pass removes the spikiest of the two vertices a crossing closes through;
// a clean contour is returned unchanged.
function removeSelfIntersections(pts: Point[]): Point[] {
  const out = pts.map(p => ({ x: p.x, y: p.y }));
  for (let pass = 0; pass < 200; pass++) {
    const n = out.length;
    if (n < 4) break;
    const W = Math.min(40, n - 2);
    let victim = -1;
    outer:
    for (let i = 0; i < n; i++) {
      const a = out[i], b = out[(i + 1) % n];
      for (let k = 2; k <= W; k++) {
        const j = (i + k) % n;
        if (!segmentsCross(a, b, out[j], out[(j + 1) % n])) continue;
        const excess = (v: number): number => {
          const p0 = out[(v - 1 + n) % n], p1 = out[v], p2 = out[(v + 1) % n];
          return Math.hypot(p1.x - p0.x, p1.y - p0.y) +
                 Math.hypot(p2.x - p1.x, p2.y - p1.y) -
                 Math.hypot(p2.x - p0.x, p2.y - p0.y);
        };
        const v1 = (i + 1) % n;
        victim = excess(j) > excess(v1) ? j : v1;
        break outer;
      }
    }
    if (victim < 0) break;
    out.splice(victim, 1);
  }
  return out;
}

// Geometric removal of the visible object sides from a silhouette contour, for
// a camera looking straight down (nadir) from cameraHeightMm above the tray.
//
// The silhouette's outer edge already coincides with the true top-face
// boundary, except on the center-facing side: there the silhouette is the
// visible wall base (z=0), which projects closer to the image center than
// the wall top (z=h). For a silhouette point P at image distance d from the
// center, the exact correction is the radial scaling P -> P * H/(H-h), i.e.
// a displacement of d * h/(H-h) away from the center. Points whose outward
// normal faces away from the center are top-face boundary points and are
// left untouched. The displacement does not depend on px/mm (it cancels
// out).
//
// At each silhouette corner where a center-facing wall base meets a top-face
// edge, the facing sign is ~0 over the projected 3D corner edge (a radial
// run), so the run is collapsed onto its top-face end. The facing is
// thresholded and median-filtered before use, so noise on a real mask
// boundary cannot flip isolated points. A final sanitize pass resets
// displacement outliers, drops consecutive duplicates, and removes
// self-intersections so the corrected boundary is always a clean, simple
// (non-crossing) contour.
function excludeSidesFromContour(
  contour: Point[],
  centroid: Point,
  objectHeightMm: number,
  cameraHeightMm: number,
  _cameraOffsetXmm: number,
  _cameraOffsetYmm: number,
  imgW: number,
  imgH: number,
  ppm: number
): Point[] {
  if (!contour.length || !ppm || !cameraHeightMm || !objectHeightMm) return contour;
  if (cameraHeightMm <= objectHeightMm) return contour;
  const n = contour.length;
  if (n < 3) return contour;

  const cx = imgW / 2;
  const cy = imgH / 2;
  const scale = cameraHeightMm / (cameraHeightMm - objectHeightMm);

  // Cumulative arc length (density-independent windows below).
  const cum = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    cum[i + 1] = cum[i] + Math.hypot(contour[j].x - contour[i].x, contour[j].y - contour[i].y);
  }
  const total = cum[n];
  if (total < 1e-9) return contour;

  // Point at absolute arc position `pos` (wraps around the contour).
  const pointAtPos = (pos: number): Point => {
    let target = pos % total;
    if (target < 0) target += total;
    let lo = 0, hi = n;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cum[mid + 1] < target) lo = mid + 1; else hi = mid;
    }
    const a = contour[lo];
    const b = contour[(lo + 1) % n];
    const l0 = cum[lo];
    const l1 = cum[lo + 1];
    const f = l1 - l0 > 1e-12 ? (target - l0) / (l1 - l0) : 0;
    return { x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f };
  };
  const pointAt = (i: number, off: number): Point => pointAtPos(cum[i] + off);

  // Outward normal per point from a wide arc window (robust at stair-stepped
  // corners), then facing = how much the point faces the image center.
  const WIN = 20;
  const facing = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const p = contour[i];
    const rx = p.x - cx;
    const ry = p.y - cy;
    const d = Math.hypot(rx, ry);
    if (d < 1e-9) continue;
    const next = pointAt(i, WIN);
    const prev = pointAt(i, -WIN);
    let nx = -(next.y - prev.y);
    let ny = next.x - prev.x;
    const nl = Math.hypot(nx, ny);
    if (nl < 1e-12) continue;
    nx /= nl;
    ny /= nl;
    if (nx * (p.x - centroid.x) + ny * (p.y - centroid.y) < 0) { nx = -nx; ny = -ny; }
    facing[i] = -(nx * rx + ny * ry) / d;
  }

  // Facing state per point: +1 = wall base (faces the image center),
  // -1 = top-face edge, 0 = neutral (corner zone, where the silhouette runs
  // radially and the facing is ~0). The raw state is median-filtered so a
  // few noisy points on a real mask boundary cannot flip to the wrong class.
  const FACING_EPS = 0.05;
  const RAD = 7;
  const rawState = new Int8Array(n);
  for (let i = 0; i < n; i++) {
    rawState[i] = facing[i] > FACING_EPS ? 1 : facing[i] < -FACING_EPS ? -1 : 0;
  }
  const state = new Int8Array(n);
  if (n <= 2 * RAD + 1) {
    state.set(rawState);
  } else {
    for (let i = 0; i < n; i++) {
      const vals = new Array<number>(2 * RAD + 1);
      for (let k = -RAD; k <= RAD; k++) vals[k + RAD] = rawState[(i + k + n) % n];
      vals.sort((a, b) => a - b);
      state[i] = vals[RAD];
    }
  }

  // Step gate: center-facing silhouette points are wall bases and get the
  // exact full radial scaling; the rest are top-face boundary points.
  const result: Point[] = new Array(n);
  const scaled = (p: Point): Point => ({ x: cx + (p.x - cx) * scale, y: cy + (p.y - cy) * scale });
  for (let i = 0; i < n; i++) {
    const p = contour[i];
    const d = Math.hypot(p.x - cx, p.y - cy);
    result[i] = d < 1e-9 || state[i] !== 1 ? p : scaled(p);
  }

  // Silhouette corners: transitions between wall (+1) and top (-1) state in
  // contour order; neutral (0) zones are the radial corner runs themselves.
  interface Crossing {
    pos: number;    // arc position of the flip
    point: Point;   // flip point
  }
  const crossings: Crossing[] = [];
  let firstSign = 0, firstPos = 0;
  let firstPt: Point = contour[0];
  let lastSign = 0;
  for (let i = 0; i < n; i++) {
    const s = state[i];
    if (s === 0) continue;
    if (firstSign === 0) { firstSign = s; firstPos = cum[i]; firstPt = contour[i]; }
    if (lastSign !== 0 && s !== lastSign) {
      crossings.push({ pos: cum[i], point: contour[i] });
    }
    lastSign = s;
  }
  if (firstSign !== 0 && lastSign !== 0 && firstSign !== lastSign) {
    crossings.push({ pos: firstPos, point: firstPt });
  }

  // Corner handling. Around a silhouette corner the raw silhouette runs:
  // top-face edge -> 3D corner edge -> wall
  // base edge. The 3D corner edge (projected vertical box edge, or the
  // visibility edge of a rounded corner) is a RADIAL segment: all its points
  // project along the same ray from the image center. The wide window smears
  // the facing sign over the whole corner, so the step gate misclassifies
  // points near it. The radial run around the flip is walked out in both
  // directions (its ends are the two corner kinks); the run collapses onto
  // its top end (the top-face corner), and a short extension beyond each
  // kink is reclassified (top side: stay put, wall side: full scaling).
  const EXT = 25;        // reclassification extension beyond each kink, px
  const ANG = Math.PI / 18; // 10 degrees: the silhouette is "radial" below this
  const TURN_K = 8;      // chord half-length for the direction metric, px
  if (crossings.length > 0) {
    // Undirected angle between the local silhouette direction and the radial
    // line through the point (0 = radial, either traversal direction).
    const radialDev = (pos: number): number => {
      const p = pointAtPos(pos);
      const rx = p.x - cx, ry = p.y - cy;
      const rd = Math.hypot(rx, ry);
      if (rd < 1e-9) return Math.PI;
      const a = pointAtPos(pos - TURN_K);
      const b = pointAtPos(pos + TURN_K);
      const ux = b.x - a.x, uy = b.y - a.y;
      const ul = Math.hypot(ux, uy);
      if (ul < 1e-9) return Math.PI;
      const cos = (ux * rx + uy * ry) / (ul * rd);
      const a2 = Math.acos(Math.min(1, Math.max(-1, cos)));
      return Math.min(a2, Math.PI - a2);
    };
    // Process flips in contour order; skip a flip that falls inside the
    // run+extension of an already-processed corner (a single corner can
    // produce several near-duplicate facing flips).
    const ordered = [...crossings].sort((a, b) => a.pos - b.pos);
    const covered: Array<{ lo: number; hi: number }> = [];
    for (const c of ordered) {
      if (covered.some(({ lo, hi }) =>
        (c.pos - lo + total) % total <= (hi - lo + total) % total)) continue;

      // Walk the radial run out from the flip in both contour directions
      // (the run may be traversed toward or away from the image center).
      // The run is at most the radial band at the flip plus a margin.
      const band = Math.hypot(c.point.x - cx, c.point.y - cy) * (scale - 1);
      const maxWalk = Math.ceil(band) + 15;
      let endF = c.pos;
      let endB = c.pos;
      for (let q = 1; q <= maxWalk; q++) {
        const pos = (c.pos + q) % total;
        if (radialDev(pos) > ANG) break;
        endF = pos;
      }
      for (let q = 1; q <= maxWalk; q++) {
        const pos = (c.pos - q + total) % total;
        if (radialDev(pos) > ANG) break;
        endB = pos;
      }
      const runLen = (endF - endB + total) % total;
      if (runLen < 6) continue; // no radial run: no corner

      // Top end = the end farther from the image center (the top-face
      // corner); the base end is the near end.
      const pf = pointAtPos(endF);
      const pb = pointAtPos(endB);
      const dF = Math.hypot(pf.x - cx, pf.y - cy);
      const dB = Math.hypot(pb.x - cx, pb.y - cy);
      const endTop = dF >= dB ? endF : endB;
      const endWall = dF >= dB ? endB : endF;
      const topDir = endTop === endF ? 1 : -1;

      // Collapse the radial run (endWall -> endTop along topDir) onto its
      // top end: the projected 3D corner edge maps to the top-face corner.
      const vTop = pointAtPos(endTop);
      const collapseLen = (topDir === 1
        ? (endTop - endWall + total) % total
        : (endWall - endTop + total) % total);
      for (let i = 0; i < n; i++) {
        const d = topDir === 1
          ? (cum[i] - endWall + total) % total
          : (endWall - cum[i] + total) % total;
        if (d <= collapseLen) result[i] = vTop;
      }
      // Reclassify the smeared extensions beyond the kinks.
      for (let i = 0; i < n; i++) {
        const dTop = topDir === 1
          ? (cum[i] - endTop + total) % total
          : (endTop - cum[i] + total) % total;
        if (dTop > 0.5 && dTop <= EXT) { result[i] = contour[i]; continue; }
        const dWall = topDir === 1
          ? (endWall - cum[i] + total) % total
          : (cum[i] - endWall + total) % total;
        if (dWall > 0.5 && dWall <= EXT) result[i] = scaled(contour[i]);
      }

      const lo = topDir === 1
        ? (endWall - EXT + total) % total
        : (endTop - EXT + total) % total;
      const hi = topDir === 1
        ? (endTop + EXT) % total
        : (endWall + EXT) % total;
      covered.push({ lo, hi });
    }
  }

  // Final sanitize so the corrected boundary is clean:
  // (1) reset points whose correction displacement is a local outlier (a
  //     misclassification blip the state filter missed) back to the raw
  //     position;
  // (2) drop consecutive duplicates (the corner-collapse fan);
  // (3) remove self-intersections so the boundary can never cross itself.
  let maxBand = 0;
  const disp = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const d = Math.hypot(contour[i].x - cx, contour[i].y - cy);
    maxBand = Math.max(maxBand, d * (scale - 1));
    disp[i] = Math.hypot(result[i].x - contour[i].x, result[i].y - contour[i].y);
  }
  if (maxBand > 4 && n > 2 * RAD + 1) {
    for (let i = 0; i < n; i++) {
      const vals = new Array<number>(2 * RAD + 1);
      for (let k = -RAD; k <= RAD; k++) vals[k + RAD] = disp[(i + k + n) % n];
      vals.sort((a, b) => a - b);
      if (Math.abs(disp[i] - vals[RAD]) > 0.6 * maxBand) result[i] = contour[i];
    }
  }
  const dedup: Point[] = [];
  for (const p of result) {
    const last = dedup[dedup.length - 1];
    if (!last || Math.hypot(p.x - last.x, p.y - last.y) >= 0.5) dedup.push(p);
  }
  if (dedup.length > 2) {
    const f0 = dedup[0], f1 = dedup[dedup.length - 1];
    if (Math.hypot(f0.x - f1.x, f0.y - f1.y) < 0.5) dedup.pop();
  }
  return removeSelfIntersections(dedup);
}

export {
  isPointInPolygon,
  polygonArea,
  polygonCentroid,
  shrinkPolygon,
  collectRayIntersections,
  excludeSidesFromContour,
  hasSelfIntersections,
  removeSelfIntersections
};
