import { rgbToLab } from './color';
import { isPointInPolygon } from './geometry';

export interface CrackResult {
  /** Per-pixel kept-crack mask in raster order of the ROI bounding box (1 = crack). */
  mask: Uint8Array;
  /** Per-pixel in-contour flag for the same grid (1 = inside the ROI contour). */
  inContour: Uint8Array;
  bbox: { x: number; y: number; width: number; height: number };
  totalCrackArea: number;
  regionCount: number;
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

/**
 * Fill small enclosed background holes inside the kept crack mask so each region
 * is a solid blob. Background = in-contour pixels that are not crack; flood-fill
 * it from the bounding-box border, then fill any interior (unreached) hole ONLY
 * if its area is below `maxHoleArea`. Large enclosed regions (e.g. a baked centre
 * ringed by bright surface) are real distinct areas and must NOT be swallowed —
 * filling them unconditionally made crack == the whole ROI. Returns filled pixels.
 */
function fillHoles(mask: Uint8Array, inContour: Uint8Array, bbW: number, bbH: number, maxHoleArea: number): number {
  const n = bbW * bbH;
  const visited = new Uint8Array(n);
  const stack: number[] = [];
  const isBg = (i: number) => inContour[i] === 1 && mask[i] === 0;

  for (let x = 0; x < bbW; x++) {
    for (const y of [0, bbH - 1]) {
      const i = y * bbW + x;
      if (isBg(i) && !visited[i]) { visited[i] = 1; stack.push(i); }
    }
  }
  for (let y = 0; y < bbH; y++) {
    for (const x of [0, bbW - 1]) {
      const i = y * bbW + x;
      if (isBg(i) && !visited[i]) { visited[i] = 1; stack.push(i); }
    }
  }

  while (stack.length > 0) {
    const cur = stack.pop() as number;
    const cx = cur % bbW;
    const cy = (cur / bbW) | 0;
    for (let d = 0; d < 4; d++) {
      const nx = cx + (d === 0 ? 1 : d === 1 ? -1 : 0);
      const ny = cy + (d === 2 ? 1 : d === 3 ? -1 : 0);
      if (nx < 0 || ny < 0 || nx >= bbW || ny >= bbH) continue;
      const ni = ny * bbW + nx;
      if (!isBg(ni) || visited[ni]) continue;
      visited[ni] = 1;
      stack.push(ni);
    }
  }

  // Fill only small enclosed holes. Each unreached background component is a hole;
  // keep it as non-crack when it is large enough to be its own region.
  let added = 0;
  for (let i = 0; i < n; i++) {
    if (!isBg(i) || visited[i]) continue;
    const comp: number[] = [];
    stack.length = 0;
    stack.push(i);
    visited[i] = 1;
    while (stack.length > 0) {
      const cur = stack.pop() as number;
      comp.push(cur);
      const cx = cur % bbW;
      const cy = (cur / bbW) | 0;
      for (let d = 0; d < 4; d++) {
        const nx = cx + (d === 0 ? 1 : d === 1 ? -1 : 0);
        const ny = cy + (d === 2 ? 1 : d === 3 ? -1 : 0);
        if (nx < 0 || ny < 0 || nx >= bbW || ny >= bbH) continue;
        const ni = ny * bbW + nx;
        if (!isBg(ni) || visited[ni]) continue;
        visited[ni] = 1;
        stack.push(ni);
      }
    }
    if (comp.length < maxHoleArea) {
      for (const p of comp) mask[p] = 1;
      added += comp.length;
    }
  }
  return added;
}

/**
 * Detect clean crack region(s) inside an ROI.
 *
 * A pixel is a raw "crack" hit when its L* exceeds the ROI's own median L* by
 * `delta`. Raw hits are noisy (texture/specular), so they are denoised with a
 * box-blur density filter (a pixel survives only if at least half of its valid
 * neighbourhood is bright) and then reduced to connected components, keeping
 * every region whose area is >= minAreaPx. The result is a coherent,
 * subtractable crack mask rather than scattered pixels.
 */
export function computeCrackMask(
  data: Uint8ClampedArray,
  bbW: number,
  bbH: number,
  contour: { x: number; y: number }[],
  bboxX: number,
  bboxY: number,
  delta: number,
  minAreaPx: number,
  kernel = 7,
): CrackResult {
  const n = bbW * bbH;
  const emptyBBox = { x: bboxX, y: bboxY, width: bbW, height: bbH };

  if (bbW <= 0 || bbH <= 0) {
    return { mask: new Uint8Array(0), inContour: new Uint8Array(0), bbox: emptyBBox, totalCrackArea: 0, regionCount: 0 };
  }

  const inContour = new Uint8Array(n);
  const lArr = new Float32Array(n).fill(-1);
  const lValues: number[] = [];

  for (let py = 0; py < bbH; py++) {
    for (let px = 0; px < bbW; px++) {
      const i = py * bbW + px;
      if (!isPointInPolygon({ x: bboxX + px, y: bboxY + py }, contour)) continue;
      inContour[i] = 1;
      const idx = i * 4;
      const lab = rgbToLab(data[idx], data[idx + 1], data[idx + 2]);
      lArr[i] = lab.l;
      lValues.push(lab.l);
    }
  }

  if (lValues.length === 0) {
    return { mask: new Uint8Array(n), inContour, bbox: emptyBBox, totalCrackArea: 0, regionCount: 0 };
  }

  const threshold = median(lValues) + delta;

  // Raw bright-hit mask.
  const raw = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (inContour[i] && lArr[i] > threshold) raw[i] = 1;
  }

  // Box-blur density denoise: keep a pixel only if >= half of its valid
  // (in-contour) k×k neighbourhood is bright. Separable running sums.
  const half = Math.floor(kernel / 2);
  const hBright = new Float32Array(n);
  const hValid = new Float32Array(n);

  for (let py = 0; py < bbH; py++) {
    let bright = 0, valid = 0;
    const rowStart = py * bbW;
    for (let px = -half; px <= half; px++) {
      if (px >= 0 && px < bbW) {
        const i = rowStart + px;
        bright += raw[i];
        valid += inContour[i];
      }
    }
    for (let px = 0; px < bbW; px++) {
      hBright[rowStart + px] = bright;
      hValid[rowStart + px] = valid;
      const addX = px + half + 1;
      const remX = px - half;
      if (addX < bbW) {
        const i = rowStart + addX;
        bright += raw[i];
        valid += inContour[i];
      }
      if (remX >= 0) {
        const i = rowStart + remX;
        bright -= raw[i];
        valid -= inContour[i];
      }
    }
  }

  const denoised = new Uint8Array(n);
  for (let px = 0; px < bbW; px++) {
    let bright = 0, valid = 0;
    for (let py = -half; py <= half; py++) {
      if (py >= 0 && py < bbH) {
        const i = py * bbW + px;
        bright += hBright[i];
        valid += hValid[i];
      }
    }
    for (let py = 0; py < bbH; py++) {
      const i = py * bbW + px;
      if (inContour[i] && valid > 0 && bright / valid >= 0.5) denoised[i] = 1;
      const addY = py + half + 1;
      const remY = py - half;
      if (addY < bbH) {
        const j = addY * bbW + px;
        bright += hBright[j];
        valid += hValid[j];
      }
      if (remY >= 0) {
        const j = remY * bbW + px;
        bright -= hBright[j];
        valid -= hValid[j];
      }
    }
  }

  // Connected components (8-connected); keep regions with area >= minAreaPx.
  const visited = new Uint8Array(n);
  const mask = new Uint8Array(n);
  let totalCrackArea = 0;
  let regionCount = 0;
  const stack: number[] = [];

  for (let i = 0; i < n; i++) {
    if (!denoised[i] || visited[i]) continue;

    // Flood fill this component.
    const comp: number[] = [];
    stack.length = 0;
    stack.push(i);
    visited[i] = 1;
    while (stack.length > 0) {
      const cur = stack.pop() as number;
      comp.push(cur);
      const cx = cur % bbW;
      const cy = (cur / bbW) | 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = cx + dx;
          const ny = cy + dy;
          if (nx < 0 || ny < 0 || nx >= bbW || ny >= bbH) continue;
          const ni = ny * bbW + nx;
          if (!denoised[ni] || visited[ni]) continue;
          visited[ni] = 1;
          stack.push(ni);
        }
      }
    }

    if (comp.length >= minAreaPx) {
      for (const p of comp) mask[p] = 1;
      totalCrackArea += comp.length;
      regionCount++;
    }
  }

  // Fill only small enclosed holes (below the min-region area) so each kept region
  // is a solid blob without swallowing large distinct areas.
  if (regionCount > 0) {
    totalCrackArea += fillHoles(mask, inContour, bbW, bbH, minAreaPx);
  }

  return { mask, inContour, bbox: emptyBBox, totalCrackArea, regionCount };
}
