import type { HistogramBin } from '../types/analysis';

/**
 * Shared histogram building blocks.
 *
 * buildHistogram is the exact algorithm used by both the pixel-analysis
 * engine and the segment-method histograms; the report backend
 * (reports/statistics.py compute_histogram) is a 1:1 port of it, so
 * workspace and report charts always match.
 */
export function buildHistogram(values: number[], binCount: number): HistogramBin[] {
  if (values.length === 0) return [];
  let min = values[0], max = values[0];
  for (let i = 1; i < values.length; i++) {
    if (values[i] < min) min = values[i];
    if (values[i] > max) max = values[i];
  }
  if (min === max) {
    return [{ low: min, high: max, count: values.length }];
  }
  const binWidth = (max - min) / binCount;
  const bins: HistogramBin[] = [];
  for (let i = 0; i < binCount; i++) {
    bins.push({ low: min + i * binWidth, high: min + (i + 1) * binWidth, count: 0 });
  }
  for (const v of values) {
    let idx = Math.floor((v - min) / binWidth);
    if (idx >= binCount) idx = binCount - 1;
    bins[idx].count++;
  }
  return bins;
}

/** Loose segment shape shared by full SegmentStats, slim report segments and mocks. */
export interface SegmentLike {
  avg_lab?: { l: number; a: number; b: number } | null;
  avg_hsl?: { h: number; s: number; l: number } | null;
  avg_rgb?: { r: number; g: number; b: number } | null;
  area?: number | null;
  shade_name?: string | null;
  classification?: string | number | null;
  corrected_lab?: { l: number; a: number; b: number } | null;
}

/** One bin of a categorical (one-per-category) histogram. */
export interface CategoricalBin {
  label: string;
  count: number;
}

/**
 * Categorical histogram: one bin per unique value, count per value.
 * Numeric-looking labels sort numerically (so 2 < 10), the rest alphabetically.
 */
export function buildCategoricalHistogram(values: string[]): CategoricalBin[] {
  const counts = new Map<string, number>();
  for (const v of values) {
    counts.set(v, (counts.get(v) ?? 0) + 1);
  }
  const labels = [...counts.keys()];
  const allNumeric = labels.every(l => l.trim() !== '' && !Number.isNaN(Number(l)));
  labels.sort((a, b) => (allNumeric ? Number(a) - Number(b) : a.localeCompare(b)));
  return labels.map(label => ({ label, count: counts.get(label)! }));
}

/**
 * Shade label of a segment. Prefers the live `getShadeName` (matches the
 * overlay/segment table), falling back to the enriched `shade_name` /
 * `classification` fields (as stored on collected report entries).
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function segmentShadeLabel(segment: any, getShadeName?: (segment: any, correctedLab?: any) => string | null): string | null {
  if (getShadeName) {
    const s = getShadeName(segment, segment.corrected_lab ?? undefined);
    if (s != null && s !== '') return String(s);
  }
  if (segment.shade_name != null && segment.shade_name !== '') return String(segment.shade_name);
  if (segment.classification != null && segment.classification !== '') return String(segment.classification);
  return null;
}

export interface ObjectCategoricalValues {
  objectId: string;
  values: string[];
}

/** Per-segment categorical values grouped per object (skips empty objects). */
export function evaluationCategoricalValues(
  evaluations: Array<{ object_id: string; segments?: SegmentLike[] }>,
  valueFn: (segment: SegmentLike) => string | null,
): ObjectCategoricalValues[] {
  const out: ObjectCategoricalValues[] = [];
  for (const ev of evaluations) {
    const values: string[] = [];
    for (const seg of ev.segments || []) {
      const v = valueFn(seg as any);
      if (v != null && v !== '') values.push(v);
    }
    if (values.length > 0) out.push({ objectId: ev.object_id, values });
  }
  return out;
}

/**
 * Metric value of one segment for a histogram variable.
 * Returns null when the variable does not apply (e.g. Shade — categorical).
 */
export function segmentMetricValue(segment: SegmentLike, variable: string): number | null {
  const lab = segment.avg_lab;
  const hsl = segment.avg_hsl;
  const rgb = segment.avg_rgb;
  switch (variable) {
    case 'L*': return lab?.l ?? null;
    case 'a*': return lab?.a ?? null;
    case 'b*': return lab?.b ?? null;
    case 'C':
      if (!lab) return null;
      return Math.sqrt(lab.a * lab.a + lab.b * lab.b);
    case 'h°':
      if (!lab) return null;
      return (Math.atan2(lab.b, lab.a) * 180 / Math.PI + 360) % 360;
    case 'L': return hsl?.l ?? null;
    case 'S': return hsl?.s ?? null;
    case 'H': return hsl?.h ?? null;
    case 'R': return rgb?.r ?? null;
    case 'G': return rgb?.g ?? null;
    case 'B': return rgb?.b ?? null;
    case 'area': return segment.area ?? null;
    default:
      return null;
  }
}

export interface ObjectHistogramValues {
  objectId: string;
  values: number[];
}

/** Per-segment metric values grouped per object (skips empty objects). */
export function evaluationHistogramValues(
  evaluations: Array<{ object_id: string; segments?: SegmentLike[] }>,
  variable: string,
): ObjectHistogramValues[] {
  const out: ObjectHistogramValues[] = [];
  for (const ev of evaluations) {
    const values: number[] = [];
    for (const seg of ev.segments || []) {
      const v = segmentMetricValue(seg, variable);
      if (v !== null && Number.isFinite(v)) values.push(v);
    }
    if (values.length > 0) out.push({ objectId: ev.object_id, values });
  }
  return out;
}
