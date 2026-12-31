import { describe, it, expect } from 'vitest';
import {
  buildHistogram,
  buildCategoricalHistogram,
  evaluationHistogramValues,
  evaluationCategoricalValues,
  segmentMetricValue,
  segmentShadeLabel,
} from '../utils/histogram';

describe('buildHistogram', () => {
  it('computes equal-width bins with the max value clamped into the last bin', () => {
    const bins = buildHistogram([0.0, 1.0, 5.0, 9.999, 10.0], 4);
    expect(bins).toHaveLength(4);
    expect(bins.map(b => b.low)).toEqual([0.0, 2.5, 5.0, 7.5]);
    expect(bins.map(b => b.high)).toEqual([2.5, 5.0, 7.5, 10.0]);
    expect(bins.map(b => b.count)).toEqual([2, 0, 1, 2]);
  });

  it('returns a single bin when all values are identical', () => {
    expect(buildHistogram([3.0, 3.0, 3.0], 10)).toEqual([
      { low: 3.0, high: 3.0, count: 3 },
    ]);
  });

  it('returns an empty array for empty input', () => {
    expect(buildHistogram([], 10)).toEqual([]);
  });

  it('conserves the total count', () => {
    const values = Array.from({ length: 100 }, (_, i) => (i % 7));
    const bins = buildHistogram(values, 13);
    expect(bins.reduce((s, b) => s + b.count, 0)).toBe(values.length);
  });

  it('handles negative ranges', () => {
    const bins = buildHistogram([-10.0, -5.0, 0.0], 3);
    expect(bins[0].low).toBe(-10.0);
    expect(bins[bins.length - 1].high).toBe(0.0);
    expect(bins.reduce((s, b) => s + b.count, 0)).toBe(3);
  });
});

describe('segmentMetricValue', () => {
  const base = {
    avg_lab: { l: 50, a: 10, b: 20 },
    avg_hsl: { h: 300, s: 50, l: 50 },
    avg_rgb: { r: 1, g: 2, b: 3 },
  };

  it('returns LAB / HSL / RGB components directly', () => {
    expect(segmentMetricValue(base, 'L*')).toBe(50);
    expect(segmentMetricValue(base, 'a*')).toBe(10);
    expect(segmentMetricValue(base, 'b*')).toBe(20);
    expect(segmentMetricValue(base, 'L')).toBe(50);
    expect(segmentMetricValue(base, 'S')).toBe(50);
    expect(segmentMetricValue(base, 'H')).toBe(300);
    expect(segmentMetricValue(base, 'R')).toBe(1);
    expect(segmentMetricValue(base, 'G')).toBe(2);
    expect(segmentMetricValue(base, 'B')).toBe(3);
  });

  it('derives C* and h° from a/b', () => {
    expect(segmentMetricValue(base, 'C')).toBeCloseTo(Math.sqrt(500));
    expect(segmentMetricValue(base, 'h°')).toBeCloseTo(
      (Math.atan2(20, 10) * 180) / Math.PI
    );
  });

  it('returns null for the categorical Shade variable and unknown variables', () => {
    expect(segmentMetricValue(base, 'Shade')).toBeNull();
    expect(segmentMetricValue(base, 'classification')).toBeNull();
  });

  it('returns the segment area for the area variable', () => {
    expect(segmentMetricValue({ ...base, area: 1234 }, 'area')).toBe(1234);
    expect(segmentMetricValue(base, 'area')).toBeNull();
  });

  it('returns null when the source block is missing', () => {
    expect(segmentMetricValue({}, 'L*')).toBeNull();
    expect(segmentMetricValue({}, 'H')).toBeNull();
    expect(segmentMetricValue({}, 'R')).toBeNull();
  });
});

describe('evaluationHistogramValues', () => {
  it('groups segment values per object', () => {
    const result = evaluationHistogramValues([
      {
        object_id: 'obj_1',
        segments: [
          { avg_lab: { l: 50, a: 0, b: 0 }, avg_hsl: { h: 0, s: 0, l: 50 }, avg_rgb: { r: 1, g: 2, b: 3 } },
          { avg_lab: { l: 60, a: 0, b: 0 }, avg_hsl: { h: 0, s: 0, l: 60 }, avg_rgb: { r: 4, g: 5, b: 6 } },
        ],
      },
      {
        object_id: 'obj_2',
        segments: [
          { avg_lab: { l: 70, a: 0, b: 0 }, avg_hsl: { h: 0, s: 0, l: 70 }, avg_rgb: { r: 7, g: 8, b: 9 } },
        ],
      },
    ], 'L*');

    expect(result.map(r => r.objectId)).toEqual(['obj_1', 'obj_2']);
    expect(result[0].values).toEqual([50, 60]);
    expect(result[1].values).toEqual([70]);
  });

  it('skips objects without numeric values', () => {
    const result = evaluationHistogramValues([
      { object_id: 'obj_1', segments: [] },
      {
        object_id: 'obj_2',
        segments: [{ avg_lab: { l: 55, a: 0, b: 0 }, avg_hsl: { h: 0, s: 0, l: 55 }, avg_rgb: { r: 1, g: 1, b: 1 } }],
      },
    ], 'L*');

    expect(result.map(r => r.objectId)).toEqual(['obj_2']);
  });

  it('drops non-finite values', () => {
    const result = evaluationHistogramValues([
      {
        object_id: 'obj_1',
        segments: [
          { avg_lab: { l: NaN, a: 0, b: 0 }, avg_hsl: { h: 0, s: 0, l: 50 }, avg_rgb: { r: 1, g: 2, b: 3 } },
          { avg_lab: { l: 50, a: 0, b: 0 }, avg_hsl: { h: 0, s: 0, l: 50 }, avg_rgb: { r: 1, g: 2, b: 3 } },
        ],
      },
    ], 'L*');

    expect(result).toEqual([{ objectId: 'obj_1', values: [50] }]);
  });

  it('returns empty for no evaluations', () => {
    expect(evaluationHistogramValues([], 'L*')).toEqual([]);
  });
});

describe('buildCategoricalHistogram', () => {
  it('produces one bin per label with counts, numeric labels sorted numerically', () => {
    // 1 < 2 < 10 (numeric), not 1 < 10 < 2 (lexical)
    expect(buildCategoricalHistogram(['2', '1', '2', '10', '1'])).toEqual([
      { label: '1', count: 2 },
      { label: '2', count: 2 },
      { label: '10', count: 1 },
    ]);
  });

  it('sorts non-numeric labels alphabetically', () => {
    expect(buildCategoricalHistogram(['beta', 'alpha', 'beta'])).toEqual([
      { label: 'alpha', count: 1 },
      { label: 'beta', count: 2 },
    ]);
  });

  it('returns empty for empty input', () => {
    expect(buildCategoricalHistogram([])).toEqual([]);
  });

  it('conserves the total count', () => {
    const values = ['a', 'b', 'a', 'c', 'b', 'a'];
    expect(buildCategoricalHistogram(values).reduce((s, b) => s + b.count, 0)).toBe(values.length);
  });
});

describe('segmentShadeLabel', () => {
  it('prefers the live getShadeName resolver', () => {
    const getShadeName = (seg: any) => (seg.corrected_lab ? 'resolved' : null);
    expect(segmentShadeLabel({ classification: '1', corrected_lab: { l: 1, a: 0, b: 0 } }, getShadeName)).toBe('resolved');
  });

  it('falls back to shade_name then classification', () => {
    expect(segmentShadeLabel({ shade_name: 'S5', classification: '9' })).toBe('S5');
    expect(segmentShadeLabel({ classification: '9' })).toBe('9');
    expect(segmentShadeLabel({})).toBeNull();
  });
});

describe('evaluationCategoricalValues', () => {
  it('groups categorical values per object and skips empty objects', () => {
    const result = evaluationCategoricalValues([
      { object_id: 'obj_1', segments: [] },
      { object_id: 'obj_2', segments: [{ classification: 'A' }, { classification: 'B' }] },
    ], seg => segmentShadeLabel(seg));

    expect(result).toEqual([{ objectId: 'obj_2', values: ['A', 'B'] }]);
  });
});
