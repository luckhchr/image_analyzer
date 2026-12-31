import { describe, it, expect } from 'vitest';
import {
  buildPreviewHistogramCharts,
  formatObjectId,
  runTagString,
} from '../utils/reportPreview';
import type { PreviewEvaluation } from '../types/report';

function makeEv(objectId: string, values: number[], overrides: Partial<PreviewEvaluation> = {}): PreviewEvaluation {
  return {
    object_id: objectId,
    segments: values.map((v, i) => ({
      segment_id: `${objectId}_seg_${i}`,
      x: 0, y: 0, width: 1, height: 1,
      area: 10,
      avg_rgb: { r: 0, g: 0, b: 0 },
      avg_hsl: { h: 0, s: 0, l: 0 },
      avg_lab: { l: v, a: 0, b: 0 },
      avg_cielch: { l: v, c: 0, h: 0 },
      std_rgb: { r: 0, g: 0, b: 0 },
      std_hsl: { h: 0, s: 0, l: 0 },
      std_lab: { l: 0, a: 0, b: 0 },
    } as any)),
    ...overrides,
  };
}

describe('runTagString', () => {
  it('formats tags like the report (key: value, space-joined)', () => {
    expect(runTagString([{ key: 'side', value: 'top' }])).toBe('side: top');
    expect(runTagString([{ key: 'side', value: 'top' }, { key: 'tray', value: '2' }]))
      .toBe('side: top tray: 2');
    expect(runTagString(undefined)).toBe('');
    expect(runTagString([])).toBe('');
  });
});

describe('formatObjectId', () => {
  it('handles plain and run-prefixed ids', () => {
    expect(formatObjectId('obj_3')).toBe('ID 4');
    expect(formatObjectId('run0_obj_3')).toBe('ID 4');
    expect(formatObjectId('custom_id')).toBe('Custom Id');
  });
});

describe('buildPreviewHistogramCharts', () => {
  const run1 = [
    makeEv('run0_obj_0', [10, 20], { runLabel: 'Run 1', runTags: [{ key: 'side', value: 'top' }] }),
    makeEv('run0_obj_1', [30], { runLabel: 'Run 1', runTags: [{ key: 'side', value: 'top' }] }),
  ];
  const run2 = [
    makeEv('run1_obj_0', [40, 50], { runLabel: 'Run 2', runTags: [{ key: 'side', value: 'bottom' }] }),
  ];

  it('aggregated: per-run charts first, then the All Objects summary', () => {
    const charts = buildPreviewHistogramCharts([...run1, ...run2], 'L*', 'aggregated', false);
    expect(charts.map(c => c.label)).toEqual([
      'Run 1 (side: top) (L*)',
      'Run 2 (side: bottom) (L*)',
      'All Objects (L*)',
    ]);
    expect(charts[0].values).toEqual([10, 20, 30]);
    expect(charts[1].values).toEqual([40, 50]);
    expect(charts[2].values).toEqual([10, 20, 30, 40, 50]);
  });

  it('aggregated: single run (or no run info) only gets the All Objects chart', () => {
    const single = buildPreviewHistogramCharts(run1, 'L*', 'aggregated', false);
    expect(single.map(c => c.label)).toEqual(['All Objects (L*)']);

    const noRuns = buildPreviewHistogramCharts(
      [makeEv('obj_0', [1]), makeEv('obj_1', [2])], 'L*', 'aggregated', false);
    expect(noRuns.map(c => c.label)).toEqual(['All Objects (L*)']);
  });

  it('aggregated: two untagged runs still get separate charts', () => {
    const plain = [
      makeEv('run0_obj_0', [1], { runLabel: 'Run 1' }),
      makeEv('run1_obj_0', [2], { runLabel: 'Run 2' }),
    ];
    const charts = buildPreviewHistogramCharts(plain, 'L*', 'aggregated', false);
    expect(charts.map(c => c.label)).toEqual(['Run 1 (L*)', 'Run 2 (L*)', 'All Objects (L*)']);
  });

  it('per-object: labels carry the object id, the run tags and the variable', () => {
    const charts = buildPreviewHistogramCharts([...run1, ...run2], 'L*', 'per-object', false);
    expect(charts.map(c => c.label)).toEqual([
      'Object: ID 1 (side: top) (L*)',
      'Object: ID 2 (side: top) (L*)',
      'Object: ID 1 (side: bottom) (L*)',
    ]);
  });

  it('categorical (Shade) values flow through per-run charts', () => {
    const evs: PreviewEvaluation[] = [
      makeEv('run0_obj_0', [1], {
        runLabel: 'Run 1', runTags: [{ key: 'side', value: 'top' }],
        segments: [{ shade_name: 'A' } as any, { shade_name: 'B' } as any],
      }),
      makeEv('run1_obj_0', [1], {
        runLabel: 'Run 2', runTags: [{ key: 'side', value: 'bottom' }],
        segments: [{ shade_name: 'A' } as any],
      }),
    ];
    const charts = buildPreviewHistogramCharts(evs, 'Shade', 'aggregated', true);
    expect(charts.map(c => c.label)).toEqual([
      'Run 1 (side: top) (Shade)',
      'Run 2 (side: bottom) (Shade)',
      'All Objects (Shade)',
    ]);
    expect(charts[0].categorical).toBe(true);
    expect(charts[0].values).toEqual(['A', 'B']);
  });

  it('skips objects without values', () => {
    const evs = [
      makeEv('run0_obj_0', [1], { runLabel: 'Run 1' }),
      makeEv('run0_obj_1', [], { runLabel: 'Run 1' }),
      makeEv('run1_obj_0', [2], { runLabel: 'Run 2' }),
    ];
    const charts = buildPreviewHistogramCharts(evs, 'L*', 'per-object', false);
    expect(charts.map(c => c.key)).toEqual(['run0_obj_0', 'run1_obj_0']);
  });
});
