import { describe, it, expect } from 'vitest';
import { generateCsvExport, type CsvExportData } from '../utils/csvExport';
import type { EvaluationResult, SegmentStats } from '../types/analysis';

function mkSegment(over: Partial<SegmentStats> = {}): SegmentStats {
  return {
    segment_id: 'seg',
    x: 0,
    y: 0,
    width: 10,
    height: 10,
    area: 100,
    avg_rgb: { r: 10, g: 20, b: 30 },
    avg_hsl: { h: 0, s: 0, l: 50 },
    avg_lab: { l: 50, a: 10, b: 20 },
    avg_cielch: { l: 50, c: 22, h: 63 },
    std_rgb: { r: 1, g: 1, b: 1 },
    std_hsl: { h: 1, s: 1, l: 1 },
    std_lab: { l: 1, a: 1, b: 1 },
    ...over,
  };
}

function mkEval(objectId: string, segments: SegmentStats[]): EvaluationResult {
  return { object_id: objectId, segments };
}

function baseData(over: Partial<CsvExportData> = {}): CsvExportData {
  return {
    activeDetections: [],
    evaluationResults: [],
    activePixelsPerMm: 0,
    hasLutData: false,
    comMetric: 'none',
    selectedCategory: 'default',
    colorSpace: 'hsv',
    lowerH: 0,
    lowerS: 0,
    lowerV: 0,
    upperH: 360,
    upperS: 100,
    upperV: 100,
    minArea: 0,
    maxArea: 10000000,
    shrinkFactor: 0,
    inverseShrink: false,
    excludeSides: false,
    objectHeightMm: 0,
    cameraHeightMm: 0,
    cameraOffsetXmm: 0,
    cameraOffsetYmm: 0,
    evaluationConfig: {
      segmentation_type: 'grid',
      segment_size: { width: 10, height: 10 },
      segment_size_unit: 'px',
      min_segment_area: 0,
    },
    activeClassConfig: null,
    uploadedImage: null,
    histogramVariable: 'L*',
    histogramScope: 'aggregated',
    histogramBins: 10,
    ...over,
  };
}

const stripBom = (s: string) => s.replace(/^\uFEFF/, '');

describe('generateCsvExport — histogram section', () => {
  it('renders an aggregated numeric histogram (L*)', () => {
    const csv = stripBom(
      generateCsvExport(
        baseData({
          evaluationResults: [
            mkEval('obj_0', [
              mkSegment({ avg_lab: { l: 50, a: 0, b: 0 } }),
              mkSegment({ avg_lab: { l: 65, a: 0, b: 0 } }),
            ]),
          ],
          histogramVariable: 'L*',
          histogramScope: 'aggregated',
          histogramBins: 5,
        }),
      ),
    );
    const lines = csv.split('\r\n');
    const headerIdx = lines.indexOf('HISTOGRAM (L*)');
    expect(headerIdx).toBeGreaterThan(-1);
    expect(lines[headerIdx + 1]).toBe('Bin Low,Bin High,Count');
    // Two L* values (50 and 65) => total count of 2 across the bins.
    let total = 0;
    for (let i = headerIdx + 2; i < lines.length; i++) {
      if (lines[i].startsWith('Object ID,') || lines[i].startsWith('HISTOGRAM') || lines[i].startsWith('METADATA')) break;
      const parts = lines[i].split(',');
      if (parts.length >= 3 && parts[2] !== 'Count') total += Number(parts[2]);
    }
    expect(total).toBe(2);
  });

  it('renders a per-object numeric histogram with 1-based Object IDs', () => {
    const csv = stripBom(
      generateCsvExport(
        baseData({
          evaluationResults: [
            mkEval('obj_0', [mkSegment({ avg_lab: { l: 50, a: 0, b: 0 } })]),
            mkEval('obj_1', [mkSegment({ avg_lab: { l: 70, a: 0, b: 0 } })]),
          ],
          histogramVariable: 'L*',
          histogramScope: 'per_object',
          histogramBins: 5,
        }),
      ),
    );
    const lines = csv.split('\r\n');
    const headerIdx = lines.indexOf('HISTOGRAM (L*)');
    expect(headerIdx).toBeGreaterThan(-1);
    expect(lines[headerIdx + 1]).toBe('Object ID,Bin Low,Bin High,Count');
    // Each object contributes its single segment to its first bin.
    expect(lines[headerIdx + 2].startsWith('1,')).toBe(true);
    expect(lines[headerIdx + 3].startsWith('2,')).toBe(true);
  });

  it('renders an aggregated Shade histogram as one row per shade', () => {
    const csv = stripBom(
      generateCsvExport(
        baseData({
          activeClassConfig: { name: 'test_config' },
          evaluationResults: [
            mkEval('obj_0', [
              mkSegment({ shade_name: '1' }),
              mkSegment({ shade_name: '1' }),
              mkSegment({ shade_name: '2' }),
            ]),
          ],
          histogramVariable: 'Shade',
          histogramScope: 'aggregated',
        }),
      ),
    );
    const lines = csv.split('\r\n');
    const headerIdx = lines.indexOf('HISTOGRAM (Shade)');
    expect(headerIdx).toBeGreaterThan(-1);
    expect(lines[headerIdx + 1]).toBe('Shade,Count');
    expect(lines[headerIdx + 2]).toBe('1,2');
    expect(lines[headerIdx + 3]).toBe('2,1');
  });

  it('renders a per-object Shade histogram with Object IDs', () => {
    const csv = stripBom(
      generateCsvExport(
        baseData({
          activeClassConfig: { name: 'test_config' },
          evaluationResults: [
            mkEval('obj_0', [mkSegment({ shade_name: '1' }), mkSegment({ shade_name: '2' })]),
            mkEval('obj_1', [mkSegment({ shade_name: '1' })]),
          ],
          histogramVariable: 'Shade',
          histogramScope: 'per_object',
        }),
      ),
    );
    const lines = csv.split('\r\n');
    const headerIdx = lines.indexOf('HISTOGRAM (Shade)');
    expect(headerIdx).toBeGreaterThan(-1);
    expect(lines[headerIdx + 1]).toBe('Object ID,Shade,Count');
    expect(lines[headerIdx + 2]).toBe('1,1,1');
    expect(lines[headerIdx + 3]).toBe('1,2,1');
    expect(lines[headerIdx + 4]).toBe('2,1,1');
  });

  it('omits the histogram section when there are no evaluation results', () => {
    const csv = stripBom(generateCsvExport(baseData({ evaluationResults: [] })));
    expect(csv.includes('HISTOGRAM')).toBe(false);
  });

  it('omits the histogram section when Shade is selected but no shade names exist', () => {
    const csv = stripBom(
      generateCsvExport(
        baseData({
          evaluationResults: [mkEval('obj_0', [mkSegment({})])],
          histogramVariable: 'Shade',
        }),
      ),
    );
    expect(csv.includes('HISTOGRAM')).toBe(false);
  });
});
