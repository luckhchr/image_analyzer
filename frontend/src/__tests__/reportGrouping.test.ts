import { describe, it, expect } from 'vitest';
import { slimDetection, slimEvaluation } from '../utils/reportGrouping';
import type { DetectionResult, EvaluationResult } from '../types/analysis';

function makeDetection(overrides: Partial<DetectionResult> = {}): DetectionResult {
  return {
    object_id: 'obj_3',
    bounding_box: { x: 10, y: 20, width: 100, height: 50 },
    contour_points: [{ x: 10, y: 20 }, { x: 110, y: 20 }, { x: 110, y: 70 }, { x: 10, y: 70 }],
    inner_contour_points: [{ x: 40, y: 30 }, { x: 80, y: 30 }, { x: 80, y: 60 }, { x: 40, y: 60 }],
    area: 5000,
    confidence: 0.99,
    ...overrides,
  };
}

describe('slimDetection', () => {
  it('converts contour points to [x, y] pairs (backend wire format)', () => {
    const slim = slimDetection(makeDetection());
    expect(slim.contour_points).toEqual([[10, 20], [110, 20], [110, 70], [10, 70]]);
    expect(slim.inner_contour_points).toEqual([[40, 30], [80, 30], [80, 60], [40, 60]]);
    expect(slim.object_id).toBe('obj_3');
    expect(slim.area).toBe(5000);
    expect(slim.bounding_box).toEqual({ x: 10, y: 20, width: 100, height: 50 });
    // pairs, not {x,y} objects — the backend rejects the object form
    expect(Array.isArray(slim.contour_points![0])).toBe(true);
  });

  it('omits contours when absent (bbox-only detection)', () => {
    const slim = slimDetection(makeDetection({ contour_points: undefined, inner_contour_points: undefined }));
    expect(slim.contour_points).toBeUndefined();
    expect(slim.inner_contour_points).toBeUndefined();
  });
});

describe('slimEvaluation', () => {
  it('emits the measurement block with run identity + overlay settings', () => {
    const ev: EvaluationResult = {
      object_id: 'run0_obj_0',
      segments: [{
        area: 100,
        avg_lab: { l: 50, a: 1, b: 2 },
        avg_hsl: { h: 10, s: 20, l: 30 },
        avg_rgb: { r: 1, g: 2, b: 3 },
        polygon_points: [{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 10, y: 10 }],
      } as any],
      roi_contours: {
        outer: [{ x: 0, y: 0 }, { x: 20, y: 0 }, { x: 20, y: 20 }, { x: 0, y: 20 }],
        inner: [{ x: 5, y: 5 }, { x: 15, y: 5 }, { x: 15, y: 15 }, { x: 5, y: 15 }],
      },
    };
    const imageRef = {
      path: 'data/uploads/x.png', uuid: 'u1', width: 100, height: 100,
      lutId: null, classConfig: null, maxMp: null, segmentationType: 'square_grid',
      overlayMode: 'classification' as const, overlayOpacity: 0.9,
      showCorrected: false, labelVariable: 'Shade',
      minSegmentMode: 'percent' as const, minSegmentArea: 0, minSegmentPercent: 50,
    };
    const slim = slimEvaluation(ev, imageRef, {
      id: 'entry_123',
      label: 'My Run',
      tags: [{ key: 'side', value: 'top' }, { key: 'tray', value: '2' }],
    }) as any;
    const m = slim.measurement;
    expect(m).toMatchObject({
      image_path: 'data/uploads/x.png',
      width: 100,
      height: 100,
      class_config: null,
      outer_contour: [[0, 0], [20, 0], [20, 20], [0, 20]],
      inner_contour: [[5, 5], [15, 5], [15, 15], [5, 15]],
      run_id: 'entry_123',
      run_label: 'My Run',
      overlay_mode: 'classification',
      overlay_opacity: 0.9,
      show_corrected: false,
      label_variable: 'Shade',
      // min-segment threshold travels with the measurement for server-side filtering
      min_segment_mode: 'percent',
      min_segment_area: 0,
      min_segment_percent: 50,
    });
    // nominal area is forwarded per segment for the server's min-size % check
    expect(slim.segments[0].nominal_area).toBeUndefined();
  });

  it('forwards the collected run\'s collector tags so the report can distinguish runs', () => {
    const ev: EvaluationResult = {
      object_id: 'run0_obj_0',
      segments: [{ area: 1, avg_lab: { l: 0, a: 0, b: 0 }, avg_hsl: { h: 0, s: 0, l: 0 }, avg_rgb: { r: 0, g: 0, b: 0 } } as any],
    };
    const imageRef = {
      path: 'data/uploads/x.png', uuid: 'u1', width: 100, height: 100,
      lutId: null, classConfig: null, maxMp: null, segmentationType: 'square_grid',
      overlayMode: 'avg_rgb' as const, overlayOpacity: 0.9,
      showCorrected: false, labelVariable: 'L*',
      minSegmentMode: 'absolute' as const, minSegmentArea: 0, minSegmentPercent: 0,
    };
    const withTags = slimEvaluation(ev, imageRef, {
      id: 'e1', label: 'Run 1', tags: [{ key: 'side', value: 'top' }],
    }) as any;
    expect(withTags.tags).toEqual([{ key: 'side', value: 'top' }]);

    const withoutTags = slimEvaluation(ev, imageRef, { id: 'e1', label: 'Run 1' }) as any;
    expect(withoutTags.tags).toBeUndefined();

    const emptyTags = slimEvaluation(ev, imageRef, { id: 'e1', label: 'Run 1', tags: [] }) as any;
    expect(emptyTags.tags).toBeUndefined();
  });

  it('forwards the original detection id so the report renderer can match the overlay', () => {
    const ev: EvaluationResult = {
      // Renumbered at collection, but the original detection id is preserved
      object_id: 'run0_obj_0',
      detection_id: 'obj_7',
      segments: [{ area: 1, avg_lab: { l: 0, a: 0, b: 0 }, avg_hsl: { h: 0, s: 0, l: 0 }, avg_rgb: { r: 0, g: 0, b: 0 } } as any],
    };
    const slim = slimEvaluation(ev) as any;
    expect(slim.object_id).toBe('run0_obj_0');
    expect(slim.detection_id).toBe('obj_7');
  });

  it('omits the measurement block without an image ref', () => {
    const ev: EvaluationResult = {
      object_id: 'obj_0',
      segments: [{ area: 1, avg_lab: { l: 0, a: 0, b: 0 }, avg_hsl: { h: 0, s: 0, l: 0 }, avg_rgb: { r: 0, g: 0, b: 0 } } as any],
    };
    const slim = slimEvaluation(ev) as any;
    expect(slim.measurement).toBeUndefined();
  });

  it('sends lut_applied_to_image so the server skips double correction on pre-converted images', () => {
    const ev: EvaluationResult = {
      object_id: 'obj_0',
      segments: [{ area: 1, avg_lab: { l: 0, a: 0, b: 0 }, avg_hsl: { h: 0, s: 0, l: 0 }, avg_rgb: { r: 0, g: 0, b: 0 } } as any],
    };
    const baseRef = {
      path: 'data/uploads/x.png', uuid: 'u1', width: 100, height: 100,
      lutId: 'lut_1', classConfig: null, maxMp: null, segmentationType: 'square_grid',
      overlayMode: 'avg_rgb' as const, overlayOpacity: 0.5,
      showCorrected: true, labelVariable: 'L*',
      minSegmentMode: 'absolute' as const, minSegmentArea: 0, minSegmentPercent: 0,
    };
    const off = slimEvaluation(ev, baseRef) as any;
    expect(off.measurement.lut_applied_to_image).toBe(false);
    expect(off.measurement.lut_id).toBe('lut_1');

    const on = slimEvaluation(ev, { ...baseRef, lutAppliedToImage: true }) as any;
    expect(on.measurement.lut_applied_to_image).toBe(true);
    expect(on.measurement.lut_id).toBe('lut_1');
  });
});
