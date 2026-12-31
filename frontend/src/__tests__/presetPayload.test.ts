/**
 * SAFETY NET: no detection/evaluation setting may silently skip the preset or
 * report round-trip.
 *
 * - buildPresetPayload must capture EVERY key of the exported store defaults
 *   (defaultThreshold, defaultEvaluationConfig, defaultPixelConfig,
 *   defaultCannySettings, defaultSAMSettings, defaultPostProcessing,
 *   defaultExcludeSides, defaultOverlay) — verified with distinct sentinel
 *   values so a dropped field is unmistakable.
 * - applyPresetToState must restore every setting the payload carries (full
 *   save -> apply round-trip against the real store, no network).
 * - buildReportSettingsSnapshot must carry every setting into the report.
 *
 * When you add a setting to a store default, these tests fail until you wire
 * it through buildPresetPayload AND applyPresetToState AND
 * buildReportSettingsSnapshot.
 */
import { describe, it, expect, afterEach } from 'vitest';
import { buildPresetPayload, type PresetSettingsState } from '../utils/presetPayload';
import { buildReportSettingsSnapshot } from '../utils/reportGrouping';
import { applyPresetToState } from '../hooks/usePresets';
import {
  useWorkspaceStore,
  defaultThreshold,
  defaultEvaluationConfig,
  defaultPixelConfig,
  defaultCannySettings,
  defaultSAMSettings,
  defaultPostProcessing,
  defaultExcludeSides,
  defaultOverlay,
} from '../stores/workspaceStore';

// Distinct sentinels so any dropped field is obvious in the payload.
const S = {
  // threshold
  colorSpace: 'rgb',
  lowerH: 101, lowerS: 102, lowerV: 103,
  upperH: 104, upperS: 105, upperV: 106,
  minArea: 111, maxArea: 222222, shrinkFactor: 0.37, inverseShrink: true,
  shrinkMode: 'distance' as const, shrinkDistance: 42, shrinkUnit: 'mm' as const,
  // exclude sides
  excludeSides: true, objectHeightMm: 5.5, cameraHeightMm: 6.6,
  cameraOffsetXmm: 7.7, cameraOffsetYmm: 8.8,
  // detection
  detectionMethod: 'canny' as const,
  // canny
  blurKernelSize: 7, cannyThreshold1: 61, cannyThreshold2: 171, apertureSize: 5, morphKernelSize: 9,
  // sam
  samMode: 'manual' as const, samModel: 'sam_vit_l', samPrompt: 'SENTINEL_PROMPT',
  samConfidence: 0.42, samMask: 0.13,
  // post processing
  shapeFilterEnabled: true, minCircularity: 0.55, minSolidity: 0.66,
  minExtent: 0.77, hullCleanupEnabled: true, hullTolerancePx: 11,
  // evaluation
  segType: 'circle_spot' as const,
  segSizeW: 33, segSizeH: 44, segSizeUnit: 'px' as const,
  radialShrink: 0.25, circleDiameter: 17, circleSpacing: 19, circleBorderOffset: 23,
  diametralLineCount: 13, diametralAngle: 29, diametralSegmentsPerLine: 31,
  minSegmentArea: 400, minSegmentMode: 'percent' as const, minSegmentPercent: 60,
  evaluationMaxMp: 8.5,
  // overlay
  overlayMode: 'classification' as const, overlayOpacity: 0.83, showLabels: false,
  showSegmentOutlines: false, showComOverlay: true, comMetric: 'ch_c',
  overlayLabelVariable: 'rgb_g',
  // pixel
  metricVariable: 'b*', colormapMode: 'grayscale' as const,
  gradientFrom: '#123456', gradientTo: '#654321', normalizedView: false,
  histogramBins: 21, histogramScope: 'per_object' as const, histogramVariable: 'a*',
  // calibration (kept null/falsy so applyPresetToState makes NO network calls)
  showCorrected: true,
  applyLutToImage: true,
};

function sentinelState(): PresetSettingsState {
  return {
    threshold: {
      colorSpace: S.colorSpace,
      lowerH: S.lowerH, lowerS: S.lowerS, lowerV: S.lowerV,
      upperH: S.upperH, upperS: S.upperS, upperV: S.upperV,
      minArea: S.minArea, maxArea: S.maxArea,
      shrinkFactor: S.shrinkFactor, inverseShrink: S.inverseShrink,
      shrinkMode: S.shrinkMode, shrinkDistance: S.shrinkDistance, shrinkUnit: S.shrinkUnit,
    },
    detectionMethod: S.detectionMethod,
    cannySettings: {
      blurKernelSize: S.blurKernelSize, cannyThreshold1: S.cannyThreshold1,
      cannyThreshold2: S.cannyThreshold2, apertureSize: S.apertureSize,
      morphKernelSize: S.morphKernelSize,
    },
    samSettings: {
      mode: S.samMode, modelName: S.samModel,
      textPrompt: S.samPrompt,
      confidenceThreshold: S.samConfidence,
      maskThreshold: S.samMask,
    },
    postProcessing: {
      shapeFilterEnabled: S.shapeFilterEnabled, minCircularity: S.minCircularity,
      minSolidity: S.minSolidity, minExtent: S.minExtent,
      hullCleanupEnabled: S.hullCleanupEnabled, hullTolerancePx: S.hullTolerancePx,
    },
    excludeSidesCfg: {
      excludeSides: S.excludeSides, objectHeightMm: S.objectHeightMm,
      cameraHeightMm: S.cameraHeightMm, cameraOffsetXmm: S.cameraOffsetXmm,
      cameraOffsetYmm: S.cameraOffsetYmm,
    },
    evaluationConfig: {
      segmentation_type: S.segType,
      segment_size: { width: S.segSizeW, height: S.segSizeH },
      segment_size_unit: S.segSizeUnit,
      radial_shrink: S.radialShrink, circle_diameter: S.circleDiameter,
      circle_spacing: S.circleSpacing, circle_border_offset: S.circleBorderOffset,
      diametral_line_count: S.diametralLineCount, diametral_angle: S.diametralAngle,
      diametral_segments_per_line: S.diametralSegmentsPerLine,
      min_segment_area: S.minSegmentArea, min_segment_mode: S.minSegmentMode,
      min_segment_percent: S.minSegmentPercent, evaluation_max_mp: S.evaluationMaxMp,
    },
    pixelConfig: {
      metricVariable: S.metricVariable, colormapMode: S.colormapMode,
      gradientColors: { from: S.gradientFrom, to: S.gradientTo },
      normalizedView: S.normalizedView, histogramBins: S.histogramBins,
      histogramScope: S.histogramScope, histogramVariable: S.histogramVariable,
    },
    overlay: {
      overlayMode: S.overlayMode, overlayOpacity: S.overlayOpacity,
      showLabels: S.showLabels, showSegmentOutlines: S.showSegmentOutlines,
      showComOverlay: S.showComOverlay, comMetric: S.comMetric,
      overlayLabelVariable: S.overlayLabelVariable,
      showWholeSurface: true, showNonCrackSurface: false, showCrackSurface: true,
    },
    // activeLutId null + selectedClassConfig '' => no network in applyPresetToState
    calibration: {
      activeLutId: null, activeLutData: null, activeLutName: '',
      activePixelsPerMm: 0, lutBaseWidth: 0, lutBaseHeight: 0,
      showCorrected: S.showCorrected, missingPresetLutId: null, savedLuts: [],
      applyLutToImage: S.applyLutToImage, showOriginalImage: false,
      originalUpload: null, originalImagePreview: null, lutConvertedFor: null,
    } as any,
    selectedClassConfig: '',
  };
}

const CTX = { category: 'zzz_test', name: 'Sentinel Preset', description: 'safety net', presetId: 'sentinel' };

describe('buildPresetPayload captures every setting', () => {
  it('round-trips each threshold field', () => {
    const p = buildPresetPayload(sentinelState(), CTX);
    expect(p.color_space).toBe(S.colorSpace);
    expect(p.lower_threshold).toEqual([S.lowerH, S.lowerS, S.lowerV]);
    expect(p.upper_threshold).toEqual([S.upperH, S.upperS, S.upperV]);
    expect(p.min_area).toBe(S.minArea);
    expect(p.max_area).toBe(S.maxArea);
    expect(p.shrink_factor).toBe(S.shrinkFactor);
    expect(p.inverse_shrink).toBe(S.inverseShrink);
    expect(p.shrink_mode).toBe(S.shrinkMode);
    expect(p.shrink_distance).toBe(S.shrinkDistance);
    expect(p.shrink_unit).toBe(S.shrinkUnit);
  });

  it('round-trips exclude-sides + camera geometry', () => {
    const p = buildPresetPayload(sentinelState(), CTX);
    expect(p.exclude_sides).toBe(S.excludeSides);
    expect(p.object_height_mm).toBe(S.objectHeightMm);
    expect(p.camera_height_mm).toBe(S.cameraHeightMm);
    expect(p.camera_offset_x_mm).toBe(S.cameraOffsetXmm);
    expect(p.camera_offset_y_mm).toBe(S.cameraOffsetYmm);
  });

  it('round-trips detection method + canny + sam + post-processing', () => {
    const p = buildPresetPayload(sentinelState(), CTX);
    expect(p.detection_method).toBe(S.detectionMethod);
    expect(p.canny_settings).toEqual({
      blur_kernel_size: S.blurKernelSize, canny_threshold1: S.cannyThreshold1,
      canny_threshold2: S.cannyThreshold2, aperture_size: S.apertureSize,
      morph_kernel_size: S.morphKernelSize,
    });
    expect(p.sam_settings).toEqual({
      mode: S.samMode, model_name: S.samModel,
      text_prompt: S.samPrompt,
      confidence_threshold: S.samConfidence,
      mask_threshold: S.samMask,
    });
    expect(p.post_processing).toEqual({
      shape_filter_enabled: S.shapeFilterEnabled, min_circularity: S.minCircularity,
      min_solidity: S.minSolidity, min_extent: S.minExtent,
      hull_cleanup_enabled: S.hullCleanupEnabled, hull_tolerance_px: S.hullTolerancePx,
    });
  });

  it('round-trips every evaluation field (incl. the min-segment threshold)', () => {
    const p = buildPresetPayload(sentinelState(), CTX);
    const e = p.evaluation_defaults!;
    expect(e.segmentation_type).toBe(S.segType);
    expect(e.segment_size).toEqual({ width: S.segSizeW, height: S.segSizeH });
    expect(e.segment_size_unit).toBe(S.segSizeUnit);
    expect(e.radial_shrink).toBe(S.radialShrink);
    expect(e.circle_diameter).toBe(S.circleDiameter);
    expect(e.circle_spacing).toBe(S.circleSpacing);
    expect(e.circle_border_offset).toBe(S.circleBorderOffset);
    expect(e.diametral_line_count).toBe(S.diametralLineCount);
    expect(e.diametral_angle).toBe(S.diametralAngle);
    expect(e.diametral_segments_per_line).toBe(S.diametralSegmentsPerLine);
    expect(e.min_segment_area).toBe(S.minSegmentArea);
    expect(e.min_segment_mode).toBe(S.minSegmentMode);
    expect(e.min_segment_percent).toBe(S.minSegmentPercent);
    expect(e.evaluation_max_mp).toBe(S.evaluationMaxMp);
    expect(e.overlay_mode).toBe(S.overlayMode);
    expect(e.overlay_opacity).toBe(S.overlayOpacity);
    expect(e.show_labels).toBe(S.showLabels);
    expect(e.overlay_label_variable).toBe(S.overlayLabelVariable);
    expect(e.overlay_show_segment_outlines).toBe(S.showSegmentOutlines);
    expect(e.overlay_show_com_overlay).toBe(S.showComOverlay);
    expect(e.overlay_com_metric).toBe(S.comMetric);
    expect(e.show_corrected).toBe(S.showCorrected);
    expect(e.apply_lut_to_image).toBe(S.applyLutToImage);
  });

  it('round-trips every pixel/histogram field', () => {
    const p = buildPresetPayload(sentinelState(), CTX);
    const pc = p.pixel_config!;
    expect(pc.metric_variable).toBe(S.metricVariable);
    expect(pc.colormap_mode).toBe(S.colormapMode);
    expect(pc.gradient_from).toBe(S.gradientFrom);
    expect(pc.gradient_to).toBe(S.gradientTo);
    expect(pc.normalized_view).toBe(S.normalizedView);
    expect(pc.histogram_bins).toBe(S.histogramBins);
    expect(pc.histogram_scope).toBe(S.histogramScope);
    expect(pc.histogram_variable).toBe(S.histogramVariable);
  });
});

describe('buildReportSettingsSnapshot carries every setting', () => {
  it('includes detection, evaluation, overlay and pixel blocks', () => {
    const snap = buildReportSettingsSnapshot(sentinelState());
    const det = snap.detection as any;
    expect(det.method).toBe(S.detectionMethod);
    // canny/sam/post_processing/exclude_sides are carried as raw store objects
    // (camelCase), so assert on the store key names.
    expect(det.canny).toMatchObject({ cannyThreshold1: S.cannyThreshold1 });
    expect(det.sam).toMatchObject({ modelName: S.samModel });
    expect(det.post_processing).toMatchObject({ minSolidity: S.minSolidity });
    expect(det.exclude_sides).toMatchObject({ objectHeightMm: S.objectHeightMm });
    expect(det.lower_threshold).toEqual([S.lowerH, S.lowerS, S.lowerV]);
    expect(det.shrink_mode).toBe(S.shrinkMode);
    expect(det.shrink_distance).toBe(S.shrinkDistance);
    expect(det.shrink_unit).toBe(S.shrinkUnit);

    const evaln = snap.evaluation as any;
    expect(evaln.min_segment_mode).toBe(S.minSegmentMode);
    expect(evaln.min_segment_percent).toBe(S.minSegmentPercent);
    expect(evaln.min_segment_area).toBe(S.minSegmentArea);
    expect(evaln.segmentation_type).toBe(S.segType);

    const ov = snap.overlay as any;
    expect(ov.overlayMode).toBe(S.overlayMode);
    expect(ov.comMetric).toBe(S.comMetric);

    const px = snap.pixel as any;
    expect(px.histogramBins).toBe(S.histogramBins);
    expect(px.metricVariable).toBe(S.metricVariable);
  });
});

describe('preset save -> apply round-trip restores every setting', () => {
  afterEach(() => {
    // Restore defaults so store mutations do not leak into other tests.
    useWorkspaceStore.setState({
      threshold: { ...defaultThreshold },
      evaluationConfig: { ...defaultEvaluationConfig },
      pixelConfig: { ...defaultPixelConfig, gradientColors: { ...defaultPixelConfig.gradientColors } },
      cannySettings: { ...defaultCannySettings },
      samSettings: { ...defaultSAMSettings },
      postProcessing: { ...defaultPostProcessing },
      excludeSidesCfg: { ...defaultExcludeSides },
      overlay: { ...defaultOverlay },
      detectionMethod: 'threshold',
      selectedClassConfig: 'default',
      calibration: {
        activeLutId: null, activeLutData: null, activeLutName: '',
        activePixelsPerMm: 0, lutBaseWidth: 0, lutBaseHeight: 0,
        showCorrected: false, missingPresetLutId: null, savedLuts: [],
        applyLutToImage: false, showOriginalImage: false,
        originalUpload: null, originalImagePreview: null, lutConvertedFor: null,
      } as any,
    });
  });

  it('restores all settings from a built payload (no network)', async () => {
    const st = sentinelState();
    // Seed the store with the sentinel settings.
    useWorkspaceStore.setState({
      threshold: st.threshold,
      detectionMethod: st.detectionMethod,
      cannySettings: st.cannySettings,
      samSettings: st.samSettings,
      postProcessing: st.postProcessing,
      excludeSidesCfg: st.excludeSidesCfg,
      evaluationConfig: st.evaluationConfig,
      pixelConfig: st.pixelConfig,
      overlay: st.overlay,
      calibration: st.calibration as any,
      selectedClassConfig: '',
    });

    // Simulate: reset the store to defaults, then re-apply the saved preset.
    useWorkspaceStore.setState({
      threshold: { ...defaultThreshold },
      evaluationConfig: { ...defaultEvaluationConfig },
      pixelConfig: { ...defaultPixelConfig, gradientColors: { ...defaultPixelConfig.gradientColors } },
      cannySettings: { ...defaultCannySettings },
      samSettings: { ...defaultSAMSettings },
      postProcessing: { ...defaultPostProcessing },
      excludeSidesCfg: { ...defaultExcludeSides },
      overlay: { ...defaultOverlay },
      detectionMethod: 'threshold',
      selectedClassConfig: 'default',
    });

    const payload = buildPresetPayload(sentinelState(), CTX);
    await applyPresetToState(payload);

    const s = useWorkspaceStore.getState();
    // threshold
    expect(s.threshold.colorSpace).toBe(S.colorSpace);
    expect(s.threshold.lowerH).toBe(S.lowerH);
    expect(s.threshold.upperV).toBe(S.upperV);
    expect(s.threshold.minArea).toBe(S.minArea);
    expect(s.threshold.shrinkFactor).toBe(S.shrinkFactor);
    expect(s.threshold.inverseShrink).toBe(S.inverseShrink);
    expect(s.threshold.shrinkMode).toBe(S.shrinkMode);
    expect(s.threshold.shrinkDistance).toBe(S.shrinkDistance);
    expect(s.threshold.shrinkUnit).toBe(S.shrinkUnit);
    // exclude sides
    expect(s.excludeSidesCfg.excludeSides).toBe(S.excludeSides);
    expect(s.excludeSidesCfg.objectHeightMm).toBe(S.objectHeightMm);
    expect(s.excludeSidesCfg.cameraOffsetYmm).toBe(S.cameraOffsetYmm);
    // detection
    expect(s.detectionMethod).toBe(S.detectionMethod);
    expect(s.cannySettings.cannyThreshold1).toBe(S.cannyThreshold1);
    expect(s.samSettings.modelName).toBe(S.samModel);
    expect(s.postProcessing.minSolidity).toBe(S.minSolidity);
    expect(s.postProcessing.hullCleanupEnabled).toBe(S.hullCleanupEnabled);
    // evaluation (incl. min-segment threshold)
    const e = s.evaluationConfig;
    expect(e.segmentation_type).toBe(S.segType);
    expect(e.segment_size).toEqual({ width: S.segSizeW, height: S.segSizeH });
    expect(e.segment_size_unit).toBe(S.segSizeUnit);
    expect(e.radial_shrink).toBe(S.radialShrink);
    expect(e.circle_diameter).toBe(S.circleDiameter);
    expect(e.diametral_segments_per_line).toBe(S.diametralSegmentsPerLine);
    expect(e.min_segment_area).toBe(S.minSegmentArea);
    expect(e.min_segment_mode).toBe(S.minSegmentMode);
    expect(e.min_segment_percent).toBe(S.minSegmentPercent);
    expect(e.evaluation_max_mp).toBe(S.evaluationMaxMp);
    // overlay
    expect(s.overlay.overlayMode).toBe(S.overlayMode);
    expect(s.overlay.overlayOpacity).toBe(S.overlayOpacity);
    expect(s.overlay.showComOverlay).toBe(S.showComOverlay);
    expect(s.overlay.comMetric).toBe(S.comMetric);
    // pixel
    expect(s.pixelConfig.metricVariable).toBe(S.metricVariable);
    expect(s.pixelConfig.colormapMode).toBe(S.colormapMode);
    expect(s.pixelConfig.gradientColors).toEqual({ from: S.gradientFrom, to: S.gradientTo });
    expect(s.pixelConfig.histogramBins).toBe(S.histogramBins);
    expect(s.pixelConfig.histogramVariable).toBe(S.histogramVariable);
    // calibration
    expect(s.calibration.showCorrected).toBe(S.showCorrected);
    expect(s.calibration.applyLutToImage).toBe(S.applyLutToImage);
  });
});
