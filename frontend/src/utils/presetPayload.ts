import type { SavePresetPayload } from '../api/presets';
import type {
  EvaluationConfig,
  PixelConfig,
  CannySettings,
  SAMSettings,
} from '../types/analysis';
import type { WorkspaceState } from '../stores/workspaceStore';

/**
 * Pure builder for the preset save/update payload, extracted from
 * usePresets.handleSavePreset so it can be unit-tested without React.
 *
 * SAFETY NET: presetPayload.test.ts asserts that every key of the exported
 * store defaults (defaultThreshold, defaultEvaluationConfig, defaultPixelConfig,
 * defaultCannySettings, defaultSAMSettings, defaultPostProcessing,
 * defaultExcludeSides, defaultOverlay) appears in the produced payload.
 * When you add a setting to a store default, this test fails until you wire
 * it through here AND applyPresetToState — so a new detection/evaluation
 * setting can never silently skip the preset round-trip.
 */

export type PresetSettingsState = Pick<
  WorkspaceState,
  | 'threshold'
  | 'detectionMethod'
  | 'cannySettings'
  | 'samSettings'
  | 'postProcessing'
  | 'excludeSidesCfg'
  | 'evaluationConfig'
  | 'pixelConfig'
  | 'overlay'
  | 'calibration'
  | 'selectedClassConfig'
>;

export interface PresetSaveContext {
  category: string;
  name: string;
  description: string;
  /** Backend preset id (category prefix already stripped) or null for a new preset. */
  presetId: string | null;
}

export function buildPresetPayload(state: PresetSettingsState, ctx: PresetSaveContext): SavePresetPayload {
  const threshold = state.threshold;
  const evalCfg: EvaluationConfig = state.evaluationConfig;
  const pixelCfg: PixelConfig = state.pixelConfig;
  const canny: CannySettings = state.cannySettings;
  const sam: SAMSettings = state.samSettings;
  const post = state.postProcessing;
  const overlay = state.overlay;
  const excludeSidesCfg = state.excludeSidesCfg;
  const calibration = state.calibration;

  return {
    category: ctx.category,
    preset_id: ctx.presetId || ctx.name.toLowerCase().replace(/\s+/g, '_'),
    name: ctx.name,
    description: ctx.description || `${ctx.name} - Custom threshold`,
    color_space: threshold.colorSpace,
    lower_threshold: [threshold.lowerH, threshold.lowerS, threshold.lowerV],
    upper_threshold: [threshold.upperH, threshold.upperS, threshold.upperV],
    min_area: threshold.minArea,
    max_area: threshold.maxArea,
    shrink_factor: threshold.shrinkFactor,
    inverse_shrink: threshold.inverseShrink,
    shrink_mode: threshold.shrinkMode,
    shrink_distance: threshold.shrinkDistance,
    shrink_unit: threshold.shrinkUnit,
    exclude_sides: excludeSidesCfg.excludeSides,
    object_height_mm: excludeSidesCfg.objectHeightMm,
    camera_height_mm: excludeSidesCfg.cameraHeightMm,
    camera_offset_x_mm: excludeSidesCfg.cameraOffsetXmm,
    camera_offset_y_mm: excludeSidesCfg.cameraOffsetYmm,

    // Detection method & settings
    detection_method: state.detectionMethod,
    canny_settings: {
      blur_kernel_size: canny.blurKernelSize,
      canny_threshold1: canny.cannyThreshold1,
      canny_threshold2: canny.cannyThreshold2,
      aperture_size: canny.apertureSize,
      morph_kernel_size: canny.morphKernelSize,
    },
    sam_settings: {
      mode: sam.mode,
      model_name: sam.modelName,
      text_prompt: sam.textPrompt,
      confidence_threshold: sam.confidenceThreshold,
      mask_threshold: sam.maskThreshold,
    },
    post_processing: {
      shape_filter_enabled: post.shapeFilterEnabled,
      min_circularity: post.minCircularity,
      min_solidity: post.minSolidity,
      min_extent: post.minExtent,
      hull_cleanup_enabled: post.hullCleanupEnabled,
      hull_tolerance_px: post.hullTolerancePx,
    },

    // All evaluation settings (the free-form block round-trips via the backend)
    evaluation_defaults: {
      segmentation_type: evalCfg.segmentation_type,
      segment_size: evalCfg.segment_size,
      segment_size_unit: evalCfg.segment_size_unit,
      radial_shrink: evalCfg.radial_shrink,
      circle_diameter: evalCfg.circle_diameter,
      circle_spacing: evalCfg.circle_spacing,
      circle_border_offset: evalCfg.circle_border_offset,
      diametral_line_count: evalCfg.diametral_line_count,
      diametral_angle: evalCfg.diametral_angle,
      diametral_segments_per_line: evalCfg.diametral_segments_per_line,
      min_segment_area: evalCfg.min_segment_area,
      min_segment_mode: evalCfg.min_segment_mode,
      min_segment_percent: evalCfg.min_segment_percent,
      evaluation_max_mp: evalCfg.evaluation_max_mp ?? null,
      lut_id: calibration.activeLutId,
      show_corrected: calibration.showCorrected,
      apply_lut_to_image: calibration.applyLutToImage,
      overlay_mode: overlay.overlayMode,
      overlay_opacity: overlay.overlayOpacity,
      show_labels: overlay.showLabels,
      overlay_label_variable: overlay.overlayLabelVariable,
      overlay_show_segment_outlines: overlay.showSegmentOutlines,
      overlay_show_com_overlay: overlay.showComOverlay,
      overlay_com_metric: overlay.comMetric,
      classification_config: state.selectedClassConfig,
    },

    // Pixel/histogram settings (first-class block)
    pixel_config: {
      metric_variable: pixelCfg.metricVariable,
      colormap_mode: pixelCfg.colormapMode,
      gradient_from: pixelCfg.gradientColors.from,
      gradient_to: pixelCfg.gradientColors.to,
      normalized_view: pixelCfg.normalizedView,
      histogram_bins: pixelCfg.histogramBins,
      histogram_scope: pixelCfg.histogramScope,
      histogram_variable: pixelCfg.histogramVariable,
    },
  };
}
