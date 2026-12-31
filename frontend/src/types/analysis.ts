export interface UploadedImage {
  filename: string;
  width: number;
  height: number;
  format: string;
  path: string;
  /** Storage UUID of the uploaded image (traceability). */
  uuid?: string;
  /** SHA-256 hash of the stored image bytes (integrity/traceability). */
  sha256?: string;
}

export interface DetectionResult {
  object_id: string;
  bounding_box: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
  contour_points?: { x: number; y: number }[];
  inner_contour_points?: { x: number; y: number }[];
  centroid?: { x: number; y: number };
  area: number;
  confidence: number;
}

export type ColormapMode = 'viridis' | 'grayscale' | 'gradient';

export interface PixelChannelStats {
  min: number;
  max: number;
  mean: number;
  median: number;
  std: number;
  pixelCount: number;
  quantiles: { q1: number; q5: number; q25: number; q75: number; q95: number; q99: number };
}

export interface HistogramBin {
  low: number;
  high: number;
  count: number;
}

export interface ClassificationBreakdownEntry {
  ruleName: string;
  pixelCount: number;
  percentage: number;
}

export interface PixelSegmentationResult {
  objectId: string;
  pixelCount: number;
  rgb: { r: PixelChannelStats; g: PixelChannelStats; b: PixelChannelStats };
  lab: { l: PixelChannelStats; a: PixelChannelStats; b: PixelChannelStats };
  cielch: { c: PixelChannelStats; h: PixelChannelStats };
  histogram: HistogramBin[];
  classificationBreakdown?: ClassificationBreakdownEntry[];
  /** Per-pixel classification indices for heatmap (0=unmatched, 1+=rule index) */
  pixelClassificationMap?: Uint8Array;
  classificationBBox?: { x: number; y: number; width: number; height: number };
}

export interface PixelConfig {
  metricVariable: string;
  colormapMode: ColormapMode;
  gradientColors: { from: string; to: string };
  normalizedView: boolean;
  histogramBins: number;
  histogramScope: 'per_object' | 'aggregated';
  /** Metric histogrammed by the segment-method histogram (independent of the pixel metric / overlay label). */
  histogramVariable: string;
}

/**
 * Adaptive crack-region detection (post-processing, before evaluation). The
 * threshold is relative to each ROI's own median L* so it holds across cakes
 * with different browning levels (a light crack on a medium cake vs a
 * medium-brown crack on a dark one). Raw per-pixel hits are denoised and kept
 * as connected regions above minAreaPx, yielding a clean subtractable region.
 */
export interface CrackDetectionSettings {
  enabled: boolean;
  /** Offset in L* units above the per-ROI median that marks a pixel as "crack". */
  delta: number;
  /** Minimum area (px²) for a connected bright region to be kept as a crack. */
  minAreaPx: number;
}

export interface EvaluationConfig {
  segmentation_type: 'square_grid' | 'radial_13' | 'circle_spot' | 'diametral_line' | 'pixel';
  segment_size: {
    width: number;
    height: number;
  };
  segment_size_unit: 'px' | 'mm';
  radial_shrink?: number;
  circle_diameter?: number;
  circle_spacing?: number;
  circle_border_offset?: number;
  diametral_line_count?: number;
  diametral_angle?: number;
  diametral_segments_per_line?: number;
  /**
   * Absolute minimum segment area, stored canonically in px² of the
   * original (full-resolution) image. The UI displays/edits it in mm² when
   * a LUT calibration (px/mm) is active and converts transparently.
   */
  min_segment_area: number;
  /** Which min-segment threshold is active. */
  min_segment_mode: 'absolute' | 'percent';
  /**
   * Relative threshold: a segment must be at least this % of its nominal
   * (unclipped) size, e.g. 50 drops edge segments smaller than half a
   * full segment. 0 = off.
   */
  min_segment_percent: number;
  evaluation_max_mp?: number | null;
}

export interface ClassificationRule {
  id: string;
  name: string;
  conditions: string;
  color: string;
  opacity: number;
  priority: number;
}

export interface ClassificationConfig {
  name: string;
  description: string;
  rules: ClassificationRule[];
  default_overlay_opacity: number;
  default_segmentation_type: string;
}

export interface SegmentStats {
  segment_id: string;
  x: number;
  y: number;
  width: number;
  height: number;
  /** Measured (ROI-clipped) area in px² of the original image. */
  area: number;
  /** Nominal (unclipped, full defined size) area of this segment in px². */
  nominal_area?: number;
  avg_rgb: { r: number; g: number; b: number };
  avg_hsl: { h: number; s: number; l: number };
  avg_lab: { l: number; a: number; b: number };
  avg_cielch: { l: number; c: number; h: number };
  std_rgb: { r: number; g: number; b: number };
  std_hsl: { h: number; s: number; l: number };
  std_lab: { l: number; a: number; b: number };
  corrected_lab?: { l: number; a: number; b: number };
  classification?: string;
  shade_name?: string;
  polygon_points?: { x: number; y: number }[];
}

export interface ObjectEvaluation {
  objectId: string;
  detection: DetectionResult;
  colorAnalysis?: ColorAnalysisResult;
  shapeAnalysis?: ShapeAnalysisResult;
  position?: PositionData;
  classification?: {
    className: string;
    confidence: number;
    features: Record<string, number>;
  };
}

export interface ColorAnalysisResult {
  objectId: string;
  lab: {
    mean: { l: number; a: number; b: number };
    std: { l: number; a: number; b: number };
  };
}

export interface ShapeAnalysisResult {
  objectId: string;
  area: number;
}

export interface PositionData {
  objectId: string;
  centerPx: { x: number; y: number };
}

/** The three surface types evaluated per object. */
export type SurfaceRegionKind = 'full' | 'normal_browned' | 'crack';

/**
 * Measured statistics for one surface region of an object (full / normal-browned
 * / crack). Produced by the evaluation engine when crack detection is enabled —
 * a true per-region evaluation, not just a detection area.
 */
export interface SurfaceRegionStats {
  region: SurfaceRegionKind;
  /** Measured area in px² of the original image. */
  area: number;
  avg_rgb: { r: number; g: number; b: number };
  avg_hsl: { h: number; s: number; l: number };
  avg_lab: { l: number; a: number; b: number };
  avg_cielch: { l: number; c: number; h: number };
  std_rgb: { r: number; g: number; b: number };
  std_hsl: { h: number; s: number; l: number };
  std_lab: { l: number; a: number; b: number };
}

export interface EvaluationResult {
  object_id: string;
  segments: SegmentStats[];
  geometric_center?: { x: number; y: number };
  center_of_mass?: { x: number; y: number };
  com_metric?: string;
  com_distance_px?: number;
  /** ROI contours baked at collection time (server-side measurement verification). */
  roi_contours?: {
    outer: { x: number; y: number }[] | null;
    inner: { x: number; y: number }[] | null;
  } | null;
  /** Original detection object_id (before the run renumbering at collection).
      The report renderer uses it to match this evaluation back to its
      detection overlay (object label, contour outline). */
  detection_id?: string;
}

export interface IntermediateMask {
  step: string;
  description: string;
  image_base64: string;
}

export type DetectionMethod = 'threshold' | 'canny' | 'watershed' | 'sam' | 'objects';

export interface SAMSettings {
  mode: 'grounded' | 'refine' | 'manual';
  modelName: string;
  textPrompt: string;
  confidenceThreshold: number;
  maskThreshold: number;
}

export interface CannySettings {
  blurKernelSize: number;
  cannyThreshold1: number;
  cannyThreshold2: number;
  apertureSize: number;
  morphKernelSize: number;
}

export interface PostProcessingConfig {
  shapeFilterEnabled: boolean;
  minCircularity: number;
  minSolidity: number;
  minExtent: number;
  hullCleanupEnabled: boolean;
  hullTolerancePx: number;
}

export interface AnalysisRun {
  runId: string;
  sessionId: string;
  detections: DetectionResult[];
  evaluations: EvaluationResult[];
  detectionMethod: DetectionMethod;
  parameters: Record<string, unknown>;
  processingTimeMs: number;
  timestamp: Date;
}

export interface AnalysisStatistics {
  totalObjects: number;
  outliers: {
    count: number;
    objectIds: string[];
    criteria: string;
  };
}
