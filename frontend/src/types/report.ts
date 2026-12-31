/**
 * Report Types
 * Defines templates, sections, grouping, statistics, and generation for inspection reports
 */

import type { EvaluationResult, DetectionResult } from './analysis';

export interface LUTInfo {
  id: string;
  name: string;
  colorchecker_type: string;
  created_at: string;
  patch_count: number;
  mean_delta_e00: number;
  pixels_per_mm?: number;
  patch_size_mm?: number;
}

// ── Tags & Grouping ───────────────────────────────────────────────

export interface ReportTag {
  key: string;
  value: string;
}

/**
 * An evaluation carrying its collected run's identity (label + collector
 * tags). Used by the template-builder preview to mirror the generated report
 * (per-object tag labels, per-run histograms).
 */
export interface PreviewEvaluation extends EvaluationResult {
  runLabel?: string;
  runTags?: ReportTag[];
}

export type ReportGroupingKey = string[];

export interface ReportGroup {
  id: string;
  label: string;
  tags: Record<string, string>;
  evaluationIds: string[];
  evaluations: EvaluationResult[];
  detections: DetectionResult[];
}

// ── Statistics ────────────────────────────────────────────────────

export type StatVariable = 'L*' | 'a*' | 'b*' | 'C' | 'h°' | 'L' | 'S' | 'H' | 'area' | 'classification';

export interface DerivedExpression {
  id: string;
  label: string;
  expression: string;
}

export type StatScope = 'per-object' | 'group-level' | 'both';

export interface StatResult {
  variable: string;
  count: number;
  mean: number;
  median: number;
  min: number;
  max: number;
  stdDev: number;
  range: number;
  percentiles: Record<string, number>;
}

export interface DerivedStatResult {
  expressionId: string;
  label: string;
  expression: string;
  value: number;
}

export interface ObjectStatistics {
  objectId: string;
  stats: StatResult[];
  derived?: DerivedStatResult[];
}

export interface GroupStatistics {
  groupId: string;
  groupLabel: string;
  stats: StatResult[];
  derived?: DerivedStatResult[];
}

// ── Report Sections ───────────────────────────────────────────────

export type TestdataField =
  | 'date'
  | 'operator'
  | 'device'
  | 'test_type'
  | 'lut_info'
  | 'lut_age_days';

export interface TestdataSection {
  type: 'testdata';
  title: string;
  visible: boolean;
  fields: TestdataField[];
}

export type ImageVariant = 'original' | 'evaluated_labeled' | 'evaluated_unlabeled';

export interface ImagesSection {
  type: 'images';
  title: string;
  visible: boolean;
  variants: ImageVariant[];
  maxWidth?: number;
  overlayFontSize?: number;
}

export interface ThumbnailSection {
  type: 'thumbnails';
  title: string;
  visible: boolean;
  variants: ImageVariant[];
  thumbnailSize?: number;
}

export interface StatisticsSection {
  type: 'statistics';
  title: string;
  visible: boolean;
  variables: StatVariable[];
  derivedExpressions?: DerivedExpression[];
  scope: StatScope;
  percentiles?: string[];
}

export interface ComparisonSection {
  type: 'comparison';
  title: string;
  visible: boolean;
  groupingKeys: ReportGroupingKey;
  variables: StatVariable[];
  chartType?: 'bar' | 'boxplot' | 'table';
}

/** Numeric variables that can be histogrammed (classification is categorical). */
export type HistogramVariable = 'L*' | 'a*' | 'b*' | 'C' | 'h°' | 'L' | 'S' | 'H' | 'area' | 'R' | 'G' | 'B' | 'Shade';
export type HistogramScope = 'aggregated' | 'per-object';

export interface HistogramSection {
  type: 'histogram';
  title: string;
  visible: boolean;
  variable: HistogramVariable;
  scope: HistogramScope;
  binCount: number;
}

export interface PluginSection {
  type: 'plugin';
  title: string;
  visible: boolean;
  pluginId: string;
  config?: Record<string, unknown>;
}

export type ReportSection = TestdataSection | ImagesSection | ThumbnailSection | StatisticsSection | ComparisonSection | HistogramSection | PluginSection;

// ── Template ──────────────────────────────────────────────────────

export interface ReportTemplate {
  id: string;
  name: string;
  description?: string;
  sections: ReportSection[];
  pluginRef?: string;
}

// ── Generation Request / Result ───────────────────────────────────

/**
 * Source image + context captured at collection time so the backend can
 * recompute (verify) the segment measurements from the stored image.
 */
export interface SourceImageRef {
  path: string;
  uuid: string;
  width: number;
  height: number;
  lutId: string | null;
  /** Display name for traceability (original upload filename). Optional. */
  name?: string;
  /** SHA-256 of the measured file (corrected copy when a LUT is baked in). */
  hash?: string;
  classConfig: string | null;
  maxMp: number | null;
  segmentationType: string;
  /**
   * True when the source image was already LUT-converted (working image).
   * The server must NOT re-apply the per-segment LUT in that case, or values
   * would be double-corrected in the report.
   */
  lutAppliedToImage?: boolean;
  /** Overlay display settings (server uses these to render run images). */
  overlayMode: 'avg_rgb' | 'classification';
  overlayOpacity: number;
  showCorrected: boolean;
  labelVariable: string;
  /**
   * Min-segment threshold at collection time (canonical px² / % of nominal
   * size). The server re-applies it during verification so a report can
   * never contain a segment the user's threshold would have excluded.
   */
  minSegmentMode: 'absolute' | 'percent';
  minSegmentArea: number;
  minSegmentPercent: number;
}

/**
 * Full detection/evaluation settings snapshot sent with the report request
 * so the report generation is aware of every setting the run used (and so
 * the safety-net tests can assert nothing is silently dropped).
 */
export interface ReportSettingsSnapshot {
  detection: object;
  evaluation: object;
  overlay: object;
  pixel: object;
}

export interface TestdataValues {
  date?: string;
  operator?: string;
  device?: string;
  testType?: string;
  names?: string[];
  lutInfo?: LUTInfo | null;
  lutAgeDays?: number | null;
}

export interface ReportGenerationRequest {
  templateId: string;
  sessionId: string;
  groupingKeys?: ReportGroupingKey;
  testdata?: Partial<TestdataValues>;
  evaluations: EvaluationResult[];
  detections: DetectionResult[];
  tags?: ReportTag[];
  image_data_uris?: Record<string, string>;
}

export interface ReportGenerationResult {
  reportId: string;
  format: 'pdf' | 'html';
  generatedAt: string;
  downloadUrl: string;
  previewUrl?: string;
}

// ── Analysis Run (used by analysisStore) ──────────────────────────

export interface AnalysisRun {
  runId: string;
  sessionId: string;
  detections: DetectionResult[];
  evaluations: EvaluationResult[];
  detectionMethod: 'threshold' | 'edge' | 'sam' | 'objects';
  parameters: Record<string, unknown>;
  processingTimeMs: number;
  timestamp: Date;
}

export interface AnalysisStatistics {
  totalObjects: number;
  perObject?: ObjectStatistics[];
  groupLevel?: GroupStatistics[];
  outliers: {
    count: number;
    objectIds: string[];
    criteria: string;
  };
}
