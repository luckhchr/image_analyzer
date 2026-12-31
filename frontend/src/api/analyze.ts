import api from './client';
import { DetectionResult, IntermediateMask, UploadedImage } from '../types/analysis';

export interface SAMDetectPayload {
  image_path: string;
  mode: 'grounded' | 'refine' | 'manual';
  text_prompt?: string;
  source_bboxes?: number[][];
  manual_bbox?: number[];
  point_coords?: number[][];
  point_labels?: number[];
  model_name?: string;
  confidence_threshold?: number;
  min_area?: number;
  max_area?: number;
  mask_threshold?: number;
  include_intermediate_masks?: boolean;
}

export interface ObjectDetectPayload {
  image_path: string;
  text_prompt?: string;
  confidence_threshold?: number;
  min_area?: number;
  max_area?: number;
}

export interface ThresholdDetectPayload {
  image_path: string;
  color_space: string;
  lower_threshold: [number, number, number];
  upper_threshold: [number, number, number];
  min_area: number;
  max_area?: number;
  shrink_factor?: number;
  inverse_shrink?: boolean;
  shrink_mode?: 'percent' | 'distance';
  shrink_distance_px?: number;
  include_intermediate_masks?: boolean;
}

export interface PresetDetectPayload {
  image_path: string;
  preset: string;
  include_intermediate_masks?: boolean;
  /** Client-resolved overrides (mm -> px) for distance shrink. */
  shrink_mode?: 'percent' | 'distance';
  shrink_distance_px?: number;
}

export interface CannyDetectPayload {
  image_path: string;
  blur_kernel_size?: number;
  canny_threshold1?: number;
  canny_threshold2?: number;
  aperture_size?: number;
  morph_kernel_size?: number;
  min_area?: number;
  max_area?: number;
  shrink_factor?: number;
  inverse_shrink?: boolean;
  shrink_mode?: 'percent' | 'distance';
  shrink_distance_px?: number;
  include_intermediate_masks?: boolean;
}

export interface WatershedDetectPayload {
  image_path: string;
  color_space: string;
  lower_threshold: [number, number, number];
  upper_threshold: [number, number, number];
  opening_kernel_size?: number;
  marker_min_distance?: number;
  min_basin_area?: number;
  max_area?: number;
  shrink_factor?: number;
  inverse_shrink?: boolean;
  shrink_mode?: 'percent' | 'distance';
  shrink_distance_px?: number;
  include_intermediate_masks?: boolean;
}

export interface ShapeFilterPayload {
  contours: Array<Array<{ x: number; y: number }>>;
  min_circularity?: number | null;
  min_solidity?: number | null;
  min_extent?: number | null;
}

export interface HullCleanPayload {
  contours: Array<Array<{ x: number; y: number }>>;
  tolerance_px?: number;
}

export interface DetectResponse {
  success: true;
  detections: DetectionResult[];
  detections_count: number;
  intermediate_masks?: IntermediateMask[];
}

export function detectByThreshold(
  payload: ThresholdDetectPayload,
): Promise<{ data: DetectResponse }> {
  return api.post('/api/v1/analyze/detect/threshold', payload);
}

export function detectByPreset(
  payload: PresetDetectPayload,
): Promise<{ data: DetectResponse }> {
  return api.post('/api/v1/analyze/detect/threshold/preset', payload);
}

export function detectByCanny(
  payload: CannyDetectPayload,
): Promise<{ data: DetectResponse }> {
  return api.post('/api/v1/analyze/detect/canny', payload);
}

export function detectByWatershed(
  payload: WatershedDetectPayload,
): Promise<{ data: DetectResponse }> {
  return api.post('/api/v1/analyze/detect/watershed', payload);
}

export function postprocessShapeFilter(
  payload: ShapeFilterPayload,
): Promise<{ data: { success: boolean; filtered_count: number; total_input: number; contours: Array<Array<{ x: number; y: number }>>; shape_scores: Record<string, unknown>[] } }> {
  return api.post('/api/v1/analyze/postprocess/shape_filter', payload);
}

export function postprocessHullClean(
  payload: HullCleanPayload,
): Promise<{ data: { success: boolean; contours: Array<Array<{ x: number; y: number }>> } }> {
  return api.post('/api/v1/analyze/postprocess/hull_clean', payload);
}

export function detectBySAM(
  payload: SAMDetectPayload,
): Promise<{ data: DetectResponse }> {
  return api.post('/api/v1/analyze/detect/sam', payload);
}

export function detectByObjects(
  payload: ObjectDetectPayload,
): Promise<{ data: DetectResponse }> {
  return api.post('/api/v1/analyze/detect/objects', payload);
}

export interface ApplyLutImagePayload {
  image_path: string;
  lut_id: string;
}

/** The converted file is a drop-in UploadedImage plus a display URL. */
export interface ApplyLutImageResponse extends UploadedImage {
  success: boolean;
  url: string;
}

export function applyLutToImage(
  payload: ApplyLutImagePayload,
): Promise<{ data: ApplyLutImageResponse }> {
  return api.post('/api/v1/analyze/lut/apply-to-image', payload);
}
