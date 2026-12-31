import api from './client';

export interface AnalysisPreset {
  preset_id: string;
  name: string;
  description: string;
  color_space: string;
  lower_threshold: [number, number, number];
  upper_threshold: [number, number, number];
  min_area: number;
  max_area: number;
  shrink_factor: number;
  inverse_shrink: boolean;
  shrink_mode?: 'percent' | 'distance';
  shrink_distance?: number;
  shrink_unit?: 'px' | 'mm';
  exclude_sides?: boolean;
  object_height_mm?: number;
  camera_height_mm?: number;
  camera_offset_x_mm?: number;
  camera_offset_y_mm?: number;

  // Detection method & settings (new)
  detection_method?: 'threshold' | 'canny' | 'watershed' | 'sam' | 'objects';
  canny_settings?: {
    blur_kernel_size: number;
    canny_threshold1: number;
    canny_threshold2: number;
    aperture_size: number;
    morph_kernel_size: number;
  };
  sam_settings?: {
    mode: string;
    model_name: string;
    text_prompt: string;
    confidence_threshold: number;
    mask_threshold: number;
  };
  post_processing?: {
    shape_filter_enabled: boolean;
    min_circularity: number;
    min_solidity: number;
    min_extent: number;
    hull_cleanup_enabled: boolean;
    hull_tolerance_px: number;
  };

  evaluation_defaults?: {
    segmentation_type: string;
    segment_size: { width: number; height: number };
    segment_size_unit: 'px' | 'mm';
    radial_shrink?: number;
    circle_diameter?: number;
    circle_spacing?: number;
    circle_border_offset?: number;
    diametral_line_count?: number;
    diametral_angle?: number;
    diametral_segments_per_line?: number;
    min_segment_area: number;
    min_segment_mode?: 'absolute' | 'percent';
    min_segment_percent?: number;
    evaluation_max_mp?: number | null;
    lut_id?: string;
    show_corrected?: boolean;
    apply_lut_to_image?: boolean;
    overlay_mode?: string;
    overlay_opacity?: number;
    show_labels?: boolean;
    overlay_label_variable?: string;
    overlay_show_segment_outlines?: boolean;
    overlay_show_com_overlay?: boolean;
    overlay_com_metric?: string;
    classification_config?: string;
  };

  pixel_config?: {
    metric_variable: string;
    colormap_mode: string;
    gradient_from: string;
    gradient_to: string;
    normalized_view: boolean;
    histogram_bins: number;
    histogram_scope: 'per_object' | 'aggregated';
    histogram_variable: string;
  };
}

export interface CategoriesResponse {
  success: true;
  categories: string[];
  default_category: string;
}

export interface PresetsResponse {
  success: true;
  presets: Record<string, AnalysisPreset>;
}

export interface SavePresetPayload {
  category: string;
  preset_id: string;
  name: string;
  description: string;
  color_space: string;
  lower_threshold: [number, number, number];
  upper_threshold: [number, number, number];
  min_area: number;
  max_area: number;
  shrink_factor: number;
  inverse_shrink: boolean;
  shrink_mode?: 'percent' | 'distance';
  shrink_distance?: number;
  shrink_unit?: 'px' | 'mm';
  exclude_sides?: boolean;
  object_height_mm?: number;
  camera_height_mm?: number;
  camera_offset_x_mm?: number;
  camera_offset_y_mm?: number;

  // Detection method & settings (new)
  detection_method?: 'threshold' | 'canny' | 'watershed' | 'sam' | 'objects';
  canny_settings?: {
    blur_kernel_size: number;
    canny_threshold1: number;
    canny_threshold2: number;
    aperture_size: number;
    morph_kernel_size: number;
  };
  sam_settings?: {
    mode: string;
    model_name: string;
    text_prompt: string;
    confidence_threshold: number;
    mask_threshold: number;
  };
  post_processing?: {
    shape_filter_enabled: boolean;
    min_circularity: number;
    min_solidity: number;
    min_extent: number;
    hull_cleanup_enabled: boolean;
    hull_tolerance_px: number;
  };

  evaluation_defaults?: Record<string, any>;
  pixel_config?: Record<string, any>;
}

export function getCategories(): Promise<{ data: CategoriesResponse }> {
  return api.get('/api/v1/analyze/categories');
}

export function getPresets(category: string): Promise<{ data: PresetsResponse }> {
  return api.get('/api/v1/analyze/presets', { params: { category } });
}

export function savePreset(payload: SavePresetPayload): Promise<{ data: { success: true } }> {
  return api.post('/api/v1/analyze/presets/save', payload);
}

export function updatePreset(
  category: string,
  presetId: string,
  payload: SavePresetPayload,
): Promise<{ data: { success: true } }> {
  return api.put(`/api/v1/analyze/presets/${category}/${presetId}`, payload);
}

export function deletePreset(
  category: string,
  presetId: string,
): Promise<{ data: { success: true } }> {
  return api.delete(`/api/v1/analyze/presets/${category}/${presetId}`);
}
