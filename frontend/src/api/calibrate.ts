import api from './client';

export interface LutInfo {
  id: string;
  name: string;
  created_at?: string;
  pixels_per_mm: number;
}

export interface LutDetail {
  lut: any[][];
  metadata?: {
    name?: string;
    pixels_per_mm?: number;
    patch_size_mm?: number;
    base_image_width?: number;
    base_image_height?: number;
  };
}

export interface LutsResponse {
  success: true;
  luts: LutInfo[];
}

export interface CheckerTypeSummary {
  id: string;
  name: string;
  description?: string;
  rows?: number;
  cols?: number;
  builtin?: boolean;
}

export interface CheckerTypesResponse {
  success: true;
  types: CheckerTypeSummary[];
}

export interface CheckerPatchInput {
  row: number;
  col: number;
  name: string;
  lab: [number, number, number];
}

export interface SaveCheckerPayload {
  id: string;
  name: string;
  description: string;
  rows: number;
  cols: number;
  patch_size_mm: number;
  sampling_diameter_mm: number;
  patches: CheckerPatchInput[];
}

export interface SaveCheckerResponse {
  success: true;
  checker: CheckerDef;
}

export interface DraftAlignRequest {
  image_path: string;
  rows: number;
  cols: number;
}

export interface DraftGridPoint {
  row: number;
  col: number;
  x: number;
  y: number;
  interpolated?: boolean;
}

export interface DraftAlignResponse {
  success: true;
  rows: number;
  cols: number;
  grid_points: DraftGridPoint[];
  diagnostics: {
    detected: number;
    expected: number;
    interpolated: string[];
    fit_residual: number;
    cell_size_px: number;
    theta_deg: number;
  };
}

export interface DraftSampleRequest {
  image_path: string;
  grid_points: DraftGridPoint[];
  sampling_diameter_mm: number;
  patch_size_mm: number;
}

export interface DraftSampleResponse {
  success: true;
  pixels_per_mm: number;
  radius_px: number;
  patches: { row: number; col: number; lab: [number, number, number] }[];
}

export interface CheckerDef {
  id: string;
  name: string;
  description?: string;
  rows: number;
  cols: number;
  patch_size_mm: number | null;
  sampling_diameter_mm?: number;
  blank_cells?: [number, number][];
  patches: {
    id: number;
    row: number;
    col: number;
    name: string;
    lab: [number, number, number];
  }[];
}

export interface CheckerGetResponse {
  success: true;
  checker: CheckerDef;
}

export function getColorcheckerTypes(): Promise<{ data: CheckerTypesResponse }> {
  return api.get('/api/v1/calibrate/colorchecker/types');
}

export function getColorchecker(checkerId: string): Promise<{ data: CheckerGetResponse }> {
  return api.get(`/api/v1/calibrate/colorchecker/types/${checkerId}`);
}

export function saveChecker(payload: SaveCheckerPayload): Promise<{ data: SaveCheckerResponse }> {
  return api.post('/api/v1/calibrate/colorchecker/types', payload);
}

export function deleteChecker(checkerId: string): Promise<{ data: { success: boolean; message?: string } }> {
  return api.delete(`/api/v1/calibrate/colorchecker/types/${checkerId}`);
}

export function draftAlign(payload: DraftAlignRequest): Promise<{ data: DraftAlignResponse }> {
  return api.post('/api/v1/calibrate/colorchecker/draft/align', payload);
}

export function draftSample(payload: DraftSampleRequest): Promise<{ data: DraftSampleResponse }> {
  return api.post('/api/v1/calibrate/colorchecker/draft/sample', payload);
}

export interface LutGetResponse {
  success: true;
  lut: LutDetail;
}

export interface ApplyLutPayload {
  lut_data: any[][];
  segment_labs: number[][];
}

export interface ApplyLutResponse {
  success: true;
  corrected_labs: number[][];
}

export interface SamplePayload {
  image_path: string;
  checker_id: string;
  grid_points: Array<{ x: number; y: number }>;
  patch_size_mm: number;
}

export interface SampleResponse {
  success: true;
  report: Record<string, any>;
  summary: Record<string, any>;
  measured_labs: number[][];
  reference_labs: number[][];
  patch_names: string[];
  pixels_per_mm?: number;
  pixels_per_mm_std?: number;
  per_patch_ppm?: number[];
  mean_rotation_angle?: number;
  rotation_std?: number;
  patch_measurements?: Record<string, any>[];
  patch_size_mm?: number;
  outlier_patches?: string[];
}

export interface BuildLutPayload {
  measured_labs: number[][];
  reference_labs: number[][];
  patch_names: string[];
  resolution: number;
  pixels_per_mm: number;
  patch_size_mm: number;
}

export interface BuildLutResponse {
  success: true;
  lut_data: any[][];
  corrected_labs: number[][];
  post_report: Array<Record<string, any>>;
  post_summary: Record<string, any>;
}

export interface SaveLutPayload {
  lut_data: any[][];
  colorchecker_type: string;
  user_name: string;
  patch_count: number;
  mean_delta_e00: number;
  pixels_per_mm: number;
  patch_size_mm: number;
  /** Pixel size of the calibration image the pixels_per_mm was derived from. */
  base_image_width?: number;
  base_image_height?: number;
  /** Path to the color-checker chart photo; stored with the profile for the data package. */
  calibration_image_path?: string;
}

export interface SaveLutResponse {
  success: true;
  lut_id: string;
}

export interface AutoAlignGridPoint {
  row: number;
  col: number;
  x: number;
  y: number;
}

export interface AutoAlignTargetResult {
  checker_id: string;
  status: 'aligned' | 'not_found';
  image_index: number | null;
  grid_points: AutoAlignGridPoint[];
  diagnostics: {
    detected: number;
    expected: number;
    interpolated: string[];
    orientation: string;
    orientation_delta_e: number;
    fit_residual: number;
    cell_size_px: number;
    theta_deg: number;
  } | null;
}

export interface AutoAlignResponse {
  success: true;
  images: string[];
  targets: AutoAlignTargetResult[];
}

export function autoAlignTargets(
  payload: { images: string[]; target_types: string[] },
): Promise<{ data: AutoAlignResponse }> {
  return api.post('/api/v1/calibrate/auto-align', payload);
}

export interface SampleMultiTargetPayload {
  checker_id: string;
  image_path: string;
  grid_points: AutoAlignGridPoint[];
  patch_size_mm: number | null;
}

export interface SampleMultiPayload {
  targets: SampleMultiTargetPayload[];
  rgb_tolerance?: number;
  sampling_diameter_mm?: number;
}

export interface SampleMultiTargetResult {
  checker_id: string;
  image_path: string;
  patch_size_mm: number | null;
  pixels_per_mm: number;
  radius_px: number;
  n_patches: number;
  patch_measurements: Record<string, any>[];
  outlier_patches: Array<{ row: number; col: number; area_px: number }>;
  per_patch_ppm: number[];
  mean_rotation_angle: number;
  rotation_std: number;
  measured_labs: number[][];
  reference_labs: number[][];
  patch_names: string[];
  report: Array<Record<string, any>>;
  summary: Record<string, any>;
}

export interface SampleMultiResponse {
  success: true;
  targets: SampleMultiTargetResult[];
  pixels_per_mm: number;
  pixels_per_mm_std: number;
  mm_reference_available: boolean;
  measured_labs: number[][];
  reference_labs: number[][];
  patch_names: string[];
  report: Array<Record<string, any>>;
  summary: Record<string, any>;
}

export function sampleMultiTargets(
  payload: SampleMultiPayload,
): Promise<{ data: SampleMultiResponse }> {
  return api.post('/api/v1/calibrate/colorchecker/sample-multi', payload);
}

export function getLuts(): Promise<{ data: LutsResponse }> {
  return api.get('/api/v1/calibrate/luts');
}

export function getLut(lutId: string): Promise<{ data: LutGetResponse }> {
  return api.get(`/api/v1/calibrate/luts/${lutId}`);
}

export function applyLut(
  payload: ApplyLutPayload,
): Promise<{ data: ApplyLutResponse }> {
  return api.post('/api/v1/calibrate/colorchecker/apply-lut', payload);
}

export function sampleColorChecker(
  payload: SamplePayload,
): Promise<{ data: SampleResponse }> {
  return api.post('/api/v1/calibrate/colorchecker/sample', payload);
}

export function buildLut(
  payload: BuildLutPayload,
): Promise<{ data: BuildLutResponse }> {
  return api.post('/api/v1/calibrate/colorchecker/build-lut', payload);
}

export function saveLut(
  payload: SaveLutPayload,
): Promise<{ data: SaveLutResponse }> {
  return api.post('/api/v1/calibrate/luts/save', payload);
}

export function deleteLut(lutId: string): Promise<{ data: { success: boolean; message?: string } }> {
  return api.delete(`/api/v1/calibrate/luts/${lutId}`);
}
