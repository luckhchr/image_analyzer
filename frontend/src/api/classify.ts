import api from './client';
import { ClassificationRule } from '../types/analysis';

export interface ClassifyConfigsResponse {
  success: true;
  configs: string[];
}

export interface ClassifyConfigDetailResponse {
  success: true;
  config: {
    name: string;
    description: string;
    rules: ClassificationRule[];
    default_overlay_opacity?: number;
    default_segmentation_type?: string;
  };
}

export function getClassificationConfigs(): Promise<{ data: ClassifyConfigsResponse }> {
  return api.get('/api/v1/classify/configs');
}

export function getClassificationConfig(
  configName: string,
): Promise<{ data: ClassifyConfigDetailResponse }> {
  return api.get(`/api/v1/classify/configs/${configName}`);
}

export function updateClassificationConfig(
  configName: string,
  payload: any,
): Promise<{ data: { success: true } }> {
  return api.post(`/api/v1/classify/configs/${configName}`, payload);
}
