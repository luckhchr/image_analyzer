import api from './client';
import { UploadedImage } from '../types/analysis';

export interface UploadResponse extends UploadedImage {
  success: true;
}

export function uploadImage(file: File): Promise<{ data: UploadResponse }> {
  const formData = new FormData();
  formData.append('file', file);
  return api.post('/api/v1/acquire/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
}
