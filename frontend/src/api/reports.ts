import api from './client';
import type { ReportTemplate, ReportSettingsSnapshot } from '../types/report';

export async function getTemplates(): Promise<ReportTemplate[]> {
  const res = await api.get('/api/v1/reports/templates');
  return res.data.templates || [];
}

export async function createTemplate(template: ReportTemplate): Promise<void> {
  await api.post('/api/v1/reports/templates', template);
}

export async function updateTemplate(id: string, template: ReportTemplate): Promise<void> {
  await api.put(`/api/v1/reports/templates/${id}`, template);
}

export async function deleteTemplate(id: string): Promise<void> {
  await api.delete(`/api/v1/reports/templates/${id}`);
}

export interface ImageMetaPayload {
  label?: string;
  name?: string;
  uuid?: string;
  hash?: string;
  /** LUT id used for this run (null/absent when none). */
  lutId?: string | null;
}

export interface GenerateReportPayload {
  templateId: string;
  sessionId?: string;
  groupingKeys?: string[];
  testdata?: Record<string, any>;
  evaluations: Record<string, any>[];
  tags?: Array<{ key: string; value: string }>;
  image_data_uris?: Record<string, string>;
  image_meta?: ImageMetaPayload[];
  /** Per-run detection geometry for server-side image rendering. Keyed by run id. */
  run_detections?: Record<string, any[]>;
  /** Full detection/evaluation settings snapshot (see buildReportSettingsSnapshot). */
  settings?: ReportSettingsSnapshot;
}

export interface GenerateReportResult {
  reportId: string;
  format: 'pdf' | 'html';
  generatedAt: string;
  downloadUrl: string;
  previewUrl?: string;
}

export async function generateReport(
  payload: GenerateReportPayload,
): Promise<GenerateReportResult> {
  const res = await api.post('/api/v1/reports/generate', payload);
  return res.data.result;
}

export interface DataPackageInclude {
  originals: boolean;
  corrected: boolean;
  overlays_labeled: boolean;
  overlays_unlabeled: boolean;
  lut: boolean;
  csv: boolean;
}

export interface DataPackagePayload extends GenerateReportPayload {
  include: DataPackageInclude;
}

/**
 * Request the server-built ZIP data package (originals, corrected, overlays,
 * LUT profile + chart, measurements CSV, manifest). Returns the raw Blob so
 * the caller can trigger a download.
 */
export async function generateDataPackage(
  payload: DataPackagePayload,
): Promise<{ blob: Blob; filename: string }> {
  const res = await api.post('/api/v1/reports/data-package', payload, {
    responseType: 'blob',
  });
  const blob = res.data as Blob;
  const cd = res.headers?.['content-disposition'] as string | undefined;
  const fallback = `data_package_${new Date().toISOString().slice(0, 10)}.zip`;
  return { blob, filename: filenameFromDisposition(cd, fallback) };
}

/** Derive a filename from a Content-Disposition header, falling back to a default. */
export function filenameFromDisposition(
  contentDisposition: string | undefined,
  fallback: string,
): string {
  if (contentDisposition) {
    const match = /filename\*?=(?:UTF-8''|")?([^";]+)"?/i.exec(contentDisposition);
    if (match && match[1]) return match[1];
  }
  return fallback;
}

/**
 * Extract a human-readable message from a data-package error. With
 * responseType 'blob', the server's JSON error body arrives as a Blob.
 */
export async function blobErrorMessage(err: unknown): Promise<string> {
  if (typeof Blob !== 'undefined' && err instanceof Blob) {
    try {
      const text = await err.text();
      try {
        const parsed = JSON.parse(text) as Record<string, unknown>;
        return String(parsed.detail || parsed.message || text || 'unknown error');
      } catch {
        return text || 'unknown error';
      }
    } catch {
      return 'unknown error';
    }
  }
  if (typeof err === 'string') return err;
  if (err && typeof err === 'object') {
    const d = err as Record<string, unknown>;
    return String(d.detail || d.message || 'unknown error');
  }
  return 'unknown error';
}

/** Trigger a browser download of a Blob with the given filename. */
export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
