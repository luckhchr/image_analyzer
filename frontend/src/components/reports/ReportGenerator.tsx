import { useState, useEffect, useMemo } from 'react';
import { useTranslation } from 'react-i18next';
import type {
  ReportTemplate,
  ReportTag,
  ReportGroupingKey,
  TestdataValues,
  SourceImageRef,
  PreviewEvaluation,
} from '../../types/report';
import type { EvaluationResult, DetectionResult } from '../../types/analysis';
import * as reportsApi from '../../api/reports';
import type { ImageMetaPayload, DataPackageInclude } from '../../api/reports';
import { TemplateBuilder } from './TemplateBuilder';
import { slimEvaluation, slimDetection, buildReportSettingsSnapshot, type SlimDetection } from '../../utils/reportGrouping';
import { useWorkspaceStore } from '../../stores/workspaceStore';

export interface ImageMeta {
  uuid?: string;
  name?: string;
  hash?: string;
  /** LUT used for this run (null when none); resolved to a name server-side. */
  lutId?: string | null;
}

export interface CollectedEntry {
  id: string;
  label: string;
  timestamp: Date;
  objectCount: number;
  evaluations: EvaluationResult[];
  detections: DetectionResult[];
  tags: ReportTag[];
  images?: CapturedImages;
  /** Source image traceability info, snapshotted at collection time. */
  imageMeta?: ImageMeta;
  /** Source image + context for server-side measurement verification. */
  imageRef?: SourceImageRef;
}

export interface CapturedImages {
  original?: string;
  evaluated_labeled?: string;
  evaluated_unlabeled?: string;
}

export interface ImageCaptureOptions {
  maxWidth?: number;
  overlayFontSize?: number;
}

export interface ReportGeneratorProps {
  evaluations?: EvaluationResult[];
  detections?: DetectionResult[];
  tags?: ReportTag[];
  testdata?: Partial<TestdataValues>;
  imagePreview?: string;
  getCapturedImages?: (options: ImageCaptureOptions) => CapturedImages | null;
  addToast?: (message: string, type: 'success' | 'error' | 'info') => void;
  externalEntries?: CollectedEntry[];
  /** Current source image context — snapshotted into each collected entry. */
  sourceImage?: SourceImageRef;
}

export function ReportGenerator({
  evaluations: propEvaluations,
  detections: propDetections,
  tags = [],
  testdata,
  imagePreview,
  getCapturedImages,
  addToast,
  externalEntries,
  sourceImage,
}: ReportGeneratorProps) {
  const { t } = useTranslation('reports');

  const [mode, setMode] = useState<'collector' | 'generate' | 'builder'>('collector');
  const [templates, setTemplates] = useState<ReportTemplate[]>([]);
  const [selectedTemplateId, setSelectedTemplateId] = useState<string>('');
  const [groupingKeys, setGroupingKeys] = useState<ReportGroupingKey>([]);

  // Collector state
  const [collectedEntries, setCollectedEntries] = useState<CollectedEntry[]>([]);
  const [pendingEvaluations, setPendingEvaluations] = useState<EvaluationResult[]>(propEvaluations || []);
  const [pendingDetections, setPendingDetections] = useState<DetectionResult[]>(propDetections || []);
  const [entryLabel, setEntryLabel] = useState('');
  const [entryTagKey, setEntryTagKey] = useState('');
  const [entryTagValue, setEntryTagValue] = useState('');

  // Extract unique names from all entries' tags for testdata
  const entryNames = useMemo(() => {
    const nameSet = new Set<string>();
    for (const entry of collectedEntries) {
      for (const tag of entry.tags) {
        if (tag.key === 'name') nameSet.add(tag.value);
      }
    }
    return Array.from(nameSet);
  }, [collectedEntries]);

  // Generation state
  const [isGenerating, setIsGenerating] = useState(false);
  const [reportId, setReportId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Data package state
  const [dpInclude, setDpInclude] = useState<DataPackageInclude>({
    originals: true, corrected: true,
    overlays_labeled: true, overlays_unlabeled: true,
    lut: true, csv: true,
  });
  const [dpBusy, setDpBusy] = useState(false);
  const [dpError, setDpError] = useState<string | null>(null);

  useEffect(() => {
    fetchTemplates();
  }, []);

  // Re-fetch templates when returning from builder mode (in case a new one was saved)
  useEffect(() => {
    if (mode === 'generate' || mode === 'builder') {
      fetchTemplates();
    }
  }, [mode]);

  useEffect(() => {
    if (propEvaluations) setPendingEvaluations(propEvaluations);
    if (propDetections) setPendingDetections(propDetections);
  }, [propEvaluations, propDetections]);

  // Sync external entries from parent
  useEffect(() => {
    if (externalEntries && externalEntries.length > 0) {
      setCollectedEntries(externalEntries);
    }
  }, [externalEntries]);

  async function fetchTemplates() {
    try {
      const all = await reportsApi.getTemplates();
      setTemplates(all);
      if (all.length && !selectedTemplateId) {
        setSelectedTemplateId(all[0].id);
      }
    } catch (err) {
      console.error('Failed to load templates:', err);
    }
  }

  // ── Collector Actions ────────────────────────────────────────

  function addEntryToCollection() {
    if (pendingEvaluations.length === 0) return;

    // Get image settings from selected template
    let maxWidth = 1500;
    let overlayFontSize = 14;
    const imgSection = selectedTemplate?.sections.find(s => s.type === 'images' && s.visible);
    if (imgSection && imgSection.type === 'images') {
      maxWidth = imgSection.maxWidth ?? 1500;
      overlayFontSize = imgSection.overlayFontSize ?? 14;
    }

    const captured = getCapturedImages?.({ maxWidth, overlayFontSize }) || null;
    const images: CapturedImages | undefined = captured || imagePreview ? {
      original: imagePreview,
      evaluated_labeled: captured?.evaluated_labeled,
      evaluated_unlabeled: captured?.evaluated_unlabeled,
    } : undefined;

    // Renumber object IDs sequentially to match evaluation tab display (ID 1, ID 2, ...)
    const runIndex = collectedEntries.length;
    const prefixedEvaluations = pendingEvaluations.map((ev, evalIdx) => {
      // Resolve this evaluation's detection ROI before renumbering (line
      // evaluations like "obj_3_line_2" map back to their base detection).
      const baseId = ev.object_id.replace(/_line_\d+$/, '');
      const det = pendingDetections.find(d => d.object_id === baseId);
      return {
        ...ev,
        object_id: `run${runIndex}_obj_${evalIdx}`,
        // Keep the original detection id so the report renderer can match
        // this evaluation back to its detection overlay after renumbering.
        detection_id: baseId,
        roi_contours: det ? {
          outer: det.contour_points?.length ? det.contour_points : null,
          inner: det.inner_contour_points?.length ? det.inner_contour_points : null,
        } : null,
      };
    });

    const entry: CollectedEntry = {
      id: `entry_${Date.now()}`,
      label: entryLabel.trim() || t('default_run_label', { count: runIndex + 1 }),
      timestamp: new Date(),
      objectCount: prefixedEvaluations.length,
      evaluations: prefixedEvaluations,
      detections: pendingDetections,
      tags: [...tags],
      images,
      imageRef: sourceImage,
      // Source-image traceability (name, uuid, hash, lut) — previously only the
      // workspace "Collect Run" path set this, so runs added here were missing
      // from the report's Image Traceability section.
      imageMeta: sourceImage ? {
        name: sourceImage.name,
        uuid: sourceImage.uuid,
        hash: sourceImage.hash,
        lutId: sourceImage.lutId,
      } : undefined,
    };

    setCollectedEntries(prev => [...prev, entry]);
    setEntryLabel('');
  }

  function removeEntry(id: string) {
    setCollectedEntries(prev => prev.filter(e => e.id !== id));
  }

  function addTagToEntry(entryId: string, key: string, value: string) {
    if (!key.trim() || !value.trim()) return;
    setCollectedEntries(prev =>
      prev.map(entry => {
        if (entry.id !== entryId) return entry;
        const updatedTags = [...entry.tags];
        const existingIdx = updatedTags.findIndex(t => t.key === key);
        if (existingIdx >= 0) {
          updatedTags[existingIdx] = { key: key.trim(), value: value.trim() };
        } else {
          updatedTags.push({ key: key.trim(), value: value.trim() });
        }
        return { ...entry, tags: updatedTags };
      })
    );
    setEntryTagKey('');
    setEntryTagValue('');
  }

  function removeTagFromEntry(entryId: string, tagIndex: number) {
    setCollectedEntries(prev =>
      prev.map(entry => {
        if (entry.id !== entryId) return entry;
        const updatedTags = [...entry.tags];
        updatedTags.splice(tagIndex, 1);
        return { ...entry, tags: updatedTags };
      })
    );
  }

  function clearCollection() {
    setCollectedEntries([]);
  }

  function moveEntry(index: number, direction: 'up' | 'down') {
    const target = direction === 'up' ? index - 1 : index + 1;
    if (target < 0 || target >= collectedEntries.length) return;
    setCollectedEntries(prev => {
      const entries = [...prev];
      [entries[index], entries[target]] = [entries[target], entries[index]];
      return entries;
    });
  }

  // ── Generation Actions ───────────────────────────────────────

  function getAllEvaluations(): EvaluationResult[] {
    return collectedEntries.flatMap(e => e.evaluations);
  }

  function getAllTags(): ReportTag[] {
    const allTags: ReportTag[] = [];
    for (const entry of collectedEntries) {
      for (const tag of entry.tags) {
        allTags.push(tag);
      }
    }
    return allTags;
  }

  function getAvailableGroupingKeys(): string[] {
    const keySet = new Set<string>();
    for (const entry of collectedEntries) {
      for (const tag of entry.tags) {
        keySet.add(tag.key);
      }
    }
    return Array.from(keySet).sort();
  }

  function buildPreviewImageUris(): Record<string, string> | undefined {
    const uris: Record<string, string> = {};
    for (let i = 0; i < collectedEntries.length; i++) {
      const entry = collectedEntries[i];
      const runLabel = entry.tags && entry.tags.length > 0
        ? entry.tags.map(t => `${t.key}:${t.value}`).join(' ')
        : (entry.label || `Run ${i + 1}`);
      const safeLabel = runLabel.replace(/[^a-zA-Z0-9_\-\s]/g, '').replace(/\s+/g, '_').toLowerCase();
      if (entry.images?.original) uris[`${safeLabel}_original`] = entry.images.original;
      if (entry.images?.evaluated_labeled) uris[`${safeLabel}_evaluated_labeled`] = entry.images.evaluated_labeled;
      if (entry.images?.evaluated_unlabeled) uris[`${safeLabel}_evaluated_unlabeled`] = entry.images.evaluated_unlabeled;
    }
    return Object.keys(uris).length > 0 ? uris : undefined;
  }

  // Evaluations enriched with their run identity (label + collector tags) so
  // the template-builder preview can mirror the generated report (per-run
  // histogram charts, per-object tag labels).
  function buildPreviewEvaluations(): PreviewEvaluation[] | undefined {
    const evals: PreviewEvaluation[] = collectedEntries.flatMap((entry, i) =>
      entry.evaluations.map(ev => ({
        ...ev,
        runLabel: entry.label || `Run ${i + 1}`,
        runTags: entry.tags,
      })),
    );
    return evals.length > 0 ? evals : undefined;
  }

  function toggleGroupingKey(key: string) {
    setGroupingKeys(prev =>
      prev.includes(key) ? prev.filter(k => k !== key) : [...prev, key]
    );
  }

  // Build the report payload shared by report generation and the data
  // package. Slims evaluations to the fields the backend needs (object_id,
  // segment geometry + source image ref) so the server can recompute the
  // measurements from the stored image — client values are never trusted.
  function buildReportPayload() {
    const slimmedEvals: Record<string, unknown>[] = [];
    for (const entry of collectedEntries) {
      // Legacy entries (collected before source-image refs existed) carry no
      // imageRef: reconstruct it from the current image when it is the same
      // stored file, so old runs can still be verified.
      const imageRef = entry.imageRef ?? (
        sourceImage && entry.imageMeta?.uuid && entry.imageMeta.uuid === sourceImage.uuid
          ? sourceImage
          : undefined
      );
      for (const ev of entry.evaluations) {
        slimmedEvals.push(slimEvaluation(ev, imageRef, { id: entry.id, label: entry.label, tags: entry.tags }));
      }
    }

    // NOTE: run images are no longer sent from the client. The backend
    // renders original/evaluated variants from the stored source image and
    // the verified measurements (see reports/image_render.py).

    // Per-run source image traceability (name, storage UUID, content hash)
    const imageMetaList: ImageMetaPayload[] = [];
    collectedEntries.forEach((entry, i) => {
      const meta = entry.imageMeta;
      if (!meta || (!meta.name && !meta.uuid && !meta.hash)) return;
      const base = entry.label || `Run ${i + 1}`;
      // Append the collector tags (e.g. "Run 1 (side: top)") so the run is
      // distinguishable, matching the per-object labels in the report body.
      const tagStr = entry.tags && entry.tags.length > 0
        ? entry.tags.map(t => `${t.key}: ${t.value}`).join(' ')
        : '';
      imageMetaList.push({
        label: tagStr ? `${base} (${tagStr})` : base,
        name: meta.name,
        uuid: meta.uuid,
        hash: meta.hash,
        lutId: meta.lutId ?? null,
      });
    });

    // Full detection/evaluation settings snapshot: report generation is
    // aware of every setting the runs used (the server validates it and
    // applies the value-affecting ones, e.g. the min-segment threshold).
    const settings = buildReportSettingsSnapshot(useWorkspaceStore.getState());

    const payload: any = {
      templateId: selectedTemplateId,
      sessionId: `session_${Date.now()}`,
      groupingKeys: groupingKeys.length > 0 ? groupingKeys : undefined,
      testdata: entryNames.length > 0 ? { ...testdata, names: entryNames } : (testdata || undefined),
      evaluations: slimmedEvals,
      tags: getAllTags().length > 0 ? getAllTags() : undefined,
      settings,
    };

    // Attach source image traceability when available
    if (imageMetaList.length > 0) {
      payload.image_meta = imageMetaList;
    }

    // Per-run detection geometry: the server renders the detection chrome
    // (contour outlines, "#N (area px²)" labels) from this + verified data.
    const runDetections: Record<string, SlimDetection[]> = {};
    for (const entry of collectedEntries) {
      if (entry.detections && entry.detections.length > 0) {
        runDetections[entry.id] = entry.detections.map(slimDetection);
      }
    }
    if (Object.keys(runDetections).length > 0) {
      payload.run_detections = runDetections;
    }

    return payload;
  }

  async function generateReport() {
    const allEvals = getAllEvaluations();
    if (!selectedTemplateId || allEvals.length === 0) return;

    setIsGenerating(true);
    setError(null);

    try {
      const payload = buildReportPayload();
      const res = await reportsApi.generateReport(payload);
      setReportId(res.reportId);
    } catch (err: any) {
      setError(err.message || err.detail || t('error_generate_report'));
    } finally {
      setIsGenerating(false);
    }
  }

  function toggleDp(key: keyof DataPackageInclude) {
    setDpInclude(prev => ({ ...prev, [key]: !prev[key] }));
  }

  async function downloadDataPackage() {
    if (!reportId || getAllEvaluations().length === 0) return;
    setDpBusy(true);
    setDpError(null);
    try {
      const payload = { ...buildReportPayload(), include: dpInclude };
      const { blob, filename } = await reportsApi.generateDataPackage(payload);
      reportsApi.downloadBlob(blob, filename);
    } catch (err) {
      setDpError(await reportsApi.blobErrorMessage(err));
    } finally {
      setDpBusy(false);
    }
  }

  function downloadPdf() {
    if (!reportId) return;
    window.open(`/api/v1/reports/download/${reportId}`, '_blank');
  }

  function previewHtml() {
    if (!reportId) return;
    window.open(`/api/v1/reports/preview/${reportId}`, '_blank');
  }

  const selectedTemplate = templates.find(t => t.id === selectedTemplateId);
  const totalObjects = getAllEvaluations().length;
  const canGenerate = !!selectedTemplate && totalObjects > 0;

  return (
    <div className="report-generator">
      <style>{reportGeneratorStyles}</style>

      <div className="rg-tabs">
        <button
          className={mode === 'collector' ? 'active' : ''}
          onClick={() => setMode('collector')}
        >
          {t('tab_collector')} {collectedEntries.length > 0 && `(${totalObjects})`}
        </button>
        <button
          className={mode === 'generate' ? 'active' : ''}
          onClick={() => setMode('generate')}
        >
          {t('tab_generate_report')}
        </button>
        <button
          className={mode === 'builder' ? 'active' : ''}
          onClick={() => setMode('builder')}
        >
          {t('tab_template_builder')}
        </button>
      </div>

      {mode === 'collector' && (
        <CollectorPanel
          pendingEvaluations={pendingEvaluations}
          collectedEntries={collectedEntries}
          entryLabel={entryLabel}
          setEntryLabel={setEntryLabel}
          entryTagKey={entryTagKey}
          setEntryTagKey={setEntryTagKey}
          entryTagValue={entryTagValue}
          setEntryTagValue={setEntryTagValue}
          onAddEntry={addEntryToCollection}
          onRemoveEntry={removeEntry}
          onMoveEntry={moveEntry}
          onAddTag={addTagToEntry}
          onRemoveTag={removeTagFromEntry}
          onClearCollection={clearCollection}
        />
      )}

      {mode === 'generate' && (
        <div className="rg-panel">
          <h3>{t('heading_generate_report')}</h3>

          <label className="rg-field">
            {t('label_template')}
            <select
              value={selectedTemplateId}
              onChange={e => setSelectedTemplateId(e.target.value)}
            >
              {templates.map(t => (
                <option key={t.id} value={t.id}>{t.name}</option>
              ))}
            </select>
          </label>

          {getAvailableGroupingKeys().length > 0 && collectedEntries.length > 1 && (
            <div className="rg-field">
              <strong>{t('heading_grouping_keys')}</strong>
              <p className="rg-hint">{t('hint_grouping_keys')}</p>
              <div className="rg-checkboxes">
                {getAvailableGroupingKeys().map(key => (
                  <label key={key} className="rg-checkbox-label">
                    <input
                      type="checkbox"
                      checked={groupingKeys.includes(key)}
                      onChange={() => toggleGroupingKey(key)}
                    />
                    {key}
                  </label>
                ))}
              </div>
            </div>
          )}

          {selectedTemplate && (
            <div className="rg-preview">
              <strong>{t('label_sections_in_report')}</strong>
              <ul>
                {selectedTemplate.sections.filter(s => s.visible).map((s, i) => (
                  <li key={i}>{s.title}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="rg-summary">
            <span>{t('summary_runs_collected', { count: collectedEntries.length })}</span>
            <span>{t('summary_total_objects', { count: totalObjects })}</span>
          </div>

          {error && <div className="rg-error">{error}</div>}

          <div className="rg-actions">
            <button
              className="rg-btn-primary"
              onClick={generateReport}
              disabled={!canGenerate || isGenerating}
            >
              {isGenerating ? t('btn_generating') : t('btn_generate_pdf')}
            </button>
          </div>

          {reportId && (
            <div className="rg-result">
              <p className="rg-success">{t('msg_report_generated', { filename: reportId })}</p>
              <div className="rg-download-actions">
                <button className="rg-btn" onClick={downloadPdf}>{t('btn_download_pdf')}</button>
                <button className="rg-btn" onClick={previewHtml}>{t('btn_preview_html')}</button>
              </div>

              <div className="rg-datapackage">
                <p className="rg-hint">{t('dp_hint')}</p>
                <div className="rg-checkboxes">
                  <label className="rg-checkbox-label">
                    <input type="checkbox" checked={dpInclude.originals} onChange={() => toggleDp('originals')} />
                    {t('dp_originals')}
                  </label>
                  <label className="rg-checkbox-label">
                    <input type="checkbox" checked={dpInclude.corrected} onChange={() => toggleDp('corrected')} />
                    {t('dp_corrected')}
                  </label>
                  <label className="rg-checkbox-label">
                    <input type="checkbox" checked={dpInclude.overlays_labeled} onChange={() => toggleDp('overlays_labeled')} />
                    {t('dp_overlays_labeled')}
                  </label>
                  <label className="rg-checkbox-label">
                    <input type="checkbox" checked={dpInclude.overlays_unlabeled} onChange={() => toggleDp('overlays_unlabeled')} />
                    {t('dp_overlays_unlabeled')}
                  </label>
                  <label className="rg-checkbox-label">
                    <input type="checkbox" checked={dpInclude.lut} onChange={() => toggleDp('lut')} />
                    {t('dp_lut')}
                  </label>
                  <label className="rg-checkbox-label">
                    <input type="checkbox" checked={dpInclude.csv} onChange={() => toggleDp('csv')} />
                    {t('dp_csv')}
                  </label>
                </div>
                <div className="rg-download-actions">
                  <button className="rg-btn" onClick={downloadDataPackage} disabled={dpBusy}>
                    {dpBusy ? t('dp_building') : t('dp_download')}
                  </button>
                </div>
                {dpError && <div className="rg-error">{dpError}</div>}
              </div>
            </div>
          )}

          {!canGenerate && totalObjects === 0 && (
            <p className="rg-empty">{t('msg_no_collected_data')}</p>
          )}
        </div>
      )}

      {mode === 'builder' && (
        <TemplateBuilder
          addToast={addToast}
          realData={{
            evaluations: buildPreviewEvaluations(),
            testdata: testdata || undefined,
            imageUris: buildPreviewImageUris(),
          }}
        />
      )}
    </div>
  );
}

// ── Collector Panel ──────────────────────────────────────────────

function CollectorPanel({
  pendingEvaluations,
  collectedEntries,
  entryLabel,
  setEntryLabel,
  entryTagKey,
  setEntryTagKey,
  entryTagValue,
  setEntryTagValue,
  onAddEntry,
  onRemoveEntry,
  onMoveEntry,
  onAddTag,
  onRemoveTag,
  onClearCollection,
}: {
  pendingEvaluations: EvaluationResult[];
  collectedEntries: CollectedEntry[];
  entryLabel: string;
  setEntryLabel: (v: string) => void;
  entryTagKey: string;
  setEntryTagKey: (v: string) => void;
  entryTagValue: string;
  setEntryTagValue: (v: string) => void;
  onAddEntry: () => void;
  onRemoveEntry: (id: string) => void;
  onMoveEntry: (index: number, direction: 'up' | 'down') => void;
  onAddTag: (entryId: string, key: string, value: string) => void;
  onRemoveTag: (entryId: string, tagIndex: number) => void;
  onClearCollection: () => void;
}) {
  const [tagInputTarget, setTagInputTarget] = useState<string | null>(null);
  const { t } = useTranslation('reports');

  return (
    <div className="rg-panel">
      <h3>{t('heading_evaluation_collector')}</h3>
      <p className="rg-hint">
        {t('hint_collector')}
      </p>

      {/* Add from current workspace */}
      <div className="rc-add-section">
        <h4>{t('heading_add_current_eval')}</h4>
        {pendingEvaluations.length > 0 ? (
          <>
            <label className="rg-field">
              {t('label_run_label')}
              <input
                type="text"
                placeholder={t('placeholder_run_label', { count: collectedEntries.length + 1 })}
                value={entryLabel}
                onChange={e => setEntryLabel(e.target.value)}
              />
            </label>
            <button
              className="rg-btn-primary rg-add-btn"
              onClick={onAddEntry}
            >
              {t('btn_add_objects', { count: pendingEvaluations.length })}
            </button>
          </>
        ) : (
          <p className="rc-empty">{t('msg_no_evaluation_data')}</p>
        )}
      </div>

      {/* Collected entries list */}
      {collectedEntries.length > 0 && (
        <>
          <div className="rc-collection-header">
            <h4>{t('heading_collected_runs', { objectCount: collectedEntries.reduce((s, e) => s + e.objectCount, 0) })}</h4>
            <button className="rg-btn rg-btn-danger" onClick={onClearCollection}>{t('btn_clear_all')}</button>
          </div>

          {collectedEntries.map((entry, idx) => (
            <div key={entry.id} className="rc-entry">
              <div className="rc-entry-header">
                <span className="rc-move-btns">
                  <button className="rc-arrow" onClick={() => onMoveEntry(idx, 'up')} disabled={idx === 0} title={t('tooltip_move_up')}>{'\u25B2'}</button>
                  <button className="rc-arrow" onClick={() => onMoveEntry(idx, 'down')} disabled={idx === collectedEntries.length - 1} title={t('tooltip_move_down')}>{'\u25BC'}</button>
                </span>
                <strong>{entry.label}</strong>
                <span className="rc-entry-meta">
                  {entry.objectCount} object(s) {'\u00B7'} {entry.timestamp.toLocaleTimeString()}
                </span>
                <button
                  className="rg-btn rg-btn-danger"
                  onClick={() => onRemoveEntry(entry.id)}
                >
                  {t('btn_remove')}
                </button>
              </div>

              {/* Tags */}
              <div className="rc-tags">
                {entry.tags.map((tag, i) => (
                  <span key={i} className="rc-tag">
                    {tag.key}: {tag.value}
                    <button className="rc-remove" onClick={() => onRemoveTag(entry.id, i)}>{'\u00D7'}</button>
                  </span>
                ))}
              </div>

              {/* Add tag */}
              {tagInputTarget === entry.id ? (
                <div className="rc-add-tag-row">
                  <input
                    type="text"
                    placeholder={t('placeholder_tag_key')}
                    value={entryTagKey}
                    onChange={e => setEntryTagKey(e.target.value)}
                    onKeyDown={e => {
                      if (e.key === 'Enter') onAddTag(entry.id, entryTagKey, entryTagValue);
                      if (e.key === 'Escape') setTagInputTarget(null);
                    }}
                  />
                  <input
                    type="text"
                    placeholder={t('placeholder_tag_value')}
                    value={entryTagValue}
                    onChange={e => setEntryTagValue(e.target.value)}
                    onKeyDown={e => {
                      if (e.key === 'Enter') onAddTag(entry.id, entryTagKey, entryTagValue);
                      if (e.key === 'Escape') setTagInputTarget(null);
                    }}
                  />
                  <button className="rg-btn" onClick={() => onAddTag(entry.id, entryTagKey, entryTagValue)}>{t('btn_apply')}</button>
                  <button className="rg-btn" onClick={() => setTagInputTarget(null)}>{t('btn_cancel')}</button>
                </div>
              ) : (
                <button
                  className="rc-add-tag-btn"
                  onClick={() => {
                    setTagInputTarget(entry.id);
                    setEntryTagKey('');
                    setEntryTagValue('');
                  }}
                >
                  {t('btn_add_tag')}
                </button>
              )}
            </div>
          ))}
        </>
      )}

      {collectedEntries.length === 0 && (
        <p className="rc-empty">{t('msg_no_runs_collected')}</p>
      )}
    </div>
  );
}

const reportGeneratorStyles = `
.report-generator {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  padding: 16px;
  color: var(--color-text-primary);
}

.rg-tabs { display: flex; gap: 0; margin-bottom: 16px; border-bottom: 2px solid var(--color-border-divider); }
.rg-tabs button {
  padding: 8px 20px;
  background: none;
  border: none;
  cursor: pointer;
  font-size: 14px;
  color: var(--color-tab-text);
  border-bottom: 2px solid transparent;
  margin-bottom: -2px;
}
.rg-tabs button.active { color: var(--color-border-active-tab); border-bottom-color: var(--color-border-active-tab); font-weight: 600; }

.rg-panel h3 { margin-bottom: 12px; color: var(--color-text-heading); }
.rg-panel h4 { margin-bottom: 10px; color: var(--color-text-heading); }

.rg-field { display: block; margin-bottom: 14px; }
.rg-field label { display: flex; flex-direction: column; gap: 4px; font-size: 13px; color: var(--color-text-label); }
.rg-field select, .rg-field input {
  padding: 6px 8px;
  border: 1px solid var(--color-border-panel);
  border-radius: 4px;
  font-size: 13px;
  background-color: var(--color-bg-input);
  color: var(--color-text-primary);
}

.rg-hint { font-size: 12px; color: var(--color-text-secondary); margin: 2px 0 12px; }

.rg-checkboxes { display: flex; gap: 16px; flex-wrap: wrap; }
.rg-checkbox-label {
  display: flex; align-items: center; gap: 6px;
  font-size: 13px; cursor: pointer; color: var(--color-text-primary);
}

.rg-preview { margin: 12px 0; padding: 10px; background: var(--color-bg-input); border-radius: 6px; font-size: 13px; }
.rg-preview ul { margin: 4px 0 0 18px; }

.rg-summary { display: flex; gap: 16px; font-size: 12px; color: var(--color-text-secondary); margin: 12px 0; }

.rg-error { padding: 8px 12px; background: rgba(255, 112, 67, 0.15); color: var(--color-icon-orange); border-radius: 4px; font-size: 13px; margin-bottom: 12px; }
.rg-empty { color: var(--color-text-disabled); font-style: italic; }

.rg-actions { margin-top: 16px; }

.rg-btn-primary {
  padding: 8px 24px;
  background: var(--color-accent-primary);
  color: #fff;
  border: none;
  border-radius: 6px;
  font-size: 14px;
  cursor: pointer;
}
.rg-btn-primary:hover { background: var(--color-accent-primary-hover); }
.rg-btn-primary:disabled { opacity: 0.5; cursor: not-allowed; }

.rg-result { margin-top: 16px; padding: 12px; background: rgba(76, 175, 80, 0.1); border-radius: 6px; }
.rg-success { color: var(--color-icon-green); font-size: 13px; margin-bottom: 8px; }

.rg-datapackage { margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--color-border-divider); }
.rg-datapackage .rg-hint { margin-bottom: 8px; }

.rg-download-actions { display: flex; gap: 8px; }
.rg-btn {
  padding: 5px 12px;
  background: var(--color-bg-button-default);
  border: 1px solid var(--color-border-divider);
  border-radius: 4px;
  cursor: pointer;
  font-size: 13px;
  color: var(--color-text-primary);
}
.rg-btn:hover { background: var(--color-bg-hover); }

.rg-btn-danger {
  background: rgba(255, 112, 67, 0.15);
  color: var(--color-icon-orange);
  border-color: var(--color-border-divider);
}
.rg-btn-danger:hover { background: rgba(255, 112, 67, 0.3); }

/* Collector-specific styles */
.rc-add-section {
  padding: 14px;
  background: var(--color-bg-input);
  border-radius: 8px;
  margin-bottom: 16px;
}
.rc-add-section h4 { margin-bottom: 10px; }

.rg-add-btn { margin-top: 8px; font-size: 13px; padding: 6px 16px; }

.rc-empty { color: var(--color-text-disabled); font-style: italic; font-size: 13px; }

.rc-collection-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 12px;
}
.rc-collection-header h4 { margin: 0; }

.rc-entry {
  border: 1px solid var(--color-border-divider);
  border-radius: 6px;
  padding: 12px;
  margin-bottom: 8px;
  background: var(--color-bg-panel);
}

.rc-entry-header {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 8px;
}
.rc-entry-meta { font-size: 12px; color: var(--color-text-secondary); }

.rc-tags { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 6px; }
.rc-tag {
  background: rgba(79, 195, 247, 0.15);
  color: var(--color-border-active-tab);
  padding: 2px 8px;
  border-radius: 10px;
  font-size: 11px;
  font-weight: 500;
  display: flex;
  align-items: center;
  gap: 4px;
}

.rc-remove {
  background: none;
  border: none;
  cursor: pointer;
  color: var(--color-text-secondary);
  font-size: 14px;
  line-height: 1;
  padding: 0;
}
.rc-remove:hover { color: var(--color-icon-orange); }

.rc-add-tag-btn {
  background: none;
  border: 1px dashed var(--color-border-divider);
  cursor: pointer;
  font-size: 12px;
  padding: 3px 10px;
  border-radius: 4px;
  color: var(--color-text-secondary);
}
.rc-add-tag-btn:hover { background: var(--color-bg-hover); }

.rc-add-tag-row {
  display: flex;
  gap: 6px;
  margin-top: 6px;
}
.rc-add-tag-row input {
  padding: 4px 8px;
  border: 1px solid var(--color-border-panel);
  border-radius: 4px;
  font-size: 12px;
  width: 130px;
  background-color: var(--color-bg-input);
  color: var(--color-text-primary);
}

.rc-move-btns { display: inline-flex; flex-direction: column; align-items: center; margin-right: 6px; vertical-align: middle; }
.rc-arrow { background: none; border: none; cursor: pointer; color: var(--color-text-secondary); font-size: 10px; line-height: 1; padding: 1px 3px; }
.rc-arrow:hover:not(:disabled) { color: var(--color-accent-primary); }
.rc-arrow:disabled { opacity: 0.25; cursor: default; }
`;
