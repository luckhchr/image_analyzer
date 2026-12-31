import { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import type { ReportTemplate, TestdataValues, PreviewEvaluation } from '../../types/report';
import { computePreviewStats } from '../../utils/mockReportData';
import { formatObjectId, runTagString, buildPreviewHistogramCharts } from '../../utils/reportPreview';
import {
  buildHistogram,
  buildCategoricalHistogram,
  type CategoricalBin,
} from '../../utils/histogram';
import { HistogramBars } from '../results/HistogramChart';

const A4_RATIO = 210 / 297;
const PREVIEW_SCALE = 0.55;
const PAGE_WIDTH_PX = 2480; // A4 at 300 DPI (210mm / 25.4 * 300)
const MARGIN = 118; // ~10mm at 300 DPI
const CONTENT_WIDTH = PAGE_WIDTH_PX - MARGIN * 2;

function formatCaption(key: string): string {
  const text = key.replace(/_/g, ' ');
  const parts = text.split(' ');
  let labelParts: string[] = [];
  let variantPart: string | null = null;

  for (let i = 0; i < parts.length; i++) {
    if (i < parts.length - 1) {
      const twoWord = `${parts[i]} ${parts[i + 1]}`;
      if (twoWord === 'evaluated labeled') { variantPart = 'Evaluated (Labeled)'; labelParts = parts.slice(0, i); break; }
      if (twoWord === 'evaluated unlabeled') { variantPart = 'Evaluated (Unlabeled)'; labelParts = parts.slice(0, i); break; }
    }
    if (parts[i] === 'original') { variantPart = 'Original'; labelParts = parts.slice(0, i); break; }
  }

  const compounds: Record<string, string> = {
    sidetop: 'side top', sidebottom: 'side bottom', frontleft: 'front left', frontright: 'front right',
  };
  const cleaned: string[] = [];
  for (let i = 0; i < labelParts.length; i++) {
    let p = labelParts[i];
    if (p === 'run') continue;
    if (p === 'obj' && i + 1 < labelParts.length) {
      const n = parseInt(labelParts[i + 1]);
      if (!isNaN(n)) { cleaned.push(`ID ${n + 1}`); i++; continue; }
    }
    if (compounds[p]) p = compounds[p];
    cleaned.push(p.charAt(0).toUpperCase() + p.slice(1));
  }

  const label = cleaned.join(' ');
  if (variantPart) return `${label} \u2014 ${variantPart}`.trim();
  return label || text;
}

function fieldLabel(f: string): string {
  const labels: Record<string, string> = {
    date: 'Date', operator: 'Operator', device: 'Device', test_type: 'Test Type',
    names: 'Names', lut_info: 'LUT Info', lut_age_days: 'LUT Age (days)',
  };
  return labels[f] || f;
}

function filterByVariants(imageUris: Record<string, string>, variants?: string[]): Record<string, string> {
  if (!variants) return imageUris;
  const allowed = new Set(variants.map(v => v.toLowerCase().replace(' ', '_')));
  const filtered: Record<string, string> = {};
  for (const [key, uri] of Object.entries(imageUris)) {
    for (const var_ of allowed) {
      if (key.toLowerCase().includes(var_)) { filtered[key] = uri; break; }
    }
  }
  return filtered;
}

// ── Section Renderers ─────────────────────────────────────────────

function TestdataPreview({ section, testdata }: { section: any; testdata?: Partial<TestdataValues> }) {
  if (!testdata) {
    return (
      <div style={{ marginBottom: 10 }}>
        <h3 style={styles.sectionTitle}>{section.title || 'Test Information'}</h3>
        <table style={styles.metaTable}>
          <tbody>
            {(section.fields || []).map((f: string) => (
              <tr key={f}><td style={styles.metaLabel}>{fieldLabel(f)}</td><td style={{ color: '#aaa', fontStyle: 'italic' }}>—</td></tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  const fieldMap: Record<string, () => string | null> = {
    date: () => (testdata as any).date_ || testdata.date || null,
    operator: () => testdata.operator || null,
    device: () => testdata.device || null,
    test_type: () => testdata.testType || null,
    names: () => (testdata.names && testdata.names.length > 0 ? testdata.names.join(', ') : null),
    lut_info: () => (typeof testdata.lutInfo === 'object' && testdata.lutInfo ? (testdata.lutInfo as any).name : null) || null,
    lut_age_days: () => testdata.lutAgeDays != null ? `${testdata.lutAgeDays.toFixed(1)} days` : null,
  };

  const rows = (section.fields || []).filter((f: string) => fieldMap[f]?.());

  if (!rows.length) return null;

  return (
    <div style={{ marginBottom: 10 }}>
      <h3 style={styles.sectionTitle}>{section.title || 'Test Information'}</h3>
      <table style={styles.metaTable}>
        <tbody>
          {rows.map((f: string) => (
            <tr key={f}><td style={styles.metaLabel}>{fieldLabel(f)}</td><td>{fieldMap[f]?.() ?? ''}</td></tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ThumbnailsPreview({ section, imageUris }: { section: any; imageUris?: Record<string, string>; scale: number }) {
  const thumbSize = Number.isFinite(section.thumbnailSize) ? section.thumbnailSize : 300;
  const filtered = imageUris ? filterByVariants(imageUris, section.variants) : {};
  const entries = Object.entries(filtered);

  if (!entries.length && !imageUris) {
    return (
      <div style={{ marginBottom: 10 }}>
        <h3 style={styles.sectionTitle}>{section.title || 'Thumbnails'}</h3>
        <div style={{ ...styles.placeholderBox, height: 60 }}>No image data in preview</div>
      </div>
    );
  }

  // Use percentage-based sizing to match generated report exactly
  const thumbPct = `${(thumbSize / PAGE_WIDTH_PX * 100).toFixed(1)}%`;
  const maxFrameWidth = CONTENT_WIDTH;
  const gap = 8;
  const colsPerRow = Math.max(1, Math.floor(maxFrameWidth / (thumbSize + gap)));
  if (!Number.isFinite(colsPerRow)) {
    return (
      <div style={{ marginBottom: 10 }}>
        <h3 style={styles.sectionTitle}>{section.title || 'Thumbnails'}</h3>
        <div style={{ ...styles.placeholderBox, height: 50 }}>Invalid thumbnail size</div>
      </div>
    );
  }

  return (
    <div style={{ marginBottom: 10 }}>
      <h3 style={styles.sectionTitle}>{section.title || 'Thumbnails'}</h3>
      {entries.length > 0 ? (
        <>
          {[...Array(Math.ceil(entries.length / colsPerRow))].map((_, rowIdx) => (
            <div key={rowIdx} style={{ display: 'flex', gap, marginBottom: gap }}>
              {entries.slice(rowIdx * colsPerRow, (rowIdx + 1) * colsPerRow).map(([key, uri]) => (
                <div key={key} style={{ width: thumbPct, minWidth: thumbPct, maxWidth: thumbPct, flexShrink: 0, textAlign: 'center' }}>
                  <img src={uri} alt="" style={{ width: '100%', aspectRatio: '4/3', objectFit: 'cover', background: '#f3f4f6', borderRadius: 3, display: 'block' }} />
                  <div style={{ fontSize: 8, color: '#6b7280', marginTop: 3 }}>{formatCaption(key)}</div>
                </div>
              ))}
            </div>
          ))}
        </>
      ) : (
        <div style={{ ...styles.placeholderBox, height: 50 }}>No matching variants</div>
      )}
    </div>
  );
}

function ImagesPreview({ section, imageUris }: { section: any; imageUris?: Record<string, string>; scale: number }) {
  const filtered = imageUris ? filterByVariants(imageUris, section.variants) : {};
  const entries = Object.entries(filtered);

  if (!entries.length && !imageUris) {
    return (
      <div style={{ marginBottom: 10 }}>
        <h3 style={styles.sectionTitle}>{section.title || 'High Resolution Images'}</h3>
        <div style={{ ...styles.placeholderBox, height: 80 }}>No image data in preview</div>
      </div>
    );
  }

  // Use percentage width to match generated report exactly
  const maxW = Number.isFinite(section.maxWidth) ? section.maxWidth : CONTENT_WIDTH;
  const imgPct = `${(maxW / PAGE_WIDTH_PX * 100).toFixed(1)}%`;

  return (
    <div style={{ marginBottom: 10 }}>
      <h3 style={styles.sectionTitle}>{section.title || 'High Resolution Images'}</h3>
      {entries.length > 0 ? entries.map(([key, uri]) => (
        <div key={key} style={{ marginBottom: 8, width: '100%', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
          <img src={uri} alt="" style={{ width: imgPct, height: 'auto', objectFit: 'contain', background: '#f3f4f6', borderRadius: 3, display: 'block' }} />
          <div style={{ fontSize: 9, color: '#6b7280', marginTop: 3 }}>{formatCaption(key)}</div>
        </div>
      )) : (
        <div style={styles.placeholderBox}>No matching variants</div>
      )}
    </div>
  );
}

function StatisticsPreview({ section, evaluations }: { section: any; evaluations?: PreviewEvaluation[] }) {
  const variables = section.variables || [];
  if (!evaluations) {
    return (
      <div style={{ marginBottom: 10 }}>
        <h3 style={styles.sectionTitle}>{section.title || 'Statistics'}</h3>
        <table style={styles.statsTable}>
          <thead><tr>
            <th style={styles.statTh}>Variable</th><th style={styles.statTh}>Count</th>
            <th style={styles.statTh}>Mean</th><th style={styles.statTh}>Min</th>
            <th style={styles.statTh}>Max</th><th style={styles.statTh}>Std Dev</th>
          </tr></thead>
          <tbody>
            {variables.map((v: string) => (
              <tr key={v}><td>{v}</td><td colSpan={5} style={{ color: '#aaa', fontStyle: 'italic' }}>No data in preview</td></tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  const perObject = computePreviewStats(evaluations, variables);
  // object_id -> run tag string (first wins) so same-ID objects from
  // different collected runs stay distinguishable (matches the report).
  const runTagByObject: Record<string, string> = {};
  for (const ev of evaluations) {
    const tagStr = runTagString(ev.runTags);
    if (tagStr && ev.object_id && !(ev.object_id in runTagByObject)) {
      runTagByObject[ev.object_id] = tagStr;
    }
  }

  return (
    <div style={{ marginBottom: 10 }}>
      <h3 style={styles.sectionTitle}>{section.title || 'Statistics'}</h3>
      {perObject.map((obj: any) => {
        const tagStr = runTagByObject[obj.objectId] || '';
        const tagSuffix = tagStr ? ` (${tagStr})` : '';
        return (
          <div key={obj.objectId} style={{ marginBottom: 8 }}>
            <div style={{ fontSize: 10, fontWeight: 600, color: '#374151', marginBottom: 3 }}>{formatObjectId(obj.objectId)}{tagSuffix}</div>
            <table style={styles.statsTable}>
              <thead><tr>
                <th style={styles.statTh}>Variable</th><th style={styles.statTh}>Count</th>
                <th style={styles.statTh}>Mean</th><th style={styles.statTh}>Min</th>
                <th style={styles.statTh}>Max</th><th style={styles.statTh}>Std Dev</th>
              </tr></thead>
              <tbody>
                {obj.stats.map((s: any) => (
                  <tr key={s.variable}>
                    <td>{s.variable}</td>
                    <td className="num">{s.count}</td>
                    <td className="num">{typeof s.mean === 'number' ? s.mean.toFixed(2) : s.mean}</td>
                    <td className="num">{typeof s.min === 'number' ? s.min.toFixed(2) : s.min}</td>
                    <td className="num">{typeof s.max === 'number' ? s.max.toFixed(2) : s.max}</td>
                    <td className="num">{typeof s.stdDev === 'number' ? s.stdDev.toFixed(2) : ''}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        );
      })}
    </div>
  );
}

function ComparisonPreview({ section }: { section: any }) {
  return (
    <div style={{ marginBottom: 10 }}>
      <h3 style={styles.sectionTitle}>{section.title || 'Comparison'}</h3>
      <div style={styles.placeholderBox}>Cross-group comparison preview requires real session data</div>
    </div>
  );
}

function HistogramPreview({ section, evaluations }: { section: any; evaluations?: PreviewEvaluation[] }) {
  const variable = section.variable || 'L*';
  const scope = section.scope || 'aggregated';
  const binCount = Number.isFinite(section.binCount) ? Math.max(5, Math.min(100, section.binCount)) : 30;
  const isShade = variable === 'Shade';

  // Mirrors the generated report: per-run charts (aggregated) + tag suffixes.
  const charts = evaluations ? buildPreviewHistogramCharts(evaluations, variable, scope, isShade) : [];

  if (!evaluations || charts.length === 0) {
    return (
      <div style={{ marginBottom: 10 }}>
        <h3 style={styles.sectionTitle}>{section.title || 'Histogram'}</h3>
        <div style={styles.placeholderBox}>No evaluation data available for histogram</div>
      </div>
    );
  }

  return (
    <div style={{ marginBottom: 10 }}>
      <h3 style={styles.sectionTitle}>{section.title || 'Histogram'}</h3>
      {charts.map(c => (
        <div key={c.key} style={{ marginBottom: 8 }}>
          <div style={{ fontSize: 10, fontWeight: 600, color: '#374151', marginBottom: 3 }}>{c.label}</div>
          {c.categorical
            ? <HistogramBars categorical={buildCategoricalHistogram(c.values as string[]) as CategoricalBin[]} solidColor="#4f9cf9" />
            : <HistogramBars bins={buildHistogram(c.values as number[], binCount)} colormapMode="viridis" />}
        </div>
      ))}
    </div>
  );
}

// ── Main Preview Panel ────────────────────────────────────────────

export function PreviewPanel({ template, testdata, evaluations, imageUris }: {
  template: ReportTemplate;
  testdata?: Partial<TestdataValues>;
  evaluations?: PreviewEvaluation[];
  imageUris?: Record<string, string>;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [scale, setScale] = useState(PREVIEW_SCALE);

  const updateScale = useCallback(() => {
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const availW = rect.width - 16; // account for padding
    const scaleByWidth = availW / (PAGE_WIDTH_PX + MARGIN * 2);
    setScale(Math.max(0.2, Math.min(scaleByWidth, 3.0)));
  }, []);

  useEffect(() => {
    updateScale();
    const el = containerRef.current;
    if (!el) return;
    const observer = new ResizeObserver(updateScale);
    observer.observe(el);
    return () => observer.disconnect();
  }, [updateScale]);

  const visibleSections = (template.sections || []).filter(s => s.visible);
  const pageWidth = PAGE_WIDTH_PX * scale;
  const padding = MARGIN * scale;

  // A4 page height at this scale — used for visual page boundary guides
  const pageHeightPx = (PAGE_WIDTH_PX / A4_RATIO) * scale;
  const [contentHeight, setContentHeight] = useState(0);
  const contentRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!contentRef.current) return;
    const observer = new ResizeObserver(() => {
      if (contentRef.current) setContentHeight(contentRef.current.scrollHeight);
    });
    observer.observe(contentRef.current);
    // Initial measurement after render
    requestAnimationFrame(() => {
      if (contentRef.current) setContentHeight(contentRef.current.scrollHeight);
    });
    return () => observer.disconnect();
  }, []);

  const pageGuideLines = useMemo(() => {
    if (!pageHeightPx || !contentHeight) return [];
    const numPages = Math.ceil(contentHeight / pageHeightPx);
    const lines: Array<{ top: number; num: number }> = [];
    for (let i = 1; i < numPages; i++) {
      lines.push({ top: i * pageHeightPx, num: i + 1 });
    }
    return lines;
  }, [pageHeightPx, contentHeight]);

  return (
    <div ref={containerRef} style={{ ...styles.container, height: '100%' }}>
      <style>{previewOverrideStyles}</style>
      <div style={{ ...styles.pageHeader, maxWidth: pageWidth + padding * 2 }}>
        <span style={styles.pageTitle}>{template.name}</span>
        <span style={{ fontSize: 8, color: '#9ca3af' }}>A4 Preview</span>
      </div>

      <div style={{
        ...styles.page,
        width: pageWidth,
        minWidth: pageWidth,
        padding,
        position: 'relative',
      }} className="preview-page">
        {template.description && (
          <p style={{ fontSize: 9, color: '#6b7280', marginBottom: 10 }}>{template.description}</p>
        )}

        {visibleSections.length === 0 && (
          <div style={styles.emptyState}>No visible sections. Add and enable sections to see them here.</div>
        )}

        <div ref={contentRef}>
          {visibleSections.map((sec, i) => {
            switch (sec.type) {
              case 'testdata': return <TestdataPreview key={i} section={sec} testdata={testdata} />;
              case 'thumbnails': return <ThumbnailsPreview key={i} section={sec} imageUris={imageUris} scale={scale} />;
              case 'images': return <ImagesPreview key={i} section={sec} imageUris={imageUris} scale={scale} />;
              case 'statistics': return <StatisticsPreview key={i} section={sec} evaluations={evaluations} />;
              case 'comparison': return <ComparisonPreview key={i} section={sec} />;
              case 'histogram': return <HistogramPreview key={i} section={sec} evaluations={evaluations} />;
              default: return null;
            }
          })}
        </div>

        {/* Page boundary guide lines */}
        {pageGuideLines.map((line) => (
          <div key={line.num} style={{
            position: 'absolute',
            left: 0,
            right: 0,
            top: line.top - padding,
            borderTop: '1px dashed #d1d5db',
            pointerEvents: 'none',
            zIndex: 10,
          }}>
            <span style={{
              position: 'absolute',
              right: 4,
              top: -7,
              fontSize: 6,
              color: '#9ca3af',
              background: '#fff',
              padding: '0 3px',
            }}>page {line.num}</span>
          </div>
        ))}

        <div style={styles.footer}>
          <span>Template Preview</span>
          <span>{template.sections.filter(s => s.visible).length} sections · Stats computed at generation time</span>
        </div>
      </div>
    </div>
  );
}

// ── Styles ────────────────────────────────────────────────────────

const previewOverrideStyles = `
.preview-page, .preview-page * {
  color: #1a1a1a !important;
}
.preview-page h3, .preview-page .group-label {
  color: #1e3a5f !important;
}
.preview-page .caption, .preview-page .metaLabel, .preview-page .label {
  color: #6b7280 !important;
}
`;

const styles: Record<string, React.CSSProperties> = {
  container: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'center',
    padding: '12px 8px',
    overflowY: 'auto',
    background: '#e5e7eb',
    borderRadius: 6,
    minHeight: 400,
  },
  pageHeader: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    width: '100%',
    maxWidth: PAGE_WIDTH_PX * PREVIEW_SCALE + MARGIN * 2 * PREVIEW_SCALE,
    marginBottom: 8,
    padding: '0 4px',
  },
  pageTitle: { fontSize: 13, fontWeight: 600, color: '#1e3a5f' },
      page: {
        width: PAGE_WIDTH_PX * PREVIEW_SCALE,
        minWidth: PAGE_WIDTH_PX * PREVIEW_SCALE,
        background: '#fff',
        color: '#1a1a1a',
        boxShadow: '0 2px 12px rgba(0,0,0,0.15)',
        borderRadius: 3,
        padding: MARGIN * PREVIEW_SCALE,
    boxSizing: 'border-box',
    display: 'flex',
    flexDirection: 'column',
    overflowY: 'auto',
    position: 'relative',
  },
  sectionTitle: { fontSize: 12, fontWeight: 600, color: '#1e3a5f', marginBottom: 5, paddingBottom: 3, borderBottom: '1.5px solid #2563eb' },
  metaTable: { width: '100%', borderCollapse: 'collapse', marginBottom: 8, fontSize: 9, color: '#1a1a1a' },
  metaLabel: { color: '#6b7280', fontStyle: 'italic', width: 90, verticalAlign: 'top', paddingTop: 2 },
  statsTable: { width: '100%', borderCollapse: 'collapse', fontSize: 8, marginBottom: 4, color: '#1a1a1a' },
  statTh: { background: '#f3f4f6', padding: '3px 5px', textAlign: 'left', fontWeight: 600, borderBottom: '1.5px solid #d1d5db', fontSize: 7, color: '#1a1a1a' },
  statTd: { padding: '2px 5px', borderBottom: '1px solid #e5e7eb', fontSize: 7, color: '#1a1a1a' },
  placeholderBox: { border: '1px dashed #d1d5db', borderRadius: 4, padding: '8px 12px', color: '#9ca3af', fontStyle: 'italic', fontSize: 9, textAlign: 'center' as const },
  emptyState: { flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#9ca3af', fontStyle: 'italic', fontSize: 10 },
  footer: { marginTop: 'auto', paddingTop: 6, borderTop: '1px solid #e5e7eb', fontSize: 7, color: '#9ca3af', display: 'flex', justifyContent: 'space-between' },
};
