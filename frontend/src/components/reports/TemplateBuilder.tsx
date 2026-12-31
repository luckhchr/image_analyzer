import { useState, useEffect, useMemo } from 'react';
import { useTranslation } from 'react-i18next';
import type {
  ReportTemplate,
  ReportSection,
  TestdataField,
  ImageVariant,
  StatVariable,
  DerivedExpression,
  StatScope,
  HistogramVariable,
  HistogramScope,
  TestdataValues,
  PreviewEvaluation,
} from '../../types/report';
import * as reportsApi from '../../api/reports';
import { PreviewPanel } from './PreviewPanel';
import { generateMockPreviewData } from '../../utils/mockReportData';

const TESTDATA_FIELDS: TestdataField[] = [
  'date', 'operator', 'device', 'test_type', 'lut_info', 'lut_age_days',
];

const IMAGE_VARIANTS: ImageVariant[] = [
  'original', 'evaluated_labeled', 'evaluated_unlabeled',
];

const STAT_VARIABLES: StatVariable[] = [
  'L*', 'a*', 'b*', 'C', 'h°', 'L', 'S', 'H', 'area', 'classification',
];

const HISTOGRAM_VARIABLES: HistogramVariable[] = [
  'L*', 'a*', 'b*', 'C', 'h°', 'L', 'S', 'H', 'area', 'R', 'G', 'B', 'Shade',
];


function fieldLabelKey(field: string): string {
  const keys: Record<string, string> = {
    date: 'field_date',
    operator: 'field_operator',
    device: 'field_device',
    test_type: 'field_test_type',
    lut_info: 'field_lut_info',
    lut_age_days: 'field_lut_age_days',
  };
  return keys[field] ?? field;
}

function variantLabelKey(v: string): string {
  const keys: Record<string, string> = {
    original: 'variant_original',
    evaluated_labeled: 'variant_evaluated_labeled',
    evaluated_unlabeled: 'variant_evaluated_unlabeled',
  };
  return keys[v] ?? v;
}

export function TemplateBuilder({ addToast, realData }: {
  addToast?: (message: string, type: 'success' | 'error' | 'info') => void;
  realData?: { evaluations?: PreviewEvaluation[]; testdata?: Partial<TestdataValues>; imageUris?: Record<string, string> };
}) {
  const { t } = useTranslation('reports');
  const [templates, setTemplates] = useState<ReportTemplate[]>([]);
  const [selectedId, setSelectedId] = useState<string>('');
  const [mode, setMode] = useState<'list' | 'edit'>('list');

  useEffect(() => {
    fetchTemplates();
  }, []);

  async function fetchTemplates() {
    try {
      setTemplates(await reportsApi.getTemplates());
    } catch (err) {
      console.error('Failed to load templates:', err);
    }
  }

  async function createBlankTemplate() {
    const id = `tpl_${Date.now()}`;
    const template: ReportTemplate = {
      id,
      name: t('btn_new_template'),
      description: '',
      sections: [],
    };
    try {
      await reportsApi.createTemplate(template);
      await fetchTemplates();
      setSelectedId(id);
      setMode('edit');
    } catch (err) {
      console.error('Failed to create template:', err);
    }
  }

  async function saveTemplate(template: ReportTemplate) {
    try {
      const existing = templates.find(t => t.id === template.id);
      if (existing) {
        await reportsApi.updateTemplate(template.id, template);
      } else {
        await reportsApi.createTemplate(template);
      }
      await fetchTemplates();
      addToast?.(t('toast_template_saved', { name: template.name }), 'success');
    } catch (err) {
      console.error('Failed to save template:', err);
      addToast?.(t('error_save_template'), 'error');
    }
  }

  async function deleteTemplate(id: string) {
    try {
      await reportsApi.deleteTemplate(id);
      await fetchTemplates();
      if (selectedId === id) {
        setMode('list');
        setSelectedId('');
      }
    } catch (err) {
      console.error('Failed to delete template:', err);
    }
  }

  function selectTemplate(id: string) {
    setSelectedId(id);
    setMode('edit');
  }

  return (
    <div className="template-builder">
      <style>{templateBuilderStyles}</style>

      {mode === 'list' && (
        <TemplateList
          templates={templates}
          onSelect={selectTemplate}
          onCreate={createBlankTemplate}
          onDelete={deleteTemplate}
        />
      )}

      {mode === 'edit' && selectedId && (
        <TemplateEditor
          template={templates.find(t => t.id === selectedId)!}
          onSave={saveTemplate}
          onBack={() => setMode('list')}
          realData={realData}
        />
      )}
    </div>
  );
}

// ── Template List ────────────────────────────────────────────────

function TemplateList({ templates, onSelect, onCreate, onDelete }: {
  templates: ReportTemplate[];
  onSelect: (id: string) => void;
  onCreate: () => void;
  onDelete: (id: string) => void;
}) {
  const { t } = useTranslation('reports');

  return (
    <div className="tb-list">
      <h3>{t('heading_template_list')}</h3>
      <button className="tb-btn tb-btn-primary" onClick={onCreate}>
        {t('btn_new_template')}
      </button>

      {templates.length === 0 && (
        <p className="tb-empty">{t('msg_no_templates')}</p>
      )}

      <div className="tb-template-grid">
        {templates.map(tmpl => (
          <div key={tmpl.id} className="tb-template-card">
            <h4>{tmpl.name}</h4>
            {tmpl.description && <p>{tmpl.description}</p>}
            <span className="tb-section-count">{t('suffix_sections_count', { count: tmpl.sections.length })}</span>
            <div className="tb-card-actions">
              <button className="tb-btn" onClick={() => onSelect(tmpl.id)}>{t('btn_edit_template')}</button>
              <button
                className="tb-btn tb-btn-danger"
                onClick={() => onDelete(tmpl.id)}
                disabled={tmpl.id === 'default'}
              >
                {t('btn_delete_template')}
              </button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

// ── Template Editor ──────────────────────────────────────────────

function TemplateEditor({ template, onSave, onBack, realData }: {
  template: ReportTemplate;
  onSave: (t: ReportTemplate) => void;
  onBack: () => void;
  realData?: { evaluations?: PreviewEvaluation[]; testdata?: Partial<TestdataValues>; imageUris?: Record<string, string> };
}) {
  const { t } = useTranslation('reports');
  const [draft, setDraft] = useState<ReportTemplate>({ ...template });
  const [dataSource, setDataSource] = useState<'mock' | 'real'>('mock');
  const [splitPercent, setSplitPercent] = useState(50);

  const hasRealData = realData && (realData.evaluations?.length ?? 0) > 0;
  const effectiveSource = hasRealData ? dataSource : 'mock';

  const mockData = useMemo(() => generateMockPreviewData(4), []);

  const previewTestdata = effectiveSource === 'real' ? realData?.testdata : mockData.testdata;
  const previewEvaluations = effectiveSource === 'real' ? realData?.evaluations : mockData.evaluations;
  const previewImageUris = effectiveSource === 'real' ? realData?.imageUris : mockData.imageUris;

  function updateMeta(field: 'name' | 'description', value: string) {
    setDraft(prev => ({ ...prev, [field]: value }));
  }

  function addSection(type: ReportSection['type']) {
    let section: ReportSection;
    switch (type) {
      case 'testdata':
        section = { type: 'testdata', title: 'Test Data', visible: true, fields: [] };
        break;
      case 'images':
        section = { type: 'images', title: 'High Resolution Images', visible: true, variants: [], maxWidth: 1500, overlayFontSize: 14 };
        break;
      case 'thumbnails':
        section = { type: 'thumbnails', title: 'Thumbnails', visible: true, variants: [], thumbnailSize: 300 };
        break;
      case 'statistics':
        section = { type: 'statistics', title: 'Statistics', visible: true, variables: [], scope: 'both' as StatScope };
        break;
      case 'comparison':
        section = { type: 'comparison', title: 'Comparison', visible: true, groupingKeys: [], variables: [] };
        break;
      case 'histogram':
        section = { type: 'histogram', title: 'Histogram', visible: true, variable: 'L*' as HistogramVariable, scope: 'aggregated' as HistogramScope, binCount: 30 };
        break;
      default:
        section = { type, title: type, visible: true } as ReportSection;
    }
    setDraft(prev => ({ ...prev, sections: [...prev.sections, section] }));
  }

  function removeSection(index: number) {
    setDraft(prev => ({
      ...prev,
      sections: prev.sections.filter((_, i) => i !== index),
    }));
  }

  function moveSection(index: number, direction: 'up' | 'down') {
    const sections = [...draft.sections];
    const target = direction === 'up' ? index - 1 : index + 1;
    if (target < 0 || target >= sections.length) return;
    [sections[index], sections[target]] = [sections[target], sections[index]];
    setDraft(prev => ({ ...prev, sections }));
  }

  function updateSection(index: number, patch: Partial<ReportSection>) {
    setDraft(prev => {
      const sections = [...prev.sections];
      sections[index] = { ...sections[index], ...patch } as ReportSection;
      return { ...prev, sections };
    });
  }

  function handleSplitDrag(e: React.MouseEvent) {
    const container = e.currentTarget.parentElement;
    if (!container) return;
    const startX = e.clientX;
    const update = (moveX: number) => {
      const rect = container.getBoundingClientRect();
      const pct = ((startX + moveX - rect.left) / rect.width) * 100;
      setSplitPercent(Math.max(25, Math.min(75, pct)));
    };
    const onMove = (ev: MouseEvent) => update(ev.clientX - startX);
    const onUp = () => { document.removeEventListener('mousemove', onMove); document.removeEventListener('mouseup', onUp); document.body.style.cursor = ''; document.body.style.userSelect = ''; };
    document.addEventListener('mousemove', onMove);
    document.addEventListener('mouseup', onUp);
    document.body.style.cursor = 'col-resize';
    document.body.style.userSelect = 'none';
  }

  return (
    <div className="tb-editor-split">
      {/* Left: Form Editor */}
      <div className="tb-editor-form" style={{ flexBasis: `${splitPercent}%`, maxWidth: `${splitPercent}%` }}>
        <div className="tb-editor-header">
          <button className="tb-btn" onClick={onBack}>{t('btn_back_to_list')}</button>
          <button className="tb-btn tb-btn-primary" onClick={() => onSave(draft)}>{t('btn_save_template')}</button>
        </div>

        <div className="tb-meta">
          <label>
            {t('label_tb_name')}
            <input
              type="text"
              value={draft.name}
              onChange={e => updateMeta('name', e.target.value)}
            />
          </label>
          <label>
            {t('label_tb_description')}
            <textarea
              value={draft.description || ''}
              onChange={e => updateMeta('description', e.target.value)}
              rows={2}
            />
          </label>
        </div>

        <h4>{t('heading_sections')}</h4>

        {draft.sections.map((section, i) => (
          <SectionEditor
            key={i}
            index={i}
            section={section}
            canMoveUp={i > 0}
            canMoveDown={i < draft.sections.length - 1}
            onChange={(patch) => updateSection(i, patch)}
            onRemove={() => removeSection(i)}
            onMoveUp={() => moveSection(i, 'up')}
            onMoveDown={() => moveSection(i, 'down')}
          />
        ))}

        <div className="tb-add-section">
          <span>{t('prefix_add_section')}</span>
          <button className="tb-btn" onClick={() => addSection('testdata')}>{t('section_type_testdata')}</button>
          <button className="tb-btn" onClick={() => addSection('thumbnails')}>{t('section_type_thumbnails')}</button>
          <button className="tb-btn" onClick={() => addSection('images')}>{t('section_type_images')}</button>
          <button className="tb-btn" onClick={() => addSection('statistics')}>{t('section_type_statistics')}</button>
          <button className="tb-btn" onClick={() => addSection('comparison')}>{t('section_type_comparison')}</button>
          <button className="tb-btn" onClick={() => addSection('histogram')}>{t('section_type_histogram')}</button>
        </div>
      </div>

      {/* Draggable Divider */}
      <div className="tb-split-divider" onMouseDown={handleSplitDrag}></div>

      {/* Right: Preview Panel */}
      <div className="tb-preview-pane" style={{ flexBasis: `${100 - splitPercent}%`, maxWidth: `${100 - splitPercent}%` }}>
        {hasRealData && (
          <div className="tb-data-source-selector">
            <span style={{ fontSize: 11, color: '#6b7280', marginRight: 8 }}>{t('label_preview_data')}</span>
            <button
              className={`tb-btn ${effectiveSource === 'mock' ? 'tb-btn-primary' : ''}`}
              onClick={() => setDataSource('mock')}
              style={{ fontSize: 11, padding: '3px 10px' }}
            >
              {t('btn_sample_data')}
            </button>
            <button
              className={`tb-btn ${effectiveSource === 'real' ? 'tb-btn-primary' : ''}`}
              onClick={() => setDataSource('real')}
              style={{ fontSize: 11, padding: '3px 10px' }}
            >
              {t('btn_session_data', { count: realData?.evaluations?.length ?? 0 })}
            </button>
          </div>
        )}
        <PreviewPanel
          template={draft}
          testdata={previewTestdata}
          evaluations={previewEvaluations}
          imageUris={previewImageUris}
        />
      </div>
    </div>
  );
}

// ── Section Editors ──────────────────────────────────────────────

function SectionEditor({ section, index, canMoveUp, canMoveDown, onChange, onRemove, onMoveUp, onMoveDown }: {
  index: number;
  section: ReportSection;
  canMoveUp: boolean;
  canMoveDown: boolean;
  onChange: (patch: Partial<ReportSection>) => void;
  onRemove: () => void;
  onMoveUp: () => void;
  onMoveDown: () => void;
}) {
  const { t } = useTranslation('reports');
  return (
    <div className="tb-section-card">
      <div className="tb-section-header">
        <span className="tb-section-index">{index + 1}. {section.type}</span>
        <input
          type="text"
          value={section.title}
          onChange={e => onChange({ title: e.target.value })}
          className="tb-section-title-input"
        />
        <label className="tb-toggle">
          <input
            type="checkbox"
            checked={section.visible}
            onChange={e => onChange({ visible: e.target.checked })}
          />
          {t('label_visible')}
        </label>
        <div className="tb-section-actions">
          <button className="tb-btn-icon" onClick={onMoveUp} disabled={!canMoveUp} title={t('tooltip_move_up')}>{'\u25B2'}</button>
          <button className="tb-btn-icon" onClick={onMoveDown} disabled={!canMoveDown} title={t('tooltip_move_down')}>{'\u25BC'}</button>
          <button className="tb-btn tb-btn-danger" onClick={onRemove}>{t('btn_remove')}</button>
        </div>
      </div>

      {section.type === 'testdata' && (
        <TestdataSectionEditor section={section} onChange={onChange} />
      )}
      {section.type === 'images' && (
        <ImagesSectionEditor section={section} onChange={onChange} />
      )}
      {section.type === 'thumbnails' && (
        <ThumbnailsSectionEditor section={section} onChange={onChange} />
      )}
      {section.type === 'statistics' && (
        <StatisticsSectionEditor section={section} onChange={onChange} />
      )}
      {section.type === 'comparison' && (
        <ComparisonSectionEditor section={section} onChange={onChange} />
      )}
      {section.type === 'histogram' && (
        <HistogramSectionEditor section={section} onChange={onChange} />
      )}
    </div>
  );
}

function TestdataSectionEditor({ section, onChange }: {
  section: Extract<ReportSection, { type: 'testdata' }>;
  onChange: (patch: Partial<ReportSection>) => void;
}) {
  const { t } = useTranslation('reports');
  function toggleField(field: TestdataField) {
    const fields = section.fields.includes(field)
      ? section.fields.filter(f => f !== field)
      : [...section.fields, field];
    onChange({ fields });
  }

  return (
    <div className="tb-field-grid">
      {TESTDATA_FIELDS.map(field => (
        <label key={field} className="tb-checkbox-label">
          <input
            type="checkbox"
            checked={section.fields.includes(field)}
            onChange={() => toggleField(field)}
          />
          {t(fieldLabelKey(field))}
        </label>
      ))}
    </div>
  );
}

function ImagesSectionEditor({ section, onChange }: {
  section: Extract<ReportSection, { type: 'images' }>;
  onChange: (patch: Partial<ReportSection>) => void;
}) {
  const { t } = useTranslation('reports');
  function toggleVariant(variant: ImageVariant) {
    const variants = section.variants.includes(variant)
      ? section.variants.filter(v => v !== variant)
      : [...section.variants, variant];
    onChange({ variants });
  }

  return (
    <div>
      <div className="tb-field-grid">
        {IMAGE_VARIANTS.map(variant => (
          <label key={variant} className="tb-checkbox-label">
            <input
              type="checkbox"
              checked={section.variants.includes(variant)}
              onChange={() => toggleVariant(variant)}
            />
            {t(variantLabelKey(variant))}
          </label>
        ))}
      </div>
      <label className="tb-number-input">
        {t('label_max_width_px')}
        <input
          type="number"
          value={section.maxWidth ?? 1500}
          onChange={e => { const v = parseInt(e.target.value, 10); onChange({ maxWidth: Number.isFinite(v) ? v : 1500 }); }}
          min={200}
          max={3000}
        />
      </label>
      <label className="tb-number-input">
        {t('label_overlay_font_size_px')}
        <input
          type="number"
          value={section.overlayFontSize ?? 14}
          onChange={e => { const v = parseInt(e.target.value, 10); onChange({ overlayFontSize: Number.isFinite(v) ? v : 14 }); }}
          min={6}
          max={32}
        />
      </label>
    </div>
  );
}

function ThumbnailsSectionEditor({ section, onChange }: {
  section: Extract<ReportSection, { type: 'thumbnails' }>;
  onChange: (patch: Partial<ReportSection>) => void;
}) {
  const { t } = useTranslation('reports');
  function toggleVariant(variant: ImageVariant) {
    const variants = section.variants.includes(variant)
      ? section.variants.filter(v => v !== variant)
      : [...section.variants, variant];
    onChange({ variants });
  }

  return (
    <div>
      <div className="tb-field-grid">
        {IMAGE_VARIANTS.map(variant => (
          <label key={variant} className="tb-checkbox-label">
            <input
              type="checkbox"
              checked={section.variants.includes(variant)}
              onChange={() => toggleVariant(variant)}
            />
            {t(variantLabelKey(variant))}
          </label>
        ))}
      </div>
      <label className="tb-number-input">
        {t('label_thumbnail_size_px')}
        <input
          type="number"
          value={section.thumbnailSize ?? 300}
          onChange={e => { const v = parseInt(e.target.value, 10); onChange({ thumbnailSize: Number.isFinite(v) ? v : 300 }); }}
          min={100}
          max={800}
        />
      </label>
    </div>
  );
}

function StatisticsSectionEditor({ section, onChange }: {
  section: Extract<ReportSection, { type: 'statistics' }>;
  onChange: (patch: Partial<ReportSection>) => void;
}) {
  const { t } = useTranslation('reports');
  const [newExprLabel, setNewExprLabel] = useState('');
  const [newExprBody, setNewExprBody] = useState('');

  function toggleVariable(variable: StatVariable) {
    const variables = section.variables.includes(variable)
      ? section.variables.filter(v => v !== variable)
      : [...section.variables, variable];
    onChange({ variables });
  }

  function addDerivedExpression() {
    if (!newExprLabel.trim() || !newExprBody.trim()) return;
    const expr: DerivedExpression = {
      id: `expr_${Date.now()}`,
      label: newExprLabel.trim(),
      expression: newExprBody.trim(),
    };
    onChange({ derivedExpressions: [...(section.derivedExpressions ?? []), expr] });
    setNewExprLabel('');
    setNewExprBody('');
  }

  function removeDerivedExpression(id: string) {
    onChange({
      derivedExpressions: (section.derivedExpressions ?? []).filter(e => e.id !== id),
    });
  }

  return (
    <div>
      <h5>{t('heading_variables')}</h5>
      <div className="tb-field-grid">
        {STAT_VARIABLES.map(variable => (
          <label key={variable} className="tb-checkbox-label">
            <input
              type="checkbox"
              checked={section.variables.includes(variable)}
              onChange={() => toggleVariable(variable)}
            />
            {variable}
          </label>
        ))}
      </div>

      <h5>{t('heading_scope')}</h5>
      <select
        value={section.scope}
        onChange={e => onChange({ scope: e.target.value as StatScope })}
      >
        <option value="per-object">{t('scope_per_object')}</option>
        <option value="group-level">{t('scope_group_level')}</option>
        <option value="both">{t('scope_both')}</option>
      </select>

      <h5>{t('heading_derived_expressions')}</h5>
      <p className="tb-hint" dangerouslySetInnerHTML={{ __html: t('hint_derived_expressions') }} />

      {(section.derivedExpressions ?? []).map(expr => (
        <div key={expr.id} className="tb-derived-row">
          <span><strong>{expr.label}</strong>: {expr.expression}</span>
          <button className="tb-btn tb-btn-danger" onClick={() => removeDerivedExpression(expr.id)}>{t('btn_remove')}</button>
        </div>
      ))}

      <div className="tb-add-derived">
        <input
          type="text"
          placeholder={t('placeholder_expr_label')}
          value={newExprLabel}
          onChange={e => setNewExprLabel(e.target.value)}
        />
        <input
          type="text"
          placeholder={t('placeholder_expr_body')}
          value={newExprBody}
          onChange={e => setNewExprBody(e.target.value)}
        />
        <button className="tb-btn" onClick={addDerivedExpression}>{t('btn_add_expression')}</button>
      </div>
    </div>
  );
}

function ComparisonSectionEditor({ section, onChange }: {
  section: Extract<ReportSection, { type: 'comparison' }>;
  onChange: (patch: Partial<ReportSection>) => void;
}) {
  const { t } = useTranslation('reports');
  const [newKey, setNewKey] = useState('');

  function addGroupingKey() {
    if (!newKey.trim()) return;
    onChange({ groupingKeys: [...section.groupingKeys, newKey.trim()] });
    setNewKey('');
  }

  function removeGroupingKey(key: string) {
    onChange({ groupingKeys: section.groupingKeys.filter(k => k !== key) });
  }

  function toggleVariable(variable: StatVariable) {
    const variables = section.variables.includes(variable)
      ? section.variables.filter(v => v !== variable)
      : [...section.variables, variable];
    onChange({ variables });
  }

  return (
    <div>
      <h5>{t('heading_grouping_keys_tb')}</h5>
      <p className="tb-hint">{t('hint_grouping_keys_tb')}</p>

      {section.groupingKeys.map(key => (
        <div key={key} className="tb-derived-row">
          <span>{key}</span>
          <button className="tb-btn tb-btn-danger" onClick={() => removeGroupingKey(key)}>{t('btn_remove')}</button>
        </div>
      ))}

      <div className="tb-add-derived">
        <input
          type="text"
          placeholder={t('placeholder_tag_key_tb')}
          value={newKey}
          onChange={e => setNewKey(e.target.value)}
        />
        <button className="tb-btn" onClick={addGroupingKey}>{t('btn_add_key')}</button>
      </div>

      <h5 style={{ marginTop: 12 }}>{t('heading_variables')}</h5>
      <div className="tb-field-grid">
        {STAT_VARIABLES.map(variable => (
          <label key={variable} className="tb-checkbox-label">
            <input
              type="checkbox"
              checked={section.variables.includes(variable)}
              onChange={() => toggleVariable(variable)}
            />
            {variable}
          </label>
        ))}
      </div>

      <h5 style={{ marginTop: 12 }}>{t('heading_chart_type')}</h5>
      <select
        value={section.chartType ?? 'table'}
        onChange={e => onChange({ chartType: e.target.value as any })}
      >
        <option value="table">{t('chart_table')}</option>
        <option value="bar">{t('chart_bar')}</option>
        <option value="boxplot">{t('chart_boxplot')}</option>
      </select>
    </div>
  );
}

function HistogramSectionEditor({ section, onChange }: {
  section: Extract<ReportSection, { type: 'histogram' }>;
  onChange: (patch: Partial<ReportSection>) => void;
}) {
  const { t } = useTranslation('reports');

  return (
    <div>
      <h5>{t('heading_variable')}</h5>
      <select
        value={section.variable}
        onChange={e => onChange({ variable: e.target.value as HistogramVariable })}
      >
        {HISTOGRAM_VARIABLES.map(v => (
          <option key={v} value={v}>{v}</option>
        ))}
      </select>

      <h5 style={{ marginTop: 12 }}>{t('heading_scope')}</h5>
      <select
        value={section.scope}
        onChange={e => onChange({ scope: e.target.value as HistogramScope })}
      >
        <option value="aggregated">{t('hist_scope_aggregated')}</option>
        <option value="per-object">{t('hist_scope_per_object')}</option>
      </select>

      <label className="tb-number-input">
        {t('label_hist_bins')}
        <input
          type="number"
          value={section.binCount}
          onChange={e => {
            const v = parseInt(e.target.value, 10);
            onChange({ binCount: Number.isFinite(v) ? Math.max(5, Math.min(100, v)) : 30 });
          }}
          min={5}
          max={100}
          step={1}
        />
      </label>
    </div>
  );
}

// ── Inline Styles ────────────────────────────────────────────────

const templateBuilderStyles = `
.template-builder {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  padding: 16px;
  color: var(--color-text-primary);
}

.tb-editor-split {
  display: flex;
  gap: 16px;
  /* Fill the available height of the center panel (header + tab bar + padding)
     instead of an arbitrary max-height, so nothing is cut off. */
  height: calc(100vh - 230px);
  min-height: 480px;
}

.tb-editor-form {
  flex: 1;
  min-width: 0;
  min-height: 0;
  overflow-y: auto;
  padding-right: 8px;
}

.tb-preview-pane {
  flex-shrink: 0;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  min-width: 200px;
  min-height: 0;
}

.tb-data-source-selector {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-bottom: 8px;
  padding: 0 4px;
}

.tb-split-divider {
  width: 6px;
  flex-shrink: 0;
  cursor: col-resize;
  background: var(--color-border-divider);
  border-radius: 3px;
  position: relative;
  transition: background 0.15s;
}

.tb-split-divider:hover {
  background: var(--color-accent-primary);
}

.tb-list h3 { margin-bottom: 12px; color: var(--color-text-heading); }

.tb-btn {
  padding: 6px 14px;
  border: 1px solid var(--color-border-divider);
  border-radius: 4px;
  background: var(--color-bg-button-default);
  cursor: pointer;
  font-size: 13px;
  color: var(--color-text-primary);
}
.tb-btn:hover { background: var(--color-bg-hover); }

.tb-btn-primary {
  background: var(--color-accent-primary);
  color: #fff;
  border-color: var(--color-accent-primary);
}
.tb-btn-primary:hover { background: var(--color-accent-primary-hover); }

.tb-btn-danger {
  background: rgba(255, 112, 67, 0.15);
  color: var(--color-icon-orange);
  border-color: var(--color-border-divider);
}
.tb-btn-danger:hover { background: rgba(255, 112, 67, 0.3); }

.tb-btn-icon {
  padding: 4px 8px;
  border: 1px solid var(--color-border-divider);
  border-radius: 3px;
  background: var(--color-bg-button-default);
  cursor: pointer;
  font-size: 12px;
  color: var(--color-text-primary);
}
.tb-btn-icon:disabled { opacity: 0.3; cursor: default; }

.tb-empty { color: var(--color-text-disabled); font-style: italic; margin: 24px 0; }

.tb-template-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
  gap: 12px;
  margin-top: 16px;
}

.tb-template-card {
  border: 1px solid var(--color-border-divider);
  border-radius: 8px;
  padding: 14px;
  background: var(--color-bg-panel);
}
.tb-template-card h4 { margin: 0 0 4px; color: var(--color-text-heading); }
.tb-template-card p { margin: 0 0 8px; font-size: 12px; color: var(--color-text-secondary); }

.tb-section-count {
  display: inline-block;
  font-size: 11px;
  background: var(--color-bg-input);
  padding: 2px 8px;
  border-radius: 10px;
  margin-bottom: 8px;
  color: var(--color-text-secondary);
}

.tb-card-actions { display: flex; gap: 6px; }

.tb-editor-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 16px;
}

.tb-meta label {
  display: block;
  margin-bottom: 8px;
  font-size: 13px;
  color: var(--color-text-label);
}
.tb-meta input, .tb-meta textarea {
  display: block;
  width: 100%;
  margin-top: 4px;
  padding: 6px 8px;
  border: 1px solid var(--color-border-panel);
  border-radius: 4px;
  font-size: 13px;
  background-color: var(--color-bg-input);
  color: var(--color-text-primary);
}

.tb-section-card {
  border: 1px solid var(--color-border-divider);
  border-radius: 6px;
  padding: 12px;
  margin-bottom: 10px;
  background: var(--color-bg-panel);
}

.tb-section-header {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 10px;
  flex-wrap: wrap;
}

.tb-section-index {
  font-weight: 600;
  text-transform: uppercase;
  font-size: 11px;
  color: var(--color-text-secondary);
  min-width: 90px;
}

.tb-section-title-input {
  flex: 1;
  min-width: 150px;
  padding: 4px 8px;
  border: 1px solid var(--color-border-panel);
  border-radius: 4px;
  font-size: 13px;
  background-color: var(--color-bg-input);
  color: var(--color-text-primary);
}

.tb-toggle {
  display: flex;
  align-items: center;
  gap: 4px;
  font-size: 12px;
  cursor: pointer;
  color: var(--color-text-primary);
}

.tb-section-actions { display: flex; gap: 4px; }

.tb-field-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  gap: 6px;
}

.tb-checkbox-label {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
  cursor: pointer;
  color: var(--color-text-primary);
}

.tb-number-input {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-top: 10px;
  font-size: 13px;
  color: var(--color-text-label);
}
.tb-number-input input {
  width: 80px;
  padding: 4px 6px;
  border: 1px solid var(--color-border-panel);
  border-radius: 4px;
  background-color: var(--color-bg-input);
  color: var(--color-text-primary);
}

.tb-derived-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 6px 0;
  font-size: 13px;
  border-bottom: 1px solid var(--color-border-divider);
}

.tb-add-derived {
  display: flex;
  gap: 6px;
  margin-top: 8px;
}
.tb-add-derived input {
  padding: 5px 8px;
  border: 1px solid var(--color-border-panel);
  border-radius: 4px;
  font-size: 13px;
  background-color: var(--color-bg-input);
  color: var(--color-text-primary);
}

.tb-hint {
  font-size: 12px;
  color: var(--color-text-secondary);
  margin: 4px 0 8px;
}
.tb-hint code {
  background: var(--color-bg-input);
  padding: 1px 4px;
  border-radius: 3px;
  font-size: 11px;
}

.tb-add-section {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 16px;
  padding-top: 12px;
  border-top: 1px solid var(--color-border-divider);
  font-size: 13px;
}

select {
  padding: 5px 8px;
  border: 1px solid var(--color-border-panel);
  border-radius: 4px;
  font-size: 13px;
  background: var(--color-bg-input);
  color: var(--color-text-primary);
}
`;
