import React from 'react';
import { useTranslation } from 'react-i18next';
import { Pencil, Save, Palette } from 'lucide-react';
import type { AnalysisPreset } from '../../api';

interface PresetBrowserProps {
  categories: { id: string; name: string; preset_count?: number; description?: string }[];
  selectedCategory: string;
  onCategoryChange: (e: React.ChangeEvent<HTMLSelectElement>) => void;
  presets: Record<string, AnalysisPreset>;
  onPresetClick: (id: string) => void;
  onEditPreset: (id: string, preset: any) => void;
  easyMode: boolean;
  onEasyModeChange: (checked: boolean) => void;
  hasImage: boolean;
  isAnalyzing: boolean;
  activeDetectionCount: number;
  totalSegments: number;
  resultObjectCount: number;
  isEvaluating: boolean;
  evaluationProgress: number;
  onRunEvaluation: () => void;
  onSavePreset: () => void;
  onShowCalibration: () => void;
  /** LUT id the applied preset references but which no longer exists. */
  missingPresetLutId?: string | null;
}

export const PresetBrowser: React.FC<PresetBrowserProps> = ({
  categories,
  selectedCategory,
  onCategoryChange,
  presets,
  onPresetClick,
  onEditPreset,
  easyMode,
  onEasyModeChange,
  hasImage,
  isAnalyzing,
  activeDetectionCount,
  totalSegments,
  resultObjectCount,
  isEvaluating,
  evaluationProgress,
  onRunEvaluation,
  onSavePreset,
  onShowCalibration,
  missingPresetLutId = null,
}) => {
  const { t } = useTranslation('detection');

  const selectedCat = categories.find(c => c.id === selectedCategory);

  return (
    <>
      {missingPresetLutId && (
        <div
          role="alert"
          style={{
            marginBottom: '12px',
            padding: '8px 12px',
            borderRadius: '4px',
            border: '1px solid var(--color-icon-orange)',
            borderLeft: '4px solid var(--color-icon-orange)',
            background: 'rgba(255, 112, 67, 0.12)',
            color: 'var(--color-icon-orange)',
            fontSize: '12px',
            lineHeight: 1.5,
          }}
        >
          {t('warning_preset_lut_missing', { id: missingPresetLutId })}
        </div>
      )}

      <div className="mb-md">
        <label className="form-label">
          {t('label_preset_category')}
        </label>
        <select
          value={selectedCategory}
          onChange={onCategoryChange}
          className="th-select"
        >
          {categories.length === 0 ? (
            <option value="">{t('option_loading_categories')}</option>
          ) : (
            categories.map((cat) => (
              <option key={cat.id} value={cat.id}>
                {cat.name} ({t('suffix_presets_count', { count: cat.preset_count || 0 })})
              </option>
            ))
          )}
        </select>
      </div>

      <p className="text-sm mb-sm">
        {t(`category_desc_${selectedCategory}`, { defaultValue: selectedCat?.description }) || t('msg_select_preset')}
      </p>

      {/* Easy Mode Toggle */}
      <div className="toggle-box">
        <label className="checkbox-label" style={{ cursor: 'pointer' }}>
          <input
            type="checkbox"
            checked={easyMode}
            onChange={(e) => onEasyModeChange(e.target.checked)}
          />
          {t('checkbox_easy_mode')}
        </label>
      </div>

      {/* Preset Buttons */}
      <div className="preset-grid">
        {Object.entries(presets).map(([id, preset]: [string, any]) => (
          <div key={id} className="preset-btn-wrapper">
            <button
              onClick={() => onPresetClick(id)}
              disabled={!hasImage || isAnalyzing}
              title={preset.description}
              className="preset-tile-btn"
            >
              {preset.name}
            </button>

            {!easyMode && (
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  onEditPreset(id, preset);
                }}
                title={t('tooltip_edit_preset')}
                className="preset-edit-btn"
              >
                <Pencil className="ui-icon ui-icon--bare" />
              </button>
            )}
          </div>
        ))}
      </div>

      {/* Step 3: Evaluate */}
      {hasImage && (
        <section className="panel-section mt-sm">
          <h3>{t('step_run_evaluation')}</h3>
          <button
            onClick={onRunEvaluation}
            disabled={isEvaluating || activeDetectionCount === 0}
            className="btn btn-evaluate btn-block"
            style={{ position: 'relative', overflow: 'hidden' }}
          >
            {isEvaluating ? t('btn_evaluating', { progress: evaluationProgress }) : activeDetectionCount === 0 ? t('btn_run_detection_first') : t('btn_run_evaluation')}
            {isEvaluating && (
              <div
                className="progress-bar-inline"
                style={{ width: `${evaluationProgress}%` }}
              />
            )}
          </button>
          <p className="text-sm mt-sm">
            {activeDetectionCount === 0
              ? t('msg_select_preset_hint')
              : t('summary_segments_objects', { segments: totalSegments, objects: resultObjectCount })}
          </p>
        </section>
      )}

      {/* Save Preset Button */}
      {!easyMode && (
        <button
          onClick={onSavePreset}
          disabled={!hasImage || isAnalyzing}
          className="btn btn-primary btn-block mt-md mb-md btn-tall"
        >
          <Save className="ui-icon" />{t('btn_save_preset')}
        </button>
      )}

      {/* Calibration Button */}
      {!easyMode && (
        <button
          onClick={onShowCalibration}
          className="btn btn-action btn-block mt-sm btn-tall"
        >
          <Palette className="ui-icon" />{t('btn_colorchecker_calibration')}
        </button>
      )}
    </>
  );
};
