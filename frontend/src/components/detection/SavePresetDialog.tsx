import React from 'react';
import { useTranslation } from 'react-i18next';
import { Pencil, Save } from 'lucide-react';
import type { EvaluationConfig } from '../../types/analysis';

interface SavePresetDialogProps {
  editingPresetId: string | null;
  presetName: string;
  setPresetName: (v: string) => void;
  presetDescription: string;
  setPresetDescription: (v: string) => void;
  selectedCategory: string;
  colorSpace: string;
  lowerH: number;
  lowerS: number;
  lowerV: number;
  upperH: number;
  upperS: number;
  upperV: number;
  minArea: number;
  maxArea: number;
  shrinkFactor: number;
  inverseShrink: boolean;
  shrinkMode?: 'percent' | 'distance';
  shrinkDistance?: number;
  shrinkUnit?: 'px' | 'mm';
  evaluationConfig: EvaluationConfig;
  activePixelsPerMm: number;
  overlayMode: 'avg_rgb' | 'classification';
  overlayOpacity: number;
  showLabels: boolean;
  overlayLabelVariable: string;
  selectedClassConfig: string;
  activeLutName: string;
  activeLutId: string | null;
  showCorrected: boolean;
  onSave: () => void;
  onDelete?: (id: string) => void;
  onClose: () => void;
}

export const SavePresetDialog: React.FC<SavePresetDialogProps> = ({
  editingPresetId,
  presetName,
  setPresetName,
  presetDescription,
  setPresetDescription,
  selectedCategory,
  colorSpace,
  lowerH, lowerS, lowerV,
  upperH, upperS, upperV,
  minArea, maxArea,
  shrinkFactor, inverseShrink,
  shrinkMode, shrinkDistance, shrinkUnit,
  evaluationConfig,
  activePixelsPerMm,
  overlayMode,
  overlayOpacity,
  showLabels,
  overlayLabelVariable,
  selectedClassConfig,
  activeLutName,
  activeLutId,
  showCorrected,
  onSave,
  onDelete,
  onClose,
}) => {
  const { t } = useTranslation('detection');

  const effUnit = (evaluationConfig.segment_size_unit === 'mm' && activePixelsPerMm > 0) ? 'mm' : 'px';

  return (
    <div className="modal-backdrop">
      <div className="modal-card">
        <h3 className="section-heading" style={{ marginTop: 0 }}>
          {editingPresetId ? <Pencil className="ui-icon" /> : <Save className="ui-icon" />}
          {editingPresetId ? t('heading_edit_preset') : t('heading_save_preset')}
        </h3>

        <div className="mb-md">
          <label className="form-label">{t('label_category')}</label>
          <input type="text" value={selectedCategory} disabled className="th-input text-disabled" />
        </div>

        <div className="mb-md">
          <label className="form-label">{t('label_preset_name')}</label>
          <input
            type="text"
            value={presetName}
            onChange={(e) => setPresetName(e.target.value)}
            placeholder={editingPresetId ? t('placeholder_new_name') : t('placeholder_custom_preset')}
            disabled={!!editingPresetId}
            className={`th-input${editingPresetId ? ' text-disabled' : ''}`}
          />
          {editingPresetId && <small className="text-sm" style={{ display: 'block', marginTop: '5px' }}>{t('note_preset_id')}</small>}
        </div>

        <div className="mb-md">
          <label className="form-label">{t('label_description')}</label>
          <textarea value={presetDescription} onChange={(e) => setPresetDescription(e.target.value)} placeholder={t('placeholder_description')} rows={3} className="th-input" style={{ resize: 'vertical' }} />
        </div>

        {/* Settings Summary */}
        <div className="info-card mb-md">
          <strong className="info-heading">{t('heading_current_settings')}</strong><br />
          <small className="text-sm">{t('settings_color_space', { value: colorSpace.toUpperCase() })}</small><br />
          <small className="text-sm">{t('settings_lower_threshold', { h: lowerH, s: lowerS, v: lowerV })}</small><br />
          <small className="text-sm">{t('settings_upper_threshold', { h: upperH, s: upperS, v: upperV })}</small><br />
          <small className="text-sm">{t('settings_min_max_area', { min: minArea, max: maxArea === 10000000 ? '\u221E' : maxArea })}</small><br />
          <small className="text-sm">
            {shrinkMode === 'distance'
              ? t('settings_roi_shrink_distance', { value: `${shrinkDistance ?? 0} ${shrinkUnit ?? 'px'}`, inverse: inverseShrink ? t('settings_inverse_suffix') : '' })
              : t('settings_roi_shrink', { value: Math.round(shrinkFactor * 100), inverse: inverseShrink ? t('settings_inverse_suffix') : '' })}
          </small><br /><br />

          <strong className="info-heading">{t('heading_evaluation_settings')}</strong><br />
          <small className="text-sm">{t('settings_segmentation', { value: evaluationConfig.segmentation_type })}</small><br />
          <small className="text-sm">{t('settings_segment_size', { w: evaluationConfig.segment_size.width, h: evaluationConfig.segment_size.height, unit: effUnit })}</small><br />
          {(evaluationConfig.min_segment_mode === 'percent' ? evaluationConfig.min_segment_percent > 0 : evaluationConfig.min_segment_area > 0) && (
            <small className="text-sm">{t('settings_min_seg_area', {
              value: evaluationConfig.min_segment_mode === 'percent'
                ? `${evaluationConfig.min_segment_percent}% of segment size`
                : activePixelsPerMm > 0
                  ? `${(evaluationConfig.min_segment_area / (activePixelsPerMm * activePixelsPerMm)).toFixed(2)} mm²`
                  : `${evaluationConfig.min_segment_area} px²`,
            })}</small>
          )}<br /><br />

          <strong className="info-heading">{t('heading_overlay_settings')}</strong><br />
          <small className="text-sm">{t('settings_mode', { value: overlayMode })}</small><br />
          <small className="text-sm">{t('settings_opacity', { value: (overlayOpacity * 100).toFixed(0) })}</small><br />
          <small className="text-sm">{t('settings_show_labels', { value: showLabels ? t('common:apply', { defaultValue: 'Yes' }) : t('common:cancel', { defaultValue: 'No' }), variable: overlayLabelVariable })}</small><br />
          {overlayMode === 'classification' && <small className="text-sm">{t('settings_class_config', { value: selectedClassConfig })}</small>}<br /><br />

          <strong className="info-heading">{t('heading_calibration_settings')}</strong><br />
          <small className="text-sm">{t('settings_lut', { value: activeLutName || activeLutId || t('settings_lut_none') })}</small><br />
          <small className="text-sm">{activePixelsPerMm > 0 ? t('settings_corrected', { value: showCorrected ? t('common:apply', { defaultValue: 'Yes' }) : t('common:cancel', { defaultValue: 'No' }), ppm: activePixelsPerMm.toFixed(2) }) : `${showCorrected ? t('common:apply', { defaultValue: 'Yes' }) : t('common:cancel', { defaultValue: 'No' })}`}</small>
        </div>

        <div className="btn-row">
          {editingPresetId && onDelete && (
            <button onClick={() => onDelete(editingPresetId)} className="btn btn-danger btn-md">{t('btn_delete_preset')}</button>
          )}
          <button onClick={onSave} className="btn btn-md flex-1" style={{ backgroundColor: editingPresetId ? 'var(--color-accent-tertiary)' : 'var(--color-accent-primary)', color: 'white' }}>
            {editingPresetId ? t('btn_update_preset') : t('common:save', { defaultValue: 'Save Preset' })}
          </button>
          <button onClick={onClose} className="btn btn-secondary btn-md flex-1">{t('common:cancel')}</button>
        </div>
      </div>
    </div>
  );
};
