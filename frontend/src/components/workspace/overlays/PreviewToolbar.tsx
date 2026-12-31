import { useTranslation } from 'react-i18next';

interface PreviewToolbarProps {
  zoomLevel: number;
  activeDetectionCount: number;
  showColorPicker: boolean;
  onZoomIn: () => void;
  onZoomOut: () => void;
  onResetZoom: () => void;
  onExportImage: () => void;
  onToggleColorInfo: () => void;
  /**
   * LUT view mode for the main preview. Only rendered when a LUT-converted
   * working image is active: 'corrected' (default) shows the converted
   * image, 'original' the untouched upload. Detection/evaluation always use
   * the corrected image regardless of the view.
   */
  lutViewMode?: 'corrected' | 'original' | null;
  onLutViewModeChange?: (mode: 'corrected' | 'original') => void;
}

export function PreviewToolbar({
  zoomLevel,
  activeDetectionCount,
  showColorPicker,
  onZoomIn,
  onZoomOut,
  onResetZoom,
  onExportImage,
  onToggleColorInfo,
  lutViewMode = null,
  onLutViewModeChange,
}: PreviewToolbarProps) {
  const { t } = useTranslation('workspace');

  return (
    <div className="preview-toolbar">
      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
        <button onClick={onZoomOut} className="ctrl-btn" title={t('tooltip_zoom_out')}>−</button>
        <span className="text-xs inline-block" style={{ minWidth: '45px', textAlign: 'center' }}>
          {Math.round(zoomLevel * 100)}%
        </span>
        <button onClick={onZoomIn} className="ctrl-btn" title={t('tooltip_zoom_in')}>+</button>
        <button onClick={onResetZoom} className="ctrl-btn-sm" title={t('tooltip_reset_zoom')}>{t('btn_reset')}</button>
        <button
          onClick={onExportImage}
          disabled={activeDetectionCount === 0}
          className={`ctrl-btn-sm${activeDetectionCount > 0 ? ' btn-action' : ''}`}
          title={t('tooltip_export_png')}
        >
          {t('btn_export_png')}
        </button>
        <button
          onClick={onToggleColorInfo}
          className={`ctrl-btn-sm${showColorPicker ? ' active' : ''}`}
        >
          {showColorPicker ? t('btn_hide_color_info') : t('btn_show_color_info')}
        </button>

        {lutViewMode && onLutViewModeChange && (
          <div
            className="lut-view-toggle"
            style={{ display: 'flex', alignItems: 'center', gap: '4px', marginLeft: '8px' }}
            title={t('tooltip_lut_view')}
          >
            <span className="text-xs">{t('label_lut_view')}:</span>
            <button
              onClick={() => onLutViewModeChange('corrected')}
              className={`ctrl-btn-sm${lutViewMode === 'corrected' ? ' active' : ''}`}
            >
              {t('view_corrected')}
            </button>
            <button
              onClick={() => onLutViewModeChange('original')}
              className={`ctrl-btn-sm${lutViewMode === 'original' ? ' active' : ''}`}
            >
              {t('view_original')}
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
