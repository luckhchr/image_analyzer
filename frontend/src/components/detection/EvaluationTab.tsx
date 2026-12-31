import React, { useEffect, useMemo } from 'react';
import { useTranslation } from 'react-i18next';
import { RefreshCw, Pencil } from 'lucide-react';
import type { EvaluationConfig, PixelConfig, ColormapMode } from '../../types/analysis';
import type { AnalysisPreset } from '../../api/presets';

interface LutInfo {
  id: string;
  name: string;
  pixels_per_mm?: number;
}

interface EvaluationTabProps {
  evaluationConfig: EvaluationConfig;
  setEvaluationConfig: React.Dispatch<React.SetStateAction<EvaluationConfig>>;
  activePixelsPerMm: number;
  /** True when the evaluated image's resolution differs from the LUT's calibration image. */
  lutResolutionMismatch?: boolean;
  imageNaturalWidth?: number;
  imageNaturalHeight?: number;
  overlayMode: 'avg_rgb' | 'classification';
  setOverlayMode: (mode: 'avg_rgb' | 'classification') => void;
  overlayOpacity: number;
  setOverlayOpacity: (v: number) => void;
  showLabels: boolean;
  setShowLabels: (v: boolean) => void;
  showSegmentOutlines: boolean;
  setShowSegmentOutlines: (v: boolean) => void;
  overlayLabelVariable: string;
  setOverlayLabelVariable: (v: string) => void;
  selectedClassConfig: string;
  setSelectedClassConfig: (v: string) => void;
  classConfigs: string[];
  activeClassConfig: { name: string; rules: { priority: number }[] } | null;
  showComOverlay: boolean;
  setShowComOverlay: (v: boolean) => void;
  comMetric: string;
  setComMetric: (v: string) => void;
  showWholeSurface: boolean;
  setShowWholeSurface: (v: boolean) => void;
  showNonCrackSurface: boolean;
  setShowNonCrackSurface: (v: boolean) => void;
  showCrackSurface: boolean;
  setShowCrackSurface: (v: boolean) => void;
  activeLutId: string | null;
  /** LUT id the applied preset references but which no longer exists. */
  missingPresetLutId?: string | null;
  onActiveLutChange: (id: string) => void;
  activeLutData: any;
  activeLutName: string;
  showCorrected: boolean;
  setShowCorrected: (v: boolean) => void;
  onApplyLutToSegments: () => void;
  /** Apply the LUT to the whole image (working image for detection/evaluation). */
  applyLutToImage: boolean;
  setApplyLutToImage: (v: boolean) => void;
  savedLuts: LutInfo[];
  presets: Record<string, AnalysisPreset>;
  editingPresetId: string | null;
  setEditingPresetId: (id: string | null) => void;
  presetName: string;
  setPresetName: (v: string) => void;
  presetDescription: string;
  setPresetDescription: (v: string) => void;
  isEvaluating: boolean;
  evaluationProgress: number;
  onRunEvaluation: () => void;
  hasImage: boolean;
  activeDetectionCount: number;
  onShowCalibration: () => void;
  onShowSaveDialog: () => void;
  onShowClassEditor: () => void;

  // Pixel segmentation props
  pixelConfig: PixelConfig;
  updatePixelConfig: (updates: Partial<PixelConfig>) => void;
  setPixelEvaluationDirty: (v: boolean) => void;
  pixelEvaluationDirty: boolean;
  onUpdatePixelEvaluation: () => void;
}

function formatNum(v: number) {
  return Math.round(v * 100) / 100;
}

/**
 * Histogram display settings (colormap, bins, scope). Shared by pixel mode
 * and the segment-based methods, which show a histogram of per-segment
 * values with the same options.
 */
function HistogramSettings({
  pixelConfig,
  updatePixelConfig,
  onPixelDirty,
  t,
}: {
  pixelConfig: PixelConfig;
  updatePixelConfig: (updates: Partial<PixelConfig>) => void;
  /** Pixel mode only: colormap/gradient changes require a re-run. */
  onPixelDirty?: () => void;
  t: (key: string) => string;
}) {
  return (
    <>
      <div>
        <label className="form-label">{t('label_colormap_mode')}</label>
        <select value={pixelConfig.colormapMode} onChange={(e) => { updatePixelConfig({ colormapMode: e.target.value as ColormapMode }); onPixelDirty?.(); }} className="th-select">
          <option value="viridis">{t('colormap_viridis')}</option>
          <option value="grayscale">{t('colormap_grayscale')}</option>
          <option value="gradient">{t('colormap_gradient')}</option>
        </select>
      </div>
      {pixelConfig.colormapMode === 'gradient' && (
        <>
          <div>
            <label className="form-label">{t('label_gradient_from')}</label>
            <input type="color" value={pixelConfig.gradientColors.from} onChange={(e) => { updatePixelConfig({ gradientColors: { ...pixelConfig.gradientColors, from: e.target.value } }); onPixelDirty?.(); }} style={{ width: '40px', height: '28px', border: 'none', cursor: 'pointer' }} />
          </div>
          <div>
            <label className="form-label">{t('label_gradient_to')}</label>
            <input type="color" value={pixelConfig.gradientColors.to} onChange={(e) => { updatePixelConfig({ gradientColors: { ...pixelConfig.gradientColors, to: e.target.value } }); onPixelDirty?.(); }} style={{ width: '40px', height: '28px', border: 'none', cursor: 'pointer' }} />
          </div>
        </>
      )}
      <div>
        <label className="form-label">{t('label_histogram_bins')}</label>
        <input type="number" value={pixelConfig.histogramBins} onChange={(e) => updatePixelConfig({ histogramBins: Math.max(5, Math.min(100, Number(e.target.value))) })} min="5" max="100" step="1" className="th-input" style={{ width: '60px' }} />
      </div>
      <div>
        <label className="form-label">{t('label_histogram_scope')}</label>
        <select value={pixelConfig.histogramScope} onChange={(e) => updatePixelConfig({ histogramScope: e.target.value as 'per_object' | 'aggregated' })} className="th-select">
          <option value="per_object">{t('histogram_per_object')}</option>
          <option value="aggregated">{t('histogram_aggregated')}</option>
        </select>
      </div>
    </>
  );
}

/** Numeric metrics that can be histogrammed for the segment methods (Shade is categorical). */
const HISTOGRAM_VARIABLE_OPTIONS: Array<{ value: string; labelKey: string }> = [
  { value: 'L*', labelKey: 'label_var_l_star' },
  { value: 'a*', labelKey: 'label_var_a_star' },
  { value: 'b*', labelKey: 'label_var_b_star' },
  { value: 'C', labelKey: 'label_var_chroma' },
  { value: 'h°', labelKey: 'label_var_hue_angle' },
  { value: 'R', labelKey: 'label_var_red' },
  { value: 'G', labelKey: 'label_var_green' },
  { value: 'B', labelKey: 'label_var_blue' },
  { value: 'S', labelKey: 'label_var_hsl_saturation' },
  { value: 'H', labelKey: 'label_var_hsl_hue' },
];

/**
 * Histogram settings for the segment-based methods. Unlike the pixel block,
 * there is no colormap here — the colormap belongs to the pixel analysis, not
 * the histogram. The variable is chosen independently of the overlay label.
 */
function SegmentHistogramSettings({
  pixelConfig,
  updatePixelConfig,
  showShadeOption,
  t,
}: {
  pixelConfig: PixelConfig;
  updatePixelConfig: (updates: Partial<PixelConfig>) => void;
  /** Offer "Shade" only when a classification config is active. */
  showShadeOption: boolean;
  t: (key: string) => string;
}) {
  const variableOptions = showShadeOption
    ? [...HISTOGRAM_VARIABLE_OPTIONS, { value: 'Shade', labelKey: 'label_var_shade' }]
    : HISTOGRAM_VARIABLE_OPTIONS;
  return (
    <>
      <div>
        <label className="form-label">{t('label_hist_variable')}</label>
        <select value={pixelConfig.histogramVariable} onChange={(e) => updatePixelConfig({ histogramVariable: e.target.value })} className="th-select">
          {variableOptions.map(o => (
            <option key={o.value} value={o.value}>{t(o.labelKey)}</option>
          ))}
        </select>
      </div>
      <div>
        <label className="form-label">{t('label_histogram_bins')}</label>
        <input type="number" value={pixelConfig.histogramBins} onChange={(e) => updatePixelConfig({ histogramBins: Math.max(5, Math.min(100, Number(e.target.value))) })} min="5" max="100" step="1" className="th-input" style={{ width: '60px' }} />
      </div>
      <div>
        <label className="form-label">{t('label_histogram_scope')}</label>
        <select value={pixelConfig.histogramScope} onChange={(e) => updatePixelConfig({ histogramScope: e.target.value as 'per_object' | 'aggregated' })} className="th-select">
          <option value="per_object">{t('histogram_per_object')}</option>
          <option value="aggregated">{t('histogram_aggregated')}</option>
        </select>
      </div>
    </>
  );
}

export const EvaluationTab: React.FC<EvaluationTabProps> = ({
  evaluationConfig,
  setEvaluationConfig,
  activePixelsPerMm,
  lutResolutionMismatch = false,
  imageNaturalWidth = 0,
  imageNaturalHeight = 0,
  overlayMode,
  setOverlayMode,
  overlayOpacity,
  setOverlayOpacity,
  showLabels,
  setShowLabels,
  showSegmentOutlines,
  setShowSegmentOutlines,
  overlayLabelVariable,
  setOverlayLabelVariable,
  selectedClassConfig,
  setSelectedClassConfig,
  classConfigs,
  activeClassConfig,
  showComOverlay,
  setShowComOverlay,
  comMetric,
  setComMetric,
  showWholeSurface,
  setShowWholeSurface,
  showNonCrackSurface,
  setShowNonCrackSurface,
  showCrackSurface,
  setShowCrackSurface,
  activeLutId,
  missingPresetLutId = null,
  onActiveLutChange,
  activeLutData,
  activeLutName,
  showCorrected,
  setShowCorrected,
  onApplyLutToSegments,
  applyLutToImage,
  setApplyLutToImage,
  savedLuts,
  presets: _presets,
  editingPresetId: _editingPresetId,
  setEditingPresetId: _setEditingPresetId,
  presetName: _presetName,
  setPresetName: _setPresetName,
  presetDescription: _presetDescription,
  setPresetDescription: _setPresetDescription,
  isEvaluating: _isEvaluating,
  evaluationProgress: _evaluationProgress,
  onRunEvaluation: _onRunEvaluation,
  hasImage,
  activeDetectionCount,
  onShowCalibration: _onShowCalibration,
  onShowSaveDialog: _onShowSaveDialog,
  onShowClassEditor,
  pixelConfig,
  updatePixelConfig,
  setPixelEvaluationDirty,
  pixelEvaluationDirty,
  onUpdatePixelEvaluation,
}) => {
  const { t } = useTranslation('detection');

  // When classification config changes in pixel mode, mark existing results dirty so "Update Evaluation" appears
  useEffect(() => {
    if (evaluationConfig.segmentation_type === 'pixel') {
      setPixelEvaluationDirty(true);
    }
  }, [selectedClassConfig, activeClassConfig]);

  // Evaluation resolution helpers
  const evalMaxMp = evaluationConfig.evaluation_max_mp ?? null;
  const isDownscaled = evalMaxMp != null && evalMaxMp > 0 && imageNaturalWidth > 0 && imageNaturalHeight > 0;
  const effectiveEvalRes = useMemo(() => {
    if (!isDownscaled || !evalMaxMp) return null;
    const totalPixels = imageNaturalWidth * imageNaturalHeight;
    const targetPixels = evalMaxMp * 1_000_000;
    const scale = Math.max(0.1, Math.sqrt(Math.min(targetPixels, totalPixels) / totalPixels));
    return {
      width: Math.round(imageNaturalWidth * scale),
      height: Math.round(imageNaturalHeight * scale),
      mp: (imageNaturalWidth * scale * imageNaturalHeight * scale / 1_000_000).toFixed(2),
    };
  }, [isDownscaled, evalMaxMp, imageNaturalWidth, imageNaturalHeight]);

  const handleSegmentTypeChange = (e: React.ChangeEvent<HTMLSelectElement>) => {
    setEvaluationConfig(prev => ({
      ...prev,
      segmentation_type: e.target.value as any,
    }));
  };

  const handleSquareUnitChange = (e: React.ChangeEvent<HTMLSelectElement>) => {
    const newUnit = e.target.value as 'px' | 'mm';
    if (activePixelsPerMm <= 0 && newUnit === 'mm') return;
    setEvaluationConfig(prev => {
      if (newUnit === 'mm' && prev.segment_size_unit === 'px') {
        return {
          ...prev,
          segment_size_unit: 'mm',
          segment_size: {
            width: Math.round(prev.segment_size.width / activePixelsPerMm * 100) / 100,
            height: Math.round(prev.segment_size.height / activePixelsPerMm * 100) / 100,
          },
        };
      } else if (newUnit === 'px' && prev.segment_size_unit === 'mm') {
        return {
          ...prev,
          segment_size_unit: 'px',
          segment_size: {
            width: Math.round(prev.segment_size.width * activePixelsPerMm),
            height: Math.round(prev.segment_size.height * activePixelsPerMm),
          },
        };
      }
      return { ...prev, segment_size_unit: newUnit };
    });
  };

  const handleCircleUnitChange = (e: React.ChangeEvent<HTMLSelectElement>) => {
    const newUnit = e.target.value as 'px' | 'mm';
    if (activePixelsPerMm <= 0 && newUnit === 'mm') return;
    setEvaluationConfig(prev => {
      if (newUnit === 'mm' && prev.segment_size_unit === 'px') {
        return {
          ...prev,
          segment_size_unit: 'mm',
          circle_diameter: prev.circle_diameter ? Math.round(prev.circle_diameter / activePixelsPerMm * 100) / 100 : 20,
          circle_spacing: prev.circle_spacing ? Math.round(prev.circle_spacing / activePixelsPerMm * 100) / 100 : 50,
          circle_border_offset: prev.circle_border_offset ? Math.round(prev.circle_border_offset / activePixelsPerMm * 100) / 100 : 20,
        };
      } else if (newUnit === 'px' && prev.segment_size_unit === 'mm') {
        return {
          ...prev,
          segment_size_unit: 'px',
          circle_diameter: prev.circle_diameter ? Math.round(prev.circle_diameter * activePixelsPerMm) : Math.round(20 * activePixelsPerMm),
          circle_spacing: prev.circle_spacing ? Math.round(prev.circle_spacing * activePixelsPerMm) : Math.round(50 * activePixelsPerMm),
          circle_border_offset: prev.circle_border_offset ? Math.round(prev.circle_border_offset * activePixelsPerMm) : Math.round(20 * activePixelsPerMm),
        };
      }
      return { ...prev, segment_size_unit: newUnit };
    });
  };

  const configurationSummary = () => {
    if (evaluationConfig.segmentation_type === 'radial_13') {
      return t('config_summary_radial', {
        count: 13,
        shrink: Math.round((evaluationConfig.radial_shrink ?? 0) * 100),
        width: evaluationConfig.segment_size.width,
        unit: evaluationConfig.segment_size_unit,
      });
    } else if (evaluationConfig.segmentation_type === 'circle_spot') {
      return t('config_summary_circle', {
        diameter: evaluationConfig.circle_diameter ?? 20,
        spacing: evaluationConfig.circle_spacing ?? 50,
        unit: evaluationConfig.segment_size_unit,
      });
    } else if (evaluationConfig.segmentation_type === 'diametral_line') {
      return t('config_summary_diametral', {
        lines: evaluationConfig.diametral_line_count ?? 12,
        angle: evaluationConfig.diametral_angle ?? 15,
        perLine: evaluationConfig.diametral_segments_per_line ?? 128,
      });
    } else if (evaluationConfig.segmentation_type === 'pixel') {
      return t('config_summary_pixel', {
        metric: pixelConfig.metricVariable,
        colormap: pixelConfig.colormapMode,
        bins: pixelConfig.histogramBins,
      });
    } else {
      const effectiveUnit = (evaluationConfig.segment_size_unit === 'mm' && activePixelsPerMm > 0) ? 'mm' : 'px';
      const w = effectiveUnit === 'mm' ? evaluationConfig.segment_size.width * activePixelsPerMm : evaluationConfig.segment_size.width;
      const h = effectiveUnit === 'mm' ? evaluationConfig.segment_size.height * activePixelsPerMm : evaluationConfig.segment_size.height;
      return t('config_summary_square', { width: Math.round(w), height: Math.round(h), unit: effectiveUnit });
    }
  };

  if (!hasImage || activeDetectionCount === 0) {
    return (
      <div className="p-0">
        <p className="empty-state">{t('msg_upload_detect_first')}</p>
      </div>
    );
  }

  return (
    <div className="p-0">
      {/* Segmentation Configuration */}
      <div className="config-box">
        <h4 className="section-heading">{t('heading_segmentation_config')}</h4>

        {/* Evaluation Resolution */}
        {imageNaturalWidth > 0 && imageNaturalHeight > 0 && (
          <div style={{ marginBottom: '15px', padding: '10px', backgroundColor: 'rgba(255,255,255,0.05)', borderRadius: '6px' }}>
            <label className="form-label">{t('heading_evaluation_resolution')}</label>
            <p className="text-xs" style={{ margin: '0 0 8px', opacity: 0.7 }}>{t('desc_evaluation_resolution')}</p>
            <div className="flex items-center gap-lg">
              <label className="checkbox-label" style={{ cursor: 'pointer' }}>
                <input
                  type="radio"
                  name="evalResolutionMode"
                  checked={!isDownscaled}
                  onChange={() => setEvaluationConfig(prev => ({ ...prev, evaluation_max_mp: null }))}
                />
                {t('label_eval_res_original')}
              </label>
              <label className="checkbox-label" style={{ cursor: 'pointer' }}>
                <input
                  type="radio"
                  name="evalResolutionMode"
                  checked={isDownscaled}
                  onChange={() => setEvaluationConfig(prev => ({ ...prev, evaluation_max_mp: prev.evaluation_max_mp ?? 1 }))}
                />
                {t('label_eval_res_downscale')}
              </label>
              {isDownscaled && (
                <input
                  type="number"
                  min="0.1"
                  max="50"
                  step="0.5"
                  value={evalMaxMp ?? 1}
                  onChange={(e) => {
                    const v = parseFloat(e.target.value);
                    if (!isNaN(v) && v > 0) {
                      setEvaluationConfig(prev => ({ ...prev, evaluation_max_mp: v }));
                    }
                  }}
                  className="th-input"
                  style={{ width: '70px' }}
                  title={t('placeholder_eval_mp')}
                />
              )}
            </div>
            {isDownscaled && effectiveEvalRes && (
              <p className="text-xs mt-sm" style={{ margin: '8px 0 0', opacity: 0.8 }}>
                {t('eval_res_effective', { width: effectiveEvalRes.width, height: effectiveEvalRes.height, mp: effectiveEvalRes.mp })}
              </p>
            )}
            {isDownscaled && (
              <p className="text-xs mt-sm" style={{ margin: '4px 0 0', opacity: 0.6, fontStyle: 'italic' }}>
                {t('eval_res_warning')}
              </p>
            )}
          </div>
        )}

        <div className="mb-md">
          <label className="form-label">
            {t('label_seg_type')}
          </label>
          <select value={evaluationConfig.segmentation_type} onChange={handleSegmentTypeChange} className="th-select">
            <option value="square_grid">{t('seg_type_square_grid')}</option>
            <option value="radial_13">{t('seg_type_radial_13')}</option>
            <option value="circle_spot">{t('seg_type_circle_spot')}</option>
            <option value="diametral_line">{t('seg_type_diametral_lines')}</option>
            <option value="pixel">{t('seg_type_pixel')}</option>
          </select>
        </div>

        <div className="flex items-center gap-lg">
          {evaluationConfig.segmentation_type === 'square_grid' ? (
            <>
              <div>
                <label className="form-label">Unit:</label>
                <select value={activePixelsPerMm > 0 ? evaluationConfig.segment_size_unit : 'px'} onChange={handleSquareUnitChange} disabled={activePixelsPerMm <= 0} title={activePixelsPerMm <= 0 ? t('tooltip_px_no_lut') : ''} className="th-select" style={{ width: '80px' }}>
                  <option value="px">{t('unit_px')}</option>
                  <option value="mm">{t('unit_mm')}</option>
                </select>
              </div>

              <div>
                <label className="form-label">{t('label_seg_width')}</label>
                <input type="number" value={formatNum(evaluationConfig.segment_size.width)} onChange={(e) => setEvaluationConfig(prev => ({ ...prev, segment_size: { ...prev.segment_size, width: Math.max(0.1, Number(e.target.value)) } }))} min="0.1" max={evaluationConfig.segment_size_unit === 'mm' ? '200' : '5000'} step={evaluationConfig.segment_size_unit === 'mm' ? '0.1' : '10'} className="th-input" style={{ width: '100px' }} />
              </div>

              <div>
                <label className="form-label">{t('label_seg_height')}</label>
                <input type="number" value={formatNum(evaluationConfig.segment_size.height)} onChange={(e) => setEvaluationConfig(prev => ({ ...prev, segment_size: { ...prev.segment_size, height: Math.max(0.1, Number(e.target.value)) } }))} min="0.1" max={evaluationConfig.segment_size_unit === 'mm' ? '200' : '5000'} step={evaluationConfig.segment_size_unit === 'mm' ? '0.1' : '10'} className="th-input" style={{ width: '100px' }} />
              </div>
            </>
          ) : evaluationConfig.segmentation_type === 'radial_13' ? (
            <div>
                <label className="form-label" title={t('tooltip_radial_shrink')}>
                  {t('label_radial_shrink', { value: Math.round((evaluationConfig.radial_shrink ?? 0) * 100) })}
              </label>
              <input type="number" min="0" max="1" step="0.05" value={evaluationConfig.radial_shrink ?? 0} onChange={(e) => setEvaluationConfig(prev => ({ ...prev, radial_shrink: Math.max(0, Math.min(1, Number(e.target.value))) }))} className="th-input" style={{ width: '100px' }} />
            </div>
          ) : evaluationConfig.segmentation_type === 'diametral_line' ? (
            <>
              <div>
                <label className="form-label">{t('label_line_count')}</label>
                <input type="number" value={evaluationConfig.diametral_line_count ?? 12} onChange={(e) => setEvaluationConfig(prev => ({ ...prev, diametral_line_count: Math.max(1, Number(e.target.value)) }))} min="1" max="72" step="1" className="th-input" style={{ width: '80px' }} />
              </div>
              <div>
                <label className="form-label">{t('label_angle_between_lines')}</label>
                <input type="number" value={evaluationConfig.diametral_angle ?? 15} onChange={(e) => setEvaluationConfig(prev => ({ ...prev, diametral_angle: Math.max(1, Number(e.target.value)) }))} min="1" max="180" step="1" className="th-input" style={{ width: '80px' }} />
              </div>
              <div>
                <label className="form-label">{t('label_segments_per_line')}</label>
                <input type="number" value={evaluationConfig.diametral_segments_per_line ?? 128} onChange={(e) => setEvaluationConfig(prev => ({ ...prev, diametral_segments_per_line: Math.max(1, Number(e.target.value)) }))} min="1" max="512" step="1" className="th-input" style={{ width: '80px' }} />
              </div>
            </>
          ) : evaluationConfig.segmentation_type === 'pixel' ? (
            <>
              <HistogramSettings
                pixelConfig={pixelConfig}
                updatePixelConfig={updatePixelConfig}
                onPixelDirty={() => setPixelEvaluationDirty(true)}
                t={t}
              />
              <label className="checkbox-label">
                <input type="checkbox" checked={pixelConfig.normalizedView} onChange={(e) => { updatePixelConfig({ normalizedView: e.target.checked }); setPixelEvaluationDirty(true); }} />
                {t('checkbox_normalized_view')}
              </label>
            </>
          ) : (
            <>
              <div>
                <label className="form-label">Unit:</label>
                <select value={evaluationConfig.segment_size_unit} onChange={handleCircleUnitChange} disabled={activePixelsPerMm <= 0} title={activePixelsPerMm <= 0 ? t('tooltip_load_lut_for_mm') : ''} className="th-select text-disabled" style={{ width: '80px', color: activePixelsPerMm <= 0 ? undefined : 'white' }}>
                  <option value="px">{t('unit_px')}</option>
                  <option value="mm">{t('unit_mm')}</option>
                </select>
              </div>
              <div>
                <label className="form-label">{t('label_circle_diameter', { unit: evaluationConfig.segment_size_unit })}</label>
                <input type="number" value={formatNum(evaluationConfig.circle_diameter ?? 20)} onChange={(e) => setEvaluationConfig(prev => ({ ...prev, circle_diameter: Math.max(0.1, Number(e.target.value)) }))} min="0.1" max={evaluationConfig.segment_size_unit === 'mm' ? '200' : '5000'} step={evaluationConfig.segment_size_unit === 'mm' ? '0.1' : '10'} className="th-input" style={{ width: '100px' }} />
              </div>
              <div>
                <label className="form-label">{t('label_spacing', { unit: evaluationConfig.segment_size_unit })}</label>
                <input type="number" value={formatNum(evaluationConfig.circle_spacing ?? 50)} onChange={(e) => setEvaluationConfig(prev => ({ ...prev, circle_spacing: Math.max(0.1, Number(e.target.value)) }))} min="0.1" max={evaluationConfig.segment_size_unit === 'mm' ? '500' : '10000'} step={evaluationConfig.segment_size_unit === 'mm' ? '0.5' : '50'} className="th-input" style={{ width: '100px' }} />
              </div>
              <div>
                <label className="form-label">{t('label_border_offset', { unit: evaluationConfig.segment_size_unit })}</label>
                <input type="number" value={formatNum(evaluationConfig.circle_border_offset ?? 20)} onChange={(e) => setEvaluationConfig(prev => ({ ...prev, circle_border_offset: Math.max(0, Number(e.target.value)) }))} min="0" max={evaluationConfig.segment_size_unit === 'mm' ? '100' : '5000'} step={evaluationConfig.segment_size_unit === 'mm' ? '0.1' : '10'} className="th-input" style={{ width: '100px' }} />
              </div>
            </>
          )}

          {evaluationConfig.segmentation_type !== 'pixel' && (
            <>
              <div>
                <label className="form-label" style={{ whiteSpace: 'nowrap' }}>{t('label_min_segment_mode')}</label>
                <select value={evaluationConfig.min_segment_mode} onChange={(e) => setEvaluationConfig(prev => ({ ...prev, min_segment_mode: e.target.value as 'absolute' | 'percent' }))} className="th-select" style={{ width: '150px' }} title={t('tooltip_min_segment_threshold')}>
                  <option value="absolute">{t('min_seg_mode_absolute')}</option>
                  <option value="percent">{t('min_seg_mode_percent')}</option>
                </select>
              </div>
              {evaluationConfig.min_segment_mode === 'absolute' ? (
                <div>
                  <label className="form-label" style={{ whiteSpace: 'nowrap' }}>{t('label_min_segment_area', { unit: activePixelsPerMm > 0 ? 'mm²' : 'px²' })}</label>
                  {/* Stored canonically in px²; shown/edited in mm² when calibrated. */}
                  <input
                    type="number"
                    min="0"
                    step={activePixelsPerMm > 0 ? '0.1' : '100'}
                    value={activePixelsPerMm > 0 ? formatNum(evaluationConfig.min_segment_area / (activePixelsPerMm * activePixelsPerMm)) : evaluationConfig.min_segment_area}
                    onChange={(e) => {
                      const v = Math.max(0, Number(e.target.value) || 0);
                      setEvaluationConfig(prev => ({
                        ...prev,
                        min_segment_area: activePixelsPerMm > 0 ? v * activePixelsPerMm * activePixelsPerMm : v,
                      }));
                    }}
                    className="th-input"
                    style={{ width: '110px' }}
                  />
                </div>
              ) : (
                <div>
                  <label className="form-label" style={{ whiteSpace: 'nowrap' }}>{t('label_min_segment_percent')}</label>
                  <input
                    type="number"
                    min="0"
                    max="100"
                    step="5"
                    value={evaluationConfig.min_segment_percent}
                    onChange={(e) => setEvaluationConfig(prev => ({ ...prev, min_segment_percent: Math.max(0, Math.min(100, Number(e.target.value) || 0)) }))}
                    className="th-input"
                    style={{ width: '80px' }}
                  />
                </div>
              )}
            </>
          )}
          </div>

        {/* Histogram options for the segment-based methods (pixel mode has its own block above) */}
        {evaluationConfig.segmentation_type !== 'pixel' && (
          <div className="flex items-end gap-lg" style={{ marginTop: '10px' }}>
            <span className="form-label" style={{ whiteSpace: 'nowrap', alignSelf: 'flex-end', paddingBottom: '6px' }}>{t('label_histogram')}</span>
            <SegmentHistogramSettings
              pixelConfig={pixelConfig}
              updatePixelConfig={updatePixelConfig}
              showShadeOption={overlayMode === 'classification' && !!activeClassConfig}
              t={t}
            />
          </div>
        )}

        <p className="text-sm mt-sm">
           {configurationSummary()}
           {evaluationConfig.segmentation_type !== 'pixel' && (
             evaluationConfig.min_segment_mode === 'percent'
               ? `, min segment size=${evaluationConfig.min_segment_percent}% of segment size`
               : evaluationConfig.min_segment_area > 0
                 ? activePixelsPerMm > 0
                   ? `, min segment area=${(evaluationConfig.min_segment_area / (activePixelsPerMm * activePixelsPerMm)).toFixed(2)} mm² (${evaluationConfig.min_segment_area} px²)`
                   : `, min segment area=${evaluationConfig.min_segment_area} px²`
                 : ''
           )}
           </p>
        </div>

        {/* Update Evaluation button for pixel mode */}
        {evaluationConfig.segmentation_type === 'pixel' && pixelEvaluationDirty && (
          <div style={{ marginBottom: '15px' }}>
            <button onClick={onUpdatePixelEvaluation} className="ctrl-btn-sm btn-warning">
              <RefreshCw className="ui-icon" />{t('btn_update_evaluation')}
            </button>
          </div>
        )}

         {/* LUT Configuration */}
      <div className="config-box">
        <h4 className="section-heading">{t('heading_color_calibration_lut')}</h4>

        <div className="mb-md">
          <label className="form-label">{t('label_active_lut')}</label>
          <select value={activeLutId || ''} onChange={(e) => onActiveLutChange(e.target.value)} className="th-select">
            <option value="">{t('option_none')}</option>
            {savedLuts.map(l => (
              <option key={l.id} value={l.id}>{l.name}{l.pixels_per_mm ? ` (${l.pixels_per_mm.toFixed(2)} px/mm)` : ''}</option>
            ))}
          </select>
        </div>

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

        {activeLutData && (
          <div className="mb-md">
            <span className="lut-badge mb-sm" style={{ display: 'inline-block' }}>
              {t('badge_active_lut', { name: activeLutName, ppm: activePixelsPerMm.toFixed(2) })}
            </span>
            <div className="flex items-center gap-md">
              <label className="checkbox-label" title={!hasImage ? t('msg_requires_image') : t('tooltip_apply_lut_to_image')}>
                <input
                  type="checkbox"
                  checked={applyLutToImage}
                  disabled={!hasImage}
                  onChange={(e) => {
                    setApplyLutToImage(e.target.checked);
                    // The sampled values ARE corrected in this mode — force the
                    // corrected display so the labels stay truthful.
                    if (e.target.checked) setShowCorrected(true);
                  }}
                />
                {t('checkbox_apply_lut_to_image')}
              </label>

              <label className="checkbox-label">
                <input
                  type="checkbox"
                  checked={applyLutToImage || showCorrected}
                  disabled={applyLutToImage}
                  onChange={(e) => setShowCorrected(e.target.checked)}
                />
                {t('checkbox_show_corrected')}
              </label>

              <button
                onClick={onApplyLutToSegments}
                disabled={applyLutToImage}
                title={applyLutToImage ? t('note_lut_in_image') : undefined}
                className="ctrl-btn-sm"
              >
                {t('btn_reapply_lut')}
              </button>
            </div>
            {applyLutToImage && (
              <p className="text-sm mt-sm" style={{ color: 'var(--color-icon-orange)' }}>
                {t('note_lut_in_image')}
              </p>
            )}
          </div>
         )}

        {activeLutData && lutResolutionMismatch && (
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
            {t('warning_lut_resolution_mismatch')}
          </div>
        )}

        </div>

        {/* Overlay Configuration */}
       <div className="config-box">
         <h4 className="section-heading">{t('heading_color_overlay')}</h4>

         <div className="mb-md">
           <label className="form-label">{t('label_mode')}</label>
           <select value={overlayMode} onChange={(e) => setOverlayMode(e.target.value as any)} className="th-select">
             <option value="avg_rgb">{t('overlay_mode_avg_rgb')}</option>
             <option value="classification">{t('overlay_mode_classification')}</option>
           </select>
         </div>

          <div className="mb-md">
            <label className="form-label" style={{ whiteSpace: 'nowrap' }}>{t('label_opacity', { value: Math.round(overlayOpacity * 100) })}</label>
            <input type="range" min="0" max="1" step="0.05" value={overlayOpacity} onChange={(e) => setOverlayOpacity(Number(e.target.value))} style={{ width: '120px' }} />
          </div>

          <div className="flex items-center gap-md flex-wrap mb-md">
            {evaluationConfig.segmentation_type !== 'pixel' && (
              <>
                <label className="checkbox-label">
                  <input type="checkbox" checked={showLabels} onChange={(e) => setShowLabels(e.target.checked)} />
                  {t('checkbox_show_labels')}
                </label>

                <label className="checkbox-label">
                  <input type="checkbox" checked={showSegmentOutlines} onChange={(e) => setShowSegmentOutlines(e.target.checked)} />
                  {t('checkbox_show_outlines')}
                </label>
              </>
            )}
          </div>

          {evaluationConfig.segmentation_type !== 'pixel' && (
            <div className="mb-md">
              <label className="form-label">{t('heading_surface_layers')}</label>
              <div className="flex items-center gap-md flex-wrap">
                <label className="checkbox-label">
                  <input type="checkbox" checked={showWholeSurface} onChange={(e) => setShowWholeSurface(e.target.checked)} />
                  {t('surface_layer_whole')}
                </label>
                <label className="checkbox-label">
                  <input type="checkbox" checked={showNonCrackSurface} onChange={(e) => setShowNonCrackSurface(e.target.checked)} />
                  {t('surface_layer_non_crack')}
                </label>
                <label className="checkbox-label">
                  <input type="checkbox" checked={showCrackSurface} onChange={(e) => setShowCrackSurface(e.target.checked)} />
                  {t('surface_layer_crack')}
                </label>
              </div>
            </div>
          )}

          {(showLabels || evaluationConfig.segmentation_type === 'pixel') && (
            <div className="mb-md">
              <label className="form-label">{evaluationConfig.segmentation_type === 'pixel' ? t('label_pixel_metric_value') : t('label_label_variable')}</label>
              <select value={overlayLabelVariable} onChange={(e) => { setOverlayLabelVariable(e.target.value); if (evaluationConfig.segmentation_type === 'pixel') setPixelEvaluationDirty(true); }} className="th-select">
                <option value="L*">{t('label_var_l_star')}</option>
                <option value="a*">{t('label_var_a_star')}</option>
                <option value="b*">{t('label_var_b_star')}</option>
                <option value="C">{t('label_var_chroma')}</option>
                <option value="h°">{t('label_var_hue_angle')}</option>
                <option value="R">{t('label_var_red')}</option>
                <option value="G">{t('label_var_green')}</option>
                <option value="B">{t('label_var_blue')}</option>
                {evaluationConfig.segmentation_type !== 'pixel' && (
                  <>
                    <option value="S">{t('label_var_hsl_saturation')}</option>
                    <option value="H">{t('label_var_hsl_hue')}</option>
                  </>
                )}
                {(overlayMode === 'classification' || evaluationConfig.segmentation_type === 'pixel') && activeClassConfig && (
                  <option value="Shade">{t('label_var_shade')}</option>
                )}
              </select>
            </div>
          )}

          {evaluationConfig.segmentation_type === 'pixel' ? (
            <>
              <div className="mb-md">
                <label className="form-label">{t('label_rules_file')}</label>
                <select value={selectedClassConfig} onChange={(e) => { setSelectedClassConfig(e.target.value); setPixelEvaluationDirty(true); }} className="th-select">
                  {classConfigs.map(cfg => (
                    <option key={cfg} value={cfg}>{cfg}</option>
                  ))}
                </select>
              </div>

              <button onClick={onShowClassEditor} className="ctrl-btn-sm btn-warning">
                <Pencil className="ui-icon" />{t('btn_edit_rules')}
              </button>

              {activeClassConfig && (
                <div className="text-xs mt-sm">
                  {t('msg_rules_loaded', { count: activeClassConfig.rules.length, name: activeClassConfig.name })}
                </div>
              )}
            </>
          ) : overlayMode === 'classification' ? (
            <>
              <div className="mb-md">
                <label className="form-label">{t('label_rules_file')}</label>
                <select value={selectedClassConfig} onChange={(e) => setSelectedClassConfig(e.target.value)} className="th-select">
                  {classConfigs.map(cfg => (
                    <option key={cfg} value={cfg}>{cfg}</option>
                  ))}
                </select>
              </div>

              <button onClick={onShowClassEditor} className="ctrl-btn-sm btn-warning">
                  <Pencil className="ui-icon" />{t('btn_edit_rules')}
                </button>
               </>
            ) : null}

          {overlayMode === 'classification' && activeClassConfig && evaluationConfig.segmentation_type !== 'pixel' && (
            <div className="text-xs mt-sm">
              {t('msg_rules_loaded', { count: activeClassConfig.rules.length, name: activeClassConfig.name })}
            </div>
          )}
        </div>

      {/* Center of Mass Configuration */}
      <div className="config-box">
        <h4 className="section-heading">{t('heading_distribution_analysis')}</h4>

        <div className="flex gap-md flex-end">
          <label className="checkbox-label">
            <input type="checkbox" checked={showComOverlay} onChange={(e) => setShowComOverlay(e.target.checked)} />
            {t('checkbox_show_com_overlay')}
          </label>

          {showComOverlay && (
            <div>
              <label className="form-label">{t('label_metric')}</label>
              <select value={comMetric} onChange={(e) => setComMetric(e.target.value)} className="th-select">
                <option value="L*">{t('com_metric_l_star')}</option>
                <option value="a*">{t('com_metric_a_star')}</option>
                <option value="b*">{t('com_metric_b_star')}</option>
                <option value="C">{t('com_metric_chroma')}</option>
                <option value="h°">{t('com_metric_hue_angle')}</option>
                <option value="L">{t('com_metric_hsl_lightness')}</option>
              </select>
            </div>
          )}
        </div>
      </div>

    </div>
  );
};
