import React, { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ChevronDown, ChevronRight, SlidersHorizontal } from 'lucide-react';
import { SAMPromptControls } from './SAMPromptControls';
import { markTruncatedInputs } from '../../utils/markTruncated';
import type { CrackDetectionSettings } from '../../types/analysis';

const CollapsibleSection: React.FC<{
  title: string;
  defaultOpen?: boolean;
  children: React.ReactNode;
}> = ({ title, defaultOpen = false, children }) => {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="collapsible-section">
      <button
        type="button"
        className="collapsible-header"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
      >
        <h3>{title}</h3>
        {open ? <ChevronDown className="ui-icon ui-icon--bare" /> : <ChevronRight className="ui-icon ui-icon--bare" />}
      </button>
      {open && <div className="collapsible-body">{children}</div>}
    </div>
  );
};

interface ThresholdControlsProps {
  colorSpace: string;
  onColorSpaceChange: (e: React.ChangeEvent<HTMLSelectElement>) => void;
  lowerH: number;
  setLowerH: (v: number) => void;
  lowerS: number;
  setLowerS: (v: number) => void;
  lowerV: number;
  setLowerV: (v: number) => void;
  upperH: number;
  setUpperH: (v: number) => void;
  upperS: number;
  setUpperS: (v: number) => void;
  upperV: number;
  setUpperV: (v: number) => void;
  minArea: number;
  setMinArea: (v: number) => void;
  maxArea: number;
  setMaxArea: (v: number) => void;
  shrinkFactor: number;
  setShrinkFactor: (v: number) => void;
  inverseShrink: boolean;
  setInverseShrink: (v: boolean) => void;
  shrinkMode: 'percent' | 'distance';
  setShrinkMode: (v: 'percent' | 'distance') => void;
  shrinkDistance: number;
  setShrinkDistance: (v: number) => void;
  shrinkUnit: 'px' | 'mm';
  setShrinkUnit: (v: 'px' | 'mm') => void;
  excludeSides: boolean;
  setExcludeSides: (v: boolean) => void;
  objectHeightMm: number;
  setObjectHeightMm: (v: number) => void;
  cameraHeightMm: number;
  setCameraHeightMm: (v: number) => void;
  cameraOffsetXmm: number;
  setCameraOffsetXmm: (v: number) => void;
  cameraOffsetYmm: number;
  setCameraOffsetYmm: (v: number) => void;
  onDetect: () => void;
  isAnalyzing: boolean;
  hasImage: boolean;
  pixelsPerMm: number;

  // Detection method selection
  detectionMethod?: 'threshold' | 'canny' | 'watershed' | 'sam' | 'objects';
  setDetectionMethod?: (method: 'threshold' | 'canny' | 'watershed' | 'sam' | 'objects') => void;

  // SAM settings
  samMode?: 'grounded' | 'refine' | 'manual';
  setSAMMode?: (mode: 'grounded' | 'refine' | 'manual') => void;
  textPrompt?: string;
  setTextPrompt?: (v: string) => void;
  samConfidenceThreshold?: number;
  setSAMConfidenceThreshold?: (v: number) => void;
  samMaskThreshold?: number;
  setSAMMaskThreshold?: (v: number) => void;

  // Canny settings
  cannyBlurKernelSize?: number;
  setCannyBlurKernelSize?: (v: number) => void;
  cannyThreshold1?: number;
  setCannyThreshold1?: (v: number) => void;
  cannyThreshold2?: number;
  setCannyThreshold2?: (v: number) => void;
  cannyApertureSize?: number;
  setCannyApertureSize?: (v: number) => void;
  cannyMorphKernelSize?: number;
  setCannyMorphKernelSize?: (v: number) => void;

  // Post-processing settings
  ppShapeFilterEnabled?: boolean;
  setPpShapeFilterEnabled?: (v: boolean) => void;
  ppMinCircularity?: number;
  setPpMinCircularity?: (v: number) => void;
  ppMinSolidity?: number;
  setPpMinSolidity?: (v: number) => void;
  ppMinExtent?: number;
  setPpMinExtent?: (v: number) => void;
  ppHullCleanupEnabled?: boolean;
  setPpHullCleanupEnabled?: (v: boolean) => void;
  ppHullTolerancePx?: number;
  setPpHullTolerancePx?: (v: number) => void;

  // Crack region detection (post-processing, before evaluation)
  crackDetection?: CrackDetectionSettings;
  setCrackDetection?: (updates: Partial<CrackDetectionSettings>) => void;

  // Compliance mode
  complianceMode?: boolean;
  setComplianceMode?: (v: boolean) => void;
}

export const ThresholdControls: React.FC<ThresholdControlsProps> = ({
  colorSpace,
  onColorSpaceChange,
  lowerH, setLowerH,
  lowerS, setLowerS,
  lowerV, setLowerV,
  upperH, setUpperH,
  upperS, setUpperS,
  upperV, setUpperV,
  minArea, setMinArea,
  maxArea, setMaxArea,
  shrinkFactor, setShrinkFactor,
  inverseShrink, setInverseShrink,
  shrinkMode, setShrinkMode,
  shrinkDistance, setShrinkDistance,
  shrinkUnit, setShrinkUnit,
  excludeSides, setExcludeSides,
  objectHeightMm, setObjectHeightMm,
  cameraHeightMm, setCameraHeightMm,
  cameraOffsetXmm, setCameraOffsetXmm,
  cameraOffsetYmm, setCameraOffsetYmm,
  onDetect,
  isAnalyzing,
  hasImage,
  pixelsPerMm,

  detectionMethod = 'threshold',
  setDetectionMethod,
  cannyBlurKernelSize = 5,
  setCannyBlurKernelSize = () => {},
  cannyThreshold1 = 50,
  setCannyThreshold1 = () => {},
  cannyThreshold2 = 150,
  setCannyThreshold2 = () => {},
  cannyApertureSize = 3,
  setCannyApertureSize = () => {},
  cannyMorphKernelSize = 3,
  setCannyMorphKernelSize = () => {},

  ppShapeFilterEnabled = false,
  setPpShapeFilterEnabled = () => {},
  ppMinCircularity = 0.3,
  setPpMinCircularity = () => {},
  ppMinSolidity = 0.5,
  setPpMinSolidity = () => {},
  ppMinExtent = 0.3,
  setPpMinExtent = () => {},
  ppHullCleanupEnabled = false,
  setPpHullCleanupEnabled = () => {},
  ppHullTolerancePx = 5,
  setPpHullTolerancePx = () => {},
  crackDetection = { enabled: false, delta: 8, minAreaPx: 500 },
  setCrackDetection = () => {},

  complianceMode = false,
  setComplianceMode = () => {},

  // SAM settings
  samMode = 'grounded',
  setSAMMode = () => {},
  textPrompt = '',
  setTextPrompt = () => {},
  samConfidenceThreshold = 0.25,
  setSAMConfidenceThreshold = () => {},
  samMaskThreshold = 0.0,
  setSAMMaskThreshold = () => {},
}) => {
  const { t } = useTranslation('detection');
  const [showCannyDebug, setShowCannyDebug] = useState(false);
  const sectionRef = useRef<HTMLElement>(null);

  useEffect(() => {
    markTruncatedInputs(sectionRef.current);
  });

  const needsThreshold = detectionMethod === 'threshold' || detectionMethod === 'watershed';

  return (
    <section className="panel-section" ref={sectionRef}>
      <CollapsibleSection title={t('heading_detection_controls')} defaultOpen>
      <div className="threshold-controls">
        {/* Detection method selector */}
        {setDetectionMethod && (
          <>
            <label>{t('label_detection_method')}</label>
            <select
              className="th-select"
              value={detectionMethod}
              onChange={(e) => setDetectionMethod(e.target.value as 'threshold' | 'canny' | 'watershed' | 'sam' | 'objects')}
              disabled={!hasImage}
            >
              <option value="threshold">{t('method_threshold')}</option>
              <option value="canny">{t('method_canny')}</option>
              <option value="watershed">{t('method_watershed')}</option>
              <option value="sam">{t('method_sam')}</option>
              <option value="objects">{t('method_objects')}</option>
            </select>
          </>
        )}

        {/* Color space + threshold controls (only for threshold/watershed) */}
        {needsThreshold && (
          <>
            <label>{t('label_color_space')}</label>
            <select
              value={colorSpace}
              onChange={onColorSpaceChange}
              disabled={!hasImage}
            >
              <option value="hsl">{t('color_space_hsl')}</option>
              <option value="rgb">{t('color_space_rgb')}</option>
              <option value="lab">{t('color_space_lab')}</option>
              <option value="lch">{t('color_space_lch')}</option>
            </select>

            {colorSpace === 'hsl' && (
              <>
                <div className="threshold-group">
                  <label>{t('label_lower_threshold')}</label>
                  <div className="threshold-trio">
                    <input type="number" placeholder="H" min="0" max="360" value={lowerH} onChange={(e) => setLowerH(Number(e.target.value))} disabled={!hasImage} />
                    <input type="number" placeholder="S" min="0" max="100" value={lowerS} onChange={(e) => setLowerS(Number(e.target.value))} disabled={!hasImage} />
                    <input type="number" placeholder="L" min="0" max="100" value={lowerV} onChange={(e) => setLowerV(Number(e.target.value))} disabled={!hasImage} />
                  </div>
                </div>
                <div className="threshold-group">
                  <label>{t('label_upper_threshold')}</label>
                  <div className="threshold-trio">
                    <input type="number" placeholder="H" min="0" max="360" value={upperH} onChange={(e) => setUpperH(Number(e.target.value))} disabled={!hasImage} />
                    <input type="number" placeholder="S" min="0" max="100" value={upperS} onChange={(e) => setUpperS(Number(e.target.value))} disabled={!hasImage} />
                    <input type="number" placeholder="L" min="0" max="100" value={upperV} onChange={(e) => setUpperV(Number(e.target.value))} disabled={!hasImage} />
                  </div>
                </div>
              </>
            )}

            {colorSpace === 'lab' && (
              <>
                <div className="threshold-group">
                  <label>{t('label_lower_threshold')}</label>
                  <div className="threshold-trio">
                    <input type="number" placeholder="L*" min="0" max="100" value={lowerH} onChange={(e) => setLowerH(Number(e.target.value))} disabled={!hasImage} />
                    <input type="number" placeholder="a*" min="-128" max="127" value={lowerS} onChange={(e) => setLowerS(Number(e.target.value))} disabled={!hasImage} />
                    <input type="number" placeholder="b*" min="-128" max="127" value={lowerV} onChange={(e) => setLowerV(Number(e.target.value))} disabled={!hasImage} />
                  </div>
                </div>
                <div className="threshold-group">
                  <label>{t('label_upper_threshold')}</label>
                  <div className="threshold-trio">
                    <input type="number" placeholder="L*" min="0" max="100" value={upperH} onChange={(e) => setUpperH(Number(e.target.value))} disabled={!hasImage} />
                    <input type="number" placeholder="a*" min="-128" max="127" value={upperS} onChange={(e) => setUpperS(Number(e.target.value))} disabled={!hasImage} />
                    <input type="number" placeholder="b*" min="-128" max="127" value={upperV} onChange={(e) => setUpperV(Number(e.target.value))} disabled={!hasImage} />
                  </div>
                </div>
              </>
            )}

            {colorSpace === 'lch' && (
              <>
                <div className="threshold-group">
                  <label>{t('label_lower_threshold')}</label>
                  <div className="threshold-trio">
                    <input type="number" placeholder="L*" min="0" max="100" value={lowerH} onChange={(e) => setLowerH(Number(e.target.value))} disabled={!hasImage} />
                    <input type="number" placeholder="C*" min="0" max="150" value={lowerS} onChange={(e) => setLowerS(Number(e.target.value))} disabled={!hasImage} />
                    <input type="number" placeholder="h°" min="0" max="360" value={lowerV} onChange={(e) => setLowerV(Number(e.target.value))} disabled={!hasImage} />
                  </div>
                </div>
                <div className="threshold-group">
                  <label>{t('label_upper_threshold')}</label>
                  <div className="threshold-trio">
                    <input type="number" placeholder="L*" min="0" max="100" value={upperH} onChange={(e) => setUpperH(Number(e.target.value))} disabled={!hasImage} />
                    <input type="number" placeholder="C*" min="0" max="150" value={upperS} onChange={(e) => setUpperS(Number(e.target.value))} disabled={!hasImage} />
                    <input type="number" placeholder="h°" min="0" max="360" value={upperV} onChange={(e) => setUpperV(Number(e.target.value))} disabled={!hasImage} />
                  </div>
                </div>
              </>
            )}
          </>
        )}

        {/* Canny-specific parameters (debug inputs, hidden by default) */}
        {detectionMethod === 'canny' && setCannyThreshold1 && (
          <>
            <button
              type="button"
              className="toggle-debug-btn"
              onClick={() => setShowCannyDebug(!showCannyDebug)}
            >
              <SlidersHorizontal className="ui-icon" />{showCannyDebug ? t('btn_collapse_params') : t('btn_expand_params')}
            </button>

            {showCannyDebug && (
              <div className="canny-params">
                <div className="threshold-group">
                  <label>{t('label_blur_kernel')}</label>
                  <input type="number" min="3" max="21" step="2" value={cannyBlurKernelSize} onChange={(e) => setCannyBlurKernelSize(Number(e.target.value))} disabled={!hasImage} />
                </div>
                <div className="threshold-group">
                  <label>{t('label_canny_t1')}</label>
                  <input type="number" min="0" max="255" value={cannyThreshold1} onChange={(e) => setCannyThreshold1(Number(e.target.value))} disabled={!hasImage} />
                </div>
                <div className="threshold-group">
                  <label>{t('label_canny_t2')}</label>
                  <input type="number" min="0" max="255" value={cannyThreshold2} onChange={(e) => setCannyThreshold2(Number(e.target.value))} disabled={!hasImage} />
                </div>
                <div className="threshold-group">
                  <label>{t('label_aperture_size')}</label>
                  <select value={cannyApertureSize} onChange={(e) => setCannyApertureSize(Number(e.target.value))} disabled={!hasImage}>
                    <option value={3}>3</option>
                    <option value={5}>5</option>
                  </select>
                </div>
                <div className="threshold-group">
                  <label>{t('label_morph_kernel')}</label>
                  <input type="number" min="1" max="15" step="2" value={cannyMorphKernelSize} onChange={(e) => setCannyMorphKernelSize(Number(e.target.value))} disabled={!hasImage} />
                </div>
              </div>
            )}
          </>
        )}

        <div className="threshold-group">
          <label>{t('label_min_area_px')}</label>
          <input type="number" value={minArea} onChange={(e) => setMinArea(Number(e.target.value))} disabled={!hasImage} />
        </div>
        <div className="threshold-group">
          <label>{t('label_max_area_px')}</label>
          <input type="number" value={maxArea} onChange={(e) => setMaxArea(Number(e.target.value))} disabled={!hasImage} />
        </div>

        {/* Compliance mode toggle */}
        {setComplianceMode && (
          <label className="checkbox-label mt-xs cursor-pointer">
            <input type="checkbox" checked={complianceMode} onChange={(e) => setComplianceMode(e.target.checked)} disabled={!hasImage} className="cb-margin" />
            {t('checkbox_compliance_mode')}
          </label>
        )}

        {/* SAM prompt controls */}
        {(detectionMethod === 'sam' || detectionMethod === 'objects') && (
          <SAMPromptControls
            samMode={samMode}
            setSAMMode={setSAMMode}
            textPrompt={textPrompt}
            setTextPrompt={setTextPrompt}
            confidenceThreshold={samConfidenceThreshold}
            setConfidenceThreshold={setSAMConfidenceThreshold}
            maskThreshold={samMaskThreshold}
            setMaskThreshold={setSAMMaskThreshold}
            hasImage={hasImage}
          />
        )}

        <button
          onClick={onDetect}
          disabled={!hasImage || isAnalyzing}
          className="detect-button"
        >
          {isAnalyzing ? t('btn_analyzing') : t('btn_run_detection')}
        </button>
      </div>
       </CollapsibleSection>

      {/* ROI Shrink section */}
      <CollapsibleSection title={t('heading_roi_shrink')}>
        <p className="text-xs mb-sm">{t('desc_roi_shrink')}</p>
        <div className="threshold-group">
          <label title={t('tooltip_roi_shrink')}>
            {shrinkMode === 'distance'
              ? t('label_roi_shrink_distance', { value: shrinkDistance, unit: pixelsPerMm > 0 ? shrinkUnit : 'px' })
              : t('label_roi_shrink', { value: Math.round(shrinkFactor * 100) })}
          </label>
          <select value={shrinkMode} onChange={(e) => setShrinkMode(e.target.value as 'percent' | 'distance')} disabled={!hasImage}>
            <option value="percent">{t('shrink_mode_percent')}</option>
            <option value="distance">{t('shrink_mode_distance')}</option>
          </select>
          {shrinkMode === 'distance' ? (
            <div className="shrink-distance-row">
              <input type="number" min="0" step="1" value={shrinkDistance} onChange={(e) => setShrinkDistance(Math.max(0, Number(e.target.value)))} disabled={!hasImage} />
              <select value={pixelsPerMm > 0 ? shrinkUnit : 'px'} onChange={(e) => setShrinkUnit(e.target.value as 'px' | 'mm')} disabled={!hasImage || pixelsPerMm <= 0} title={pixelsPerMm <= 0 ? t('tooltip_shrink_unit_no_ppm') : undefined}>
                <option value="px">{t('shrink_unit_px')}</option>
                {pixelsPerMm > 0 && <option value="mm">{t('shrink_unit_mm')}</option>}
              </select>
            </div>
          ) : (
            <input type="number" min="0" max="1" step="0.05" value={shrinkFactor} onChange={(e) => setShrinkFactor(Math.max(0, Math.min(1, Number(e.target.value))))} disabled={!hasImage} />
          )}
          <label className="checkbox-label mt-xs cursor-pointer" title={t('tooltip_inverse_shrink')}>
            <input type="checkbox" checked={inverseShrink} onChange={(e) => setInverseShrink(e.target.checked)} disabled={!hasImage} className="cb-margin" />
            {t('checkbox_inverse_shrink')}
          </label>
        </div>
      </CollapsibleSection>

      {/* Post-processing section */}
      {setDetectionMethod && (
        <CollapsibleSection title={t('heading_post_processing')}>
          <p className="text-xs mb-sm">{t('desc_post_processing')}</p>

          {setPpShapeFilterEnabled && (
            <div className="pp-section">
              <label className="checkbox-label cursor-pointer">
                <input type="checkbox" checked={ppShapeFilterEnabled} onChange={(e) => setPpShapeFilterEnabled(e.target.checked)} disabled={!hasImage} className="cb-margin" />
                {t('checkbox_shape_filter')}
              </label>
              {ppShapeFilterEnabled && (
                <div className="threshold-group">
                  <label>{t('label_min_circularity')}</label>
                  <input type="number" min="0" max="1" step="0.05" value={ppMinCircularity} onChange={(e) => setPpMinCircularity(Math.max(0, Math.min(1, Number(e.target.value))))} disabled={!hasImage} />
                </div>
              )}
              {ppShapeFilterEnabled && (
                <div className="threshold-group">
                  <label>{t('label_min_solidity')}</label>
                  <input type="number" min="0" max="1" step="0.05" value={ppMinSolidity} onChange={(e) => setPpMinSolidity(Math.max(0, Math.min(1, Number(e.target.value))))} disabled={!hasImage} />
                </div>
              )}
              {ppShapeFilterEnabled && (
                <div className="threshold-group">
                  <label>{t('label_min_extent')}</label>
                  <input type="number" min="0" max="1" step="0.05" value={ppMinExtent} onChange={(e) => setPpMinExtent(Math.max(0, Math.min(1, Number(e.target.value))))} disabled={!hasImage} />
                </div>
              )}
            </div>
          )}

          {setPpHullCleanupEnabled && (
            <div className="pp-section">
              <label className="checkbox-label cursor-pointer">
                <input type="checkbox" checked={ppHullCleanupEnabled} onChange={(e) => setPpHullCleanupEnabled(e.target.checked)} disabled={!hasImage} className="cb-margin" />
                {t('checkbox_hull_cleanup')}
              </label>
              {ppHullCleanupEnabled && (
                <div className="threshold-group">
                  <label>{t('label_hull_tolerance_px')}</label>
                  <input type="number" min="1" max="20" value={ppHullTolerancePx} onChange={(e) => setPpHullTolerancePx(Math.max(1, Math.min(20, Number(e.target.value))))} disabled={!hasImage} />
                </div>
              )}
            </div>
          )}

          {setCrackDetection && (
            <div className="pp-section">
              <label className="checkbox-label cursor-pointer">
                <input type="checkbox" checked={crackDetection.enabled} onChange={(e) => setCrackDetection({ enabled: e.target.checked })} disabled={!hasImage} className="cb-margin" />
                {t('checkbox_crack_detection')}
              </label>
              <p className="text-xs mb-sm">{t('desc_crack_detection')}</p>
              {crackDetection.enabled && (
                <div className="threshold-group">
                  <label>{t('label_crack_delta')}</label>
                  <input type="number" min="0" max="60" step="1" value={crackDetection.delta} onChange={(e) => setCrackDetection({ delta: Math.max(0, Number(e.target.value) || 0) })} disabled={!hasImage} />
                </div>
              )}
              {crackDetection.enabled && (
                <div className="threshold-group">
                  <label>{t('label_crack_min_area')}</label>
                  <input type="number" min="0" max="100000" step="50" value={crackDetection.minAreaPx} onChange={(e) => setCrackDetection({ minAreaPx: Math.max(0, Number(e.target.value) || 0) })} disabled={!hasImage} />
                </div>
              )}
            </div>
          )}
        </CollapsibleSection>
      )}

      <CollapsibleSection title={t('heading_exclude_sides')}>
        <p className="text-xs mb-sm">
          {t('desc_exclude_sides')}
        </p>
        {!pixelsPerMm ? (
          <p className="text-error">
            {t('msg_requires_lut')}
          </p>
        ) : null}
        <label className="checkbox-label mb-sm cursor-pointer">
          <input
            type="checkbox"
            checked={excludeSides}
            onChange={(e) => setExcludeSides(e.target.checked)}
            disabled={!hasImage || !pixelsPerMm}
            className="cb-margin"
          />
          {t('checkbox_exclude_sides')}
        </label>
        <div className="threshold-group">
          <label>{t('label_object_height_mm')}</label>
          <input type="number" min="0" step="0.1" value={objectHeightMm} onChange={(e) => setObjectHeightMm(Number(e.target.value))} disabled={!excludeSides || !pixelsPerMm} />
        </div>
        <div className="threshold-group">
          <label>{t('label_camera_height_mm')}</label>
          <input type="number" min="0" step="1" value={cameraHeightMm} onChange={(e) => setCameraHeightMm(Number(e.target.value))} disabled={!excludeSides || !pixelsPerMm} />
        </div>
        <div className="threshold-group">
          <label>{t('label_camera_offset_x_mm')}</label>
          <input type="number" step="0.1" value={cameraOffsetXmm} onChange={(e) => setCameraOffsetXmm(Number(e.target.value))} disabled={!excludeSides || !pixelsPerMm} />
        </div>
        <div className="threshold-group">
          <label>{t('label_camera_offset_y_mm')}</label>
          <input type="number" min="0" step="0.1" value={cameraOffsetYmm} onChange={(e) => setCameraOffsetYmm(Number(e.target.value))} disabled={!excludeSides || !pixelsPerMm} />
        </div>
      </CollapsibleSection>
    </section>
  );
};
