import { useTranslation } from 'react-i18next';

interface SAMPromptControlsProps {
  samMode: 'grounded' | 'refine' | 'manual';
  setSAMMode: (mode: 'grounded' | 'refine' | 'manual') => void;
  textPrompt: string;
  setTextPrompt: (v: string) => void;
  confidenceThreshold: number;
  setConfidenceThreshold: (v: number) => void;
  maskThreshold: number;
  setMaskThreshold: (v: number) => void;
  hasImage: boolean;
}

export function SAMPromptControls({
  samMode,
  setSAMMode,
  textPrompt,
  setTextPrompt,
  confidenceThreshold,
  setConfidenceThreshold,
  maskThreshold,
  setMaskThreshold,
  hasImage,
}: SAMPromptControlsProps) {
  const { t } = useTranslation('detection');

  return (
    <div className="sam-controls">
      {/* Mode selector */}
      <label>{t('label_sam_mode')}</label>
      <div className="method-selector">
        {[
          ['grounded', t('sam_mode_grounded')],
          ['refine', t('sam_mode_refine')],
          ['manual', t('sam_mode_manual')],
        ].map(([val, label]) => (
          <label key={val} className={`method-radio ${samMode === val ? 'active' : ''}`}>
            <input
              type="radio"
              name="samMode"
              value={val}
              checked={samMode === val}
              onChange={() => setSAMMode(val as 'grounded' | 'refine' | 'manual')}
              disabled={!hasImage}
            />
            <span>{label}</span>
          </label>
        ))}
      </div>

      {/* Grounded mode: text prompt */}
      {samMode === 'grounded' && (
        <>
          <label>{t('label_text_prompt')}</label>
          <input
            type="text"
            placeholder={t('placeholder_text_prompt')}
            value={textPrompt}
            onChange={(e) => setTextPrompt(e.target.value)}
            disabled={!hasImage}
          />
        </>
      )}

      {/* Refine mode: info */}
      {samMode === 'refine' && (
        <div className="sam-info-box">
          {t('refine_mode_info')}
        </div>
      )}

      {/* Manual mode: info */}
      {samMode === 'manual' && (
        <div className="sam-info-box">
          {t('manual_mode_info')}
        </div>
      )}

      {/* Shared threshold controls */}
      <label>{t('label_confidence_threshold')}</label>
      <input
        type="range"
        min="0.05"
        max="0.95"
        step="0.05"
        value={confidenceThreshold}
        onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
        disabled={!hasImage}
      />
      <span className="sam-slider-value">{confidenceThreshold.toFixed(2)}</span>

      <label>{t('label_mask_threshold')}</label>
      <input
        type="range"
        min="-0.5"
        max="0.5"
        step="0.05"
        value={maskThreshold}
        onChange={(e) => setMaskThreshold(Number(e.target.value))}
        disabled={!hasImage}
      />
      <span className="sam-slider-value">{maskThreshold.toFixed(2)}</span>

      {/* Inline styles for SAM controls */}
      <style>{`
        .sam-controls { margin-top: 8px; }
        .sam-controls label { font-weight: 500; display: block; margin-bottom: 4px; margin-top: 8px; color: var(--color-text-label); }
        .sam-controls input[type="text"] {
          width: 100%; padding: 6px 8px; border: 1px solid var(--color-border-panel); border-radius: 4px;
          font-size: 13px; box-sizing: border-box;
          background-color: var(--color-bg-input); color: var(--color-text-primary);
        }
        .sam-info-box {
          font-size: 12px; color: var(--color-text-label); padding: 8px; margin-top: 4px;
          background: var(--color-bg-input); border-radius: 4px; line-height: 1.5;
        }
        .sam-slider-value {
          display: inline-block; font-size: 12px; color: var(--color-text-label); margin-left: 8px;
        }
      `}</style>
    </div>
  );
}
