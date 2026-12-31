import { useTranslation } from 'react-i18next';
import { rgbToHsl, rgbToLab, rgbToCielch } from '../../../utils/color';

interface ColorInfoTooltipProps {
  pixelColor: { r: number; g: number; b: number };
  mousePosition: { x: number; y: number };
  onClose: () => void;
}

export function ColorInfoTooltip({ pixelColor, mousePosition, onClose }: ColorInfoTooltipProps) {
  const { t } = useTranslation('workspace');

  const [h, s, l] = rgbToHsl(pixelColor.r, pixelColor.g, pixelColor.b);
  const lab = rgbToLab(pixelColor.r, pixelColor.g, pixelColor.b);
  const cielch = rgbToCielch(pixelColor.r, pixelColor.g, pixelColor.b);

  return (
    <div className="color-info-tooltip">
      <button
        onClick={(e) => {
          e.stopPropagation();
          onClose();
        }}
        style={{
          position: 'absolute',
          top: '5px',
          right: '5px',
          background: 'none',
          border: 'none',
          color: '#888',
          cursor: 'pointer',
          fontSize: '16px',
          padding: '2px 6px'
        }}
      >
        ×
      </button>

      <div className="color-preview" style={{
        backgroundColor: `rgb(${pixelColor.r}, ${pixelColor.g}, ${pixelColor.b})`
      }} />

      <div className="color-value">
        <span className="color-label">{t('color_label_rgb')}</span>
        <span className="color-text">
          R:{pixelColor.r} G:{pixelColor.g} B:{pixelColor.b}
        </span>
      </div>

      <div className="color-value">
        <span className="color-label">{t('color_label_hsl')}</span>
        <span className="color-text">
          H:{h}° S:{s}% L:{l}%
        </span>
      </div>

      <div className="color-value">
        <span className="color-label">{t('color_label_lab')}</span>
        <span className="color-text">
          L:{lab.l.toFixed(1)} A:{lab.a.toFixed(1)} B:{lab.b.toFixed(1)}
        </span>
      </div>

      <div className="color-value">
        <span className="color-label">{t('color_label_lch')}</span>
        <span className="color-text">
          L:{cielch.l.toFixed(1)} C:{cielch.c.toFixed(1)} h:{cielch.h.toFixed(1)}°
        </span>
      </div>

      <div className="pixel-position">
        {t('color_position', { x: mousePosition.x, y: mousePosition.y })}
      </div>
    </div>
  );
}
