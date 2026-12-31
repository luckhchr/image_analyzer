import { rgbToHsl, rgbToLab, rgbToCielch } from '../../../utils/color';

interface ColorTooltipProps {
  mousePosition: { x: number; y: number };
  pixelColor: { r: number; g: number; b: number };
  showColorPicker: boolean;
  onClose: () => void;
}

export function ColorTooltip({ mousePosition, pixelColor, onClose }: ColorTooltipProps) {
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
        <span className="color-label">RGB:</span>
        <span className="color-text">
          R:{pixelColor.r} G:{pixelColor.g} B:{pixelColor.b}
        </span>
      </div>

      <div className="color-value">
        <span className="color-label">HSL:</span>
        <span className="color-text">
          H:{h}° S:{s}% L:{l}%
        </span>
      </div>

      <div className="color-value">
        <span className="color-label">LAB:</span>
        <span className="color-text">
          L:{lab.l.toFixed(1)} A:{lab.a.toFixed(1)} B:{lab.b.toFixed(1)}
        </span>
      </div>

      <div className="color-value">
        <span className="color-label">LCH:</span>
        <span className="color-text">
          L:{cielch.l.toFixed(1)} C:{cielch.c.toFixed(1)} h:{cielch.h.toFixed(1)}°
        </span>
      </div>

      <div className="pixel-position">
        X: {mousePosition.x}, Y: {mousePosition.y}
      </div>
    </div>
  );
}
