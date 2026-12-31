import type { SegmentStats } from '../types/analysis';
import { labToRgb } from '../utils/color';

interface ClassificationColor {
  color: string;
  opacity: number;
}

export interface SegmentFillOptions {
  overlayMode: 'avg_rgb' | 'classification';
  overlayOpacity: number;
  showCorrected: boolean;
  hasLutData: boolean;
  getClassificationColor: (segment: SegmentStats, correctedLab?: { l: number; a: number; b: number }) => ClassificationColor | null;
}

export function computeSegmentFillColor(
  segment: SegmentStats,
  options: SegmentFillOptions,
  format: 'rgba' | 'hex-alpha' = 'rgba'
): string {
  const useCorrected = options.showCorrected && options.hasLutData && !!segment.corrected_lab;
  const correctedLab = useCorrected ? segment.corrected_lab : undefined;

  if (options.overlayMode === 'classification') {
    const cls = options.getClassificationColor(segment, correctedLab);
    if (cls) {
      const hex = cls.color;
      const r = parseInt(hex.slice(1, 3), 16);
      const g = parseInt(hex.slice(3, 5), 16);
      const b = parseInt(hex.slice(5, 7), 16);
      if (format === 'hex-alpha') {
        const alpha = Math.round(options.overlayOpacity * 255).toString(16).padStart(2, '0');
        return `${hex}${alpha}`;
      }
      return `rgba(${r}, ${g}, ${b}, ${options.overlayOpacity})`;
    }
    return `rgba(${segment.avg_rgb.r}, ${segment.avg_rgb.g}, ${segment.avg_rgb.b}, ${options.overlayOpacity})`;
  }

  if (useCorrected && correctedLab) {
    const [r, g, b] = labToRgb(correctedLab.l, correctedLab.a, correctedLab.b);
    return `rgba(${r},${g},${b},${options.overlayOpacity})`;
  }

  return `rgba(${segment.avg_rgb.r}, ${segment.avg_rgb.g}, ${segment.avg_rgb.b}, ${options.overlayOpacity})`;
}
