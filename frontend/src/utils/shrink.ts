/**
 * Resolve the ROI shrink setting into the pixel-only payload the backend
 * detectors expect. Percentage mode insets by a fraction toward the centroid;
 * distance mode insets by a fixed distance, expressed in mm when a
 * pixels-per-mm value is available and in pixels otherwise.
 */

export type ShrinkMode = 'percent' | 'distance';
export type ShrinkUnit = 'px' | 'mm';

export interface ShrinkSource {
  shrinkMode: ShrinkMode;
  shrinkFactor: number;
  inverseShrink: boolean;
  shrinkDistance: number;
  shrinkUnit: ShrinkUnit;
}

export interface ResolvedShrink {
  shrink_mode: ShrinkMode;
  shrink_factor: number;
  inverse_shrink: boolean;
  shrink_distance_px: number;
}

/** Convert the stored shrink into a backend request block (px-only distance). */
export function resolveShrink(s: ShrinkSource, pixelsPerMm: number): ResolvedShrink {
  const inverse = s.inverseShrink;
  if (s.shrinkMode === 'distance') {
    const value = Math.max(0, s.shrinkDistance);
    // mm only means something with a known resolution; otherwise treat as px.
    const px = s.shrinkUnit === 'mm' && pixelsPerMm > 0 ? value * pixelsPerMm : value;
    return {
      shrink_mode: 'distance',
      shrink_factor: 0,
      inverse_shrink: inverse,
      shrink_distance_px: Math.round(px * 100) / 100,
    };
  }
  return {
    shrink_mode: 'percent',
    shrink_factor: Math.max(0, Math.min(1, s.shrinkFactor)),
    inverse_shrink: inverse,
    shrink_distance_px: 0,
  };
}
