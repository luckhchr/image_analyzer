import { rgbToHsl, rgbToLab, labToChroma, labToHue, rgbToCielch, labToRgb } from '../utils/color';
import { describe, it, expect } from 'vitest';

describe('rgbToHsl', () => {
  it('converts pure red to HSL', () => {
    const [h, s, l] = rgbToHsl(255, 0, 0);
    expect(h).toBe(0);
    expect(s).toBe(100);
    expect(l).toBe(50);
  });

  it('converts pure green to HSL', () => {
    const [h] = rgbToHsl(0, 255, 0);
    expect(h).toBe(120);
  });

  it('converts pure blue to HSL', () => {
    const [h] = rgbToHsl(0, 0, 255);
    expect(h).toBe(240);
  });

  it('converts white to achromatic', () => {
    const [h, s, l] = rgbToHsl(255, 255, 255);
    expect(h).toBe(0);
    expect(s).toBe(0);
    expect(l).toBe(100);
  });

  it('converts black to achromatic', () => {
    const [h, s, l] = rgbToHsl(0, 0, 0);
    expect(h).toBe(0);
    expect(s).toBe(0);
    expect(l).toBe(0);
  });

  it('converts gray to achromatic', () => {
    const [h, s] = rgbToHsl(128, 128, 128);
    expect(h).toBe(0);
    expect(s).toBe(0);
  });

  it('returns hue in range 0-360', () => {
    for (let r = 0; r < 256; r += 51) {
      for (let g = 0; g < 256; g += 51) {
        for (let b = 0; b < 256; b += 51) {
          const [h] = rgbToHsl(r, g, b);
          expect(h).toBeGreaterThanOrEqual(0);
          expect(h).toBeLessThanOrEqual(360);
        }
      }
    }
  });

  it('returns saturation and lightness in range 0-100', () => {
    const [, s, l] = rgbToHsl(200, 100, 50);
    expect(s).toBeGreaterThanOrEqual(0);
    expect(s).toBeLessThanOrEqual(100);
    expect(l).toBeGreaterThanOrEqual(0);
    expect(l).toBeLessThanOrEqual(100);
  });
});

describe('rgbToLab', () => {
  it('converts white D65 to near-zero a and b', () => {
    const { l, a, b } = rgbToLab(255, 255, 255);
    expect(l).toBeCloseTo(100, 0);
    expect(a).toBeCloseTo(0, 0);
    expect(b).toBeCloseTo(0, 0);
  });

  it('converts black to low L*', () => {
    const { l } = rgbToLab(0, 0, 0);
    expect(l).toBeCloseTo(0, 0);
  });

  it('pure red has positive a* (red-green axis)', () => {
    const { a } = rgbToLab(255, 0, 0);
    expect(a).toBeGreaterThan(0);
  });

  it('pure green has negative a* (green side of red-green axis)', () => {
    const { a } = rgbToLab(0, 128, 0);
    expect(a).toBeLessThan(0);
  });

  it('pure blue has negative b* (blue side of yellow-blue axis)', () => {
    const { b } = rgbToLab(0, 0, 255);
    expect(b).toBeLessThan(0);
  });

  it('L* is in approximate range 0-100 for all valid RGB', () => {
    for (let r = 0; r < 256; r += 51) {
      for (let g = 0; g < 256; g += 51) {
        for (let bCol = 0; bCol < 256; bCol += 51) {
          const { l } = rgbToLab(r, g, bCol);
          expect(l).toBeGreaterThanOrEqual(-0.01);
          expect(l).toBeLessThanOrEqual(100.01);
        }
      }
    }
  });

  it('is deterministic', () => {
    const result1 = rgbToLab(180, 95, 42);
    const result2 = rgbToLab(180, 95, 42);
    expect(result1).toEqual(result2);
  });
});

describe('labToChroma', () => {
  it('returns zero for neutral colors (a=0, b=0)', () => {
    expect(labToChroma(0, 0)).toBe(0);
  });

  it('returns positive value for chromatic colors', () => {
    const c = labToChroma(50, -30);
    expect(c).toBeGreaterThan(0);
  });

  it('matches Euclidean distance formula', () => {
    expect(labToChroma(3, 4)).toBeCloseTo(5, 10);
  });

  it('is symmetric for sign flips', () => {
    expect(labToChroma(10, -20)).toBeCloseTo(labToChroma(-10, 20), 10);
  });
});

describe('labToHue', () => {
  it('returns hue angle in range 0-360', () => {
    const angles = [
      labToHue(1, 0),
      labToHue(-1, 0),
      labToHue(0, 1),
      labToHue(0, -1),
      labToHue(1, 1),
    ];
    for (const angle of angles) {
      expect(angle).toBeGreaterThanOrEqual(0);
      expect(angle).toBeLessThan(360);
    }
  });

  it('positive a, zero b gives hue near 0', () => {
    expect(labToHue(10, 0)).toBeCloseTo(0, 0);
  });

  it('zero a, positive b gives hue near 90', () => {
    expect(labToHue(0, 10)).toBeCloseTo(90, 0);
  });

  it('negative a, zero b gives hue near 180', () => {
    expect(labToHue(-10, 0)).toBeCloseTo(180, 0);
  });

  it('zero a, negative b gives hue near 270', () => {
    expect(labToHue(0, -10)).toBeCloseTo(270, 0);
  });
});

describe('rgbToCielch', () => {
  it('returns L*, C* (chroma), h° (hue) for a known color', () => {
    const { l, c, h } = rgbToCielch(255, 0, 0);
    expect(l).toBeGreaterThan(40);
    expect(l).toBeLessThan(60);
    expect(c).toBeGreaterThan(0);
    expect(h).toBeGreaterThanOrEqual(0);
    expect(h).toBeLessThan(360);
  });

  it('white has zero chroma', () => {
    const { c } = rgbToCielch(255, 255, 255);
    expect(c).toBeCloseTo(0, 0);
  });

  it('chroma is never negative', () => {
    for (let r = 0; r < 256; r += 51) {
      for (let g = 0; g < 256; g += 51) {
        for (let b = 0; b < 256; b += 51) {
          const { c } = rgbToCielch(r, g, b);
          expect(c).toBeGreaterThanOrEqual(0);
        }
      }
    }
  });

  it('hue is in range 0-360', () => {
    for (let r = 0; r < 256; r += 51) {
      for (let g = 0; g < 256; g += 51) {
        for (let b = 0; b < 256; b += 51) {
          const { h } = rgbToCielch(r, g, b);
          expect(h).toBeGreaterThanOrEqual(0);
          expect(h).toBeLessThan(360);
        }
      }
    }
  });
});

describe('labToRgb', () => {
  it('converts white LAB back to RGB (255, 255, 255)', () => {
    const lab = rgbToLab(255, 255, 255);
    const [r, g, b] = labToRgb(lab.l, lab.a, lab.b);
    expect(r).toBeCloseTo(255, 0);
    expect(g).toBeCloseTo(255, 0);
    expect(b).toBeCloseTo(255, 0);
  });

  it('converts black LAB back to RGB (0, 0, 0)', () => {
    const lab = rgbToLab(0, 0, 0);
    const [r, g, b] = labToRgb(lab.l, lab.a, lab.b);
    expect(r).toBeCloseTo(0, 0);
    expect(g).toBeCloseTo(0, 0);
    expect(b).toBeCloseTo(0, 0);
  });

  it('round-trips red', () => {
    const lab = rgbToLab(255, 0, 0);
    const [r, g, b] = labToRgb(lab.l, lab.a, lab.b);
    expect(r).toBeCloseTo(255, 0);
    expect(g).toBeCloseTo(0, 1);
    expect(b).toBeCloseTo(0, 1);
  });

  it('round-trips green', () => {
    const lab = rgbToLab(0, 128, 0);
    const [r, g, b] = labToRgb(lab.l, lab.a, lab.b);
    expect(r).toBeCloseTo(0, 1);
    expect(g).toBeCloseTo(128, 2);
    expect(b).toBeCloseTo(0, 1);
  });

  it('round-trips blue', () => {
    const lab = rgbToLab(0, 0, 255);
    const [r, g, b] = labToRgb(lab.l, lab.a, lab.b);
    expect(r).toBeCloseTo(0, 1);
    expect(g).toBeCloseTo(0, 1);
    expect(b).toBeCloseTo(255, 0);
  });

  it('round-trips a variety of colors within tolerance', () => {
    const samples = [
      [180, 95, 42],   // brown (food color)
      [70, 130, 180], // steel blue
      [255, 165, 0],  // orange
      [128, 0, 128],  // purple
    ];
    for (const [rIn, gIn, bIn] of samples) {
      const lab = rgbToLab(rIn, gIn, bIn);
      const [rOut, gOut, bOut] = labToRgb(lab.l, lab.a, lab.b);
      expect(rOut).toBeCloseTo(rIn, 0);
      expect(gOut).toBeCloseTo(gIn, 0);
      expect(bOut).toBeCloseTo(bIn, 0);
    }
  });

  it('returns values clamped to 0-255', () => {
    const [r, g, b] = labToRgb(100, -200, 300);
    expect(r).toBeGreaterThanOrEqual(0);
    expect(r).toBeLessThanOrEqual(255);
    expect(g).toBeGreaterThanOrEqual(0);
    expect(g).toBeLessThanOrEqual(255);
    expect(b).toBeGreaterThanOrEqual(0);
    expect(b).toBeLessThanOrEqual(255);
  });

  it('returns tuple of exactly 3 numbers', () => {
    const result = labToRgb(50, 10, -20);
    expect(result.length).toBe(3);
  });
});
