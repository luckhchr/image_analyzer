export interface LabColor {
  l: number;
  a: number;
  b: number;
}

function rgbToHsl(r: number, g: number, b: number): [number, number, number] {
  r /= 255; g /= 255; b /= 255;

  const max = Math.max(r, g, b), min = Math.min(r, g, b);
  let h = 0, s = 0, l = (max + min) / 2;

  if (max !== min) {
    const d = max - min;
    s = l > 0.5 ? d / (2 - max - min) : d / (max + min);

    switch (max) {
      case r: h = ((g - b) / d + (g < b ? 6 : 0)) / 6; break;
      case g: h = ((b - r) / d + 2) / 6; break;
      case b: h = ((r - g) / d + 4) / 6; break;
    }
  }

  return [Math.round(h * 360), Math.round(s * 100), Math.round(l * 100)];
}

function rgbToLab(r: number, g: number, b: number): LabColor {
  let rLin = r / 255, gLin = g / 255, bLin = b / 255;

  rLin = rLin > 0.04045 ? Math.pow((rLin + 0.055) / 1.055, 2.4) : rLin / 12.92;
  gLin = gLin > 0.04045 ? Math.pow((gLin + 0.055) / 1.055, 2.4) : gLin / 12.92;
  bLin = bLin > 0.04045 ? Math.pow((bLin + 0.055) / 1.055, 2.4) : bLin / 12.92;

  const x = rLin * 0.4124564 + gLin * 0.3575761 + bLin * 0.1804375;
  const y = rLin * 0.2126729 + gLin * 0.7151522 + bLin * 0.0721750;
  const z = rLin * 0.0193339 + gLin * 0.1191920 + bLin * 0.9503041;

  const xRef = 0.95047, yRef = 1.0, zRef = 1.08883;

  let fx = x / xRef, fy = y / yRef, fz = z / zRef;

  const delta = 6 / 29;
  const delta3 = delta * delta * delta;

  fx = fx > delta3 ? Math.pow(fx, 1/3) : fx / (3 * delta * delta) + 4/29;
  fy = fy > delta3 ? Math.pow(fy, 1/3) : fy / (3 * delta * delta) + 4/29;
  fz = fz > delta3 ? Math.pow(fz, 1/3) : fz / (3 * delta * delta) + 4/29;

  const L = (116 * fy) - 16;
  const a = 500 * (fx - fy);
  const b_val = 200 * (fy - fz);

  return { l: L, a, b: b_val };
}

function labToChroma(a: number, b: number): number {
  return Math.sqrt(a * a + b * b);
}

function labToHue(a: number, b: number): number {
  return (Math.atan2(b, a) * 180 / Math.PI + 360) % 360;
}


/** Convert RGB -> CIELCH: L* (0-100), C* (chroma >= 0), h° (hue angle 0-360). */
export function rgbToCielch(r: number, g: number, b: number): { l: number; c: number; h: number } {
  const lab = rgbToLab(r, g, b);
  return {
    l: lab.l,
    c: labToChroma(lab.a, lab.b),
    h: labToHue(lab.a, lab.b)
  };
}

/** Convert CIELAB -> sRGB. Inverse of rgbToLab. Returns [r, g, b] clamped to 0-255. */
export function labToRgb(l: number, a: number, b: number): [number, number, number] {
  const fy = (l + 16) / 116;
  const fx = a / 500 + fy;
  const fz = fy - b / 200;
  const delta = 6 / 29;
  const finv = (t: number) => t > delta ? t * t * t : 3 * delta * delta * (t - 4 / 29);
  const x = finv(fx) * 0.95047;
  const y = finv(fy) * 1.0;
  const z = finv(fz) * 1.08883;
  let rLin = x * 3.2404542 + y * -1.5371385 + z * -0.4985314;
  let gLin = x * -0.9692660 + y * 1.8760108 + z * 0.0415560;
  let bLin = x * 0.0556434 + y * -0.2040259 + z * 1.0572252;
  const compand = (c: number) => {
    c = Math.max(0, Math.min(1, c));
    return c > 0.0031308 ? 1.055 * Math.pow(c, 1 / 2.4) - 0.055 : 12.92 * c;
  };
  return [Math.round(compand(rLin) * 255), Math.round(compand(gLin) * 255), Math.round(compand(bLin) * 255)];
}

export { rgbToHsl, rgbToLab, labToChroma, labToHue };
