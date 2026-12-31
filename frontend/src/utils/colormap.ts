import type { ColormapMode } from '../types/analysis';

const VIRIDIS: [number, number, number][] = [
  [68,1,84],[72,35,116],[64,67,135],[52,94,141],[41,120,142],
  [32,144,140],[34,167,132],[68,190,112],[121,209,81],[189,222,38],[253,231,37]
];

function interpolateViridis(t: number): [number, number, number] {
  t = Math.max(0, Math.min(1, t));
  const idx = t * (VIRIDIS.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.min(lo + 1, VIRIDIS.length - 1);
  const frac = idx - lo;
  const c0 = VIRIDIS[lo];
  const c1 = VIRIDIS[hi];
  return [
    Math.round(c0[0] + (c1[0] - c0[0]) * frac),
    Math.round(c0[1] + (c1[1] - c0[1]) * frac),
    Math.round(c0[2] + (c1[2] - c0[2]) * frac),
  ];
}

function hexToRgb(hex: string): [number, number, number] {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return [r, g, b];
}

function rgbToHex(r: number, g: number, b: number): string {
  return '#' + [r, g, b].map(c => Math.max(0, Math.min(255, Math.round(c))).toString(16).padStart(2, '0')).join('');
}

function viridis(t: number): string {
  const [r, g, b] = interpolateViridis(t);
  return rgbToHex(r, g, b);
}

function grayscale(t: number): string {
  const v = Math.round(t * 255);
  return rgbToHex(v, v, v);
}

function gradient(fromColor: string, toColor: string, t: number): string {
  const [r0, g0, b0] = hexToRgb(fromColor);
  const [r1, g1, b1] = hexToRgb(toColor);
  return rgbToHex(
    r0 + (r1 - r0) * t,
    g0 + (g1 - g0) * t,
    b0 + (b1 - b0) * t,
  );
}

export function valueToColor(
  value: number,
  minVal: number,
  maxVal: number,
  mode: ColormapMode,
  normalized: boolean,
  gradientColors?: { from: string; to: string }
): string {
  let t: number;
  if (normalized && minVal !== maxVal) {
    t = (value - minVal) / (maxVal - minVal);
  } else {
    const range = Math.max(1, maxVal - minVal);
    t = value / range;
  }
  t = Math.max(0, Math.min(1, t));

  switch (mode) {
    case 'viridis': return viridis(t);
    case 'grayscale': return grayscale(t);
    case 'gradient':
      if (gradientColors) {
        return gradient(gradientColors.from, gradientColors.to, t);
      }
      return viridis(t);
    default: return viridis(t);
  }
}

export function getColormapSample(mode: ColormapMode, gradientColors?: { from: string; to: string }): string[] {
  const samples: string[] = [];
  for (let i = 0; i <= 20; i++) {
    const t = i / 20;
    switch (mode) {
      case 'viridis': samples.push(viridis(t)); break;
      case 'grayscale': samples.push(grayscale(t)); break;
      case 'gradient':
        if (gradientColors) {
          samples.push(gradient(gradientColors.from, gradientColors.to, t));
        } else {
          samples.push(viridis(t));
        }
        break;
      default: samples.push(viridis(t));
    }
  }
  return samples;
}
