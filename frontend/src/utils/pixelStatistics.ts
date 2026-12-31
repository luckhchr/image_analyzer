import { calculateMean, calculateStdDev } from './statistics';

export function calculateMedian(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 0) {
    return (sorted[mid - 1] + sorted[mid]) / 2;
  }
  return sorted[mid];
}

export function calculateQuantile(sortedValues: number[], q: number): number {
  if (sortedValues.length === 0) return 0;
  const pos = q * (sortedValues.length - 1);
  const base = Math.floor(pos);
  const rest = pos - base;
  if (base + 1 < sortedValues.length) {
    return sortedValues[base] + rest * (sortedValues[base + 1] - sortedValues[base]);
  }
  return sortedValues[base];
}

export function computeChannelStats(values: number[]) {
  const count = values.length;
  if (count === 0) {
    return {
      min: 0, max: 0, mean: 0, median: 0, std: 0, pixelCount: 0,
      quantiles: { q1: 0, q5: 0, q25: 0, q75: 0, q95: 0, q99: 0 },
    };
  }

  const sorted = [...values].sort((a, b) => a - b);
  const mean = calculateMean(values);
  const std = calculateStdDev(values, mean);

  return {
    min: sorted[0],
    max: sorted[sorted.length - 1],
    mean: Math.round(mean * 100) / 100,
    median: Math.round(calculateMedian(values) * 100) / 100,
    std: Math.round(std * 100) / 100,
    pixelCount: count,
    quantiles: {
      q1: Math.round(calculateQuantile(sorted, 0.01) * 100) / 100,
      q5: Math.round(calculateQuantile(sorted, 0.05) * 100) / 100,
      q25: Math.round(calculateQuantile(sorted, 0.25) * 100) / 100,
      q75: Math.round(calculateQuantile(sorted, 0.75) * 100) / 100,
      q95: Math.round(calculateQuantile(sorted, 0.95) * 100) / 100,
      q99: Math.round(calculateQuantile(sorted, 0.99) * 100) / 100,
    },
  };
}
