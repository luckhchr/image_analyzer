import { describe, it, expect } from 'vitest';
import { calculateMean, calculateStdDev } from '../utils/statistics';

describe('calculateMean', () => {
  it('returns 0 for empty array', () => {
    expect(calculateMean([])).toBe(0);
  });

  it('computes mean of simple values', () => {
    expect(calculateMean([2, 4, 6])).toBeCloseTo(4, 10);
  });

  it('handles single element', () => {
    expect(calculateMean([42])).toBe(42);
  });

  it('handles negative values', () => {
    expect(calculateMean([-2, 2])).toBeCloseTo(0, 10);
  });

  it('computes mean of LAB L* values typical for food images', () => {
    const lValues = [55.3, 60.1, 48.7, 52.9, 57.2];
    const expected = (55.3 + 60.1 + 48.7 + 52.9 + 57.2) / 5;
    expect(calculateMean(lValues)).toBeCloseTo(expected, 10);
  });
});

describe('calculateStdDev', () => {
  it('returns 0 for empty array', () => {
    expect(calculateStdDev([], 0)).toBe(0);
  });

  it('returns 0 when all values are identical', () => {
    expect(calculateStdDev([5, 5, 5, 5], 5)).toBeCloseTo(0, 10);
  });

  it('computes population standard deviation correctly', () => {
    const vals = [2, 4, 4, 4, 5, 5, 7, 9];
    const mean = 5;
    const sd = calculateStdDev(vals, mean);
    expect(sd).toBeCloseTo(2, 0);
  });

  it('handles single element', () => {
    expect(calculateStdDev([42], 42)).toBe(0);
  });

  it('stddev is always non-negative', () => {
    expect(calculateStdDev([1, 3, 5, 7, 9], 5)).toBeGreaterThanOrEqual(0);
  });

  it('larger spread produces larger stddev', () => {
    const mean = 5;
    const tight = [4, 5, 6];
    const wide = [1, 5, 9];
    expect(calculateStdDev(wide, mean)).toBeGreaterThan(calculateStdDev(tight, mean));
  });

  it('handles negative values', () => {
    const vals = [-3, -1, 1, 3];
    expect(calculateStdDev(vals, 0)).toBeCloseTo(2.236, 2);
  });
});
