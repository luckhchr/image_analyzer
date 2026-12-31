import { describe, it, expect } from 'vitest';
import { resolveShrink, type ShrinkSource } from '../utils/shrink';

const base: ShrinkSource = {
  shrinkMode: 'percent',
  shrinkFactor: 0.2,
  inverseShrink: false,
  shrinkDistance: 0,
  shrinkUnit: 'px',
};

describe('resolveShrink', () => {
  it('passes percentage mode through, clamped to [0,1]', () => {
    expect(resolveShrink({ ...base, shrinkFactor: 0.25 }, 10)).toEqual({
      shrink_mode: 'percent',
      shrink_factor: 0.25,
      inverse_shrink: false,
      shrink_distance_px: 0,
    });
    expect(resolveShrink({ ...base, shrinkFactor: 5 }, 10).shrink_factor).toBe(1);
    expect(resolveShrink({ ...base, shrinkFactor: -1 }, 10).shrink_factor).toBe(0);
  });

  it('converts mm to px when a resolution is available', () => {
    const r = resolveShrink({ ...base, shrinkMode: 'distance', shrinkDistance: 2, shrinkUnit: 'mm' }, 10);
    expect(r).toEqual({
      shrink_mode: 'distance',
      shrink_factor: 0,
      inverse_shrink: false,
      shrink_distance_px: 20,
    });
  });

  it('treats the value as px when mm is chosen but no resolution exists', () => {
    const r = resolveShrink({ ...base, shrinkMode: 'distance', shrinkDistance: 2, shrinkUnit: 'mm' }, 0);
    expect(r.shrink_distance_px).toBe(2);
    expect(r.shrink_mode).toBe('distance');
    expect(r.shrink_factor).toBe(0);
  });

  it('uses px directly for px unit', () => {
    const r = resolveShrink({ ...base, shrinkMode: 'distance', shrinkDistance: 7, shrinkUnit: 'px' }, 10);
    expect(r.shrink_distance_px).toBe(7);
  });

  it('preserves the inverse flag in both modes', () => {
    expect(resolveShrink({ ...base, inverseShrink: true }, 10).inverse_shrink).toBe(true);
    expect(
      resolveShrink({ ...base, shrinkMode: 'distance', inverseShrink: true }, 10).inverse_shrink,
    ).toBe(true);
  });
});
