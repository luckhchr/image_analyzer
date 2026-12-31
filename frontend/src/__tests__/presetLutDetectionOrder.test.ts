import { describe, it, expect, beforeEach, vi } from 'vitest';
import { renderHook, act } from '@testing-library/react';
import type { RefObject } from 'react';
import { useDetection } from '../hooks/useDetection';
import { useWorkspaceStore } from '../stores/workspaceStore';
import { applyLutToImage } from '../api/analyze';
import { detectByPreset } from '../api';

// applyLutToImage is imported directly by useLutImageConversion (../api/analyze);
// detectByPreset is imported by useDetection via the ../api barrel. Override both
// while keeping every other export intact so the barrels stay importable.
vi.mock('../api/analyze', async (orig) => ({ ...(await orig()), applyLutToImage: vi.fn() }));
vi.mock('../api', async (orig) => ({ ...(await orig()), detectByPreset: vi.fn() }));
// Simulate a preset that applies its LUT to the image, synchronously writing the
// flags the reactive conversion effect would otherwise only pick up on re-render.
vi.mock('../hooks/usePresets', async (orig) => ({
  ...(await orig()),
  applyPresetToState: vi.fn(async () => {
    const { useWorkspaceStore: store } = await import('../stores/workspaceStore');
    store.getState().setActiveLutId('L1');
    store.getState().setApplyLutToImage(true);
  }),
}));

const mockApplyLut = vi.mocked(applyLutToImage);
const mockDetect = vi.mocked(detectByPreset);
const addToast = vi.fn();

const ORIGINAL = {
  filename: 'orig.png',
  width: 100,
  height: 50,
  format: 'png',
  path: '/data/uploads/orig.png',
  uuid: 'orig-uuid',
};
const CONVERTED = {
  filename: 'lut_orig.png',
  width: 100,
  height: 50,
  format: 'png',
  path: '/data/uploads/converted.png',
  uuid: 'conv-uuid',
};

beforeEach(() => {
  vi.clearAllMocks();
  mockApplyLut.mockResolvedValue({
    data: { ...CONVERTED, success: true, url: '/preview/converted.png' },
  });
  mockDetect.mockResolvedValue({
    data: { success: true, detections: [], detections_count: 0 },
  });
  const s = useWorkspaceStore.getState();
  s.resetLutConversion();
  s.setApplyLutToImage(false);
  s.setActiveLutId(null);
  s.setUploadedImage({ ...ORIGINAL });
  s.setDetections([]);
  s.setPresets({ P1: { id: 'P1', defaults: { apply_lut_to_image: true } } } as never);
});

describe('useDetection.handlePreset LUT ordering', () => {
  it('converts the working image BEFORE detecting on the corrected pixels', async () => {
    const imageRef = { current: null } as RefObject<HTMLImageElement | null>;
    const { result } = renderHook(() => useDetection({ addToast, imageRef }));

    await act(async () => {
      await result.current.handlePreset('P1');
    });

    // The LUT was applied to the ORIGINAL upload first...
    expect(mockApplyLut).toHaveBeenCalledWith({ image_path: ORIGINAL.path, lut_id: 'L1' });
    // ...and detection ran against the converted image, not the raw upload.
    expect(mockDetect).toHaveBeenCalledTimes(1);
    expect(mockDetect.mock.calls[0][0]).toMatchObject({ image_path: CONVERTED.path, preset: 'P1' });
  });
});
