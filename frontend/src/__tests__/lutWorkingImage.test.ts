import { describe, it, expect, beforeEach, vi } from 'vitest';
import { ensureLutWorkingImage } from '../hooks/useLutImageConversion';
import { applyLutToImage } from '../api/analyze';
import { useWorkspaceStore } from '../stores/workspaceStore';

vi.mock('../api/analyze', () => ({ applyLutToImage: vi.fn() }));

const mockApplyLut = vi.mocked(applyLutToImage);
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

function resetStore() {
  const s = useWorkspaceStore.getState();
  s.resetLutConversion();
  s.setApplyLutToImage(false);
  s.setActiveLutId(null);
  s.setUploadedImage({ ...ORIGINAL });
}

beforeEach(() => {
  vi.clearAllMocks();
  mockApplyLut.mockResolvedValue({
    data: { ...CONVERTED, success: true, url: '/preview/converted.png' },
  });
  resetStore();
});

describe('ensureLutWorkingImage', () => {
  it('converts the original into the LUT working image when apply-to-image is on', async () => {
    const s = useWorkspaceStore.getState();
    s.setActiveLutId('L1');
    s.setApplyLutToImage(true);

    await ensureLutWorkingImage(addToast);

    expect(mockApplyLut).toHaveBeenCalledTimes(1);
    expect(mockApplyLut).toHaveBeenCalledWith({ image_path: ORIGINAL.path, lut_id: 'L1' });
    const st = useWorkspaceStore.getState();
    expect(st.uploadedImage?.path).toBe(CONVERTED.path);
    expect(st.calibration.lutConvertedFor).toEqual({ imageUuid: CONVERTED.uuid, lutId: 'L1' });
    expect(st.calibration.originalUpload?.path).toBe(ORIGINAL.path);
    expect(addToast).not.toHaveBeenCalled();
  });

  it('does not re-convert when already converted for the same image + LUT', async () => {
    const s = useWorkspaceStore.getState();
    s.setActiveLutId('L1');
    s.setApplyLutToImage(true);

    await ensureLutWorkingImage(addToast);
    await ensureLutWorkingImage(addToast);

    expect(mockApplyLut).toHaveBeenCalledTimes(1);
  });

  it('restores the original when apply-to-image is turned off', async () => {
    const s = useWorkspaceStore.getState();
    s.setActiveLutId('L1');
    s.setApplyLutToImage(true);
    await ensureLutWorkingImage(addToast);
    expect(useWorkspaceStore.getState().uploadedImage?.path).toBe(CONVERTED.path);

    useWorkspaceStore.getState().setApplyLutToImage(false);
    await ensureLutWorkingImage(addToast);

    const st = useWorkspaceStore.getState();
    expect(st.uploadedImage?.path).toBe(ORIGINAL.path);
    expect(st.calibration.lutConvertedFor).toBeNull();
  });

  it('re-converts from the ORIGINAL (never the converted image) when the LUT is switched', async () => {
    const s = useWorkspaceStore.getState();
    s.setActiveLutId('L1');
    s.setApplyLutToImage(true);
    await ensureLutWorkingImage(addToast);

    useWorkspaceStore.getState().setActiveLutId('L2');
    await ensureLutWorkingImage(addToast);

    expect(mockApplyLut).toHaveBeenCalledTimes(2);
    for (const [payload] of mockApplyLut.mock.calls) {
      expect(payload.image_path).toBe(ORIGINAL.path);
    }
    expect(useWorkspaceStore.getState().calibration.lutConvertedFor).toEqual({
      imageUuid: CONVERTED.uuid,
      lutId: 'L2',
    });
  });

  it('joins a concurrent conversion for the same target instead of double-converting', async () => {
    const s = useWorkspaceStore.getState();
    s.setActiveLutId('L1');
    s.setApplyLutToImage(true);

    await Promise.all([ensureLutWorkingImage(addToast), ensureLutWorkingImage(addToast)]);

    expect(mockApplyLut).toHaveBeenCalledTimes(1);
  });
});
