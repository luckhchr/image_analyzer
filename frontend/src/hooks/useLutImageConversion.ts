import { useEffect } from 'react';
import { applyLutToImage } from '../api/analyze';
import { useWorkspaceStore } from '../stores/workspaceStore';
import type { ToastFn } from '../components/common/Toast';

/**
 * Bookkeeping for the (possibly in-flight) LUT working-image conversion so the
 * reactive effect and explicit awaits share one request and never race:
 *  - the same (image, LUT) conversion is never issued twice concurrently;
 *  - a superseding request (different LUT, or toggle-off) discards the stale
 *    in-flight result instead of clobbering the newer working image.
 */
let activeKey = '';
let activePromise: Promise<void> | null = null;
let tokenSeq = 0;

/**
 * Bring the working image in line with `applyLutToImage` + the active LUT:
 *
 * - applyLutToImage + active LUT + image  ->  convert the ORIGINAL image once
 *   (backend, idempotent) and make the converted file the working image for
 *   ALL detection methods and evaluation (stale results are cleared).
 * - toggle off / LUT removed              ->  restore the original image.
 * - LUT switched while converted          ->  re-convert from the stashed
 *   original (never from a previously converted image).
 * - already in the desired state          ->  no-op.
 *
 * Awaitable so callers that must act on the corrected pixels (preset
 * detection) can run AFTER the conversion instead of racing the reactive
 * effect, which only fires once React re-renders.
 */
export function ensureLutWorkingImage(addToast: ToastFn): Promise<void> {
  const store = useWorkspaceStore.getState();
  const img = store.uploadedImage;
  const imageUuid = img?.uuid;
  if (!img || !imageUuid) return Promise.resolve();

  const { activeLutId, applyLutToImage: applyOn, lutConvertedFor, originalUpload } = store.calibration;
  const wantedKey = applyOn && activeLutId ? `${imageUuid}:${activeLutId}` : '';

  // Already in the desired state: converted for this exact (image, LUT) pair,
  // or (mode off / no LUT) nothing to convert.
  const convertedMatch =
    wantedKey !== '' &&
    lutConvertedFor?.lutId === activeLutId &&
    lutConvertedFor?.imageUuid === imageUuid;
  if (convertedMatch || (wantedKey === '' && !lutConvertedFor)) {
    return Promise.resolve();
  }

  // A conversion for the exact same target is already running: join it.
  if (wantedKey !== '' && activePromise && activeKey === wantedKey) {
    return activePromise;
  }

  const token = ++tokenSeq;
  const promise = (async () => {
    try {
      if (wantedKey === '') {
        // Restore the original whenever the conversion is no longer active.
        if (lutConvertedFor) {
          if (originalUpload) {
            store.setUploadedImage(originalUpload);
            store.setImagePreview(store.calibration.originalImagePreview ?? '');
          }
          store.resetLutConversion();
          store.clearResultsOnUpload();
        }
        return;
      }

      // Always convert from the original — never from a converted image.
      const base = lutConvertedFor ? originalUpload : img;
      if (!base) return;
      if (!useWorkspaceStore.getState().calibration.lutConvertedFor) {
        store.setLutOriginalImage(img, store.imagePreview);
      }
      const { data } = await applyLutToImage({ image_path: base.path, lut_id: activeLutId! });
      if (token !== tokenSeq) return; // superseded by a newer request
      if (!data.success) throw new Error('LUT image conversion failed');
      const st = useWorkspaceStore.getState();
      st.setUploadedImage(data);
      st.setImagePreview(data.url);
      st.setLutConvertedFor({ imageUuid: data.uuid ?? imageUuid, lutId: activeLutId! });
      st.clearResultsOnUpload();
    } catch (e) {
      if (token !== tokenSeq) return;
      useWorkspaceStore.getState().setApplyLutToImage(false);
      addToast(typeof e === 'string' ? e : 'LUT image conversion failed', 'error');
    } finally {
      if (token === tokenSeq) {
        activePromise = null;
        activeKey = '';
      }
    }
  })();

  activeKey = wantedKey;
  activePromise = promise;
  return promise;
}

/**
 * Reactive wrapper: keeps the LUT-converted working image in sync whenever the
 * apply-to-image flag, the active LUT, or the image changes. New uploads reset
 * the bookkeeping (resetLutConversion in useImageUpload), so a fresh image is
 * converted from itself on the next run.
 */
export function useLutImageConversion(addToast: ToastFn): void {
  const applyLutToImageOn = useWorkspaceStore((s) => s.calibration.applyLutToImage);
  const activeLutId = useWorkspaceStore((s) => s.calibration.activeLutId);
  const imageUuid = useWorkspaceStore((s) => s.uploadedImage?.uuid);

  useEffect(() => {
    void ensureLutWorkingImage(addToast);
  }, [applyLutToImageOn, activeLutId, imageUuid, addToast]);
}
