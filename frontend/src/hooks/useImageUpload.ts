import { useCallback } from 'react';
import { uploadImage } from '../api';
import { useWorkspaceStore, type WorkspaceState } from '../stores/workspaceStore';
import type { ToastFn } from '../components/common/Toast';

interface UseImageUploadOptions {
  addToast: ToastFn;
}

export function useImageUpload({ addToast }: UseImageUploadOptions) {
  const setUploadedImage = useWorkspaceStore((s: WorkspaceState) => s.setUploadedImage);
  const setImagePreview = useWorkspaceStore((s: WorkspaceState) => s.setImagePreview);
  const clearResultsOnUpload = useWorkspaceStore((s: WorkspaceState) => s.clearResultsOnUpload);
  const resetLutConversion = useWorkspaceStore((s: WorkspaceState) => s.resetLutConversion);

  const handleFileUpload = useCallback(async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files?.[0]) return;
    const file = e.target.files[0];

    try {
      // Read the preview data URL in parallel with the upload, so both can be
      // committed in one batch (the LUT-conversion effect stashes the current
      // preview as the "original" and must see the new one).
      const dataUrlPromise = new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = (ev) => resolve(ev.target?.result as string);
        reader.onerror = () => reject(new Error('Failed to read image file'));
        reader.readAsDataURL(file);
      });
      const [dataUrl, { data }] = await Promise.all([dataUrlPromise, uploadImage(file)]);

      if (data.success) {
        resetLutConversion();
        setUploadedImage(data);
        setImagePreview(dataUrl);
        clearResultsOnUpload();
      } else {
        addToast('Failed to upload image', 'error');
      }
    } catch (error: unknown) {
      addToast(typeof error === 'string' ? error : 'Failed to upload image', 'error');
    }
  }, [setUploadedImage, setImagePreview, clearResultsOnUpload, resetLutConversion, addToast]);

  return { handleFileUpload };
}
