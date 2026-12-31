import { useCallback } from 'react';
import type { DetectionResult, PixelSegmentationResult } from '../types/analysis';
import { useWorkspaceStore } from '../stores/workspaceStore';
import { runPixelAnalysis } from '../utils/pixelSegmentation';
import type { ToastFn } from '../components/common/Toast';

function computeEvaluationScale(maxMp: number | null | undefined, naturalW: number, naturalH: number): number {
  if (maxMp == null || maxMp <= 0) return 1.0;
  const totalPixels = naturalW * naturalH;
  const targetPixels = maxMp * 1_000_000;
  if (targetPixels >= totalPixels) return 1.0;
  return Math.max(0.1, Math.sqrt(targetPixels / totalPixels));
}

function scaleDetection(det: DetectionResult, scale: number): DetectionResult {
  const bbox = det.bounding_box;
  const contourPoints = det.contour_points?.map(p => ({ x: p.x * scale, y: p.y * scale }));
  const innerContourPoints = det.inner_contour_points?.map(p => ({ x: p.x * scale, y: p.y * scale }));
  const centroid = det.centroid ? { x: det.centroid.x * scale, y: det.centroid.y * scale } : undefined;
  return {
    ...det,
    bounding_box: {
      x: bbox.x * scale,
      y: bbox.y * scale,
      width: bbox.width * scale,
      height: bbox.height * scale,
    },
    contour_points: contourPoints,
    inner_contour_points: innerContourPoints,
    centroid: centroid,
    area: det.area * scale * scale,
  };
}

function unscalePixelResults(results: PixelSegmentationResult[], invScale: number): PixelSegmentationResult[] {
  if (invScale === 1) return results;
  return results.map(r => ({
    ...r,
    classificationBBox: r.classificationBBox ? {
      x: r.classificationBBox.x * invScale,
      y: r.classificationBBox.y * invScale,
      width: r.classificationBBox.width * invScale,
      height: r.classificationBBox.height * invScale,
    } : undefined,
  }));
}

interface UsePixelSegmentationOptions {
  addToast: ToastFn;
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
}

export function usePixelSegmentation({ addToast, canvasRef }: UsePixelSegmentationOptions) {
  const handleRunPixelAnalysis = useCallback(async () => {
    const store = useWorkspaceStore.getState();

    if (!store.uploadedImage || store.getActiveDetections().length === 0) {
      addToast('Please upload an image and detect or draw shapes first', 'error');
      return;
    }

    store.setIsEvaluating(true);
    store.setEvaluationProgress(0);

    const hiddenImg = document.querySelector('img[alt=""][class*="hidden"]') as HTMLImageElement | null;
    const canvas = canvasRef.current;

    if (!canvas || !hiddenImg) {
      addToast('Could not access image for pixel analysis', 'error');
      store.setIsEvaluating(false);
      return;
    }

    // Compute evaluation scale from config
    const evalConfig = store.evaluationConfig;
    const evalScale = computeEvaluationScale(evalConfig.evaluation_max_mp, hiddenImg.naturalWidth, hiddenImg.naturalHeight);
    const scaledW = Math.max(1, Math.floor(hiddenImg.naturalWidth * evalScale));
    const scaledH = Math.max(1, Math.floor(hiddenImg.naturalHeight * evalScale));

    canvas.width = scaledW;
    canvas.height = scaledH;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      addToast('Could not get canvas context', 'error');
      store.setIsEvaluating(false);
      return;
    }

    ctx.drawImage(hiddenImg, 0, 0, scaledW, scaledH);
    await new Promise<void>((resolve) => setTimeout(resolve, 10));

    const activeDetections = store.getActiveDetections();
    const pixelConfig = store.pixelConfig;
    const overlayLabelVariable = store.overlay.overlayLabelVariable;
    const classConfig = store.activeClassConfig;

    // Scale detections to match scaled canvas for evaluation
    const evalDetections = evalScale < 1.0 ? activeDetections.map(d => scaleDetection(d, evalScale)) : activeDetections;

    try {
      const results = await runPixelAnalysis(
        ctx,
        evalDetections,
        classConfig ?? null,
        overlayLabelVariable,
        pixelConfig.histogramBins,
        (progress) => store.setEvaluationProgress(progress)
      );

      // Unscale classification bbox back to original resolution for overlay rendering
      const invScale = 1 / evalScale;
      const finalResults = unscalePixelResults(results, invScale);

      store.setPixelResults(finalResults);
      store.setPixelEvaluationDirty(false);
      store.setEvaluationProgress(100);

      const totalPixels = results.reduce((sum, r) => sum + r.pixelCount, 0);
      addToast(`Pixel analysis complete: ${totalPixels.toLocaleString()} pixels across ${results.length} objects`, 'success');
    } catch (err) {
      addToast('Pixel analysis failed', 'error');
      console.error('Pixel analysis error:', err);
    }

    store.setIsEvaluating(false);
  }, [canvasRef, addToast]);

  return { handleRunPixelAnalysis };
}
