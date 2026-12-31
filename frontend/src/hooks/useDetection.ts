import { useCallback } from 'react';
import { detectByThreshold, detectByPreset, detectByCanny, detectByWatershed, postprocessShapeFilter, postprocessHullClean, detectBySAM, detectByObjects } from '../api';
import type { ThresholdDetectPayload, PresetDetectPayload, CannyDetectPayload, WatershedDetectPayload, SAMDetectPayload, ObjectDetectPayload } from '../api';
import { useWorkspaceStore, type WorkspaceState } from '../stores/workspaceStore';
import { excludeSidesFromContour } from '../utils/geometry';
import { resolveShrink } from '../utils/shrink';
import type { ToastFn } from '../components/common/Toast';
import { applyPresetToState as applyPresetToStateImpl } from './usePresets';
import { ensureLutWorkingImage } from './useLutImageConversion';

interface UseDetectionOptions {
  addToast: ToastFn;
  /** Ref to the visible image element (for dimension detection) */
  imageRef: React.RefObject<HTMLImageElement | null>;
}

export function useDetection({ addToast, imageRef }: UseDetectionOptions) {
  const uploadedImage = useWorkspaceStore((s: WorkspaceState) => s.uploadedImage);
  const setDisplayDimensions = useWorkspaceStore((s: WorkspaceState) => s.setDisplayDimensions);
  const setScaledDimensions = useWorkspaceStore((s: WorkspaceState) => s.setScaledDimensions);
  const setIsAnalyzing = useWorkspaceStore((s: WorkspaceState) => s.setIsAnalyzing);
  const setDetections = useWorkspaceStore((s: WorkspaceState) => s.setDetections);

  // Shared helper: ensure dimensions are current before detection.
  // Always re-measures — displayDimensions may be stale from a previous image upload.
  const ensureDisplayDimensions = useCallback(() => {
    if (!imageRef.current) return;

    const img = imageRef.current;
    if (img.naturalWidth === 0) return;

    setDisplayDimensions({ width: img.naturalWidth, height: img.naturalHeight });

    // Use rendered size — offsetWidth/Height are accurate after paint.
    // If not yet painted (offset is 0), fall back to natural dimensions.
    const w = img.offsetWidth || img.naturalWidth;
    const h = img.offsetHeight || img.naturalHeight;
    setScaledDimensions({ width: w, height: h });
  }, [imageRef, setDisplayDimensions, setScaledDimensions]);

  // Shared helper: apply side exclusion to detections if configured
  const maybeExcludeSides = useCallback((detections: any[]): any[] => {
    const store = useWorkspaceStore.getState();
    const excludeCfg = store.excludeSidesCfg;
    const calibration = store.calibration;
    const img = uploadedImage;

    if (!excludeCfg.excludeSides || !calibration.activePixelsPerMm || detections.length === 0 || !img) {
      return detections;
    }

    return detections.map(det => {
      if (!det.contour_points || !det.centroid) return det;
      return {
        ...det,
        contour_points: excludeSidesFromContour(
          det.contour_points, det.centroid,
          excludeCfg.objectHeightMm, excludeCfg.cameraHeightMm,
          excludeCfg.cameraOffsetXmm, excludeCfg.cameraOffsetYmm,
          img.width, img.height, calibration.activePixelsPerMm,
        ),
      };
    });
  }, [uploadedImage]);

  // Shared helper: apply post-processing to detections if configured
  const maybeApplyPostProcessing = useCallback(async (detections: any[]): Promise<any[]> => {
    const store = useWorkspaceStore.getState();
    const pp = store.postProcessing;

    let currentDetections = [...detections];

    // Step 1: Shape filter
    if (pp.shapeFilterEnabled && currentDetections.length > 0) {
      try {
        const contours = currentDetections.map(d => d.contour_points || []);
        const { data } = await postprocessShapeFilter({
          contours,
          min_circularity: pp.minCircularity || null,
          min_solidity: pp.minSolidity || null,
          min_extent: pp.minExtent || null,
        });

        if (data.success) {
          // Map filtered contours back to detection objects
          const keptIndices = new Set<number>();
          for (let i = 0; i < data.contours.length; i++) {
            keptIndices.add(i);
          }
          currentDetections = currentDetections.filter((_, i) => keptIndices.has(i));

          // Update contour points with cleaned versions
          let ci = 0;
          currentDetections = currentDetections.map(det => ({
            ...det,
            contour_points: data.contours[ci++] || det.contour_points,
          }));
        }
      } catch (err) {
        console.warn('Shape filter post-processing failed:', err);
      }
    }

    // Step 2: Hull cleanup
    if (pp.hullCleanupEnabled && currentDetections.length > 0) {
      try {
        const contours = currentDetections.map(d => d.contour_points || []);
        const { data } = await postprocessHullClean({
          contours,
          tolerance_px: pp.hullTolerancePx,
        });

        if (data.success) {
          currentDetections = currentDetections.map((det, i) => ({
            ...det,
            contour_points: data.contours[i] || det.contour_points,
          }));
        }
      } catch (err) {
        console.warn('Hull cleanup post-processing failed:', err);
      }
    }

    return currentDetections;
  }, []);

  // A new detection run invalidates overlays derived from the previous run
  // (evaluation segment labels, pixel heatmap, compliance intermediate masks).
  const clearStaleOverlays = useCallback(() => {
    const st = useWorkspaceStore.getState();
    st.setEvaluationResults([]);
    st.setPixelResults([]);
    st.setIntermediateMasks([]);
  }, []);

  // Detection with method dispatch + post-processing
  const handleDetect = useCallback(async () => {
    if (!uploadedImage?.path) {
      addToast('Please upload an image first', 'error');
      return;
    }

    ensureDisplayDimensions();

    setIsAnalyzing(true);
    clearStaleOverlays();

    try {
      const store = useWorkspaceStore.getState();
      const threshold = store.threshold;
      const method = store.detectionMethod;
      const complianceMode = store.postProcessing.shapeFilterEnabled || store.postProcessing.hullCleanupEnabled;
      // Resolve the ROI shrink into a pixel-only block for the backend.
      const shrink = resolveShrink(threshold, store.calibration.activePixelsPerMm);

      let response: { data: { success: boolean; detections: any[]; intermediate_masks?: any[] } };

      if (method === 'canny') {
        const canny = store.cannySettings;
        const payload: CannyDetectPayload = {
          image_path: uploadedImage.path,
          blur_kernel_size: canny.blurKernelSize,
          canny_threshold1: canny.cannyThreshold1,
          canny_threshold2: canny.cannyThreshold2,
          aperture_size: canny.apertureSize,
          morph_kernel_size: canny.morphKernelSize,
          min_area: threshold.minArea,
          max_area: threshold.maxArea,
          ...shrink,
          include_intermediate_masks: complianceMode,
        };
        response = await detectByCanny(payload);
      } else if (method === 'watershed') {
        const payload: WatershedDetectPayload = {
          image_path: uploadedImage.path,
          color_space: threshold.colorSpace,
          lower_threshold: [threshold.lowerH, threshold.lowerS, threshold.lowerV],
          upper_threshold: [threshold.upperH, threshold.upperS, threshold.upperV],
          opening_kernel_size: 5,
          marker_min_distance: 30,
          min_basin_area: threshold.minArea,
          max_area: threshold.maxArea,
          ...shrink,
          include_intermediate_masks: complianceMode,
        };
        response = await detectByWatershed(payload);
      } else if (method === 'sam') {
        const sam = store.samSettings;
        const activeDets = store.manualMode ? store.manualDetections : store.detections;

        let payload: SAMDetectPayload = {
          image_path: uploadedImage.path,
          mode: sam.mode,
          model_name: sam.modelName,
          confidence_threshold: sam.confidenceThreshold,
          min_area: threshold.minArea,
          max_area: threshold.maxArea,
          mask_threshold: sam.maskThreshold,
          include_intermediate_masks: complianceMode,
        };

        if (sam.mode === 'grounded') {
          payload.text_prompt = sam.textPrompt;
        } else if (sam.mode === 'refine') {
          const bboxes: number[][] = activeDets.map(d => [
            d.bounding_box.x,
            d.bounding_box.y,
            d.bounding_box.x + d.bounding_box.width,
            d.bounding_box.y + d.bounding_box.height,
          ]);
          payload.source_bboxes = bboxes;
        }

        response = await detectBySAM(payload);
      } else if (method === 'objects') {
        const sam = store.samSettings;
        const objectPayload: ObjectDetectPayload = {
          image_path: uploadedImage.path,
          text_prompt: sam.textPrompt || undefined,
          confidence_threshold: sam.confidenceThreshold,
          min_area: threshold.minArea,
          max_area: threshold.maxArea,
        };

        const objectResp = await detectByObjects(objectPayload);
        response = objectResp as typeof response;
      } else {
        const payload: ThresholdDetectPayload = {
          image_path: uploadedImage.path,
          color_space: threshold.colorSpace,
          lower_threshold: [threshold.lowerH, threshold.lowerS, threshold.lowerV],
          upper_threshold: [threshold.upperH, threshold.upperS, threshold.upperV],
          min_area: threshold.minArea,
          max_area: threshold.maxArea,
          ...shrink,
          include_intermediate_masks: complianceMode,
        };
        response = await detectByThreshold(payload);
      }

      if (response.data.success) {
        // Store intermediate masks for compliance view
        if (response.data.intermediate_masks?.length) {
          useWorkspaceStore.getState().setIntermediateMasks(response.data.intermediate_masks);
        } else {
          useWorkspaceStore.getState().setIntermediateMasks([]);
        }

        let detections = maybeExcludeSides(response.data.detections);

        // Apply post-processing if configured
        const pp = store.postProcessing;
        if (pp.shapeFilterEnabled || pp.hullCleanupEnabled) {
          detections = await maybeApplyPostProcessing(detections);
        }

        setDetections(detections);
      } else {
        addToast('Detection failed', 'error');
      }
    } catch (error: unknown) {
      addToast(typeof error === 'string' ? error : 'Failed to run detection', 'error');
    } finally {
      setIsAnalyzing(false);
    }
  }, [uploadedImage, ensureDisplayDimensions, maybeExcludeSides, maybeApplyPostProcessing, setIsAnalyzing, setDetections, addToast, clearStaleOverlays]);

  // Preset-based detection (always uses threshold method)
  const handlePreset = useCallback(async (presetId: string) => {
    if (!uploadedImage?.path) {
      addToast('Please upload an image first', 'error');
      return;
    }

    ensureDisplayDimensions();

    const store = useWorkspaceStore.getState();
    const preset = store.presets.presets[presetId];
    if (!preset) {
      console.error(`Preset "${presetId}" not found in loaded presets:`, Object.keys(store.presets.presets));
      addToast(`Preset "${presetId}" not available`, 'error');
      return;
    }

    await applyPresetToStateImpl(preset);

    // If the preset applies its LUT to the image, convert the working image now
    // and await it. Otherwise detection would run on the raw upload while the
    // reactive conversion effect (which only fires after this handler returns)
    // lags behind — objects would be detected before the LUT is applied. The
    // same call also restores the original if a previous preset had converted.
    await ensureLutWorkingImage(addToast);

    setIsAnalyzing(true);
    clearStaleOverlays();

    try {
      const workingState = useWorkspaceStore.getState();
      const workingPath = workingState.uploadedImage?.path;
      if (!workingPath) {
        addToast('Please upload an image first', 'error');
        return;
      }
      // Resolve the preset's (just-applied) shrink; the server has no mm/px, so
      // pass the pixel-resolved distance explicitly for distance mode.
      const presetShrink = resolveShrink(
        workingState.threshold,
        workingState.calibration.activePixelsPerMm,
      );
      const payload: PresetDetectPayload = {
        image_path: workingPath,
        preset: presetId,
        shrink_mode: presetShrink.shrink_mode,
        shrink_distance_px: presetShrink.shrink_distance_px,
      };

      const { data } = await detectByPreset(payload);

      if (data.success) {
        setDetections(maybeExcludeSides(data.detections));
      } else {
        addToast('Detection failed', 'error');
      }
    } catch (error: unknown) {
      addToast(typeof error === 'string' ? error : 'Failed to run detection with preset', 'error');
    } finally {
      setIsAnalyzing(false);
    }
  }, [uploadedImage, ensureDisplayDimensions, maybeExcludeSides, setIsAnalyzing, setDetections, addToast, clearStaleOverlays]);

  return { handleDetect, handlePreset };
}
