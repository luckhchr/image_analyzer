import { useCallback, useEffect } from 'react';
import type { AnalysisPreset } from '../api';
import { getCategories, getPresets, savePreset, updatePreset, deletePreset } from '../api';
import { useWorkspaceStore, type WorkspaceState } from '../stores/workspaceStore';
import { buildPresetPayload } from '../utils/presetPayload';
import type { ToastFn } from '../components/common/Toast';

interface UsePresetsOptions {
  addToast: ToastFn;
}

/**
 * Prefixes backend preset IDs with category (e.g. "colors_small_cakes_hsl").
 */
function prefixPresetId(category: string, id: string): string {
  return `${category}_${id}`;
}

/**
 * Strips category prefix from a prefixed ID.
 */
function stripPrefix(prefixedId: string, category: string): string {
  const re = new RegExp(`^${category}_`);
  return prefixedId.replace(re, '');
}

export function usePresets({ addToast }: UsePresetsOptions) {
  const categories = useWorkspaceStore((s: WorkspaceState) => s.presets.categories);
  const selectedCategory = useWorkspaceStore((s: WorkspaceState) => s.presets.selectedCategory);
  const presets = useWorkspaceStore((s: WorkspaceState) => s.presets.presets);
  const setCategories = useWorkspaceStore((s: WorkspaceState) => s.setCategories);
  const setSelectedCategory = useWorkspaceStore((s: WorkspaceState) => s.setSelectedCategory);
  const setPresets = useWorkspaceStore((s: WorkspaceState) => s.setPresets);

  // Load categories on mount
  useEffect(() => {
    getCategories().then(r => {
      if (r.data.success) {
        setCategories(r.data.categories || []);
      }
    }).catch(() => {});
  }, [setCategories]);

  /** Reload presets for a category, prefixing IDs with the category name. */
  const reloadPresets = useCallback(async (category: string) => {
    try {
      const { data } = await getPresets(category);
      if (data.success) {
        const prefixed: Record<string, AnalysisPreset> = {};
        Object.entries(data.presets || {}).forEach(([id, preset]) => {
          prefixed[prefixPresetId(category, id)] = preset;
        });
        setPresets(prefixed);
      }
    } catch (err) {
      console.error('Failed to load presets:', err);
    }
  }, [setPresets]);

  const handleCategoryChange = useCallback(async (e: React.ChangeEvent<HTMLSelectElement>) => {
    const newCategory = e.target.value;
    setSelectedCategory(newCategory);
    useWorkspaceStore.getState().closeSaveDialog();
    await reloadPresets(newCategory);
  }, [setSelectedCategory, reloadPresets]);

  const handleSavePreset = useCallback(async () => {
    const store = useWorkspaceStore.getState();
    const { presetName, presetDescription, editingPresetId } = store.savePresetDialog;

    if (!presetName.trim()) {
      addToast('Please enter a preset name', 'error');
      return;
    }

    // Strip category prefix from editingPresetId for backend call
    const backendPresetId = editingPresetId
      ? stripPrefix(editingPresetId, selectedCategory)
      : null;

    // Pure, testable payload builder (see utils/presetPayload.ts + the
    // presetPayload.test.ts safety-net that every setting is captured).
    const payload = buildPresetPayload(store, {
      category: selectedCategory,
      name: presetName,
      description: presetDescription,
      presetId: backendPresetId,
    });

    try {
      const { data } = backendPresetId
        ? await updatePreset(selectedCategory, backendPresetId, payload)
        : await savePreset(payload);

      if (data.success) {
        addToast(`Preset "${presetName}" ${backendPresetId ? 'updated' : 'saved'} successfully!`, 'success');

        // Reload presets for this category
        const { data: reloadData } = await getPresets(selectedCategory);
        if (reloadData.success) {
          const prefixed: Record<string, AnalysisPreset> = {};
          Object.entries(reloadData.presets || {}).forEach(([id, preset]) => {
            prefixed[prefixPresetId(selectedCategory, id)] = preset;
          });
          setPresets(prefixed);

          // Reload the saved preset into current UI state so settings reflect immediately
          const savedPresetId = backendPresetId || presetName.toLowerCase().replace(/\s+/g, '_');
          const reloadedPreset = reloadData.presets?.[savedPresetId];
          if (reloadedPreset) {
            await applyPresetToState(reloadedPreset);
          }
        }

        store.closeSaveDialog();
      }
    } catch (error: unknown) {
      console.error('Failed to save preset:', error);
      addToast(typeof error === 'string' ? error : 'Failed to save preset', 'error');
    }
  }, [selectedCategory, setPresets, addToast]);

  const handleDeletePreset = useCallback(async (presetId: string) => {
    if (!confirm('Are you sure you want to delete this preset? This cannot be undone.')) return;

    // Strip category prefix for backend call
    const backendPresetId = stripPrefix(presetId, selectedCategory);

    try {
      const { data } = await deletePreset(selectedCategory, backendPresetId);
      if (data.success) {
        addToast('Preset deleted successfully', 'success');
        const store = useWorkspaceStore.getState();
        store.closeSaveDialog();

        // Reload presets to update the UI
        await reloadPresets(selectedCategory);
      }
    } catch (error: unknown) {
      addToast(typeof error === 'string' ? error : 'Failed to delete preset', 'error');
    }
  }, [selectedCategory, setPresets, addToast, reloadPresets]);

  return {
    categories,
    selectedCategory,
    presets,
    handleCategoryChange,
    handleSavePreset,
    handleDeletePreset,
    reloadPresets,
  };
}

/** Apply a preset object to current UI state (detection + evaluation + overlay settings). */
export async function applyPresetToState(preset: any): Promise<void> {
  const store = useWorkspaceStore.getState();

  // Threshold settings
  store.updateThreshold({
    colorSpace: preset.color_space,
    lowerH: preset.lower_threshold[0],
    lowerS: preset.lower_threshold[1],
    lowerV: preset.lower_threshold[2],
    upperH: preset.upper_threshold[0],
    upperS: preset.upper_threshold[1],
    upperV: preset.upper_threshold[2],
    minArea: preset.min_area,
    maxArea: preset.max_area,
    shrinkFactor: preset.shrink_factor || 0.0,
    inverseShrink: !!preset.inverse_shrink,
    shrinkMode: preset.shrink_mode === 'distance' ? 'distance' : 'percent',
    shrinkDistance: preset.shrink_distance || 0,
    shrinkUnit: preset.shrink_unit === 'mm' ? 'mm' : 'px',
  });

  // Exclude sides settings from preset (match inline behavior)
  store.updateExcludeSides({ excludeSides: !!preset.exclude_sides });
  store.updateExcludeSides({ objectHeightMm: preset.object_height_mm || 0 });
  store.updateExcludeSides({ cameraHeightMm: preset.camera_height_mm || 0 });
  store.updateExcludeSides({ cameraOffsetXmm: preset.camera_offset_x_mm || 0 });
  store.updateExcludeSides({ cameraOffsetYmm: preset.camera_offset_y_mm || 0 });

  // Detection method & settings (new)
  if (preset.detection_method) {
    // Legacy presets may still carry the old 'yolo' method key
    const method = (preset.detection_method as string) === 'yolo' ? 'objects' : preset.detection_method;
    store.setDetectionMethod(method);
  }
  if (preset.canny_settings) {
    const cs = preset.canny_settings;
    store.updateCannySettings({
      blurKernelSize: cs.blur_kernel_size ?? 5,
      cannyThreshold1: cs.canny_threshold1 ?? 50,
      cannyThreshold2: cs.canny_threshold2 ?? 150,
      apertureSize: cs.aperture_size ?? 3,
      morphKernelSize: cs.morph_kernel_size ?? 3,
    });
  }
  if (preset.post_processing) {
    const pp = preset.post_processing;
    store.updatePostProcessing({
      shapeFilterEnabled: pp.shape_filter_enabled ?? false,
      minCircularity: pp.min_circularity ?? 0.3,
      minSolidity: pp.min_solidity ?? 0.5,
      minExtent: pp.min_extent ?? 0.3,
      hullCleanupEnabled: pp.hull_cleanup_enabled ?? false,
      hullTolerancePx: pp.hull_tolerance_px ?? 5,
    });
  }

  // Evaluation defaults
  const defaults = preset.evaluation_defaults;
  if (defaults) {
    if (defaults.segmentation_type) {
      store.setEvaluationConfig((prev: any) => ({ ...prev, segmentation_type: defaults.segmentation_type }));
    }
    if (defaults.segment_size) {
      store.setEvaluationConfig((prev: any) => ({ ...prev, segment_size: defaults.segment_size }));
    }
    if (defaults.segment_size_unit) {
      store.setEvaluationConfig((prev: any) => ({ ...prev, segment_size_unit: defaults.segment_size_unit }));
    }
    // All evaluation settings (single batched update; missing keys keep current values)
    const evalUpdates: Record<string, unknown> = {};
    if (defaults.radial_shrink !== undefined) evalUpdates.radial_shrink = defaults.radial_shrink;
    if (defaults.circle_diameter !== undefined) evalUpdates.circle_diameter = defaults.circle_diameter;
    if (defaults.circle_spacing !== undefined) evalUpdates.circle_spacing = defaults.circle_spacing;
    if (defaults.circle_border_offset !== undefined) evalUpdates.circle_border_offset = defaults.circle_border_offset;
    if (defaults.diametral_line_count !== undefined) evalUpdates.diametral_line_count = defaults.diametral_line_count;
    if (defaults.diametral_angle !== undefined) evalUpdates.diametral_angle = defaults.diametral_angle;
    if (defaults.diametral_segments_per_line !== undefined) evalUpdates.diametral_segments_per_line = defaults.diametral_segments_per_line;
    if (defaults.min_segment_area !== undefined) evalUpdates.min_segment_area = defaults.min_segment_area;
    if (defaults.min_segment_mode !== undefined) evalUpdates.min_segment_mode = defaults.min_segment_mode;
    if (defaults.min_segment_percent !== undefined) evalUpdates.min_segment_percent = defaults.min_segment_percent;
    if (defaults.evaluation_max_mp !== undefined) evalUpdates.evaluation_max_mp = defaults.evaluation_max_mp ?? null;
    if (Object.keys(evalUpdates).length > 0) {
      store.setEvaluationConfig((prev: any) => ({ ...prev, ...evalUpdates }));
    }
    if (defaults.overlay_mode) {
      store.updateOverlay({ overlayMode: defaults.overlay_mode });
    }
    if (defaults.overlay_opacity !== undefined) {
      store.updateOverlay({ overlayOpacity: defaults.overlay_opacity });
    }
    if (defaults.show_labels !== undefined) {
      store.updateOverlay({ showLabels: defaults.show_labels });
    }
    if (defaults.overlay_label_variable) {
      store.updateOverlay({ overlayLabelVariable: defaults.overlay_label_variable });
    }
    // Overlay extras (outlines / CoM overlay / CoM metric)
    const overlayUpdates: Record<string, unknown> = {};
    if (defaults.overlay_show_segment_outlines !== undefined) overlayUpdates.showSegmentOutlines = defaults.overlay_show_segment_outlines;
    if (defaults.overlay_show_com_overlay !== undefined) overlayUpdates.showComOverlay = defaults.overlay_show_com_overlay;
    if (defaults.overlay_com_metric !== undefined) overlayUpdates.comMetric = defaults.overlay_com_metric;
    if (Object.keys(overlayUpdates).length > 0) {
      store.updateOverlay(overlayUpdates);
    }
    // SAM settings
    if (preset.sam_settings) {
      const ss = preset.sam_settings;
      store.updateSAMSettings({
        mode: (ss.mode as any) ?? 'grounded',
        modelName: ss.model_name ?? 'nanosam',
        textPrompt: ss.text_prompt ?? '',
        confidenceThreshold: ss.confidence_threshold ?? 0.25,
        maskThreshold: ss.mask_threshold ?? 0.0,
      });
    }
    // Pixel / histogram settings
    if (preset.pixel_config) {
      const pc = preset.pixel_config;
      store.updatePixelConfig({
        metricVariable: pc.metric_variable,
        colormapMode: (pc.colormap_mode as any) ?? 'viridis',
        gradientColors: { from: pc.gradient_from ?? '#0000ff', to: pc.gradient_to ?? '#ff0000' },
        normalizedView: pc.normalized_view ?? true,
        histogramBins: pc.histogram_bins ?? 30,
        histogramScope: (pc.histogram_scope as any) ?? 'aggregated',
        histogramVariable: pc.histogram_variable ?? 'L*',
      });
    }
    if (defaults.classification_config) {
      store.setSelectedClassConfig(defaults.classification_config);
      // Load activeClassConfig directly so it's available immediately for evaluation
      try {
        const { getClassificationConfig } = await import('../api/classify');
        const { data } = await getClassificationConfig(defaults.classification_config);
        if (data.success) {
          store.setActiveClassConfig({
            ...data.config,
            default_overlay_opacity: data.config.default_overlay_opacity ?? 0.5,
            default_segmentation_type: data.config.default_segmentation_type ?? 'square_grid',
          });
        }
      } catch { /* Config not found, useEffect will retry */ }
    }
    if (defaults.lut_id) {
      try {
        const { getLut } = await import('../api');
        const { data } = await getLut(defaults.lut_id);
        if (data.success) {
          store.setActiveLutId(defaults.lut_id);
          store.setActiveLutData(data.lut.lut);
          store.setActiveLutName(data.lut.metadata?.name || defaults.lut_id);
          store.setActivePixelsPerMm(data.lut.metadata?.pixels_per_mm || 0);
          store.setLutBaseDimensions(data.lut.metadata?.base_image_width || 0, data.lut.metadata?.base_image_height || 0);
          store.setMissingPresetLutId(null);
        } else {
          store.setMissingPresetLutId(defaults.lut_id);
        }
      } catch {
        // LUT no longer exists — flag it so the UI can suggest updating the preset
        store.setMissingPresetLutId(defaults.lut_id);
      }
    } else {
      store.setMissingPresetLutId(null);
    }
    if (defaults.show_corrected !== undefined) {
      store.setShowCorrected(defaults.show_corrected);
    }
    if (defaults.apply_lut_to_image !== undefined) {
      // The conversion effect reacts to this (needs the LUT above to be loaded
      // first, which it is: lut_id is restored earlier in this function).
      store.setApplyLutToImage(!!defaults.apply_lut_to_image);
    }
  }
}
