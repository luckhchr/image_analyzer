import { create } from 'zustand';
import type {
  UploadedImage,
  DetectionResult,
  EvaluationConfig,
  ClassificationConfig,
  EvaluationResult,
  PixelSegmentationResult,
  PixelConfig,
  CrackDetectionSettings,
  IntermediateMask,
  CannySettings,
  PostProcessingConfig,
  SAMSettings,
} from '../types/analysis';
import type { ReportTag } from '../types/report';
import type { AnalysisPreset } from '../api/presets';

// --- Threshold detection settings ---
interface ThresholdSettings {
  colorSpace: string;
  lowerH: number;
  lowerS: number;
  lowerV: number;
  upperH: number;
  upperS: number;
  upperV: number;
  minArea: number;
  maxArea: number;
  shrinkFactor: number;
  inverseShrink: boolean;
  /** 'percent' insets by a fraction toward the centroid; 'distance' by a fixed mm/px. */
  shrinkMode: 'percent' | 'distance';
  /** Fixed inset value, interpreted in `shrinkUnit` (mm if ppm available, else px). */
  shrinkDistance: number;
  shrinkUnit: 'px' | 'mm';
}

// --- Exclude sides settings ---
interface ExcludeSidesSettings {
  excludeSides: boolean;
  objectHeightMm: number;
  cameraHeightMm: number;
  cameraOffsetXmm: number;
  cameraOffsetYmm: number;
}

// --- Overlay & classification settings ---
interface OverlaySettings {
  overlayMode: 'avg_rgb' | 'classification';
  overlayOpacity: number;
  showLabels: boolean;
  showSegmentOutlines: boolean;
  showComOverlay: boolean;
  comMetric: string;
  overlayLabelVariable: string;
  /** Per-layer visibility for the surface breakdown (whole / non-crack / crack). */
  showWholeSurface: boolean;
  showNonCrackSurface: boolean;
  showCrackSurface: boolean;
}

// --- Calibration / LUT state ---
interface CalibrationState {
  activeLutId: string | null;
  activeLutData: any[][] | null;
  activeLutName: string;
  activePixelsPerMm: number;
  /** Pixel size of the LUT's calibration image (for resolution-mismatch warnings). */
  lutBaseWidth: number;
  lutBaseHeight: number;
  showCorrected: boolean;
  savedLuts: Array<{ id: string; name: string; created_at?: string; pixels_per_mm?: number }>;
  /** LUT id referenced by the applied preset but no longer present (needs preset update). */
  missingPresetLutId: string | null;
  /**
   * Apply the active LUT to the whole image (backend conversion). When on,
   * the converted image becomes the working image for ALL detection methods
   * and evaluation; segment values are already corrected (no per-segment
   * LUT round-trip, no double correction in reports).
   */
  applyLutToImage: boolean;
  /**
   * View toggle for the main preview while a LUT-converted working image is
   * active: true shows the ORIGINAL image, false (default) shows the
   * corrected one. Only affects display — detection/evaluation always use
   * the working (corrected) image.
   */
  showOriginalImage: boolean;
  /** Original image stashed while a LUT-converted working image is active (for restore). */
  originalUpload: UploadedImage | null;
  originalImagePreview: string | null;
  /** Identifies the current working image as a LUT conversion of `imageUuid` with `lutId`. */
  lutConvertedFor: { imageUuid: string; lutId: string } | null;
}

// --- Preset management ---
interface PresetState {
  categories: { id: string; name: string; preset_count?: number; description?: string }[];
  selectedCategory: string;
  presets: Record<string, AnalysisPreset>;
}

// --- Save preset dialog ---
interface SavePresetDialogState {
  showSaveDialog: boolean;
  presetName: string;
  presetDescription: string;
  editingPresetId: string | null;
}

// --- Zoom & pan ---
interface ZoomPanState {
  zoomLevel: number;
  panOffset: { x: number; y: number };
  isPanning: boolean;
  panStart: { x: number; y: number };
}

// --- Image display dimensions ---
interface DisplayDimensions {
  width: number;
  height: number;
}

// --- Mouse / color sampling ---
interface ColorSampleState {
  mousePosition: { x: number; y: number } | null;
  pixelColor: { r: number; g: number; b: number } | null;
  showColorPicker: boolean;
}

// --- Report collection ---
export interface CollectedEntry {
  id: string;
  label: string;
  timestamp: Date;
  objectCount: number;
  evaluations: EvaluationResult[];
  detections: DetectionResult[];
  tags: ReportTag[];
  images?: { original?: string; evaluated_labeled?: string; evaluated_unlabeled?: string };
}

interface ReportCollectionState {
  runTags: ReportTag[];
  collectedEntries: CollectedEntry[];
}

// --- Full workspace state ---
export interface WorkspaceState {
  // Image upload
  uploadedImage: UploadedImage | null;
  imagePreview: string | null;

  // Detections
  detections: DetectionResult[];
  manualDetections: DetectionResult[];
  isAnalyzing: boolean;

  // Evaluation
  evaluationResults: EvaluationResult[];
  evaluationConfig: EvaluationConfig;
  isEvaluating: boolean;
  evaluationProgress: number;

  // Pixel segmentation
  pixelResults: PixelSegmentationResult[];
  pixelConfig: PixelConfig;
  pixelEvaluationDirty: boolean;
  crackDetection: CrackDetectionSettings;

  // Threshold settings
  threshold: ThresholdSettings;

  // Detection method selection
  detectionMethod: 'threshold' | 'canny' | 'watershed' | 'sam' | 'objects';
  cannySettings: CannySettings;
  samSettings: SAMSettings;
  postProcessing: PostProcessingConfig;
  intermediateMasks: IntermediateMask[];

  // Exclude sides
  excludeSidesCfg: ExcludeSidesSettings;

  // Overlay & classification
  overlay: OverlaySettings;
  classConfigs: string[];
  selectedClassConfig: string;
  activeClassConfig: ClassificationConfig | null;
  showClassEditor: boolean;

  // Calibration / LUT
  calibration: CalibrationState;
  showCalibration: boolean;

  // Presets
  presets: PresetState;
  savePresetDialog: SavePresetDialogState;

  // UI state
  easyMode: boolean;
  activeTab: 'preview' | 'results' | 'evaluation' | 'report';
  manualMode: boolean;

  // Zoom & pan
  zoomPan: ZoomPanState;

  // Display dimensions
  displayDimensions: DisplayDimensions;
  scaledDimensions: DisplayDimensions;

  // Color sampling
  colorSample: ColorSampleState;

  // Report collection
  reportCollection: ReportCollectionState;

  // --- Actions: Image upload ---
  setUploadedImage: (img: UploadedImage | null) => void;
  setImagePreview: (src: string | null) => void;
  clearResultsOnUpload: () => void;

  // --- Actions: Detections ---
  setDetections: (dets: DetectionResult[]) => void;
  setManualDetections: (dets: DetectionResult[]) => void;
  setIsAnalyzing: (v: boolean) => void;

  // --- Actions: Evaluation ---
  setEvaluationResults: (results: EvaluationResult[]) => void;
  setEvaluationConfig: (cfg: EvaluationConfig | ((prev: EvaluationConfig) => EvaluationConfig)) => void;
  setIsEvaluating: (v: boolean) => void;
  setEvaluationProgress: (v: number) => void;

  // --- Actions: Pixel segmentation ---
  setPixelResults: (results: PixelSegmentationResult[]) => void;
  updatePixelConfig: (updates: Partial<PixelConfig>) => void;
  setPixelEvaluationDirty: (v: boolean) => void;
  setCrackDetection: (updates: Partial<CrackDetectionSettings>) => void;

  // --- Actions: Threshold settings ---
  updateThreshold: (updates: Partial<ThresholdSettings>) => void;
  resetThreshold: () => void;

  // --- Actions: Detection method & post-processing ---
  setDetectionMethod: (method: 'threshold' | 'canny' | 'watershed' | 'sam' | 'objects') => void;
  updateCannySettings: (updates: Partial<CannySettings>) => void;
  updateSAMSettings: (updates: Partial<SAMSettings>) => void;
  updatePostProcessing: (updates: Partial<PostProcessingConfig>) => void;
  setIntermediateMasks: (masks: IntermediateMask[]) => void;

  // --- Actions: Exclude sides ---
  updateExcludeSides: (updates: Partial<ExcludeSidesSettings>) => void;

  // --- Actions: Overlay & classification ---
  updateOverlay: (updates: Partial<OverlaySettings>) => void;
  setClassConfigs: (configs: string[]) => void;
  setSelectedClassConfig: (name: string) => void;
  setActiveClassConfig: (cfg: ClassificationConfig | null) => void;
  setShowClassEditor: (v: boolean) => void;

  // --- Actions: Calibration / LUT ---
  setActiveLutId: (id: string | null) => void;
  setMissingPresetLutId: (id: string | null) => void;
  setActiveLutData: (data: unknown) => void;
  setActiveLutName: (name: string) => void;
  setActivePixelsPerMm: (v: number) => void;
  setLutBaseDimensions: (w: number, h: number) => void;
  setShowCorrected: (v: boolean) => void;
  setSavedLuts: (luts: CalibrationState['savedLuts']) => void;
  setShowCalibration: (v: boolean) => void;
  clearActiveLut: () => void;
  setApplyLutToImage: (v: boolean) => void;
  setShowOriginalImage: (v: boolean) => void;
  setLutOriginalImage: (img: UploadedImage | null, preview: string | null) => void;
  setLutConvertedFor: (v: CalibrationState['lutConvertedFor']) => void;
  /** Drop LUT-conversion bookkeeping (called on new upload). */
  resetLutConversion: () => void;

  // --- Actions: Presets ---
  setCategories: (cats: unknown[]) => void;
  setSelectedCategory: (cat: string) => void;
  setPresets: (presets: Record<string, unknown>) => void;

  // --- Actions: Save preset dialog ---
  openSaveDialog: (presetId?: string | null) => void;
  closeSaveDialog: () => void;
  setPresetName: (name: string) => void;
  setPresetDescription: (desc: string) => void;

  // --- Actions: UI state ---
  setEasyMode: (v: boolean) => void;
  setActiveTab: (tab: 'preview' | 'results' | 'evaluation' | 'report') => void;
  setManualMode: (v: boolean) => void;

  // --- Actions: Zoom & pan ---
  setZoomLevel: (v: number) => void;
  setPanOffset: (offset: { x: number; y: number }) => void;
  setIsPanning: (v: boolean) => void;
  setPanStart: (pos: { x: number; y: number }) => void;
  resetZoom: () => void;

  // --- Actions: Display dimensions ---
  setDisplayDimensions: (dims: DisplayDimensions) => void;
  setScaledDimensions: (dims: DisplayDimensions) => void;

  // --- Actions: Color sampling ---
  setMousePosition: (pos: { x: number; y: number } | null) => void;
  setPixelColor: (color: { r: number; g: number; b: number } | null) => void;
  setShowColorPicker: (v: boolean) => void;

  // --- Actions: Report collection ---
  setRunTags: (tags: ReportTag[]) => void;
  addCollectedEntry: (entry: unknown) => void;
  setCollectedEntries: (entries: unknown[]) => void;

  // --- Computed getters ---
  getActiveDetections: () => DetectionResult[];
}

export const defaultThreshold: ThresholdSettings = {
  colorSpace: 'hsl',
  lowerH: 0,
  lowerS: 100,
  lowerV: 100,
  upperH: 360,
  upperS: 100,
  upperV: 100,
  minArea: 100,
  maxArea: 10000000,
  shrinkFactor: 0.0,
  inverseShrink: false,
  shrinkMode: 'percent',
  shrinkDistance: 0,
  shrinkUnit: 'px',
};

export const defaultEvaluationConfig: EvaluationConfig = {
  segmentation_type: 'square_grid',
  segment_size: { width: 50, height: 50 },
  segment_size_unit: 'mm',
  radial_shrink: 0.0,
  circle_diameter: 20,
  circle_spacing: 50,
  circle_border_offset: 20,
  diametral_line_count: 12,
  diametral_angle: 15,
  diametral_segments_per_line: 128,
  min_segment_area: 0,
  min_segment_mode: 'absolute',
  min_segment_percent: 0,
  evaluation_max_mp: null,
};

// Exported defaults double as the canonical key set for the preset/report
// safety-net tests: adding a field here must be mirrored in buildPresetPayload
// and buildReportSettingsSnapshot, which the tests assert by enumerating keys.
export const defaultPixelConfig: PixelConfig = {
  metricVariable: 'L*',
  colormapMode: 'viridis',
  gradientColors: { from: '#0000ff', to: '#ff0000' },
  normalizedView: true,
  histogramBins: 30,
  histogramScope: 'aggregated',
  histogramVariable: 'L*',
};
export const defaultCannySettings: CannySettings = {
  blurKernelSize: 5,
  cannyThreshold1: 50,
  cannyThreshold2: 150,
  apertureSize: 3,
  morphKernelSize: 3,
};
export const defaultSAMSettings: SAMSettings = {
  mode: 'grounded',
  modelName: 'nanosam',
  textPrompt: '',
  confidenceThreshold: 0.25,
  maskThreshold: 0.0,
};
export const defaultPostProcessing: PostProcessingConfig = {
  shapeFilterEnabled: false,
  minCircularity: 0.3,
  minSolidity: 0.5,
  minExtent: 0.3,
  hullCleanupEnabled: false,
  hullTolerancePx: 5,
};
export const defaultExcludeSides: ExcludeSidesSettings = {
  excludeSides: false,
  objectHeightMm: 0,
  cameraHeightMm: 0,
  cameraOffsetXmm: 0,
  cameraOffsetYmm: 0,
};
export const defaultOverlay: OverlaySettings = {
  overlayMode: 'avg_rgb',
  overlayOpacity: 0.5,
  showLabels: true,
  showSegmentOutlines: true,
  showComOverlay: false,
  comMetric: 'L*',
  overlayLabelVariable: 'L*',
  // Whole + crack on by default (the meaningful distinction); non-crack is
  // redundant with whole so it starts hidden and can be toggled in the tab.
  showWholeSurface: true,
  showNonCrackSurface: false,
  showCrackSurface: true,
};

export const useWorkspaceStore = create<WorkspaceState>((set, get) => ({
  // --- Initial state ---
  uploadedImage: null,
  imagePreview: null,

  detections: [],
  manualDetections: [],
  isAnalyzing: false,

  evaluationResults: [],
  evaluationConfig: defaultEvaluationConfig,
  isEvaluating: false,
  evaluationProgress: 0,

  pixelResults: [],
  pixelConfig: { ...defaultPixelConfig, gradientColors: { ...defaultPixelConfig.gradientColors } },
  pixelEvaluationDirty: false,
  crackDetection: { enabled: false, delta: 8, minAreaPx: 500 },

  threshold: { ...defaultThreshold },

  // Detection method & post-processing defaults
  detectionMethod: 'threshold',
  cannySettings: { ...defaultCannySettings },
  samSettings: { ...defaultSAMSettings },
  postProcessing: { ...defaultPostProcessing },
  intermediateMasks: [],
  excludeSidesCfg: { ...defaultExcludeSides },

  overlay: { ...defaultOverlay },
  classConfigs: [],
  selectedClassConfig: 'default',
  activeClassConfig: null,
  showClassEditor: false,

  calibration: {
    activeLutId: null,
    activeLutData: null,
    activeLutName: '',
    activePixelsPerMm: 0,
    lutBaseWidth: 0,
    lutBaseHeight: 0,
    showCorrected: false,
    missingPresetLutId: null,
    savedLuts: [],
    applyLutToImage: false,
    showOriginalImage: false,
    originalUpload: null,
    originalImagePreview: null,
    lutConvertedFor: null,
  },
  showCalibration: false,

  presets: {
    categories: [],
    selectedCategory: 'colors',
    presets: {},
  },
  savePresetDialog: {
    showSaveDialog: false,
    presetName: '',
    presetDescription: '',
    editingPresetId: null,
  },

  easyMode: false,
  activeTab: 'preview',
  manualMode: false,

  zoomPan: {
    zoomLevel: 1,
    panOffset: { x: 0, y: 0 },
    isPanning: false,
    panStart: { x: 0, y: 0 },
  },

  displayDimensions: { width: 0, height: 0 },
  scaledDimensions: { width: 0, height: 0 },

  colorSample: {
    mousePosition: null,
    pixelColor: null,
    showColorPicker: true,
  },

  reportCollection: {
    runTags: [],
    collectedEntries: [],
  },

  // --- Actions: Image upload ---
  setUploadedImage: (img) => set({ uploadedImage: img }),
  setImagePreview: (src) => set({ imagePreview: src }),
  clearResultsOnUpload: () => set({
    detections: [],
    evaluationResults: [],
    manualDetections: [],
    pixelResults: [],
    displayDimensions: { width: 0, height: 0 },
    activeTab: 'preview',
    manualMode: false,
    pixelEvaluationDirty: false,
    intermediateMasks: [],
  }),

  // --- Actions: Detections ---
  setDetections: (dets) => set({ detections: dets }),
  setManualDetections: (dets) => set({ manualDetections: dets }),
  setIsAnalyzing: (v) => set({ isAnalyzing: v }),

  // --- Actions: Evaluation ---
  setEvaluationResults: (results) => set({ evaluationResults: results }),
  setEvaluationConfig: (cfg) => set((state) => ({
    evaluationConfig: typeof cfg === 'function' ? cfg(state.evaluationConfig) : cfg,
  })),
  setIsEvaluating: (v) => set({ isEvaluating: v }),
  setEvaluationProgress: (v) => set({ evaluationProgress: v }),

  // --- Actions: Pixel segmentation ---
  setPixelResults: (results) => set({ pixelResults: results }),
  updatePixelConfig: (updates) => set((state) => ({
    pixelConfig: { ...state.pixelConfig, ...updates },
  })),
  setPixelEvaluationDirty: (v) => set({ pixelEvaluationDirty: v }),
  setCrackDetection: (updates) => set((state) => ({
    crackDetection: { ...state.crackDetection, ...updates },
  })),

  // --- Actions: Threshold settings ---
  updateThreshold: (updates) => set((state) => ({
    threshold: { ...state.threshold, ...updates },
  })),
  resetThreshold: () => set({ threshold: { ...defaultThreshold } }),

  // --- Actions: Detection method & post-processing ---
  setDetectionMethod: (method) => set({ detectionMethod: method }),
  updateCannySettings: (updates) => set((state) => ({
    cannySettings: { ...state.cannySettings, ...updates },
  })),
  updateSAMSettings: (updates) => set((state) => ({
    samSettings: { ...state.samSettings, ...updates },
  })),
  updatePostProcessing: (updates) => set((state) => ({
    postProcessing: { ...state.postProcessing, ...updates },
  })),
  setIntermediateMasks: (masks) => set({ intermediateMasks: masks }),

  // --- Actions: Exclude sides ---
  updateExcludeSides: (updates) => set((state) => ({
    excludeSidesCfg: { ...state.excludeSidesCfg, ...updates },
  })),

  // --- Actions: Overlay & classification ---
  updateOverlay: (updates) => set((state) => ({
    overlay: { ...state.overlay, ...updates },
  })),
  setClassConfigs: (configs) => set({ classConfigs: configs }),
  setSelectedClassConfig: (name) => set({ selectedClassConfig: name }),
  setActiveClassConfig: (cfg) => set({ activeClassConfig: cfg }),
  setShowClassEditor: (v) => set({ showClassEditor: v }),

  // --- Actions: Calibration / LUT ---
  setActiveLutId: (id) => set((state) => ({
    calibration: { ...state.calibration, activeLutId: id },
  })),
  setMissingPresetLutId: (id) => set((state) => ({
    calibration: { ...state.calibration, missingPresetLutId: id },
  })),
  setActiveLutData: (data) => set((state) => ({
    calibration: { ...state.calibration, activeLutData: data as any[][] | null },
  })),
  setActiveLutName: (name) => set((state) => ({
    calibration: { ...state.calibration, activeLutName: name },
  })),
  setActivePixelsPerMm: (v) => set((state) => ({
    calibration: { ...state.calibration, activePixelsPerMm: v },
  })),
  setLutBaseDimensions: (w, h) => set((state) => ({
    calibration: { ...state.calibration, lutBaseWidth: w, lutBaseHeight: h },
  })),
  setShowCorrected: (v) => set((state) => ({
    calibration: { ...state.calibration, showCorrected: v },
  })),
  setSavedLuts: (luts) => set((state) => ({
    calibration: { ...state.calibration, savedLuts: luts },
  })),
  setShowCalibration: (v) => set({ showCalibration: v }),
  clearActiveLut: () => set((state) => ({
    calibration: {
      ...state.calibration,
      activeLutId: null,
      activeLutData: null,
      activeLutName: '',
      activePixelsPerMm: 0,
      lutBaseWidth: 0,
      lutBaseHeight: 0,
      missingPresetLutId: null,
      // Without a LUT the converted working image cannot exist: the restore
      // effect (keyed on activeLutId/applyLutToImage) puts the original back.
      applyLutToImage: false,
    },
  })),
  setApplyLutToImage: (v) => set((state) => ({
    calibration: { ...state.calibration, applyLutToImage: v },
  })),
  setShowOriginalImage: (v) => set((state) => ({
    calibration: { ...state.calibration, showOriginalImage: v },
  })),
  setLutOriginalImage: (img, preview) => set((state) => ({
    calibration: { ...state.calibration, originalUpload: img, originalImagePreview: preview },
  })),
  setLutConvertedFor: (v) => set((state) => ({
    calibration: { ...state.calibration, lutConvertedFor: v },
  })),
  resetLutConversion: () => set((state) => ({
    calibration: {
      ...state.calibration,
      originalUpload: null,
      originalImagePreview: null,
      lutConvertedFor: null,
      showOriginalImage: false,
    },
  })),

  // --- Actions: Presets ---
  setCategories: (cats) => set((state) => ({
    presets: { ...state.presets, categories: cats as PresetState['categories'] },
  })),
  setSelectedCategory: (cat) => set((state) => ({
    presets: { ...state.presets, selectedCategory: cat },
  })),
  setPresets: (presets) => set((state) => ({
    presets: { ...state.presets, presets: presets as PresetState['presets'] },
  })),

  // --- Actions: Save preset dialog ---
  openSaveDialog: (presetId = null) => set({
    savePresetDialog: {
      showSaveDialog: true,
      presetName: '',
      presetDescription: '',
      editingPresetId: presetId,
    },
  }),
  closeSaveDialog: () => set({
    savePresetDialog: {
      showSaveDialog: false,
      presetName: '',
      presetDescription: '',
      editingPresetId: null,
    },
  }),
  setPresetName: (name) => set((state) => ({
    savePresetDialog: { ...state.savePresetDialog, presetName: name },
  })),
  setPresetDescription: (desc) => set((state) => ({
    savePresetDialog: { ...state.savePresetDialog, presetDescription: desc },
  })),

  // --- Actions: UI state ---
  setEasyMode: (v) => set({ easyMode: v }),
  setActiveTab: (tab) => set({ activeTab: tab }),
  setManualMode: (v) => set({ manualMode: v }),

  // --- Actions: Zoom & pan ---
  setZoomLevel: (v) => set((state) => ({
    zoomPan: { ...state.zoomPan, zoomLevel: v },
  })),
  setPanOffset: (offset) => set((state) => ({
    zoomPan: { ...state.zoomPan, panOffset: offset },
  })),
  setIsPanning: (v) => set((state) => ({
    zoomPan: { ...state.zoomPan, isPanning: v },
  })),
  setPanStart: (pos) => set((state) => ({
    zoomPan: { ...state.zoomPan, panStart: pos },
  })),
  resetZoom: () => set({
    zoomPan: { zoomLevel: 1, panOffset: { x: 0, y: 0 }, isPanning: false, panStart: { x: 0, y: 0 } },
  }),

  // --- Actions: Display dimensions ---
  setDisplayDimensions: (dims) => set({ displayDimensions: dims }),
  setScaledDimensions: (dims) => set({ scaledDimensions: dims }),

  // --- Actions: Color sampling ---
  setMousePosition: (pos) => set((state) => ({
    colorSample: { ...state.colorSample, mousePosition: pos },
  })),
  setPixelColor: (color) => set((state) => ({
    colorSample: { ...state.colorSample, pixelColor: color },
  })),
  setShowColorPicker: (v) => set((state) => ({
    colorSample: { ...state.colorSample, showColorPicker: v },
  })),

  // --- Actions: Report collection ---
  setRunTags: (tags) => set((state) => ({
    reportCollection: { ...state.reportCollection, runTags: tags },
  })),
  addCollectedEntry: (entry) => set((state) => ({
    reportCollection: {
      ...state.reportCollection,
      collectedEntries: [...state.reportCollection.collectedEntries, entry as CollectedEntry],
    },
  })),
  setCollectedEntries: (entries) => set((state) => ({
    reportCollection: { ...state.reportCollection, collectedEntries: entries as CollectedEntry[] },
  })),

  // --- Computed getters ---
  getActiveDetections: () => {
    const state = get();
    return state.manualMode ? state.manualDetections : state.detections;
  },
}));
