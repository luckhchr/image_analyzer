import React, { useRef, useEffect, useCallback, useState, useMemo } from 'react';
import { useTranslation } from 'react-i18next';
import {
  Settings, Sun, Moon, LogOut, FolderUp, Search, Image as ImageIcon,
  BarChart3, Microscope, FileText,
} from 'lucide-react';
import { ColorCheckerPanel } from '../calibration/ColorCheckerPanel';
import { useTheme } from '../../stores/themeStore';
import { useWorkspaceStore, type WorkspaceState } from '../../stores/workspaceStore';
import { useImageUpload } from '../../hooks/useImageUpload';
import { useLutImageConversion } from '../../hooks/useLutImageConversion';
import { usePresets } from '../../hooks/usePresets';
import { useDetection } from '../../hooks/useDetection';
import { useZoomPan } from '../../hooks/useZoomPan';
import { useEvaluationEngine } from '../../hooks/useEvaluationEngine';
import { usePixelSegmentation } from '../../hooks/usePixelSegmentation';
import { useManualROI } from './ManualROIEditor';
import type { ManualROIResult } from './ManualROIEditor';
import type { DetectionResult, PixelSegmentationResult } from '../../types/analysis';
import {
  getCategories, getPresets, AnalysisPreset,
  getClassificationConfigs, getClassificationConfig, updateClassificationConfig,
  getLuts, getLut,
} from '../../api';
import { ResultsTabContent } from '../results/ResultsTabContent';
import { computeCentersOfMass } from '../../utils/evaluation';
import { ColorInfoTooltip } from './overlays/ColorInfoTooltip';
import { PreviewToolbar } from './overlays/PreviewToolbar';
import { DetectionOverlayLayer } from './overlays/DetectionOverlayLayer';
import { SegmentOverlaySVG } from './overlays/SegmentOverlaySVG';
import { PixelHeatmapOverlay } from './overlays/PixelHeatmapOverlay';
import { CrackRegionOverlay } from './overlays/CrackRegionOverlay';
import { HeatmapLegend } from './overlays/HeatmapLegend';
import { EvaluationProgressOverlay } from './overlays/EvaluationProgressOverlay';
import { ThresholdControls } from '../detection/ThresholdControls';
import { IntermediateMasksViewer } from '../detection/IntermediateMasksViewer';
import { PresetBrowser } from '../detection/PresetBrowser';
import { RunLabelTile } from '../detection/RunLabelTile';
import { EvaluationTab as EvaluationTabComponent } from '../detection/EvaluationTab';
import { ReportGenerator } from '../reports/ReportGenerator';
import type { CollectedEntry, CapturedImages } from '../reports/ReportGenerator';
import { SavePresetDialog } from '../detection/SavePresetDialog';
import { ClassRulesEditor } from '../detection/ClassRulesEditor';
import { rgbToHsl, labToChroma, labToHue, rgbToLab } from '../../utils/color';
import { valueToColor } from '../../utils/colormap';
import { isPointInPolygon } from '../../utils/geometry';
import { useClassification } from '../../hooks/useClassification';
import { computeSegmentFillColor } from '../../utils/segmentFill';
import { drawOverlays, CanvasOverlayConfig } from '../../utils/canvasOverlay';
import { useToast, ToastContainer } from '../common/Toast';
import { logout as doLogout, checkAuth } from '../../api/auth';
import { useUserSettingsStore } from '../../stores/userSettingsStore';
import { UserProfile } from '../common/UserProfile';


export function ImageWorkspace() {
  const { t, i18n: localI18n } = useTranslation('workspace');
  const [lang, setLang] = useState(localI18n.language === 'de' ? 'de' : 'en');

  const switchLanguage = (lng: string) => {
    localI18n.changeLanguage(lng);
    setLang(lng);
  };

  const { theme, toggleTheme } = useTheme();
  const { toasts, addToast } = useToast();

  // Auth state
  const [username, setUsername] = useState<string | null>(null);
  const [isAdmin, setIsAdmin] = useState(false);
  const [showProfile, setShowProfile] = useState(false);

  // User settings
  const { settings } = useUserSettingsStore();

  useEffect(() => {
    checkAuth().then((status) => {
      if (status.authenticated && status.username) {
        setUsername(status.username);
        setIsAdmin(!!status.isAdmin);
      }
    }).catch(() => {});
  }, []);

  const handleLogout = async () => {
    await doLogout();
    window.location.href = '/login';
  };

  // Apply theme from settings when it changes
  useEffect(() => {
    if (settings.theme) {
      document.documentElement.setAttribute('data-theme', settings.theme);
    }
  }, [settings.theme]);

  // DOM refs (declared early so hooks can reference them)
  const imageRef = useRef<HTMLImageElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const hiddenImageRef = useRef<HTMLImageElement>(null);

  // Image upload state → workspaceStore
  const uploadedImage = useWorkspaceStore((s: WorkspaceState) => s.uploadedImage);
  const imagePreview = useWorkspaceStore((s: WorkspaceState) => s.imagePreview);
  const lutOriginalPreview = useWorkspaceStore((s: WorkspaceState) => s.calibration.originalImagePreview);
  const lutShowOriginal = useWorkspaceStore((s: WorkspaceState) => s.calibration.showOriginalImage);
  const lutAppliedToImage = useWorkspaceStore((s: WorkspaceState) => s.calibration.applyLutToImage);
  const setLutShowOriginal = useWorkspaceStore((s: WorkspaceState) => s.setShowOriginalImage);
  const setLutApplyToImage = useWorkspaceStore((s: WorkspaceState) => s.setApplyLutToImage);
  const lutOriginalUpload = useWorkspaceStore((s: WorkspaceState) => s.calibration.originalUpload);
  const lutConvertedFor = useWorkspaceStore((s: WorkspaceState) => s.calibration.lutConvertedFor);

  // The hidden sampling img + all detection/evaluation always use the working
  // image (= imagePreview). The visible img may show the original instead
  // (view toggle) when a LUT-converted working image is active.
  const displayPreview: string | undefined =
    (lutAppliedToImage && lutShowOriginal && lutOriginalPreview ? lutOriginalPreview : imagePreview) ?? undefined;

  // The "Upload Image" panel describes the image the user actually uploaded.
  // When a LUT-converted working image is active, keep showing the original
  // file (name/size/format) instead of the derived __lut_ copy.
  const displayUpload = (lutConvertedFor && lutOriginalUpload) ? lutOriginalUpload : uploadedImage;

  // Image upload hook
  const { handleFileUpload } = useImageUpload({ addToast });

  // Keep the LUT-converted working image in sync with the settings
  useLutImageConversion(addToast);

  // Presets hook (handles category change, save/delete presets)
  const presetHook = usePresets({ addToast });

  // Detection hook (threshold + preset detection with side exclusion)
  const { handleDetect: detectFromHook, handlePreset: presetDetectFromHook } = useDetection({ addToast, imageRef });

  // Detection state → workspaceStore
  const detections = useWorkspaceStore((s: WorkspaceState) => s.detections);
  const isAnalyzing = useWorkspaceStore((s: WorkspaceState) => s.isAnalyzing);

  // Evaluation state → workspaceStore
  const isEvaluating = useWorkspaceStore((s: WorkspaceState) => s.isEvaluating);
  const evaluationProgress = useWorkspaceStore((s: WorkspaceState) => s.evaluationProgress);

  // Threshold settings → workspaceStore (individual selectors for existing JSX compatibility)
  const threshold = useWorkspaceStore((s: WorkspaceState) => s.threshold);
  const colorSpace = threshold.colorSpace;
  const lowerH = threshold.lowerH;
  const lowerS = threshold.lowerS;
  const lowerV = threshold.lowerV;
  const upperH = threshold.upperH;
  const upperS = threshold.upperS;
  const upperV = threshold.upperV;
  const minArea = threshold.minArea;
  const maxArea = threshold.maxArea;
  const shrinkFactor = threshold.shrinkFactor;
  const inverseShrink = threshold.inverseShrink;
  const shrinkMode = threshold.shrinkMode;
  const shrinkDistance = threshold.shrinkDistance;
  const shrinkUnit = threshold.shrinkUnit;
  const updateThreshold = useWorkspaceStore((s: WorkspaceState) => s.updateThreshold);

  // Threshold setters (thin wrappers for child component compatibility)
  const setColorSpace = (v: string) => updateThreshold({ colorSpace: v });
  const setLowerH = (v: number) => updateThreshold({ lowerH: v });
  const setLowerS = (v: number) => updateThreshold({ lowerS: v });
  const setLowerV = (v: number) => updateThreshold({ lowerV: v });
  const setUpperH = (v: number) => updateThreshold({ upperH: v });
  const setUpperS = (v: number) => updateThreshold({ upperS: v });
  const setUpperV = (v: number) => updateThreshold({ upperV: v });
  const setMinArea = (v: number) => updateThreshold({ minArea: v });
  const setMaxArea = (v: number) => updateThreshold({ maxArea: v });
  const setShrinkFactor = (v: number) => updateThreshold({ shrinkFactor: v });
  const setInverseShrink = (v: boolean) => updateThreshold({ inverseShrink: v });
  const setShrinkMode = (v: 'percent' | 'distance') => updateThreshold({ shrinkMode: v });
  const setShrinkDistance = (v: number) => updateThreshold({ shrinkDistance: v });
  const setShrinkUnit = (v: 'px' | 'mm') => updateThreshold({ shrinkUnit: v });

  // Easy mode toggle → workspaceStore
  const easyMode = useWorkspaceStore((s: WorkspaceState) => s.easyMode);
  const setEasyMode = useWorkspaceStore((s: WorkspaceState) => s.setEasyMode);

  // Run label tags & collected entries → workspaceStore
  const runTags = useWorkspaceStore((s: WorkspaceState) => s.reportCollection.runTags);
  const setRunTags = useWorkspaceStore((s: WorkspaceState) => s.setRunTags);
  const collectedEntries = useWorkspaceStore((s: WorkspaceState) => s.reportCollection.collectedEntries);
  const addCollectedEntry = useWorkspaceStore((s: WorkspaceState) => s.addCollectedEntry);

  // Exclude sides settings → workspaceStore
  const excludeSidesCfg = useWorkspaceStore((s: WorkspaceState) => s.excludeSidesCfg);
  const excludeSides = excludeSidesCfg.excludeSides;
  const objectHeightMm = excludeSidesCfg.objectHeightMm;
  const cameraHeightMm = excludeSidesCfg.cameraHeightMm;
  const cameraOffsetXmm = excludeSidesCfg.cameraOffsetXmm;
  const cameraOffsetYmm = excludeSidesCfg.cameraOffsetYmm;
  const updateExcludeSides = useWorkspaceStore((s: WorkspaceState) => s.updateExcludeSides);

  // Exclude sides setters (thin wrappers for child component compatibility)
  const setExcludeSides = (v: boolean) => updateExcludeSides({ excludeSides: v });
  const setObjectHeightMm = (v: number) => updateExcludeSides({ objectHeightMm: v });
  const setCameraHeightMm = (v: number) => updateExcludeSides({ cameraHeightMm: v });
  const setCameraOffsetXmm = (v: number) => updateExcludeSides({ cameraOffsetXmm: v });
  const setCameraOffsetYmm = (v: number) => updateExcludeSides({ cameraOffsetYmm: v });

  // Detection method & post-processing → workspaceStore
  const detectionMethod = useWorkspaceStore((s: WorkspaceState) => s.detectionMethod);
  const setDetectionMethod = useWorkspaceStore((s: WorkspaceState) => s.setDetectionMethod);
  const cannySettings = useWorkspaceStore((s: WorkspaceState) => s.cannySettings);
  const updateCannySettings = useWorkspaceStore((s: WorkspaceState) => s.updateCannySettings);
  const postProcessing = useWorkspaceStore((s: WorkspaceState) => s.postProcessing);
  const updatePostProcessing = useWorkspaceStore((s: WorkspaceState) => s.updatePostProcessing);
  const intermediateMasks = useWorkspaceStore((s: WorkspaceState) => s.intermediateMasks);

  // SAM settings → workspaceStore
  const samSettings = useWorkspaceStore((s: WorkspaceState) => s.samSettings);
  const updateSAMSettings = useWorkspaceStore((s: WorkspaceState) => s.updateSAMSettings);

  // Thin wrappers for canny settings
  const setCannyBlurKernelSize = (v: number) => updateCannySettings({ blurKernelSize: v });
  const setCannyThreshold1 = (v: number) => updateCannySettings({ cannyThreshold1: v });
  const setCannyThreshold2 = (v: number) => updateCannySettings({ cannyThreshold2: v });
  const setCannyApertureSize = (v: number) => updateCannySettings({ apertureSize: v });
  const setCannyMorphKernelSize = (v: number) => updateCannySettings({ morphKernelSize: v });

  // Thin wrappers for post-processing
  const setPpShapeFilterEnabled = (v: boolean) => updatePostProcessing({ shapeFilterEnabled: v });
  const setPpMinCircularity = (v: number) => updatePostProcessing({ minCircularity: v });
  const setPpMinSolidity = (v: number) => updatePostProcessing({ minSolidity: v });
  const setPpMinExtent = (v: number) => updatePostProcessing({ minExtent: v });
  const setPpHullCleanupEnabled = (v: boolean) => updatePostProcessing({ hullCleanupEnabled: v });
  const setPpHullTolerancePx = (v: number) => updatePostProcessing({ hullTolerancePx: v });

  // Compliance mode is active when any PP or intermediate mask capture is enabled
  const complianceMode = postProcessing.shapeFilterEnabled || postProcessing.hullCleanupEnabled;
  const setComplianceMode = (v: boolean) => {
    if (v && !complianceMode) {
      updatePostProcessing({ shapeFilterEnabled: true });
    } else if (!v && complianceMode) {
      updatePostProcessing({ shapeFilterEnabled: false, hullCleanupEnabled: false });
    }
  };

  // Presets from config → workspaceStore
  const categories = useWorkspaceStore((s: WorkspaceState) => s.presets.categories);
  const selectedCategory = useWorkspaceStore((s: WorkspaceState) => s.presets.selectedCategory);
  const presets = useWorkspaceStore((s: WorkspaceState) => s.presets.presets);
  const setCategories = useWorkspaceStore((s: WorkspaceState) => s.setCategories);
  const setSelectedCategory = useWorkspaceStore((s: WorkspaceState) => s.setSelectedCategory);
  const setPresets = useWorkspaceStore((s: WorkspaceState) => s.setPresets);

  // Save preset dialog state → workspaceStore
  const savePresetDialog = useWorkspaceStore((s: WorkspaceState) => s.savePresetDialog);
  const showSaveDialog = savePresetDialog.showSaveDialog;
  const presetName = savePresetDialog.presetName;
  const presetDescription = savePresetDialog.presetDescription;
  const editingPresetId = savePresetDialog.editingPresetId;
  const openSaveDialog = useWorkspaceStore((s: WorkspaceState) => s.openSaveDialog);
  const closeSaveDialog = useWorkspaceStore((s: WorkspaceState) => s.closeSaveDialog);
  const setPresetName = useWorkspaceStore((s: WorkspaceState) => s.setPresetName);
  const setPresetDescription = useWorkspaceStore((s: WorkspaceState) => s.setPresetDescription);

  // Standalone setter for editingPresetId (used by EvaluationTab without opening dialog)
  const setEditingPresetId = (id: string | null) => {
    useWorkspaceStore.setState(state => ({
      savePresetDialog: { ...state.savePresetDialog, editingPresetId: id }
    }));
  };

  // Tab state → workspaceStore
  const activeTab = useWorkspaceStore((s: WorkspaceState) => s.activeTab);
  const setActiveTab = useWorkspaceStore((s: WorkspaceState) => s.setActiveTab);

  // Mouse tracking and color info → workspaceStore
  const colorSample = useWorkspaceStore((s: WorkspaceState) => s.colorSample);
  const mousePosition = colorSample.mousePosition;
  const pixelColor = colorSample.pixelColor;
  const showColorPicker = colorSample.showColorPicker;
  const setMousePosition = useWorkspaceStore((s: WorkspaceState) => s.setMousePosition);
  const setPixelColor = useWorkspaceStore((s: WorkspaceState) => s.setPixelColor);
  const setShowColorPicker = useWorkspaceStore((s: WorkspaceState) => s.setShowColorPicker);

  // Image display dimensions → workspaceStore
  const displayDimensions = useWorkspaceStore((s: WorkspaceState) => s.displayDimensions);
  const scaledDimensions = useWorkspaceStore((s: WorkspaceState) => s.scaledDimensions);
  const setDisplayDimensions = useWorkspaceStore((s: WorkspaceState) => s.setDisplayDimensions);
  const setScaledDimensions = useWorkspaceStore((s: WorkspaceState) => s.setScaledDimensions);


  // Evaluation state → workspaceStore
  const evaluationResults = useWorkspaceStore((s: WorkspaceState) => s.evaluationResults);
  const evaluationConfig = useWorkspaceStore((s: WorkspaceState) => s.evaluationConfig);
  const setEvaluationResults = useWorkspaceStore((s: WorkspaceState) => s.setEvaluationResults);
  const setEvaluationConfig = useWorkspaceStore((s: WorkspaceState) => s.setEvaluationConfig);

  // Pixel segmentation state → workspaceStore
  const pixelResults = useWorkspaceStore((s: WorkspaceState) => s.pixelResults);
  const pixelConfig = useWorkspaceStore((s: WorkspaceState) => s.pixelConfig);
  const pixelEvaluationDirty = useWorkspaceStore((s: WorkspaceState) => s.pixelEvaluationDirty);
  const updatePixelConfig = useWorkspaceStore((s: WorkspaceState) => s.updatePixelConfig);
  const setPixelEvaluationDirty = useWorkspaceStore((s: WorkspaceState) => s.setPixelEvaluationDirty);
  const crackDetection = useWorkspaceStore((s: WorkspaceState) => s.crackDetection);
  const setCrackDetection = useWorkspaceStore((s: WorkspaceState) => s.setCrackDetection);

  // Classification & overlay state → workspaceStore
  const overlay = useWorkspaceStore((s: WorkspaceState) => s.overlay);
  const overlayMode = overlay.overlayMode;
  const overlayOpacity = overlay.overlayOpacity;
  const showLabels = overlay.showLabels;
  const showSegmentOutlines = overlay.showSegmentOutlines;
  const showComOverlay = overlay.showComOverlay;
  const comMetric = overlay.comMetric;
  const overlayLabelVariable = overlay.overlayLabelVariable;
  const showWholeSurface = overlay.showWholeSurface;
  const showNonCrackSurface = overlay.showNonCrackSurface;
  const showCrackSurface = overlay.showCrackSurface;
  const updateOverlay = useWorkspaceStore((s: WorkspaceState) => s.updateOverlay);

  // Overlay setters (thin wrappers for child component compatibility)
  const setOverlayMode = (v: 'avg_rgb' | 'classification') => updateOverlay({ overlayMode: v });
  const setOverlayOpacity = (v: number) => updateOverlay({ overlayOpacity: v });
  const setShowLabels = (v: boolean) => updateOverlay({ showLabels: v });
  const setShowSegmentOutlines = (v: boolean) => updateOverlay({ showSegmentOutlines: v });
  const setShowComOverlay = (v: boolean) => updateOverlay({ showComOverlay: v });
  const setComMetric = (v: string) => updateOverlay({ comMetric: v });
  const setOverlayLabelVariable = (v: string) => updateOverlay({ overlayLabelVariable: v });
  const setShowWholeSurface = (v: boolean) => updateOverlay({ showWholeSurface: v });
  const setShowNonCrackSurface = (v: boolean) => updateOverlay({ showNonCrackSurface: v });
  const setShowCrackSurface = (v: boolean) => updateOverlay({ showCrackSurface: v });

  // Per-layer visibility for the surface breakdown, passed to the segment overlay.
  const surfaceLayerVisibility = { whole: showWholeSurface, nonCrack: showNonCrackSurface, crack: showCrackSurface };

  // Classification configs → workspaceStore
  const classConfigs = useWorkspaceStore((s: WorkspaceState) => s.classConfigs);
  const selectedClassConfig = useWorkspaceStore((s: WorkspaceState) => s.selectedClassConfig);
  const activeClassConfig = useWorkspaceStore((s: WorkspaceState) => s.activeClassConfig);
  const showClassEditor = useWorkspaceStore((s: WorkspaceState) => s.showClassEditor);
  const setClassConfigs = useWorkspaceStore((s: WorkspaceState) => s.setClassConfigs);
  const setSelectedClassConfig = useWorkspaceStore((s: WorkspaceState) => s.setSelectedClassConfig);
  const setActiveClassConfig = useWorkspaceStore((s: WorkspaceState) => s.setActiveClassConfig);
  const setShowClassEditor = useWorkspaceStore((s: WorkspaceState) => s.setShowClassEditor);

  // Calibration state → workspaceStore
  const calibration = useWorkspaceStore((s: WorkspaceState) => s.calibration);
  const showCalibration = useWorkspaceStore((s: WorkspaceState) => s.showCalibration);
  const activeLutId = calibration.activeLutId;
  const activeLutData = calibration.activeLutData;
  const activeLutName = calibration.activeLutName;
  const activePixelsPerMm = calibration.activePixelsPerMm;
  const lutBaseWidth = calibration.lutBaseWidth;
  const lutBaseHeight = calibration.lutBaseHeight;
  const showCorrected = calibration.showCorrected;
  const savedLuts = calibration.savedLuts;
  const missingPresetLutId = calibration.missingPresetLutId;
  const setShowCalibration = useWorkspaceStore((s: WorkspaceState) => s.setShowCalibration);
  const setActiveLutId = useWorkspaceStore((s: WorkspaceState) => s.setActiveLutId);
  const setMissingPresetLutId = useWorkspaceStore((s: WorkspaceState) => s.setMissingPresetLutId);
  const setActiveLutData = useWorkspaceStore((s: WorkspaceState) => s.setActiveLutData);
  const setActiveLutName = useWorkspaceStore((s: WorkspaceState) => s.setActiveLutName);
  const setActivePixelsPerMm = useWorkspaceStore((s: WorkspaceState) => s.setActivePixelsPerMm);
  const setLutBaseDimensions = useWorkspaceStore((s: WorkspaceState) => s.setLutBaseDimensions);
  const setShowCorrected = useWorkspaceStore((s: WorkspaceState) => s.setShowCorrected);
  const setSavedLuts = useWorkspaceStore((s: WorkspaceState) => s.setSavedLuts);

  // Days elapsed since the active LUT was created (report "LUT Age" field).
  // Falls back to the timestamp embedded in the LUT id (YYYYMMDD_HHMMSS).
  const lutAgeDays = useMemo(() => {
    const lut = savedLuts.find(l => l.id === activeLutId);
    let created = lut?.created_at;
    if (!created && activeLutId) {
      const m = activeLutId.match(/^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})/);
      if (m) created = `${m[1]}-${m[2]}-${m[3]}T${m[4]}:${m[5]}:${m[6]}`;
    }
    if (!created) return undefined;
    const t = new Date(created).getTime();
    if (Number.isNaN(t)) return undefined;
    return (Date.now() - t) / 86400000;
  }, [savedLuts, activeLutId]);

  // Warn when the evaluated image's pixel size differs from the LUT's
  // calibration image — a resized image invalidates the px/mm (and px/mm²).
  const lutResolutionMismatch = useMemo(() => {
    if (!uploadedImage || !activeLutId || activePixelsPerMm <= 0) return false;
    if (lutBaseWidth <= 0 || lutBaseHeight <= 0) return false;
    const tol = (v: number) => Math.max(1, v * 0.005);
    return (
      Math.abs(uploadedImage.width - lutBaseWidth) > tol(lutBaseWidth) ||
      Math.abs(uploadedImage.height - lutBaseHeight) > tol(lutBaseHeight)
    );
  }, [uploadedImage, activeLutId, activePixelsPerMm, lutBaseWidth, lutBaseHeight]);
  // Zoom and pan → extracted hook
  const previewWrapperRef = useRef<HTMLDivElement>(null);
  const { zoomLevel, panOffset, isPanning, zoomIn, zoomOut, resetZoom, handleWheel, handlePanStart, handlePanMove, handlePanEnd } = useZoomPan({
    previewWrapperRef,
    imageRef,
  });

  // Manual selection mode state → workspaceStore
  const manualMode = useWorkspaceStore((s: WorkspaceState) => s.manualMode);
  const manualDetections = useWorkspaceStore((s: WorkspaceState) => s.manualDetections);
  const setManualMode = useWorkspaceStore((s: WorkspaceState) => s.setManualMode);
  const setManualDetections = useWorkspaceStore((s: WorkspaceState) => s.setManualDetections);

  // Ref for evaluate callback — avoids forward-reference since handleRunEvaluation is defined later
   const onEvaluateRef = useRef<(() => void) | null>(null);

  // Manual ROI editor hook — manages all drawing state, handlers, overlay, toolbar
   const manualROI: ManualROIResult = useManualROI({
    imageRef: imageRef as React.RefObject<HTMLImageElement | null>,
    displayDimensions, zoomLevel, isPanning,
    onDetectionsChange: useCallback((dets: DetectionResult[]) => setManualDetections(dets), []),
    onClearResults: useCallback(() => setEvaluationResults([]), []),
    onEvaluateRef,
    isEvaluating,
   });

  // Sync manualMode from hook to parent state (needed for activeDetections, etc.)
    useEffect(() => { if (manualROI.manualMode !== manualMode) setManualMode(manualROI.manualMode); }, [manualROI.manualMode]);

  // Warn on page refresh/leave when there's unsaved data
  const hasUnsavedData = uploadedImage && (detections.length > 0 || evaluationResults.length > 0 || collectedEntries.length > 0);
  useEffect(() => {
    if (!hasUnsavedData) return;

    const handleBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = '';
    };

    window.addEventListener('beforeunload', handleBeforeUnload);
    return () => window.removeEventListener('beforeunload', handleBeforeUnload);
  }, [hasUnsavedData]);


  // Update display dimensions when image loads
  useEffect(() => {
    if (!imageRef.current || !uploadedImage) return;

    const img = imageRef.current;

    const updateDimensions = () => {
      setDisplayDimensions({
        width: img.naturalWidth,
        height: img.naturalHeight
      });

      // Calculate scaled dimensions (actual displayed size) - both X and Y
      const rect = img.getBoundingClientRect();
      console.log('Image dimensions:', {
        natural: `${img.naturalWidth}x${img.naturalHeight}`,
        displayed: `${rect.width}x${rect.height}`
      });

      setScaledDimensions({
        width: rect.width,
        height: rect.height
      });
    };

    // Set dimensions after image loads
    if (img.complete) {
      updateDimensions();
    } else {
      img.onload = updateDimensions;
    }

    return () => {
      img.onload = null;
    };
  }, [displayPreview, uploadedImage]);

  // Update scaled dimensions when switching back to preview tab
  // (the image may have been resized while hidden in another tab)
  useEffect(() => {
    if (activeTab === 'preview' && imageRef.current && imagePreview) {
      const img = imageRef.current;
      if (img.offsetWidth > 0) {
        setScaledDimensions({ width: img.offsetWidth, height: img.offsetHeight });
        setDisplayDimensions({ width: img.naturalWidth, height: img.naturalHeight });
      }
    }
  }, [activeTab, imagePreview]);

  // The sampling canvas always mirrors the HIDDEN image (the working image —
  // LUT-converted when that mode is on), so evaluation and color picking
  // operate on the same pixels the server sees.
  useEffect(() => {
    const img = hiddenImageRef.current;
    const canvas = canvasRef.current;
    if (!img || !canvas || !imagePreview) return;

    const draw = () => {
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      const ctx = canvas.getContext('2d');
      if (ctx) ctx.drawImage(img, 0, 0);
    };

    if (img.complete && img.naturalWidth > 0) {
      draw();
    } else {
      img.onload = draw;
    }
    return () => {
      img.onload = null;
    };
  }, [imagePreview]);

  // Update scaled dimensions on window resize
  useEffect(() => {
    const handleResize = () => {
      if (imageRef.current) {
        const img = imageRef.current;
        setScaledDimensions({
          width: img.offsetWidth,
          height: img.offsetHeight
        });
        console.log('Resized to:', `${img.offsetWidth}x${img.offsetHeight}`);
      }
    };

    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, [zoomLevel]);

  // Update scaled dimensions when manual mode is toggled (layout changes)
  useEffect(() => {
    if (manualMode && imageRef.current) {
      const timer = setTimeout(() => {
        if (imageRef.current) {
          if (imageRef.current.offsetWidth > 0) {
            setScaledDimensions({ width: imageRef.current.offsetWidth, height: imageRef.current.offsetHeight });
          }
        }
      }, 100);
      return () => clearTimeout(timer);
    }
   }, [manualMode]);

 // Load categories and presets on mount
  useEffect(() => {
    const loadConfig = async () => {
      try {
        console.log('Loading configuration...');

        // Load categories first
        const { data } = await getCategories();
        console.log('Categories response:', data);

        if (data.success) {
          setCategories(data.categories || []);

          // Load presets for default category
          const presetCategory = data.default_category || 'colors';
          setSelectedCategory(presetCategory);
          await loadPresetsForCategory(presetCategory);
        } else {
          console.error('Failed to load categories:', data);
        }
      } catch (error) {
        console.error('Failed to load configuration:', error);
      }
    };

    const loadPresetsForCategory = async (category: string) => {
      try {
        console.log(`Loading presets for category: ${category}`);
        const { data } = await getPresets(category);
        console.log('Presets response:', data);

        if (data.success) {
          // Add category prefix to preset IDs so they match what backend expects
          const prefixedPresets: Record<string, AnalysisPreset> = {};
          Object.entries(data.presets || {}).forEach(([id, preset]) => {
            const fullId = `${category}_${id}`;
            prefixedPresets[fullId] = preset;
          });

          setPresets(prefixedPresets);
          console.log(`Loaded ${Object.keys(prefixedPresets).length} presets from category "${category}"`);
        }
      } catch (error) {
        console.error(`Failed to load presets for ${category}:`, error);
      }
    };

    const loadClassConfigs = async () => {
      try {
        const { data } = await getClassificationConfigs();
        if (data.success) {
          setClassConfigs(data.configs || []);
          // Only set default if store is still at initial value — don't override preset-applied config
          if (data.configs && data.configs.length > 0 && useWorkspaceStore.getState().selectedClassConfig === 'default') {
            setSelectedClassConfig(data.configs[0]);
          }
        }
      } catch (error) {
        console.error('Failed to load classification configs:', error);
      }
    };

    loadConfig();
    loadClassConfigs();

    const loadLuts = async () => {
      try {
        const { data } = await getLuts();
        if (data.success) {
          setSavedLuts((data.luts || []).map(l => ({ id: l.id, name: l.name, created_at: l.created_at, pixels_per_mm: l.pixels_per_mm || 0 })));
        }
      } catch { /* ignore */ }
    };
    loadLuts();
  }, []);

  // Handle category change → usePresets hook
   const handleCategoryChange = async (e: React.ChangeEvent<HTMLSelectElement>) => {
    await presetHook.handleCategoryChange(e);
    console.log(`Switched to category "${useWorkspaceStore.getState().presets.selectedCategory}" with ${Object.keys(useWorkspaceStore.getState().presets.presets).length} presets`);
  };

  // Load classification config when selected config changes
  useEffect(() => {
    const loadConfig = async () => {
      try {
        const { data } = await getClassificationConfig(selectedClassConfig);
        if (data.success) {
          setActiveClassConfig({
            ...data.config,
            default_overlay_opacity: data.config.default_overlay_opacity ?? 0.5,
            default_segmentation_type: data.config.default_segmentation_type ?? 'square_grid',
          });
          if (data.config.default_overlay_opacity !== undefined) {
            setOverlayOpacity(data.config.default_overlay_opacity);
          }
        }
      } catch (error) {
        console.error('Failed to load classification config:', error);
      }
    };
    loadConfig();
  }, [selectedClassConfig]);

  // Evaluation engine → extracted hook
  const { handleRunEvaluation, applyLutToSegments } = useEvaluationEngine({ addToast, canvasRef });

  // Pixel segmentation → extracted hook
  const { handleRunPixelAnalysis } = usePixelSegmentation({ addToast, canvasRef });

  // Unified evaluation handler — dispatches based on segmentation type
  const handleUnifiedEvaluation = useCallback(() => {
    if (evaluationConfig.segmentation_type === 'pixel') {
      return handleRunPixelAnalysis();
    }
    return handleRunEvaluation();
  }, [evaluationConfig.segmentation_type, handleRunEvaluation, handleRunPixelAnalysis]);

  // Wire evaluate ref for useManualROI hook (avoids forward-reference issue)
  onEvaluateRef.current = handleUnifiedEvaluation;

  const { getClassificationColor, getShadeName } = useClassification(activeClassConfig, overlayMode);

  // Re-enrich segments with shade_name when classification config or overlay mode changes
  useEffect(() => {
    if (!activeClassConfig || evaluationResults.length === 0) return;
    const updated = evaluationResults.map(r => ({
      ...r,
      segments: r.segments.map(seg => {
        const segAny = seg as any;
        const correctedLab = segAny.corrected_lab || undefined;
        const shade = getShadeName(seg, correctedLab);
        return {
          ...seg,
          shade_name: shade ?? undefined,
        };
      }),
    }));
    setEvaluationResults(updated);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeClassConfig]);

  const segmentFillOptions = {
    overlayMode,
    overlayOpacity,
    showCorrected,
    hasLutData: !!activeLutData,
    getClassificationColor,
    getShadeName,
  };

  // Save current settings as preset → usePresets hook
   const handleSavePreset = async () => {
    await presetHook.handleSavePreset();
  };

  // Open save dialog with current settings or edit existing preset
  const handleOpenSaveDialog = (presetId?: string, presetData?: any) => {
    if (presetId && presetData) {
      // Edit mode - load existing preset data
      useWorkspaceStore.getState().openSaveDialog(presetId);
      setPresetName(presetData.name || '');
      setPresetDescription(presetData.description || '');
    } else {
      // Create new preset
      useWorkspaceStore.getState().openSaveDialog(null);
      setPresetName(`Custom_${Date.now()}`);
    }
  };

  // Handle mouse move for color sampling
  const handleMouseMove = (e: React.MouseEvent<HTMLImageElement>) => {
    if (isPanning) return;
     if (!canvasRef.current || !displayDimensions.width) return;

    const canvas = canvasRef.current;
    const img = e.currentTarget;
    const rect = img.getBoundingClientRect();

    // Calculate pixel coordinates from mouse position relative to image
    const scaleX = displayDimensions.width / rect.width;
    const scaleY = displayDimensions.height / rect.height;

    const x = Math.floor((e.clientX - rect.left) * scaleX);
    const y = Math.floor((e.clientY - rect.top) * scaleY);

    if (x >= 0 && x < displayDimensions.width && y >= 0 && y < displayDimensions.height) {
      setMousePosition({ x, y });

      // Get pixel color from canvas
      const ctx = canvas.getContext('2d');
      if (ctx) {
        const pixelData = ctx.getImageData(x, y, 1, 1).data;
        setPixelColor({
          r: pixelData[0],
          g: pixelData[1],
          b: pixelData[2]
        });
      }
    }
  };

  const handleMouseLeave = () => {
    setMousePosition(null);
    setPixelColor(null);
  };

  // --- Manual selection helpers ---

 // Determine which detection array to use for evaluation
   const activeDetections = manualMode ? manualDetections : detections;
  // Keep scaledDimensions synced with actual displayed image size
  useEffect(() => {
    if (!imageRef.current || !uploadedImage) return;
    const img = imageRef.current;
    const update = () => {
      if (img.offsetWidth > 0) {
        setScaledDimensions({ width: img.offsetWidth, height: img.offsetHeight });
      }
    };
    // Initial update
    update();
    // Watch for resize
    const ro = new ResizeObserver(update);
    ro.observe(img);
    return () => ro.disconnect();
  }, [uploadedImage]);

  // Recompute center of mass when metric changes
  useEffect(() => {
    if (evaluationResults.length > 0) {
      setEvaluationResults(computeCentersOfMass(evaluationResults, activeDetections, comMetric));
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [comMetric]);

 const handleDetect = async () => {
    if (!uploadedImage?.path) {
      console.error('No image uploaded or path missing:', uploadedImage);
      addToast(t('toast_upload_first'), 'error');
      return;
    }

    console.log('Starting detection with:', {
      image_path: uploadedImage.path,
      color_space: colorSpace,
      lower_threshold: [lowerH, lowerS, lowerV],
      upper_threshold: [upperH, upperS, upperV],
      min_area: minArea,
      shrink_factor: shrinkFactor,
      inverse_shrink: inverseShrink
    });

    await detectFromHook();

    // Post-detection logging (hook sets detections in store)
    const count = useWorkspaceStore.getState().detections.length;
    console.log(`Detected ${count} objects`);
  };

 const handlePreset = async (presetId: string) => {
    await presetDetectFromHook(presetId);

    // Post-detection logging
    const store = useWorkspaceStore.getState();
    console.log(`Preset "${presetId}" detected ${store.detections.length} objects`);
  };

  // Delete a preset → usePresets hook
  const handleDeletePreset = async (presetId: string) => {
    await presetHook.handleDeletePreset(presetId);
   };

  // Collect current run into report collector
  const handleCollectRun = useCallback(() => {
    if (evaluationResults.length === 0 || !hiddenImageRef.current || !imagePreview) return;

    const img = hiddenImageRef.current;
    const origW = img.naturalWidth;
    const origH = img.naturalHeight;
    const maxReportW = 1500;
    const scale = Math.min(1, maxReportW / origW);
    const w = Math.round(origW * scale);
    const h = Math.round(origH * scale);

    // Build captured images. The shared overlay routine keeps report captures
    // in sync with the live view: ROI clipping, segment fills (polygon + rect),
    // and labels for every supported variable (incl. Shade).
    const overlayConfig: CanvasOverlayConfig = {
      evaluations: evaluationResults,
      detections: activeDetections,
      scale,
      showLabels,
      overlayLabelVariable,
      activePixelsPerMm,
      segmentFillOptions,
    };

    const createCanvas = (withLabels: boolean): string => {
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      const ctx = c.getContext('2d')!;
      ctx.drawImage(img, 0, 0, w, h);
      drawOverlays(ctx, overlayConfig, withLabels);
      return c.toDataURL('image/png', 0.85);
    };

    const scaleOriginal = (): string => {
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      const ctx = c.getContext('2d')!;
      ctx.drawImage(img, 0, 0, w, h);
      return c.toDataURL('image/png', 0.85);
    };

    const images: CapturedImages = {
      original: scaleOriginal(),
      evaluated_labeled: createCanvas(true),
      evaluated_unlabeled: createCanvas(false),
    };

    // Enrich evaluations with shade_name for classification stats
    // Renumber object IDs sequentially to match evaluation tab display (ID 1, ID 2, ...)
    const runIndex = collectedEntries.length;
    const enrichedEvaluations = evaluationResults.map((evalResult, evalIdx) => {
      // Resolve this evaluation's detection ROI before renumbering (line
      // evaluations like "obj_3_line_2" map back to their base detection).
      const baseId = evalResult.object_id.replace(/_line_\d+$/, '');
      const det = activeDetections.find(d => d.object_id === baseId);
      return {
        ...evalResult,
        object_id: `run${runIndex}_obj_${evalIdx}`,
        // Keep the original detection id so the report renderer can match
        // this evaluation back to its detection overlay after renumbering.
        detection_id: baseId,
        roi_contours: det ? {
          outer: det.contour_points?.length ? det.contour_points : null,
          inner: det.inner_contour_points?.length ? det.inner_contour_points : null,
        } : null,
        segments: evalResult.segments.map(seg => {
          const segAny = seg as any;
          const correctedLab = segAny.corrected_lab || undefined;
          return {
            ...seg,
            shade_name: segmentFillOptions.getShadeName?.(seg, correctedLab) ?? undefined,
          };
        }),
      };
    });

    const entry: CollectedEntry = {
      id: `entry_${Date.now()}`,
      label: `Run ${collectedEntries.length + 1}`,
      timestamp: new Date(),
      objectCount: evaluationResults.length,
      evaluations: enrichedEvaluations,
      detections: activeDetections,
      tags: [...runTags],
      images,
      imageMeta: uploadedImage ? {
        uuid: uploadedImage.uuid,
        // Keep the name the user actually uploaded (not the derived __lut_ copy).
        name: displayUpload ? displayUpload.filename : uploadedImage.filename,
        hash: uploadedImage.sha256,
        // The LUT this run's measurements used (baked in or applied per-pixel).
        lutId: activeLutId || null,
      } : undefined,
      imageRef: uploadedImage ? {
        path: uploadedImage.path,
        uuid: uploadedImage.uuid ?? '',
        width: uploadedImage.width,
        height: uploadedImage.height,
        lutId: activeLutId || null,
        classConfig: activeClassConfig ? selectedClassConfig || null : null,
        maxMp: evaluationConfig.evaluation_max_mp ?? null,
        segmentationType: evaluationConfig.segmentation_type,
        lutAppliedToImage: lutAppliedToImage,
        overlayMode,
        overlayOpacity,
        showCorrected,
        labelVariable: overlayLabelVariable,
        minSegmentMode: evaluationConfig.min_segment_mode,
        minSegmentArea: evaluationConfig.min_segment_area,
        minSegmentPercent: evaluationConfig.min_segment_percent,
      } : undefined,
    };

    addCollectedEntry(entry);
    addToast(t('toast_run_collected', { count: collectedEntries.length + 1 }), 'success');
  }, [evaluationResults, activeDetections, runTags, imagePreview, collectedEntries, segmentFillOptions, overlayLabelVariable, showLabels, uploadedImage, displayUpload, activeLutId, activeClassConfig, selectedClassConfig, evaluationConfig, lutAppliedToImage, overlayMode, overlayOpacity, showCorrected, addToast]);
  const handleExportImage = () => {
    if (!hiddenImageRef.current || !uploadedImage) return;

    const img = hiddenImageRef.current;
    const exportCanvas = document.createElement('canvas');
    exportCanvas.width = img.naturalWidth;
    exportCanvas.height = img.naturalHeight;
    const ctx = exportCanvas.getContext('2d');
    if (!ctx) return;

    // Draw base image
    ctx.drawImage(img, 0, 0);

    const colors = ['#FFD700', '#00FFFF', '#FF69B4', '#7FFF00', '#FF4500'];

    // Helper: build ROI path from detection
    const buildRoiPath = (det: DetectionResult) => {
      if (det.contour_points && det.contour_points.length > 0) {
        ctx.beginPath();
        ctx.moveTo(det.contour_points[0].x, det.contour_points[0].y);
        for (let i = 1; i < det.contour_points.length; i++) {
          ctx.lineTo(det.contour_points[i].x, det.contour_points[i].y);
        }
        ctx.closePath();
        // Add inner contour as hole (reverse winding for nonzero fill rule)
        if (det.inner_contour_points && det.inner_contour_points.length > 0) {
          ctx.moveTo(det.inner_contour_points[0].x, det.inner_contour_points[0].y);
          for (let i = 1; i < det.inner_contour_points.length; i++) {
            ctx.lineTo(det.inner_contour_points[i].x, det.inner_contour_points[i].y);
          }
          ctx.closePath();
        }
      } else {
        ctx.rect(
          det.bounding_box.x,
          det.bounding_box.y,
          det.bounding_box.width,
          det.bounding_box.height
        );
      }
    };

    // --- Draw evaluation segments clipped to ROI, then ROI outlines and labels on top ---
    if (evaluationResults.length > 0) {
      evaluationResults.forEach((evalResult, evalIdx) => {
        const baseId = evalResult.object_id.replace(/_line_\d+$/, '');
        const det = activeDetections.find(d => d.object_id === baseId);
        if (!det) return;

        const borderColor = colors[evalIdx % colors.length];

        // Clip to ROI, draw segments inside
        ctx.save();
        buildRoiPath(det);
        ctx.clip('evenodd');

        // Draw individual segments (clipped to ROI)
        evalResult.segments.forEach((segment) => {
           const segFill = computeSegmentFillColor(segment, segmentFillOptions);

          if (segment.polygon_points && segment.polygon_points.length > 0) {
            ctx.fillStyle = segFill;
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.7)';
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(segment.polygon_points[0].x, segment.polygon_points[0].y);
            for (let i = 1; i < segment.polygon_points.length; i++) {
              ctx.lineTo(segment.polygon_points[i].x, segment.polygon_points[i].y);
            }
            ctx.closePath();
            ctx.fill();
            ctx.stroke();
          } else {
            ctx.fillStyle = segFill;
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.7)';
            ctx.lineWidth = 1;
            ctx.fillRect(segment.x, segment.y, segment.width, segment.height);
            ctx.strokeRect(segment.x, segment.y, segment.width, segment.height);
          }
        });

        // Draw labels (also clipped to ROI)
        if (showLabels) {
          evalResult.segments.forEach((segment) => {
            const seg = segment as any;
            const useCorrected = showCorrected && activeLutData && seg.corrected_lab;
            const lab = useCorrected ? seg.corrected_lab : segment.avg_lab;
            const rgb = seg.corrected_lab && useCorrected
              ? (() => {
                  const fy2 = (seg.corrected_lab.l + 16) / 116;
                  const fx2 = seg.corrected_lab.a / 500 + fy2;
                  const fz2 = fy2 - seg.corrected_lab.b / 200;
                  const delta2 = 6 / 29;
                  const finv2 = (t: number) => t > delta2 ? t * t * t : 3 * delta2 * delta2 * (t - 4 / 29);
                  const x2 = finv2(fx2) * 0.95047;
                  const y2 = finv2(fy2) * 1.0;
                  const z2 = finv2(fz2) * 1.08883;
                  let r2 = x2 * 3.2404542 + y2 * -1.5371385 + z2 * -0.4985314;
                  let g2 = x2 * -0.9692660 + y2 * 1.8760108 + z2 * 0.0415560;
                  let b2 = x2 * 0.0556434 + y2 * -0.2040259 + z2 * 1.0572252;
                  r2 = r2 > 0.0031308 ? 1.055 * Math.pow(r2, 1 / 2.4) - 0.055 : 12.92 * r2;
                  g2 = g2 > 0.0031308 ? 1.055 * Math.pow(g2, 1 / 2.4) - 0.055 : 12.92 * g2;
                  b2 = b2 > 0.0031308 ? 1.055 * Math.pow(b2, 1 / 2.4) - 0.055 : 12.92 * b2;
                  return {
                    r: Math.max(0, Math.min(255, Math.round(r2 * 255))),
                    g: Math.max(0, Math.min(255, Math.round(g2 * 255))),
                    b: Math.max(0, Math.min(255, Math.round(b2 * 255)))
                  };
                })()
              : segment.avg_rgb;
            const [hslH, hslS] = rgbToHsl(rgb.r, rgb.g, rgb.b);
            const chroma = labToChroma(lab.a, lab.b);
            const hue = labToHue(lab.a, lab.b);
            let labelText: string;
            switch (overlayLabelVariable) {
              case 'R': labelText = `R:${rgb.r}`; break;
              case 'G': labelText = `G:${rgb.g}`; break;
              case 'B': labelText = `B:${rgb.b}`; break;
              case 'L*': labelText = `L*:${lab.l.toFixed(1)}`; break;
              case 'a*': labelText = `a*:${lab.a.toFixed(1)}`; break;
              case 'b*': labelText = `b*:${lab.b.toFixed(1)}`; break;
              case 'S': labelText = `S:${hslS}`; break;
              case 'H': labelText = `H:${hslH}`; break;
              case 'C': labelText = `C:${chroma.toFixed(1)}`; break;
              case 'h°': labelText = `h°:${hue.toFixed(1)}`; break;
              case 'Shade': {
                const seg = segment as any;
                const useCorrected = showCorrected && activeLutData && seg.corrected_lab;
                const shade = getShadeName(segment, useCorrected ? seg.corrected_lab : undefined);
                labelText = shade || `L*:${lab.l.toFixed(1)}`;
                break;
              }
              default: labelText = `L*:${lab.l.toFixed(1)}`;
            }

            let labelX: number, labelY: number;
            if (segment.polygon_points && segment.polygon_points.length > 0) {
              const pts = segment.polygon_points as { x: number, y: number }[];
              const cx = pts.reduce((s, p) => s + p.x, 0) / pts.length;
              const cy = pts.reduce((s, p) => s + p.y, 0) / pts.length;
              labelX = cx;
              labelY = cy;
            } else {
              labelX = segment.x + segment.width / 2;
              labelY = segment.y + segment.height / 2;
            }

            ctx.fillStyle = 'white';
            ctx.font = 'bold 12px sans-serif';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.shadowColor = 'rgba(0,0,0,0.8)';
            ctx.shadowBlur = 3;
            ctx.fillText(labelText, labelX, labelY);
            ctx.shadowBlur = 0;
          });
        }

        ctx.restore();

        // Draw ROI outline on top (not clipped)
        ctx.strokeStyle = borderColor;
        ctx.lineWidth = 3;
        buildRoiPath(det);
        ctx.stroke();

        // Draw object label just outside the ROI
        const objLabel = `#${evalIdx + 1}  |  ${t('export_label_area')} ${Math.round(det.area)} px²${activePixelsPerMm > 0 ? ` (${(det.area / (activePixelsPerMm * activePixelsPerMm)).toFixed(1)} mm²)` : ''}  |  ${t('export_label_segments')} ${evalResult.segments.length}`;

        // Compute label position: top-left of ROI bounding box
        let labelX: number, labelY: number;
        if (det.contour_points && det.contour_points.length > 0) {
          const minX = Math.min(...det.contour_points.map(p => p.x));
          const minY = Math.min(...det.contour_points.map(p => p.y));
          labelX = minX;
          labelY = minY - 8;
        } else {
          labelX = det.bounding_box.x;
          labelY = det.bounding_box.y - 6;
        }

        // Draw background pill
        ctx.font = 'bold 16px sans-serif';
        const textMetrics = ctx.measureText(objLabel);
        const pillPad = 6;
        ctx.fillStyle = 'rgba(0,0,0,0.7)';
        ctx.strokeStyle = 'none';
        ctx.beginPath();
        ctx.roundRect(labelX - pillPad, labelY - 18, textMetrics.width + pillPad * 2, 22, 4);
        ctx.fill();

        // Draw text
        ctx.fillStyle = 'white';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'bottom';
        ctx.fillText(objLabel, labelX, labelY + 2);
      });
    } else {
      // No evaluation results — just draw detection outlines and labels
      activeDetections.forEach((det, idx) => {
        const borderColor = colors[idx % colors.length];
        ctx.strokeStyle = borderColor;
        ctx.lineWidth = 3;
        buildRoiPath(det);
        ctx.stroke();

        const labelX = det.contour_points && det.contour_points.length > 0
          ? Math.min(...det.contour_points.map(p => p.x))
          : det.bounding_box.x;
        const labelY = det.contour_points && det.contour_points.length > 0
          ? Math.min(...det.contour_points.map(p => p.y)) - 8
          : det.bounding_box.y - 6;

        const objLabel = `#${idx + 1}  |  ${t('export_label_area')} ${Math.round(det.area)} px²${activePixelsPerMm > 0 ? ` (${(det.area / (activePixelsPerMm * activePixelsPerMm)).toFixed(1)} mm²)` : ''}`;

        ctx.font = 'bold 14px sans-serif';
        const textMetrics = ctx.measureText(objLabel);
        const pillPad = 6;
        ctx.fillStyle = 'rgba(0,0,0,0.7)';
        ctx.strokeStyle = 'none';
        ctx.beginPath();
        ctx.roundRect(labelX - pillPad, labelY - 18, textMetrics.width + pillPad * 2, 22, 4);
        ctx.fill();

        ctx.fillStyle = 'white';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'bottom';
        ctx.fillText(objLabel, labelX, labelY + 2);
      });
    }

    // --- Draw pixel heatmap overlay + legend (pixel segmentation mode) ---
    if (evaluationConfig.segmentation_type === 'pixel' && pixelResults.length > 0) {
      const isShadeMode = overlayLabelVariable === 'Shade';

      // Build rule color map for Shade mode
      const ruleColors: Record<number, [number, number, number]> = {};
      if (isShadeMode && activeClassConfig) {
        for (let i = 0; i < activeClassConfig.rules.length; i++) {
          const hex = activeClassConfig.rules[i].color;
          ruleColors[i + 1] = [
            parseInt(hex.slice(1, 3), 16),
            parseInt(hex.slice(3, 5), 16),
            parseInt(hex.slice(5, 7), 16)
          ];
        }
      }

      // Compute global min/max for numeric mode
      let gMin = Infinity, gMax = -Infinity;
      if (!isShadeMode) {
        const statsMap: Record<string, keyof PixelSegmentationResult['lab']> = {
          'L*': 'l' as const, 'a*': 'a' as const, 'b*': 'b' as const,
        };
        for (const r of pixelResults) {
          let valMin = Infinity, valMax = -Infinity;
          if (statsMap[overlayLabelVariable]) {
            const key = statsMap[overlayLabelVariable];
            valMin = r.lab[key].min;
            valMax = r.lab[key].max;
          } else if (overlayLabelVariable === 'C') {
            valMin = r.cielch.c.min;
            valMax = r.cielch.c.max;
          } else if (overlayLabelVariable === 'h°') {
            valMin = r.cielch.h.min;
            valMax = r.cielch.h.max;
          } else if (overlayLabelVariable === 'R') {
            valMin = r.rgb.r.min;
            valMax = r.rgb.r.max;
          } else if (overlayLabelVariable === 'G') {
            valMin = r.rgb.g.min;
            valMax = r.rgb.g.max;
          } else if (overlayLabelVariable === 'B') {
            valMin = r.rgb.b.min;
            valMax = r.rgb.b.max;
          }
          gMin = Math.min(gMin, valMin);
          gMax = Math.max(gMax, valMax);
        }
      }

      if (!isShadeMode && isFinite(gMin) && isFinite(gMax)) {
        // Get original image pixel data
        const tempCanvas = document.createElement('canvas');
        tempCanvas.width = img.naturalWidth;
        tempCanvas.height = img.naturalHeight;
        const tempCtx = tempCanvas.getContext('2d');
        if (tempCtx) {
          tempCtx.drawImage(img, 0, 0);

          for (const det of activeDetections) {
            const contour = det.contour_points && det.contour_points.length > 0
              ? det.contour_points
              : [
                  { x: det.bounding_box.x, y: det.bounding_box.y },
                  { x: det.bounding_box.x + det.bounding_box.width, y: det.bounding_box.y },
                  { x: det.bounding_box.x + det.bounding_box.width, y: det.bounding_box.y + det.bounding_box.height },
                  { x: det.bounding_box.x, y: det.bounding_box.y + det.bounding_box.height },
                ];

            const bbX = Math.max(0, Math.floor(Math.min(...contour.map(p => p.x))));
            const bbY = Math.max(0, Math.floor(Math.min(...contour.map(p => p.y))));
            const bbW = Math.ceil(Math.max(...contour.map(p => p.x))) - bbX;
            const bbH = Math.ceil(Math.max(...contour.map(p => p.y))) - bbY;

            if (bbW <= 0 || bbH <= 0) continue;

            const pixelResult = pixelResults.find(r => r.objectId === det.object_id);

            // Clip to contour
            ctx.save();
            ctx.beginPath();
            ctx.moveTo(contour[0].x, contour[0].y);
            for (let i = 1; i < contour.length; i++) {
              ctx.lineTo(contour[i].x, contour[i].y);
            }
            if (det.inner_contour_points && det.inner_contour_points.length > 0) {
              ctx.moveTo(det.inner_contour_points[0].x, det.inner_contour_points[0].y);
              for (let i = 1; i < det.inner_contour_points.length; i++) {
                ctx.lineTo(det.inner_contour_points[i].x, det.inner_contour_points[i].y);
              }
            }
            ctx.closePath();
            ctx.clip('evenodd');

            if (isShadeMode && pixelResult?.pixelClassificationMap && pixelResult.classificationBBox) {
              // Shade mode: use classification map directly
              const classMap = pixelResult.pixelClassificationMap;
              const cbb = pixelResult.classificationBBox;
              for (let py = 0; py < cbb.height; py++) {
                for (let px = 0; px < cbb.width; px++) {
                  const worldX = cbb.x + px;
                  const worldY = cbb.y + py;
                  if (!isPointInPolygon({ x: worldX, y: worldY }, contour)) continue;

                  const mapIdx = py * cbb.width + px;
                  const ruleIdx = classMap[mapIdx] || 0;

                  let cr = 64, cg = 64, cb = 64;
                  if (ruleIdx > 0 && ruleColors[ruleIdx]) {
                    [cr, cg, cb] = ruleColors[ruleIdx];
                  }

                  ctx.fillStyle = `rgba(${cr},${cg},${cb},${overlayOpacity})`;
                  ctx.fillRect(worldX, worldY, 1, 1);
                }
              }
            } else if (!isShadeMode) {
              // Numeric metric mode: compute from image pixels
              const imageData = tempCtx.getImageData(bbX, bbY, bbW, bbH);
              const data = imageData.data;

              for (let py = 0; py < bbH; py++) {
                for (let px = 0; px < bbW; px++) {
                  const worldX = bbX + px;
                  const worldY = bbY + py;
                  if (!isPointInPolygon({ x: worldX, y: worldY }, contour)) continue;

                  const idx = (py * bbW + px) * 4;
                  const pr = data[idx];
                  const pg = data[idx + 1];
                  const pb = data[idx + 2];

                  let value: number;
                  const lab = rgbToLab(pr, pg, pb);
                  const c = labToChroma(lab.a, lab.b);
                  const h = labToHue(lab.a, lab.b);
                  switch (overlayLabelVariable) {
                    case 'L*': value = lab.l; break;
                    case 'a*': value = lab.a; break;
                    case 'b*': value = lab.b; break;
                    case 'C': value = c; break;
                    case 'h°': value = h; break;
                    case 'R': value = pr; break;
                    case 'G': value = pg; break;
                    case 'B': value = pb; break;
                    default: value = lab.l;
                  }

                  const color = valueToColor(value, gMin, gMax, pixelConfig.colormapMode, pixelConfig.normalizedView, pixelConfig.gradientColors);
                  ctx.fillStyle = color.replace(')', `,${overlayOpacity})`).replace('rgb(', 'rgba(');
                  ctx.fillRect(worldX, worldY, 1, 1);
                }
              }
            }

            ctx.restore();
          }
        }
      }

      // --- Draw legend ---
      const legendBarW = 24;
      const legendBarH = 200;
      const fontSize = 13;
      let metricLabel = overlayLabelVariable;
      if (overlayLabelVariable === 'C') metricLabel = 'C*';
      else if (overlayLabelVariable === 'Shade') metricLabel = 'Rule';

      const legendX = 18; // pill left at legendX - 8 = 10
      const legendY = 10 + fontSize + 6; // pill top at legendY - fontSize - 6 = 10

      ctx.save();

      // Background pill
      const bgWidth = legendBarW + 60;
      const bgHeight = isShadeMode && activeClassConfig
        ? legendBarH + fontSize * 2 + 12
        : legendBarH + fontSize * 2 + 12;
      ctx.fillStyle = 'rgba(0, 0, 0, 0.75)';
      ctx.beginPath();
      ctx.roundRect(legendX - 8, legendY - fontSize - 6, bgWidth, bgHeight, 6);
      ctx.fill();

      // Metric label at top
      ctx.fillStyle = '#ccc';
      ctx.font = `bold ${fontSize}px sans-serif`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(metricLabel, legendX + legendBarW + 8, legendY - fontSize);

      if (isShadeMode && activeClassConfig) {
        // Shade mode: rule color blocks with names
        const rules = activeClassConfig.rules;
        if (rules.length > 0) {
          const blockH = Math.max(2, legendBarH / rules.length);
          for (let i = 0; i < rules.length; i++) {
            ctx.fillStyle = rules[i].color;
            ctx.fillRect(legendX, legendY + i * blockH, legendBarW, blockH + 1);

            // Rule name label
            ctx.fillStyle = '#ccc';
            ctx.font = `${Math.max(9, fontSize - 2)}px sans-serif`;
            ctx.textAlign = 'left';
            ctx.textBaseline = 'middle';
            const labelY = legendY + i * blockH + blockH / 2;
            ctx.fillText(rules[i].name, legendX + legendBarW + 8, labelY);
          }
        }
      } else if (isFinite(gMin) && isFinite(gMax)) {
        // Numeric mode: gradient bar with value labels
        for (let y = 0; y < legendBarH; y++) {
          const t = 1 - y / (legendBarH - 1);
          const value = gMin + t * (gMax - gMin);
          const color = valueToColor(value, gMin, gMax, pixelConfig.colormapMode, pixelConfig.normalizedView, pixelConfig.gradientColors);
          ctx.fillStyle = color;
          ctx.fillRect(legendX, legendY + y, legendBarW, 1);
        }

        // Value labels: max (top), mid, min (bottom)
        ctx.font = `${fontSize}px sans-serif`;
        ctx.textAlign = 'left';
        ctx.fillStyle = '#ccc';
        ctx.textBaseline = 'top';
        ctx.fillText(gMax.toFixed(1), legendX + legendBarW + 8, legendY);

        ctx.fillStyle = '#999';
        ctx.font = `${fontSize - 2}px sans-serif`;
        ctx.textBaseline = 'middle';
        ctx.fillText(((gMin + gMax) / 2).toFixed(1), legendX + legendBarW + 8, legendY + legendBarH / 2);

        ctx.fillStyle = '#ccc';
        ctx.font = `${fontSize}px sans-serif`;
        ctx.textBaseline = 'bottom';
        ctx.fillText(gMin.toFixed(1), legendX + legendBarW + 8, legendY + legendBarH);
      }

      ctx.restore();
    }

    // Trigger download
    const link = document.createElement('a');
    link.download = `analysis_${uploadedImage.filename.replace(/\.[^.]+$/, '')}_exported.png`;
    link.href = exportCanvas.toDataURL('image/png');
    link.click();
  };

  if (showProfile) {
    return <UserProfile username={username} onBack={() => setShowProfile(false)} />;
  }

  return (
    <div className="workspace">
      {/* Header */}
      <header className="header">
        <h1>{t('app_title')}</h1>
        <div style={{ display: 'flex', gap: '6px', alignItems: 'center' }}>
          {username && (
            <span className="user-badge" title={username}>{username}</span>
          )}
          <button className="theme-toggle-btn" onClick={() => setShowProfile(true)} title="Settings"><Settings className="ui-icon ui-icon--bare" /></button>
          <button className="theme-toggle-btn" onClick={toggleTheme} title={theme === 'dark' ? t('theme_toggle_light') : t('theme_toggle_dark')}>
            {theme === 'dark' ? <Sun className="ui-icon ui-icon--bare" /> : <Moon className="ui-icon ui-icon--bare" />}
          </button>
          <select
            value={lang}
            onChange={(e) => switchLanguage(e.target.value)}
            className="th-select"
            style={{ width: 'auto', padding: '4px 8px', fontSize: '13px' }}
          >
            <option value="en">EN</option>
            <option value="de">DE</option>
          </select>
          <button className="theme-toggle-btn" onClick={handleLogout} title="Sign out"><LogOut className="ui-icon ui-icon--bare" /></button>
        </div>
      </header>

      <div className={`main-content${manualMode ? ' left-hidden' : ''}${easyMode && activeTab === 'preview' ? ' right-narrow' : (activeTab !== 'preview' || easyMode) ? ' right-hidden' : ''}`}>
        {/* Left Panel: Upload & Controls */}
        {!manualMode && (
         <div className="left-panel">
          {/* File Upload */}
          <section className="panel-section">
            <h3><FolderUp className="ui-icon" />{t('step_upload_image')}</h3>
            <label className="upload-button">
              {t('choose_image_file')}
              <input
                type="file"
                accept="image/*"
                onChange={handleFileUpload}
                className="hidden-el"
               />
            </label>

            {uploadedImage && (
              <div className="upload-info">
                <p><strong>{t('label_filename')}</strong> {displayUpload?.filename}</p>
                <p><strong>{t('label_size')}</strong> {displayUpload?.width} × {displayUpload?.height}</p>
                <p><strong>{t('label_format')}</strong> {displayUpload?.format}</p>
              </div>
            )}
          </section>

          {/* Detection Controls */}
          <section className="panel-section">
            <h3><Search className="ui-icon" />{t('step_configure_detection')}</h3>
            <PresetBrowser
              categories={categories}
              selectedCategory={selectedCategory}
              onCategoryChange={handleCategoryChange}
              presets={presets}
              onPresetClick={handlePreset}
              onEditPreset={handleOpenSaveDialog}
              easyMode={easyMode}
              onEasyModeChange={setEasyMode}
              hasImage={!!uploadedImage}
              isAnalyzing={isAnalyzing}
              activeDetectionCount={activeDetections.length}
              totalSegments={evaluationResults.reduce((sum, r) => sum + r.segments.length, 0)}
              resultObjectCount={evaluationResults.length}
              isEvaluating={isEvaluating}
              evaluationProgress={evaluationProgress}
              onRunEvaluation={handleUnifiedEvaluation}
              onSavePreset={handleOpenSaveDialog}
              onShowCalibration={() => setShowCalibration(true)}
              missingPresetLutId={missingPresetLutId}
            />
          </section>
        </div>
        )}

        {/* Center: Image Preview */}
        {/* Combined Preview & Results Panel with Tabs */}
        <div className="center-panel">
          <section className="panel-section p-0">
            {/* Tab Headers */}
            <div className="tab-bar">
              <button
                onClick={() => setActiveTab('preview')}
                className={`tab-btn${activeTab === 'preview' ? ' active' : ''}`}
              >
                <ImageIcon className="ui-icon" />{t('tab_image_preview')}
              </button>
              <button
                onClick={() => setActiveTab('results')}
                className={`tab-btn${activeTab === 'results' ? ' active' : ''}`}
              >
                <BarChart3 className="ui-icon" />{t('tab_detection_results')}
              </button>
                {!easyMode && (
                <button
                  onClick={() => setActiveTab('evaluation')}
                  className={`tab-btn${activeTab === 'evaluation' ? ' active' : ''}`}
                >
                   <Microscope className="ui-icon" />{t('tab_evaluation_settings')}
                 </button>
                )}
                <button
                  onClick={() => setActiveTab('report')}
                  className={`tab-btn${activeTab === 'report' ? ' active' : ''}`}
                >
                  <FileText className="ui-icon" />{t('tab_report')}
                </button>
            </div>

            {/* Persistent hidden canvas and image for pixel sampling */}
            {imagePreview && (
              <>
                <canvas ref={canvasRef} className="hidden-el" />
                <img
                  ref={hiddenImageRef}
                  src={imagePreview}
                  alt=""
                  className="hidden-el"
                />
              </>
            )}

            {/* Tab Content */}
            {activeTab === 'preview' && (
                <div className="p-0">
                 {/* Manual ROI toolbar from hook */}
                 {manualROI.toolbarJSX}

                  {uploadedImage && (
                      <PreviewToolbar
                        zoomLevel={zoomLevel}
                        activeDetectionCount={activeDetections.length}
                        showColorPicker={showColorPicker}
                        onZoomIn={zoomIn}
                        onZoomOut={zoomOut}
                        onResetZoom={resetZoom}
                        onExportImage={handleExportImage}
                        onToggleColorInfo={() => setShowColorPicker(!showColorPicker)}
                        lutViewMode={lutAppliedToImage ? (lutShowOriginal ? 'original' : 'corrected') : null}
                        onLutViewModeChange={(mode) => setLutShowOriginal(mode === 'original')}
                      />
                  )}

          {imagePreview ? (
                 <div
                    className="preview-container"
                    style={{ cursor: manualROI.handlers.cursor || 'default' }}
                    onWheel={handleWheel}
                    onMouseDown={(e) => { manualROI.handlers.onMouseDown?.(e); if (!manualMode) handlePanStart(e); }}
                    onMouseMove={(e) => { manualROI.handlers.onMouseMove?.(e); if (!manualMode) handlePanMove(e); }}
                    onMouseUp={(e) => { manualROI.handlers.onMouseUp?.(e); if (!manualMode) handlePanEnd(); }}
                     onMouseLeave={() => { handlePanEnd(); handleMouseLeave(); }}
                    onDoubleClick={manualROI.handlers.onDblClick}
                    onContextMenu={manualROI.handlers.onContextMenu}
                    onDragStart={(e) => e.preventDefault()}
                  >
                 {/* Image wrapper for proper positioning */}
                 <div
                   className="preview-wrapper"
                   ref={previewWrapperRef}
                   style={{
                     transform: `translate(${panOffset.x}px, ${panOffset.y}px) scale(${zoomLevel})`,
                     transformOrigin: '0 0',
                     transition: isPanning ? 'none' : 'transform 0.1s ease-out'
                   }}
                 >
                {/* Visible image (may show the original via the view toggle;
                    sampling/detection always use the hidden working image) */}
                     <img
                       ref={imageRef}
                       src={displayPreview}
                       alt={t('img_alt_uploaded')}
                      draggable={false}
                      onMouseMove={handleMouseMove}
                      onMouseLeave={handleMouseLeave}
                      onDragStart={(e) => e.preventDefault()}
                       style={{ cursor: 'crosshair' }}
                    />

                 {/* Manual drawing SVG overlay */}
                     {/* Manual ROI overlay from hook */}
                    {manualROI.overlaySVG}

                     {/* Detection Overlays */}
                    {activeDetections.length > 0 && displayDimensions.width > 0 && (
                      <DetectionOverlayLayer
                        detections={activeDetections}
                        displayDimensions={displayDimensions}
                        scaledDimensions={scaledDimensions}
                      />
                    )}

                    {/* Evaluation Segment Overlays - inside preview wrapper for proper alignment */}
                    {evaluationResults.length > 0 && evaluationConfig.segmentation_type !== 'pixel' && (
                      <SegmentOverlaySVG
                        evaluationResults={evaluationResults}
                        activeDetections={activeDetections}
                        displayDimensions={displayDimensions}
                        scaledDimensions={scaledDimensions}
                        segmentFillOptions={segmentFillOptions}
                        showSegmentOutlines={showSegmentOutlines}
                        showLabels={showLabels}
                        overlayLabelVariable={overlayLabelVariable}
                        activePixelsPerMm={activePixelsPerMm}
                        showComOverlay={showComOverlay}
                        showCorrected={showCorrected}
                        hasLutData={!!activeLutData}
                        surfaceLayerVisibility={surfaceLayerVisibility}
                      />
                    )}

                    {/* Pixel Heatmap Overlay */}
                    {pixelResults.length > 0 && evaluationConfig.segmentation_type === 'pixel' && (() => {
                      const getStats = (metric: string, result: PixelSegmentationResult) => {
                        switch (metric) {
                          case 'L*': return result.lab.l;
                          case 'a*': return result.lab.a;
                          case 'b*': return result.lab.b;
                          case 'C': return result.cielch.c;
                          case 'h°': return result.cielch.h;
                          case 'R': return result.rgb.r;
                          case 'G': return result.rgb.g;
                          case 'B': return result.rgb.b;
                          default: return result.lab.l;
                        }
                      };
                      const isShade = overlayLabelVariable === 'Shade';
                      let gMin = Infinity, gMax = -Infinity;
                      if (!isShade) {
                        for (const r of pixelResults) {
                          const ch = getStats(overlayLabelVariable, r);
                          gMin = Math.min(gMin, ch.min);
                          gMax = Math.max(gMax, ch.max);
                        }
                      }
                      return isShade || (isFinite(gMin) && isFinite(gMax)) ? (
                        <>
                          <PixelHeatmapOverlay
                            pixelResults={pixelResults}
                            activeDetections={activeDetections}
                            displayDimensions={displayDimensions}
                            scaledDimensions={scaledDimensions}
                            metricVariable={overlayLabelVariable}
                            colormapMode={pixelConfig.colormapMode}
                            gradientColors={pixelConfig.gradientColors}
                             normalizedView={pixelConfig.normalizedView}
                             overlayOpacity={overlayOpacity}
                             activeClassConfig={activeClassConfig}
                           />
                          <HeatmapLegend
                            minVal={gMin}
                            maxVal={gMax}
                            colormapMode={pixelConfig.colormapMode}
                            gradientColors={pixelConfig.gradientColors}
                            normalizedView={pixelConfig.normalizedView}
                            metricVariable={overlayLabelVariable}
                            activeClassConfig={activeClassConfig}
                          />
                        </>
                      ) : null;
                    })()}

                    {/* Crack region overlay (post-processing, before evaluation) */}
                    {crackDetection.enabled && activeDetections.length > 0 && (
                      <CrackRegionOverlay
                        activeDetections={activeDetections}
                        displayDimensions={displayDimensions}
                        scaledDimensions={scaledDimensions}
                        delta={crackDetection.delta}
                        minAreaPx={crackDetection.minAreaPx}
                        overlayOpacity={overlayOpacity}
                      />
                    )}

                    {/* Evaluation Progress Overlay */}
                    {isEvaluating && (
                      <EvaluationProgressOverlay progress={evaluationProgress} />
                    )}
                </div>

                     {/* Color Info Tooltip - outside preview-wrapper so it stays fixed during zoom/pan */}
                    {showColorPicker && mousePosition && pixelColor && (
                      <ColorInfoTooltip
                        pixelColor={pixelColor}
                        mousePosition={mousePosition}
                        onClose={() => setShowColorPicker(false)}
                      />
                    )}
             </div>
             ) : null}
               </div>
             )}

            {activeTab === 'results' && (
              <ResultsTabContent
                activeDetections={activeDetections}
                evaluationResults={evaluationResults}
                pixelResults={pixelResults}
                pixelConfig={pixelConfig}
                overlayLabelVariable={overlayLabelVariable}
                activePixelsPerMm={activePixelsPerMm}
                hasLutData={!!activeLutData}
                comMetric={comMetric}
                selectedCategory={selectedCategory}
                colorSpace={colorSpace}
                lowerH={lowerH}
                lowerS={lowerS}
                lowerV={lowerV}
                upperH={upperH}
                upperS={upperS}
                upperV={upperV}
                minArea={minArea}
                maxArea={maxArea}
                shrinkFactor={shrinkFactor}
                inverseShrink={inverseShrink}
                shrinkMode={shrinkMode}
                shrinkDistance={shrinkDistance}
                shrinkUnit={shrinkUnit}
                excludeSides={excludeSides}
                objectHeightMm={objectHeightMm}
                cameraHeightMm={cameraHeightMm}
                cameraOffsetXmm={cameraOffsetXmm}
                cameraOffsetYmm={cameraOffsetYmm}
                evaluationConfig={evaluationConfig}
                activeClassConfig={activeClassConfig}
                getShadeName={getShadeName}
                uploadedImage={uploadedImage}
              />
            )}

            {activeTab === 'evaluation' && (
              <EvaluationTabComponent
                evaluationConfig={evaluationConfig}
                setEvaluationConfig={setEvaluationConfig}
                activePixelsPerMm={activePixelsPerMm}
                lutResolutionMismatch={lutResolutionMismatch}
                imageNaturalWidth={displayDimensions.width}
                imageNaturalHeight={displayDimensions.height}
                overlayMode={overlayMode}
                setOverlayMode={setOverlayMode}
                overlayOpacity={overlayOpacity}
                setOverlayOpacity={setOverlayOpacity}
                showLabels={showLabels}
                setShowLabels={setShowLabels}
                showSegmentOutlines={showSegmentOutlines}
                setShowSegmentOutlines={setShowSegmentOutlines}
                overlayLabelVariable={overlayLabelVariable}
                setOverlayLabelVariable={setOverlayLabelVariable}
                selectedClassConfig={selectedClassConfig}
                setSelectedClassConfig={setSelectedClassConfig}
                classConfigs={classConfigs}
                activeClassConfig={activeClassConfig}
                showComOverlay={showComOverlay}
                setShowComOverlay={setShowComOverlay}
                comMetric={comMetric}
                setComMetric={setComMetric}
                showWholeSurface={showWholeSurface}
                setShowWholeSurface={setShowWholeSurface}
                showNonCrackSurface={showNonCrackSurface}
                setShowNonCrackSurface={setShowNonCrackSurface}
                showCrackSurface={showCrackSurface}
                setShowCrackSurface={setShowCrackSurface}
                activeLutId={activeLutId}
                missingPresetLutId={missingPresetLutId}
                 onActiveLutChange={async (id) => {
                   if (!id) {
                     setActiveLutId(null);
                     setActiveLutData(null);
                     setActiveLutName('');
                     setActivePixelsPerMm(0);
                     setLutBaseDimensions(0, 0);
                     setMissingPresetLutId(null);
                     setLutApplyToImage(false);
                     return;
                   }
                  try {
                    const { data } = await getLut(id);
                    if (data.success) {
                      setActiveLutId(id);
                      setActiveLutData(data.lut.lut);
                      setActiveLutName(data.lut.metadata?.name || id);
                      setActivePixelsPerMm(data.lut.metadata?.pixels_per_mm || 0);
                      setLutBaseDimensions(data.lut.metadata?.base_image_width || 0, data.lut.metadata?.base_image_height || 0);
                      setMissingPresetLutId(null);
                      await applyLutToSegments(data.lut.lut);
                    }
                  } catch { /* ignore */ }
                }}
                 activeLutData={activeLutData}
                 activeLutName={activeLutName}
                 showCorrected={showCorrected}
                 setShowCorrected={setShowCorrected}
                 onApplyLutToSegments={() => { if (activeLutData) applyLutToSegments(activeLutData); }}
                 applyLutToImage={lutAppliedToImage}
                 setApplyLutToImage={setLutApplyToImage}
                 savedLuts={savedLuts}
                presets={presets}
                editingPresetId={editingPresetId}
                setEditingPresetId={setEditingPresetId}
                presetName={presetName}
                setPresetName={setPresetName}
                presetDescription={presetDescription}
                setPresetDescription={setPresetDescription}
                isEvaluating={isEvaluating}
                evaluationProgress={evaluationProgress}
                onRunEvaluation={handleUnifiedEvaluation}
                hasImage={!!uploadedImage}
                activeDetectionCount={activeDetections.length}
                onShowCalibration={() => setShowCalibration(true)}
                onShowSaveDialog={() => openSaveDialog()}
                onShowClassEditor={() => setShowClassEditor(true)}
                pixelConfig={pixelConfig}
                updatePixelConfig={updatePixelConfig}
                setPixelEvaluationDirty={setPixelEvaluationDirty}
                pixelEvaluationDirty={pixelEvaluationDirty}
                 onUpdatePixelEvaluation={handleRunPixelAnalysis}
               />
            )}

            <div style={{ display: activeTab === 'report' ? 'block' : 'none' }}>
              <ReportGenerator
                evaluations={evaluationResults}
                detections={activeDetections}
                tags={runTags}
                externalEntries={collectedEntries}
                addToast={addToast}
                imagePreview={imagePreview ?? undefined}
                  sourceImage={uploadedImage ? {
                    path: uploadedImage.path,
                    uuid: uploadedImage.uuid ?? '',
                    width: uploadedImage.width,
                    height: uploadedImage.height,
                    lutId: activeLutId || null,
                    // Traceability: original upload name + the measured file's
                    // hash (the corrected copy when a LUT is baked in).
                    name: displayUpload ? displayUpload.filename : uploadedImage.filename,
                    hash: uploadedImage.sha256,
                    classConfig: activeClassConfig ? selectedClassConfig || null : null,
                    maxMp: evaluationConfig.evaluation_max_mp ?? null,
                    segmentationType: evaluationConfig.segmentation_type,
                    lutAppliedToImage: lutAppliedToImage,
                    overlayMode,
                    overlayOpacity,
                    showCorrected,
                    labelVariable: overlayLabelVariable,
                    minSegmentMode: evaluationConfig.min_segment_mode,
                    minSegmentArea: evaluationConfig.min_segment_area,
                    minSegmentPercent: evaluationConfig.min_segment_percent,
                  } : undefined}
                testdata={{
                  date: new Date().toISOString().split('T')[0],
                  operator: settings.displayName || username || undefined,
                  device: settings.deviceName || undefined,
                  testType: presetName
                    ? `${settings.defaultTestType} — ${presetName}`
                    : (settings.defaultTestType || undefined),
                  lutInfo: (activeLutId || activeLutName ? { id: activeLutId, name: activeLutName } : undefined) as any,
                  lutAgeDays,
                }}
                getCapturedImages={(options) => {
                  if (!hiddenImageRef.current || !imagePreview) return null;
                  const img = hiddenImageRef.current;
                  const origW = img.naturalWidth;
                  const origH = img.naturalHeight;

                  // Use maxWidth from template settings, default to 1500px
                  const maxReportW = options?.maxWidth ?? 1500;
                  const scale = Math.min(1, maxReportW / origW);
                  const w = Math.round(origW * scale);
                  const h = Math.round(origH * scale);

                  // Helper: build ROI path from detection (scaled)
                  const buildRoiPath = (ctx: CanvasRenderingContext2D, det: DetectionResult) => {
                    if (det.contour_points && det.contour_points.length > 0) {
                      ctx.beginPath();
                      ctx.moveTo(det.contour_points[0].x * scale, det.contour_points[0].y * scale);
                      for (let i = 1; i < det.contour_points.length; i++) {
                        ctx.lineTo(det.contour_points[i].x * scale, det.contour_points[i].y * scale);
                      }
                      ctx.closePath();
                      if (det.inner_contour_points && det.inner_contour_points.length > 0) {
                        ctx.moveTo(det.inner_contour_points[0].x * scale, det.inner_contour_points[0].y * scale);
                        for (let i = 1; i < det.inner_contour_points.length; i++) {
                          ctx.lineTo(det.inner_contour_points[i].x * scale, det.inner_contour_points[i].y * scale);
                        }
                        ctx.closePath();
                      }
                    } else {
                      ctx.rect(
                        det.bounding_box.x * scale,
                        det.bounding_box.y * scale,
                        det.bounding_box.width * scale,
                        det.bounding_box.height * scale
                      );
                    }
                  };

                  // Helper: compute label text for a segment (matches preview)
                  const getLabelText = (segment: any): string => {
                    const useCorrected = showCorrected && activeLutData && segment.corrected_lab;
                    const lab = useCorrected ? segment.corrected_lab : segment.avg_lab;
                    const rgb = segment.avg_rgb;
                    const [hslH, hslS] = (() => {
                      // Simple RGB to HSL conversion for label display
                      const r = rgb.r / 255, g = rgb.g / 255, b = rgb.b / 255;
                      const max = Math.max(r, g, b), min = Math.min(r, g, b);
                      let h = 0, s = 0;
                      if (max !== min) {
                        s = (max - min) / (1 - Math.abs(max + min));
                        if (max === r) h = ((g - b) / (max - min)) * 60;
                        else if (max === g) h = 120 + ((b - r) / (max - min)) * 60;
                        else h = 240 + ((r - g) / (max - min)) * 60;
                        if (h < 0) h += 360;
                      }
                      return [Math.round(h), Math.round(s * 100)];
                    })();
                    const chroma = Math.sqrt(lab.a * lab.a + lab.b * lab.b);
                    let hue = (Math.atan2(lab.b, lab.a) * 180 / Math.PI + 360) % 360;

                    switch (overlayLabelVariable) {
                      case 'R': return `R:${rgb.r}`;
                      case 'G': return `G:${rgb.g}`;
                      case 'B': return `B:${rgb.b}`;
                      case 'L*': return `L*:${lab.l.toFixed(1)}`;
                      case 'a*': return `a*:${lab.a.toFixed(1)}`;
                      case 'b*': return `b*:${lab.b.toFixed(1)}`;
                      case 'S': return `S:${hslS}`;
                      case 'H': return `H:${hslH}`;
                      case 'C': return `C:${chroma.toFixed(1)}`;
                      case 'h°': return `h°:${hue.toFixed(1)}`;
                      case 'Shade': {
                        const seg = segment as any;
                        const useCorrected = showCorrected && activeLutData && seg.corrected_lab;
                        const shade = getShadeName(segment, useCorrected ? seg.corrected_lab : undefined);
                        return shade || `L*:${lab.l.toFixed(1)}`;
                      }
                      default: return `L*:${lab.l.toFixed(1)}`;
                    }
                  };

                  // Helper: draw overlays on a canvas context (scaled)
                  const colors = ['#FFD700', '#00FFFF', '#FF69B4', '#7FFF00', '#FF4500'];
                  const drawOverlays = (ctx: CanvasRenderingContext2D, withLabels: boolean) => {
                    if (evaluationResults.length === 0) return;
                    evaluationResults.forEach((evalResult, evalIdx) => {
                      const baseId = evalResult.object_id.replace(/_line_\d+$/, '');
                      const det = activeDetections.find(d => d.object_id === baseId);
                      if (!det) return;
                      const borderColor = colors[evalIdx % colors.length];

                      ctx.save();
                      buildRoiPath(ctx, det);
                      ctx.clip('evenodd');

                      // Draw segments with fill + outline (scaled)
                      evalResult.segments.forEach((segment) => {
                        const segFill = computeSegmentFillColor(segment, segmentFillOptions);
                        if (segment.polygon_points && segment.polygon_points.length > 0) {
                          ctx.fillStyle = segFill;
                          ctx.strokeStyle = 'rgba(255, 255, 255, 0.7)';
                          ctx.lineWidth = Math.max(1, scale);
                          ctx.beginPath();
                          ctx.moveTo(segment.polygon_points[0].x * scale, segment.polygon_points[0].y * scale);
                          for (let i = 1; i < segment.polygon_points.length; i++) {
                            ctx.lineTo(segment.polygon_points[i].x * scale, segment.polygon_points[i].y * scale);
                          }
                          ctx.closePath();
                          ctx.fill();
                          ctx.stroke();
                        } else {
                          ctx.fillStyle = segFill;
                          ctx.strokeStyle = 'rgba(255, 255, 255, 0.7)';
                          ctx.lineWidth = Math.max(1, scale);
                          const sx = segment.x * scale, sy = segment.y * scale;
                          const sw = segment.width * scale, sh = segment.height * scale;
                          ctx.fillRect(sx, sy, sw, sh);
                          ctx.strokeRect(sx, sy, sw, sh);
                        }
                      });

                      // Draw labels if requested (scaled)
                      if (withLabels && showLabels) {
                        const baseFontSize = options?.overlayFontSize ?? 14;
                        const fontSize = Math.max(6, Math.round(baseFontSize * scale / (maxReportW / origW)));
                        evalResult.segments.forEach((segment) => {
                          const labelText = getLabelText(segment);
                          let labelX: number, labelY: number;
                          if (segment.polygon_points && segment.polygon_points.length > 0) {
                            const pts = segment.polygon_points as { x: number; y: number }[];
                            labelX = pts.reduce((s, p) => s + p.x * scale, 0) / pts.length;
                            labelY = pts.reduce((s, p) => s + p.y * scale, 0) / pts.length;
                          } else {
                            labelX = (segment.x + segment.width / 2) * scale;
                            labelY = (segment.y + segment.height / 2) * scale;
                          }
                          ctx.fillStyle = 'white';
                          ctx.font = `bold ${fontSize}px sans-serif`;
                          ctx.textAlign = 'center';
                          ctx.textBaseline = 'middle';
                          ctx.shadowColor = 'rgba(0,0,0,0.8)';
                          ctx.shadowBlur = Math.max(1, 3 * scale);
                          ctx.fillText(labelText, labelX, labelY);
                          ctx.shadowBlur = 0;
                        });
                      }
                      ctx.restore();

                      // Draw ROI outline on top (not clipped, scaled)
                      ctx.strokeStyle = borderColor;
                      ctx.lineWidth = Math.max(1, 3 * scale);
                      buildRoiPath(ctx, det);
                      ctx.stroke();

                      // Draw object label just outside the ROI (scaled) — only in labeled variant
                      if (withLabels && showLabels) {
                        const baseObjFontSize = options?.overlayFontSize ? options.overlayFontSize + 2 : 16;
                        const objLabelFontSize = Math.max(8, Math.round(baseObjFontSize * scale / (maxReportW / origW)));
                        const pillPad = Math.max(2, Math.round(6 * scale));
                        const objLabel = `#${evalIdx + 1} | ${t('export_label_area')} ${Math.round(det.area)} px²${activePixelsPerMm > 0 ? ` (${(det.area / (activePixelsPerMm * activePixelsPerMm)).toFixed(1)} mm²)` : ''} | ${t('export_label_segments')} ${evalResult.segments.length}`;

                        let labelX: number, labelY: number;
                        if (det.contour_points && det.contour_points.length > 0) {
                          const minX = Math.min(...det.contour_points.map(p => p.x * scale));
                          const minY = Math.min(...det.contour_points.map(p => p.y * scale));
                          labelX = minX;
                          labelY = minY - pillPad;
                        } else {
                          labelX = det.bounding_box.x * scale;
                          labelY = det.bounding_box.y * scale - pillPad;
                        }

                        ctx.font = `bold ${objLabelFontSize}px sans-serif`;
                        const textMetrics = ctx.measureText(objLabel);
                        ctx.fillStyle = 'rgba(0,0,0,0.7)';
                        ctx.strokeStyle = 'none';
                        ctx.beginPath();
                        ctx.roundRect(labelX - pillPad, labelY - objLabelFontSize * 0.6, textMetrics.width + pillPad * 2, objLabelFontSize + pillPad * 2, pillPad);
                        ctx.fill();

                        ctx.fillStyle = 'white';
                        ctx.textAlign = 'left';
                        ctx.textBaseline = 'top';
                        ctx.fillText(objLabel, labelX - pillPad / 2, labelY - pillPad / 2);
                      }
                    });
                  };

                  // Create offscreen canvases for each variant (scaled down)
                  const createCanvas = (withLabels: boolean): string => {
                    const c = document.createElement('canvas');
                    c.width = w;
                    c.height = h;
                    const ctx = c.getContext('2d')!;
                    ctx.drawImage(img, 0, 0, w, h);
                    drawOverlays(ctx, withLabels);
                    return c.toDataURL('image/png', 0.85);
                  };

                  // Scale original image too
                  const scaleOriginal = (): string => {
                    const c = document.createElement('canvas');
                    c.width = w;
                    c.height = h;
                    const ctx = c.getContext('2d')!;
                    ctx.drawImage(img, 0, 0, w, h);
                    return c.toDataURL('image/png', 0.85);
                  };

                  return {
                    original: scaleOriginal(),
                    evaluated_labeled: createCanvas(true),
                    evaluated_unlabeled: createCanvas(false),
                  };
                }}
              />
            </div>
          </section>
         </div>

          {/* Right Panel: Detection Controls + Run Label (preview tab) */}
          {!manualMode && activeTab === 'preview' && (
            <div className="right-panel">
              {!easyMode && uploadedImage && (
                 <ThresholdControls
                   colorSpace={colorSpace}
                   onColorSpaceChange={(e) => setColorSpace(e.target.value)}
                   lowerH={lowerH} setLowerH={setLowerH}
                   lowerS={lowerS} setLowerS={setLowerS}
                   lowerV={lowerV} setLowerV={setLowerV}
                   upperH={upperH} setUpperH={setUpperH}
                   upperS={upperS} setUpperS={setUpperS}
                   upperV={upperV} setUpperV={setUpperV}
                   minArea={minArea} setMinArea={setMinArea}
                   maxArea={maxArea} setMaxArea={setMaxArea}
                    shrinkFactor={shrinkFactor} setShrinkFactor={setShrinkFactor}
                    inverseShrink={inverseShrink} setInverseShrink={setInverseShrink}
                    shrinkMode={shrinkMode} setShrinkMode={setShrinkMode}
                    shrinkDistance={shrinkDistance} setShrinkDistance={setShrinkDistance}
                    shrinkUnit={shrinkUnit} setShrinkUnit={setShrinkUnit}
                   excludeSides={excludeSides} setExcludeSides={setExcludeSides}
                   objectHeightMm={objectHeightMm} setObjectHeightMm={setObjectHeightMm}
                   cameraHeightMm={cameraHeightMm} setCameraHeightMm={setCameraHeightMm}
                   cameraOffsetXmm={cameraOffsetXmm} setCameraOffsetXmm={setCameraOffsetXmm}
                   cameraOffsetYmm={cameraOffsetYmm} setCameraOffsetYmm={setCameraOffsetYmm}
                   onDetect={handleDetect}
                   isAnalyzing={isAnalyzing}
                   hasImage={!!uploadedImage}
                   pixelsPerMm={activePixelsPerMm}
                   detectionMethod={detectionMethod}
                   setDetectionMethod={setDetectionMethod}
                   cannyBlurKernelSize={cannySettings.blurKernelSize}
                   setCannyBlurKernelSize={setCannyBlurKernelSize}
                   cannyThreshold1={cannySettings.cannyThreshold1}
                   setCannyThreshold1={setCannyThreshold1}
                   cannyThreshold2={cannySettings.cannyThreshold2}
                   setCannyThreshold2={setCannyThreshold2}
                   cannyApertureSize={cannySettings.apertureSize}
                   setCannyApertureSize={setCannyApertureSize}
                   cannyMorphKernelSize={cannySettings.morphKernelSize}
                   setCannyMorphKernelSize={setCannyMorphKernelSize}
                   ppShapeFilterEnabled={postProcessing.shapeFilterEnabled}
                   setPpShapeFilterEnabled={setPpShapeFilterEnabled}
                   ppMinCircularity={postProcessing.minCircularity}
                   setPpMinCircularity={setPpMinCircularity}
                   ppMinSolidity={postProcessing.minSolidity}
                   setPpMinSolidity={setPpMinSolidity}
                   ppMinExtent={postProcessing.minExtent}
                   setPpMinExtent={setPpMinExtent}
                   ppHullCleanupEnabled={postProcessing.hullCleanupEnabled}
                   setPpHullCleanupEnabled={setPpHullCleanupEnabled}
                    ppHullTolerancePx={postProcessing.hullTolerancePx}
                    setPpHullTolerancePx={setPpHullTolerancePx}
                    crackDetection={crackDetection}
                    setCrackDetection={setCrackDetection}
                     complianceMode={complianceMode}
                    setComplianceMode={setComplianceMode}
                    samMode={samSettings.mode}
                    setSAMMode={(m) => updateSAMSettings({ mode: m })}
                    textPrompt={samSettings.textPrompt}
                    setTextPrompt={(v) => updateSAMSettings({ textPrompt: v })}
                    samConfidenceThreshold={samSettings.confidenceThreshold}
                    setSAMConfidenceThreshold={(v) => updateSAMSettings({ confidenceThreshold: v })}
                    samMaskThreshold={samSettings.maskThreshold}
                    setSAMMaskThreshold={(v) => updateSAMSettings({ maskThreshold: v })}
                    />
               )}

              {/* Intermediate masks viewer for compliance */}
              {intermediateMasks.length > 0 && (
                <IntermediateMasksViewer masks={intermediateMasks} />
              )}

              {uploadedImage && (
                <RunLabelTile
                  tags={runTags}
                  onTagsChange={setRunTags}
                  onCollect={handleCollectRun}
                  disabled={evaluationResults.length === 0}
                  entryCount={collectedEntries.length}
                  defaultName={(displayUpload?.filename ?? uploadedImage.filename).replace(/\.[^.]+$/, '')}
                />
              )}
            </div>
          )}

         </div>

        {/* Save Preset Dialog */}
        {showSaveDialog && (
          <SavePresetDialog
            editingPresetId={editingPresetId}
            presetName={presetName}
            setPresetName={setPresetName}
            presetDescription={presetDescription}
            setPresetDescription={setPresetDescription}
            selectedCategory={selectedCategory}
            colorSpace={colorSpace}
            lowerH={lowerH} lowerS={lowerS} lowerV={lowerV}
            upperH={upperH} upperS={upperS} upperV={upperV}
            minArea={minArea} maxArea={maxArea}
             shrinkFactor={shrinkFactor} inverseShrink={inverseShrink}
             shrinkMode={shrinkMode} shrinkDistance={shrinkDistance} shrinkUnit={shrinkUnit}
            evaluationConfig={evaluationConfig}
            activePixelsPerMm={activePixelsPerMm}
            overlayMode={overlayMode}
            overlayOpacity={overlayOpacity}
            showLabels={showLabels}
            overlayLabelVariable={overlayLabelVariable}
            selectedClassConfig={selectedClassConfig}
            activeLutName={activeLutName}
            activeLutId={activeLutId}
            showCorrected={showCorrected}
            onSave={handleSavePreset}
            onDelete={handleDeletePreset}
            onClose={closeSaveDialog}
          />
        )}

        {/* Classification Rules Editor */}
        {showClassEditor && (
          <ClassRulesEditor
            selectedClassConfig={selectedClassConfig}
            activeClassConfig={activeClassConfig}
            setActiveClassConfig={setActiveClassConfig}
            onSave={async () => {
              if (!activeClassConfig) return;
              try {
                await updateClassificationConfig(selectedClassConfig, activeClassConfig);
                addToast(t('toast_rules_saved'), 'success');
              } catch (error) {
                addToast(typeof error === 'string' ? error : t('toast_save_failed'), 'error');
              }
            }}
            onClose={() => setShowClassEditor(false)}
          />
        )}

        {/* Calibration Panel Modal */}
        {showCalibration && (
            <ColorCheckerPanel isAdmin={isAdmin} onClose={() => {
              setShowCalibration(false);
              // Reload LUTs after calibration
              getLuts().then(r => {
                if (r.data.success) {
                  setSavedLuts((r.data.luts || []).map(l => ({ id: l.id, name: l.name, created_at: l.created_at, pixels_per_mm: l.pixels_per_mm || 0 })));
                }
              }).catch(() => {});
            }} />
         )}

      {/* Toast Notifications */}
      <ToastContainer toasts={toasts} />

    </div>
  );
}
