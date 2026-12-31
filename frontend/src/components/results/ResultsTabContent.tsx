import { useTranslation } from 'react-i18next';
import { FileSpreadsheet } from 'lucide-react';
import type { DetectionResult, EvaluationConfig, ClassificationConfig, PixelSegmentationResult, PixelConfig, SegmentStats } from '../../types/analysis';
import { generateCsvExport, downloadCsv } from '../../utils/csvExport';
import { DetectionTable } from './DetectionTable';
import { EvaluationSegmentTable } from './EvaluationSegmentTable';
import { ComAnalysisTable } from './ComAnalysisTable';
import { PixelStatsTable } from './PixelStatsTable';
import { HistogramChart } from './HistogramChart';
import { SegmentHistogramChart } from './SegmentHistogramChart';

interface ResultsTabContentProps {
  activeDetections: DetectionResult[];
  evaluationResults: any[];
  pixelResults: PixelSegmentationResult[];
  pixelConfig: PixelConfig;
  overlayLabelVariable: string;
  activePixelsPerMm: number;
  hasLutData: boolean;
  comMetric: string;
  selectedCategory: string;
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
  shrinkMode?: 'percent' | 'distance';
  shrinkDistance?: number;
  shrinkUnit?: 'px' | 'mm';
  excludeSides: boolean;
  objectHeightMm: number;
  cameraHeightMm: number;
  cameraOffsetXmm: number;
  cameraOffsetYmm: number;
  evaluationConfig: EvaluationConfig;
  activeClassConfig: ClassificationConfig | null;
  getShadeName: (segment: SegmentStats, correctedLab?: { l: number; a: number; b: number }) => string | null;
  uploadedImage: { path: string; width: number; height: number } | null;
}

export function ResultsTabContent({
  activeDetections,
  evaluationResults,
  pixelResults,
  pixelConfig,
  overlayLabelVariable,
  activePixelsPerMm,
  hasLutData,
  comMetric,
  selectedCategory,
  colorSpace,
  lowerH,
  lowerS,
  lowerV,
  upperH,
  upperS,
  upperV,
  minArea,
  maxArea,
  shrinkFactor,
  inverseShrink,
  shrinkMode,
  shrinkDistance,
  shrinkUnit,
  excludeSides,
  objectHeightMm,
  cameraHeightMm,
  cameraOffsetXmm,
  cameraOffsetYmm,
  evaluationConfig,
  activeClassConfig,
  getShadeName,
  uploadedImage,
}: ResultsTabContentProps) {
  const { t } = useTranslation('results');

  const handleExportCsv = () => {
    const csvContent = generateCsvExport({
      activeDetections,
      evaluationResults,
      activePixelsPerMm,
      hasLutData,
      comMetric,
      selectedCategory,
      colorSpace,
      lowerH,
      lowerS,
      lowerV,
      upperH,
      upperS,
      upperV,
      minArea,
      maxArea,
      shrinkFactor,
      inverseShrink,
      shrinkMode,
      shrinkDistance,
      shrinkUnit,
      excludeSides,
      objectHeightMm,
      cameraHeightMm,
      cameraOffsetXmm,
      cameraOffsetYmm,
      evaluationConfig,
      activeClassConfig,
      uploadedImage,
      histogramVariable: pixelConfig.histogramVariable || 'L*',
      histogramScope: pixelConfig.histogramScope,
      histogramBins: pixelConfig.histogramBins,
      getShadeName,
    });

    downloadCsv(csvContent, `detection_results_${new Date().toISOString().slice(0, 10)}.csv`);
  };

  const isPixelMode = evaluationConfig.segmentation_type === 'pixel';

  return (
    <div className="p-0">
      <div style={{ marginBottom: '15px', display: 'flex', justifyContent: 'flex-end', marginRight: '10px' }}>
        <button
          onClick={handleExportCsv}
          className={`ctrl-btn-sm${activeDetections.length > 0 ? ' btn-action' : ''}`}
        >
          <FileSpreadsheet className="ui-icon" />{t('btn_export_csv')}
        </button>
      </div>

      <DetectionTable
        detections={activeDetections}
        pixelsPerMm={activePixelsPerMm}
      />

      {/* Pixel Mode Results */}
      {isPixelMode && (
        <>
          <PixelStatsTable pixelResults={pixelResults} metricVariable={overlayLabelVariable} />
          <HistogramChart
            pixelResults={pixelResults}
            metricVariable={overlayLabelVariable}
            histogramScope={pixelConfig.histogramScope}
            colormapMode={pixelConfig.colormapMode}
            gradientColors={pixelConfig.gradientColors}
          />
        </>
      )}

      {/* Segment Mode Results */}
      {!isPixelMode && (
        <>
          {/* Evaluation Results */}
          <EvaluationSegmentTable
            evaluationResults={evaluationResults}
            pixelsPerMm={activePixelsPerMm}
            hasLutData={hasLutData}
            classConfig={activeClassConfig}
            getShadeName={getShadeName}
          />

          {/* Histogram of per-segment metric values (same block as the report) */}
          <SegmentHistogramChart
            evaluations={evaluationResults}
            variable={pixelConfig.histogramVariable || 'L*'}
            histogramScope={pixelConfig.histogramScope}
            binCount={pixelConfig.histogramBins}
            getShadeName={getShadeName}
          />

          {/* Object Summary - Center of Mass */}
          <ComAnalysisTable
            evaluationResults={evaluationResults}
            pixelsPerMm={activePixelsPerMm}
            comMetric={comMetric}
          />
        </>
      )}
    </div>
  );
}
