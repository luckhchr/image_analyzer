import type { DetectionResult, EvaluationResult } from '../types/analysis';
import {
  buildHistogram,
  buildCategoricalHistogram,
  segmentMetricValue,
  segmentShadeLabel,
} from './histogram';

/** Quote a CSV field if it contains a comma, quote or newline. */
function csvField(value: string): string {
  if (/[",\n\r]/.test(value)) {
    return '"' + value.replace(/"/g, '""') + '"';
  }
  return value;
}

export interface CsvExportData {
  activeDetections: DetectionResult[];
  evaluationResults: EvaluationResult[];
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
  evaluationConfig: {
    segmentation_type: string;
    segment_size: { width: number; height: number };
    segment_size_unit: 'px' | 'mm';
    min_segment_area: number;
    min_segment_mode?: 'absolute' | 'percent';
    min_segment_percent?: number;
  };
  activeClassConfig: { name: string } | null;
  uploadedImage: { path: string; width: number; height: number } | null;
  // Histogram settings — mirror the results-tab segment histogram.
  histogramVariable: string;
  histogramScope: 'per_object' | 'aggregated';
  histogramBins: number;
  getShadeName?: (segment: any, correctedLab?: any) => string | null;
}

export function generateCsvExport(data: CsvExportData): string {
  const {
    activeDetections, evaluationResults, activePixelsPerMm, hasLutData, comMetric,
    selectedCategory, colorSpace, lowerH, lowerS, lowerV, upperH, upperS, upperV,
    minArea, maxArea, shrinkFactor, inverseShrink, shrinkMode, shrinkDistance, shrinkUnit, excludeSides, objectHeightMm,
    cameraHeightMm, cameraOffsetXmm, cameraOffsetYmm, evaluationConfig, activeClassConfig, uploadedImage,
    histogramVariable, histogramScope, histogramBins, getShadeName
  } = data;

  const hasCorrected = hasLutData && evaluationResults.some(r => r.segments.some((s: any) => s.corrected_lab));
  const hasClassification = !!activeClassConfig;
  const rows: string[] = [];

  // Detection results section
  if (activeDetections.length > 0) {
    rows.push('DETECTION RESULTS');
    const detHeaders = ['Object ID', 'Area (px²)'];
    if (activePixelsPerMm > 0) detHeaders.push('Area (mm²)', 'Centroid X (mm)', 'Centroid Y (mm)');
    detHeaders.push('Centroid X (px)', 'Centroid Y (px)');
    rows.push(detHeaders.join(','));

    activeDetections.forEach((det, idx) => {
      const cells: string[] = [String(idx + 1), String(Math.round(det.area))];
      if (activePixelsPerMm > 0 && det.centroid) {
        cells.push(
          (det.area / (activePixelsPerMm * activePixelsPerMm)).toFixed(2),
          (det.centroid.x / activePixelsPerMm).toFixed(2),
          (det.centroid.y / activePixelsPerMm).toFixed(2)
        );
      }
      cells.push(String(det.centroid?.x || '-'), String(det.centroid?.y || '-'));
      rows.push(cells.join(','));
    });
  }

  // Separator between sections
  if (activeDetections.length > 0 && evaluationResults.length > 0) {
    rows.push('');
  }

  // Segment evaluation section
  if (evaluationResults.length > 0) {
    rows.push('SEGMENT EVALUATION');
    const headers = ['Object ID', 'Segment ID', 'Area (px²)'];
    if (activePixelsPerMm > 0) headers.push('Area (mm²)', 'X (mm)', 'Y (mm)');
    headers.push('X (px)', 'Y (px)', 'Avg R', 'Avg G', 'Avg B', 'HSL H°', 'HSL S%', 'HSL L%', 'Avg L*', 'Avg a*', 'Avg b*', 'CIELCh C', 'CIELCh h°');
    if (hasCorrected) headers.push('Corr L*', 'Corr a*', 'Corr b*', 'Corr CIELCh C', 'Corr CIELCh h°');
    headers.push('Std R', 'Std G', 'Std B', 'Std H', 'Std S', 'Std L');
    if (hasClassification) headers.push('Classification');
    rows.push(headers.join(','));

    evaluationResults.forEach((evalResult, evalIdx) => {
      evalResult.segments.forEach((segment, segIdx) => {
        const c = Math.sqrt(segment.avg_lab.a * segment.avg_lab.a + segment.avg_lab.b * segment.avg_lab.b);
        const h = (Math.atan2(segment.avg_lab.b, segment.avg_lab.a) * 180 / Math.PI + 360) % 360;
        const cells: string[] = [
          String(evalIdx + 1),
          String(segIdx + 1),
          String(segment.area),
          ...(activePixelsPerMm > 0 ? [
            (segment.area / (activePixelsPerMm * activePixelsPerMm)).toFixed(2),
            (segment.x / activePixelsPerMm).toFixed(2),
            (segment.y / activePixelsPerMm).toFixed(2)
          ] : []),
          String(segment.x),
          String(segment.y),
          String(segment.avg_rgb.r),
          String(segment.avg_rgb.g),
          String(segment.avg_rgb.b),
          String(segment.avg_hsl.h),
          String(segment.avg_hsl.s),
          String(segment.avg_hsl.l),
          segment.avg_lab.l.toFixed(1),
          segment.avg_lab.a.toFixed(1),
          segment.avg_lab.b.toFixed(1),
          c.toFixed(1),
          h.toFixed(1)
        ];

        const cl = (segment as any).corrected_lab;
        if (hasCorrected && cl) {
          const cc = Math.sqrt(cl.a * cl.a + cl.b * cl.b);
          const ch = (Math.atan2(cl.b, cl.a) * 180 / Math.PI + 360) % 360;
          cells.push(
            cl.l.toFixed(1), cl.a.toFixed(1), cl.b.toFixed(1),
            cc.toFixed(1), ch.toFixed(1)
          );
        } else if (hasCorrected) {
          cells.push('', '', '', '', '');
        }

        cells.push(
          String(segment.std_rgb.r), String(segment.std_rgb.g), String(segment.std_rgb.b),
          String(Math.round(segment.std_hsl.h)), String(Math.round(segment.std_hsl.s)), String(Math.round(segment.std_hsl.l))
        );

        if (hasClassification) {
          const shade = (segment as any).shade_name;
          cells.push(shade || '');
        }

        rows.push(cells.join(','));
      });
    });
  }

  // Histogram section (mirror of the results-tab segment histogram)
  if (evaluationResults.length > 0) {
    const isShade = histogramVariable === 'Shade';
    const getValue = (seg: any): string | number | null => {
      if (isShade) return segmentShadeLabel(seg, getShadeName);
      const v = segmentMetricValue(seg, histogramVariable);
      return v != null && Number.isFinite(v) ? v : null;
    };

    if (histogramScope === 'aggregated') {
      const allValues: (string | number)[] = [];
      evaluationResults.forEach(ev => {
        (ev.segments || []).forEach(seg => {
          const v = getValue(seg);
          if (v != null) allValues.push(v);
        });
      });
      if (allValues.length > 0) {
        rows.push('');
        rows.push(`HISTOGRAM (${histogramVariable})`);
        if (isShade) {
          rows.push('Shade,Count');
          buildCategoricalHistogram(allValues as string[]).forEach(b => rows.push(`${csvField(b.label)},${b.count}`));
        } else {
          rows.push('Bin Low,Bin High,Count');
          buildHistogram(allValues as number[], histogramBins).forEach(b => rows.push(`${b.low.toFixed(2)},${b.high.toFixed(2)},${b.count}`));
        }
      }
    } else {
      // per-object: keep the same 1-based Object ID numbering as the segment table
      const anyValues = evaluationResults.some(ev => (ev.segments || []).some(seg => getValue(seg) != null));
      if (anyValues) {
        rows.push('');
        rows.push(`HISTOGRAM (${histogramVariable})`);
        rows.push(isShade ? 'Object ID,Shade,Count' : 'Object ID,Bin Low,Bin High,Count');
        evaluationResults.forEach((ev, evalIdx) => {
          const values: (string | number)[] = [];
          (ev.segments || []).forEach(seg => {
            const v = getValue(seg);
            if (v != null) values.push(v);
          });
          if (values.length === 0) return;
          if (isShade) {
            buildCategoricalHistogram(values as string[]).forEach(b => rows.push(`${evalIdx + 1},${csvField(b.label)},${b.count}`));
          } else {
            buildHistogram(values as number[], histogramBins).forEach(b => rows.push(`${evalIdx + 1},${b.low.toFixed(2)},${b.high.toFixed(2)},${b.count}`));
          }
        });
      }
    }
  }

  // Center of Mass section
  if (evaluationResults.length > 0 && comMetric !== 'none') {
    rows.push('');
    rows.push('CENTER OF MASS ANALYSIS');
    const comHeaders = ['Object ID', 'Geometric X (px)', 'Geometric Y (px)'];
    if (activePixelsPerMm > 0) comHeaders.push('Geometric X (mm)', 'Geometric Y (mm)');
    comHeaders.push('CoM X (px)', 'CoM Y (px)');
    if (activePixelsPerMm > 0) comHeaders.push('CoM X (mm)', 'CoM Y (mm)');
    comHeaders.push('Distance (px)');
    if (activePixelsPerMm > 0) comHeaders.push('Distance (mm)');
    rows.push(comHeaders.join(','));

    evaluationResults.forEach((result, idx) => {
      const gc = result.geometric_center;
      const com = result.center_of_mass;
      const dist = result.com_distance_px ?? 0;
      const cells: string[] = [String(idx + 1)];

      if (gc) {
        cells.push(String(Math.round(gc.x)), String(Math.round(gc.y)));
        if (activePixelsPerMm > 0) {
          cells.push(
            (gc.x / activePixelsPerMm).toFixed(2),
            (gc.y / activePixelsPerMm).toFixed(2)
          );
        }
      } else {
        cells.push('-', '-');
        if (activePixelsPerMm > 0) cells.push('', '');
      }

      if (com) {
        cells.push(String(Math.round(com.x)), String(Math.round(com.y)));
        if (activePixelsPerMm > 0) {
          cells.push(
            (com.x / activePixelsPerMm).toFixed(2),
            (com.y / activePixelsPerMm).toFixed(2)
          );
        }
      } else {
        cells.push('-', '-');
        if (activePixelsPerMm > 0) cells.push('', '');
      }

      cells.push(dist.toFixed(1));
      if (activePixelsPerMm > 0) {
        cells.push((dist / activePixelsPerMm).toFixed(2));
      }
      rows.push(cells.join(','));
    });
  }

  // Metadata footer
  const now = new Date();
  const dateStr = now.toLocaleDateString('en-GB');
  const timeStr = now.toLocaleTimeString('en-GB', { hour12: false });
  rows.push('');
  rows.push('METADATA');
  rows.push('Date,' + dateStr);
  rows.push('Time,' + timeStr);

  // Detection settings
  if (activeDetections.length > 0) {
    rows.push('Detection Preset,' + selectedCategory + ' / ' + colorSpace.toUpperCase());
    rows.push('Lower Threshold,[' + lowerH + ', ' + lowerS + ', ' + lowerV + ']');
    rows.push('Upper Threshold,[' + upperH + ', ' + upperS + ', ' + upperV + ']');
    rows.push('Min Area (px²),' + minArea);
    rows.push('Max Area (px²),' + (maxArea >= 10000000 ? '∞' : maxArea));
    const shrinkLabel = shrinkMode === 'distance'
      ? `${shrinkDistance ?? 0} ${shrinkUnit ?? 'px'}`
      : `${Math.round(shrinkFactor * 100)}%`;
    rows.push('ROI Shrink,' + shrinkLabel);
    if (inverseShrink) rows.push('Inverse Shrink,outer ring');
    if (excludeSides && activePixelsPerMm > 0) {
      rows.push('Exclude Sides,enabled (obj: ' + objectHeightMm + 'mm, cam: ' + cameraHeightMm + 'mm, offX: ' + cameraOffsetXmm + 'mm, offY: ' + cameraOffsetYmm + 'mm)');
    }
  }

  // Evaluation settings
  if (evaluationResults.length > 0) {
    const effUnit = evaluationConfig.segment_size_unit === 'mm' && activePixelsPerMm > 0 ? 'mm' : 'px';
    rows.push('Segmentation,' + evaluationConfig.segmentation_type);
    rows.push('Segment Size,' + evaluationConfig.segment_size.width + ' x ' + evaluationConfig.segment_size.height + ' ' + effUnit);
    if (evaluationConfig.min_segment_mode === 'percent') {
      if ((evaluationConfig.min_segment_percent ?? 0) > 0) {
        rows.push('Min Segment Size,' + evaluationConfig.min_segment_percent + '% of segment size');
      }
    } else if (evaluationConfig.min_segment_area > 0) {
      rows.push('Min Segment Area,' + evaluationConfig.min_segment_area + ' px²' +
        (activePixelsPerMm > 0 ? ` (${(evaluationConfig.min_segment_area / (activePixelsPerMm * activePixelsPerMm)).toFixed(2)} mm²)` : ''));
    }
  }

  // Classification settings
  if (activeClassConfig) {
    rows.push('Classification Config,' + activeClassConfig.name);
  }

  // Image info
  if (uploadedImage) {
    rows.push('Image Path,' + uploadedImage.path);
    rows.push('Image Size,' + uploadedImage.width + ' x ' + uploadedImage.height + ' px');
  }

  return '\uFEFF' + rows.join('\r\n');
}

export function downloadCsv(csvContent: string, filename: string) {
  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
