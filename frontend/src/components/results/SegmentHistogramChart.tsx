import React from 'react';
import { useTranslation } from 'react-i18next';
import type { EvaluationResult, SegmentStats } from '../../types/analysis';
import {
  buildHistogram,
  buildCategoricalHistogram,
  evaluationHistogramValues,
  evaluationCategoricalValues,
  segmentShadeLabel,
  type CategoricalBin,
} from '../../utils/histogram';
import { HistogramBars } from './HistogramChart';

interface SegmentHistogramChartProps {
  evaluations: EvaluationResult[];
  /** Metric to histogram (L*, a*, b*, C, h°, L, S, H, R, G, B, area, Shade). */
  variable: string;
  histogramScope: 'per_object' | 'aggregated';
  binCount: number;
  /** Live shade resolver (matches the overlay / segment table). Optional. */
  getShadeName?: (segment: SegmentStats, correctedLab?: { l: number; a: number; b: number }) => string | null;
}

/**
 * Histogram of per-segment metric values for the segment-based evaluation
 * methods (square_grid, radial_13, circle_spot, diametral_line) — the same
 * building block the report histogram section renders server-side.
 *
 * The variable is chosen explicitly (independent of the pixel metric and the
 * overlay label). For "Shade" it is categorical: one bar per shade. The bars
 * use a single color — the colormap belongs to the pixel analysis, not the
 * histogram.
 */
export const SegmentHistogramChart: React.FC<SegmentHistogramChartProps> = ({
  evaluations,
  variable,
  histogramScope,
  binCount,
  getShadeName,
}) => {
  const { t } = useTranslation('results');
  const isShade = variable === 'Shade';

  // ── Categorical (Shade): one bar per shade ──────────────────────
  if (isShade) {
    const perObject = evaluationCategoricalValues(
      evaluations,
      seg => segmentShadeLabel(seg, getShadeName),
    );
    if (perObject.length === 0) return null;

    const renderCat = (title: string, values: string[]) => {
      const bins = buildCategoricalHistogram(values);
      if (bins.length === 0) return null;
      return (
        <div key={title} style={{ marginBottom: '20px' }}>
          <h4 className="section-heading">{title}</h4>
          <HistogramBars categorical={bins as CategoricalBin[]} solidColor="#4f9cf9" />
        </div>
      );
    };

    if (histogramScope === 'aggregated') {
      return renderCat(`${t('heading_histogram')} (${variable})`, perObject.flatMap(o => o.values));
    }
    return (
      <div>
        {perObject.map((o, idx) =>
          renderCat(`${t('heading_histogram')} — ${t('col_object_id')} ${idx + 1} (${variable})`, o.values)
        )}
      </div>
    );
  }

  // ── Numeric: equal-width bins ───────────────────────────────────
  const perObject = evaluationHistogramValues(evaluations, variable);
  if (perObject.length === 0) return null;

  const renderChart = (title: string, values: number[]) => {
    const bins = buildHistogram(values, binCount);
    if (bins.length === 0) return null;
    return (
      <div key={title} style={{ marginBottom: '20px' }}>
        <h4 className="section-heading">{title}</h4>
        <HistogramBars bins={bins} solidColor="#4f9cf9" />
      </div>
    );
  };

  if (histogramScope === 'aggregated') {
    const allValues = perObject.flatMap(o => o.values);
    return renderChart(`${t('heading_histogram')} (${variable})`, allValues);
  }

  return (
    <div>
      {perObject.map((o, idx) =>
        renderChart(`${t('heading_histogram')} — ${t('col_object_id')} ${idx + 1} (${variable})`, o.values)
      )}
    </div>
  );
};
