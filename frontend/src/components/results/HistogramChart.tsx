import React from 'react';
import { useTranslation } from 'react-i18next';
import type { PixelSegmentationResult, ColormapMode, HistogramBin } from '../../types/analysis';
import { valueToColor } from '../../utils/colormap';
import type { CategoricalBin } from '../../utils/histogram';

interface HistogramChartProps {
  pixelResults: PixelSegmentationResult[];
  metricVariable: string;
  histogramScope: 'per_object' | 'aggregated';
  colormapMode: ColormapMode;
  gradientColors?: { from: string; to: string };
}

export interface HistogramBarsProps {
  /** Numeric equal-width bins (pixel + numeric segment histograms). */
  bins?: HistogramBin[];
  /** Categorical bars, one per category (Shade histogram). Mutually exclusive with `bins`. */
  categorical?: CategoricalBin[];
  /** Value-mapped bar colors (pixel histogram). Ignored when `solidColor` is set. */
  colormapMode?: ColormapMode;
  gradientColors?: { from: string; to: string };
  /** When set, all bars use this single color (segment histograms) instead of the value-mapped pixel colormap. */
  solidColor?: string;
}

/**
 * Pure SVG bar chart, shared by the results-tab histograms (pixel and
 * segment methods) and the report preview. Mirrors the backend
 * _histogram_svg geometry (viewBox 1000x230, viridis bars, min/max axis).
 *
 * Supports two modes: numeric equal-width bins (`bins`) and categorical
 * one-per-category bars (`categorical`, e.g. one bar per Shade).
 */
export const HistogramBars: React.FC<HistogramBarsProps> = ({ bins, categorical, colormapMode, gradientColors, solidColor }) => {
  const isCategorical = !!categorical;
  const bars: { count: number }[] = isCategorical ? (categorical as CategoricalBin[]) : (bins ?? []);
  if (bars.length === 0) return null;

  const n = bars.length;
  const maxCount = Math.max(...bars.map((b: { count: number }) => b.count));
  const chartHeight = 200;
  // Top padding so the count label above the tallest bar is not clipped, and
  // bottom padding for the axis / category labels.
  const topPad = 18;
  const bottomPad = 18;
  const baseline = topPad + chartHeight;
  const viewBoxHeight = baseline + bottomPad;
  const barGap = 1;
  const viewBoxWidth = 1000;
  const barWidth = (viewBoxWidth - barGap * (n + 1)) / n;

  const minVal = bins && bins.length ? bins[0].low : 0;
  const maxVal = bins && bins.length ? bins[bins.length - 1].high : 0;
  const showCategoryLabels = isCategorical && n <= 40;

  return (
    <div style={{ width: '100%', overflowX: 'auto' }}>
      <svg viewBox={`0 0 ${viewBoxWidth} ${viewBoxHeight}`} preserveAspectRatio="xMidYMid meet" style={{ display: 'block', width: '100%', maxWidth: `${viewBoxWidth}px`, height: `${viewBoxHeight}px` }}>
      {bars.map((bar: { count: number }, i: number) => {
        const barH = maxCount > 0 ? (bar.count / maxCount) * chartHeight : 0;
        const x = barGap + i * (barWidth + barGap);
        const y = baseline - barH;
        let color: string;
        if (isCategorical) {
          color = solidColor ?? '#4f9cf9';
        } else {
          const bin = (bins as HistogramBin[])[i];
          const t_val = maxVal !== minVal ? (bin.low - minVal) / (maxVal - minVal) : 0;
          color = solidColor ?? valueToColor(t_val, 0, 1, colormapMode ?? 'viridis', false, gradientColors);
        }

        return (
          <g key={i}>
            <rect x={x} y={y} width={barWidth} height={barH} fill={color} stroke="rgba(255,255,255,0.3)" strokeWidth="0.5" />
            {n <= 40 && (
              <text
                x={x + barWidth / 2}
                y={y - 5}
                fill="#ccc"
                fontSize="12"
                textAnchor="middle"
              >
                {bar.count > 0 ? bar.count : ''}
              </text>
            )}
            {showCategoryLabels && (
              <text
                x={x + barWidth / 2}
                y={baseline + 14}
                fill="#bbb"
                fontSize="12"
                textAnchor="middle"
              >
                {(categorical as CategoricalBin[])[i].label}
              </text>
            )}
          </g>
        );
      })}
      <line x1={barGap} y1={baseline} x2={viewBoxWidth - barGap} y2={baseline} stroke="#666" strokeWidth="1" />
      {!isCategorical && (
        <>
          <text x={barGap} y={baseline + 14} fill="#bbb" fontSize="11">{minVal.toFixed(1)}</text>
          <text x={viewBoxWidth - barGap} y={baseline + 14} fill="#bbb" fontSize="11" textAnchor="end">{maxVal.toFixed(1)}</text>
        </>
      )}
    </svg>
    </div>
  );
};

export const HistogramChart: React.FC<HistogramChartProps> = ({
  pixelResults,
  metricVariable,
  histogramScope,
  colormapMode,
  gradientColors,
}) => {
  const { t } = useTranslation('results');

  if (pixelResults.length === 0 || metricVariable === 'Shade') return null;

  const getMetricStats = (result: PixelSegmentationResult) => {
    switch (metricVariable) {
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

  const renderHistogram = (result: PixelSegmentationResult, title: string) => {
    const bins = result.histogram;
    if (bins.length === 0) return null;

    return (
      <div key={title} style={{ marginBottom: '20px' }}>
        <h4 className="section-heading">{title}</h4>
        <HistogramBars bins={bins} colormapMode={colormapMode} gradientColors={gradientColors} />
      </div>
    );
  };

  if (histogramScope === 'aggregated') {
    const mergedBins: Record<string, number> = {};
    let globalMin = Infinity;
    let globalMax = -Infinity;

    for (const result of pixelResults) {
      const stats = getMetricStats(result);
      globalMin = Math.min(globalMin, stats.min);
      globalMax = Math.max(globalMax, stats.max);
    }

    if (!isFinite(globalMin)) return null;

    const binCount = pixelResults[0]?.histogram.length ?? 30;
    const binWidth = (globalMax - globalMin) / binCount || 1;

    for (const result of pixelResults) {
      for (const bin of result.histogram) {
        const midPoint = (bin.low + bin.high) / 2;
        const key = Math.floor((midPoint - globalMin) / binWidth).toString();
        mergedBins[key] = (mergedBins[key] || 0) + bin.count;
      }
    }

    const aggregated: { low: number; high: number; count: number }[] = [];
    for (let i = 0; i < binCount; i++) {
      aggregated.push({
        low: globalMin + i * binWidth,
        high: globalMin + (i + 1) * binWidth,
        count: mergedBins[i.toString()] || 0,
      });
    }

    const fakeResult: PixelSegmentationResult = {
      objectId: 'aggregated',
      pixelCount: aggregated.reduce((s, b) => s + b.count, 0),
      rgb: { r: { min: 0, max: 0, mean: 0, median: 0, std: 0, pixelCount: 0, quantiles: { q1: 0, q5: 0, q25: 0, q75: 0, q95: 0, q99: 0 } }, g: { min: 0, max: 0, mean: 0, median: 0, std: 0, pixelCount: 0, quantiles: { q1: 0, q5: 0, q25: 0, q75: 0, q95: 0, q99: 0 } }, b: { min: 0, max: 0, mean: 0, median: 0, std: 0, pixelCount: 0, quantiles: { q1: 0, q5: 0, q25: 0, q75: 0, q95: 0, q99: 0 } } },
      lab: { l: { min: globalMin, max: globalMax, mean: 0, median: 0, std: 0, pixelCount: 0, quantiles: { q1: 0, q5: 0, q25: 0, q75: 0, q95: 0, q99: 0 } }, a: { min: 0, max: 0, mean: 0, median: 0, std: 0, pixelCount: 0, quantiles: { q1: 0, q5: 0, q25: 0, q75: 0, q95: 0, q99: 0 } }, b: { min: 0, max: 0, mean: 0, median: 0, std: 0, pixelCount: 0, quantiles: { q1: 0, q5: 0, q25: 0, q75: 0, q95: 0, q99: 0 } } },
      cielch: { c: { min: 0, max: 0, mean: 0, median: 0, std: 0, pixelCount: 0, quantiles: { q1: 0, q5: 0, q25: 0, q75: 0, q95: 0, q99: 0 } }, h: { min: 0, max: 0, mean: 0, median: 0, std: 0, pixelCount: 0, quantiles: { q1: 0, q5: 0, q25: 0, q75: 0, q95: 0, q99: 0 } } },
      histogram: aggregated,
    };

    return renderHistogram(fakeResult, `${t('heading_histogram')} (${metricVariable})`);
  }

  return (
    <div>
      {pixelResults.map((result, idx) =>
        renderHistogram(result, `${t('heading_histogram')} — ${t('col_object_id')} ${idx + 1}`)
      )}
    </div>
  );
};
