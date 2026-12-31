import React from 'react';
import { useTranslation } from 'react-i18next';
import type { PixelSegmentationResult, ClassificationBreakdownEntry } from '../../types/analysis';

interface PixelStatsTableProps {
  pixelResults: PixelSegmentationResult[];
  metricVariable: string;
}

export const PixelStatsTable: React.FC<PixelStatsTableProps> = ({ pixelResults, metricVariable }) => {
  const { t } = useTranslation('results');

  if (pixelResults.length === 0) {
    return <p className="empty-state">{t('msg_run_pixel_eval_first')}</p>;
  }

  const totalPixels = pixelResults.reduce((sum, r) => sum + r.pixelCount, 0);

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

  const metricLabel = (metric: string) => {
    switch (metric) {
      case 'L*': return 'L*';
      case 'a*': return 'a*';
      case 'b*': return 'b*';
      case 'C': return 'C*';
      case 'h°': return 'h°';
      case 'R': return 'R';
      case 'G': return 'G';
      case 'B': return 'B';
      default: return metric;
    }
  };

  const isShadeMode = metricVariable === 'Shade';

  return (
    <>
      <div className="results-summary" style={{ marginBottom: '15px' }}>
        {t('msg_pixel_stats_summary', { count: totalPixels.toLocaleString(), objects: pixelResults.length })}
      </div>

      {!isShadeMode && (
        <>
          <h4 className="section-heading">{metricLabel(metricVariable)} — {t('heading_per_object_stats')}</h4>

          <div style={{ overflowX: 'auto', marginBottom: '20px' }}>
            <table className="results-table">
              <thead>
                <tr>
                  <th>{t('col_object_id')}</th>
                  <th>{t('col_pixels')}</th>
                  <th>Min</th>
                  <th>Max</th>
                  <th>Mean</th>
                  <th>Median</th>
                  <th>Std</th>
                  <th>Q1</th>
                  <th>Q5</th>
                  <th>Q25</th>
                  <th>Q75</th>
                  <th>Q95</th>
                  <th>Q99</th>
                </tr>
              </thead>
              <tbody>
                {pixelResults.map((result, idx) => {
                  const stats = getMetricStats(result);
                  return (
                    <tr key={result.objectId}>
                      <td>{idx + 1}</td>
                      <td>{stats.pixelCount.toLocaleString()}</td>
                      <td>{stats.min.toFixed(2)}</td>
                      <td>{stats.max.toFixed(2)}</td>
                      <td>{stats.mean.toFixed(2)}</td>
                      <td>{stats.median.toFixed(2)}</td>
                      <td>{stats.std.toFixed(2)}</td>
                      <td>{stats.quantiles.q1.toFixed(2)}</td>
                      <td>{stats.quantiles.q5.toFixed(2)}</td>
                      <td>{stats.quantiles.q25.toFixed(2)}</td>
                      <td>{stats.quantiles.q75.toFixed(2)}</td>
                      <td>{stats.quantiles.q95.toFixed(2)}</td>
                      <td>{stats.quantiles.q99.toFixed(2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}

      {pixelResults.some(r => r.classificationBreakdown && r.classificationBreakdown!.length > 0) && (
        <>
          <h4 className="section-heading">{t('heading_classification_breakdown')}</h4>
          <div style={{ overflowX: 'auto' }}>
            <table className="results-table">
              <thead>
                <tr>
                  <th>{t('col_object_id')}</th>
                  <th>{t('col_rule_name')}</th>
                  <th>{t('col_pixels_matched')}</th>
                  <th>{t('col_percentage')}</th>
                </tr>
              </thead>
              <tbody>
                {pixelResults.flatMap((result, idx) => {
                  if (!result.classificationBreakdown || result.classificationBreakdown.length === 0) return [];
                  return result.classificationBreakdown.map((entry: ClassificationBreakdownEntry, _entryIdx: number) => (
                    <tr key={`${result.objectId}_${_entryIdx}`}>
                      <td>{idx + 1}</td>
                      <td style={{ fontWeight: 'bold' }}>{entry.ruleName}</td>
                      <td>{entry.pixelCount.toLocaleString()}</td>
                      <td>{entry.percentage.toFixed(1)}%</td>
                    </tr>
                  ));
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </>
  );
};
