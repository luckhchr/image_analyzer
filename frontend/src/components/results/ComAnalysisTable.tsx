import React from 'react';
import { useTranslation } from 'react-i18next';

interface ComResult {
  object_id: string;
  geometric_center?: { x: number; y: number };
  center_of_mass?: { x: number; y: number };
  com_distance_px?: number;
}

interface ComAnalysisTableProps {
  evaluationResults: ComResult[];
  pixelsPerMm: number;
  comMetric: string;
}

export const ComAnalysisTable: React.FC<ComAnalysisTableProps> = ({
  evaluationResults,
  pixelsPerMm,
  comMetric,
}) => {
  const { t } = useTranslation('results');

  const hasComData = evaluationResults.some(r => r.geometric_center && r.center_of_mass);

  if (!hasComData) return null;

  return (
    <div style={{ marginTop: '20px' }}>
      <h4 className="section-heading" style={{ marginTop: '20px', marginBottom: '10px' }}>
        {t('heading_com_analysis', { metric: comMetric })}
      </h4>
      <div style={{ overflowX: 'auto' }}>
        <table className="results-table">
          <thead>
            <tr>
              <th>{t('col_object_id')}</th>
              <th>{pixelsPerMm > 0 ? t('col_geometric_center') : 'Geometric Center (x,y)'}</th>
              <th>{pixelsPerMm > 0 ? t('col_center_of_mass') : 'Center of Mass (x,y)'}</th>
              <th>{pixelsPerMm > 0 ? t('col_distance_px_mm') : 'Distance px'}</th>
            </tr>
          </thead>
          <tbody>
            {evaluationResults.map((result, idx) => {
              if (!result.geometric_center || !result.center_of_mass) return null;
              const gc = result.geometric_center;
              const com = result.center_of_mass;
              const dist = result.com_distance_px ?? 0;
              return (
                <tr key={result.object_id}>
                  <td>{idx + 1}</td>
                  <td>({Math.round(gc.x)},{Math.round(gc.y)}){pixelsPerMm > 0 ? ` (${(gc.x / pixelsPerMm).toFixed(1)},${(gc.y / pixelsPerMm).toFixed(1)}) mm` : ''}</td>
                  <td>({Math.round(com.x)},{Math.round(com.y)}){pixelsPerMm > 0 ? ` (${(com.x / pixelsPerMm).toFixed(1)},${(com.y / pixelsPerMm).toFixed(1)}) mm` : ''}</td>
                  <td>{dist.toFixed(1)}{pixelsPerMm > 0 ? ` / ${(dist / pixelsPerMm).toFixed(2)} mm` : ''}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};
