import React from 'react';
import { useTranslation } from 'react-i18next';
import type { DetectionResult } from '../../types/analysis';

interface DetectionTableProps {
  detections: DetectionResult[];
  pixelsPerMm: number;
}

export const DetectionTable: React.FC<DetectionTableProps> = ({
  detections,
  pixelsPerMm,
}) => {
  const { t } = useTranslation('results');

  if (detections.length === 0) {
    return <p className="empty-state">{t('msg_no_results')}</p>;
  }

  const areaCell = (px: number) =>
    `${Math.round(px)}${pixelsPerMm > 0 ? ` / ${(px / (pixelsPerMm * pixelsPerMm)).toFixed(2)} mm²` : ''}`;

  return (
    <>
      <div className="results-summary" style={{ marginBottom: '15px' }}>
        {t('suffix_objects_detected', { count: detections.length })}
      </div>

      <table className="results-table">
        <thead>
          <tr>
            <th>ID</th>
            <th>{pixelsPerMm > 0 ? t('col_area_px_mm') : 'Area (px²)'}</th>
            <th>{pixelsPerMm > 0 ? t('col_centroid_x') : 'Centroid X'}</th>
            <th>{pixelsPerMm > 0 ? t('col_centroid_y') : 'Centroid Y'}</th>
          </tr>
        </thead>
        <tbody>
          {detections.map((det, idx) => (
            <tr key={det.object_id}>
              <td>{idx + 1}</td>
              <td>{areaCell(det.area)}</td>
              <td>{det.centroid?.x || '-'}{pixelsPerMm > 0 && det.centroid ? ` / ${(det.centroid.x / pixelsPerMm).toFixed(2)}` : ''}</td>
              <td>{det.centroid?.y || '-'}{pixelsPerMm > 0 && det.centroid ? ` / ${(det.centroid.y / pixelsPerMm).toFixed(2)}` : ''}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
};
