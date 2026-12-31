import React from 'react';
import { useTranslation } from 'react-i18next';
import type { SegmentStats, ClassificationConfig } from '../../types/analysis';
import { ThTip } from '../common/ThTip';

interface EvaluationResultWithSegments {
  object_id: string;
  segments: (SegmentStats & { corrected_lab?: { l: number; a: number; b: number } })[];
}

interface EvaluationSegmentTableProps {
  evaluationResults: EvaluationResultWithSegments[];
  pixelsPerMm: number;
  hasLutData: boolean;
  classConfig: ClassificationConfig | null;
  getShadeName: (segment: SegmentStats, correctedLab?: { l: number; a: number; b: number }) => string | null;
}

export const EvaluationSegmentTable: React.FC<EvaluationSegmentTableProps> = ({
  evaluationResults,
  pixelsPerMm,
  hasLutData,
  classConfig,
  getShadeName,
}) => {
  const { t } = useTranslation('results');

  if (evaluationResults.length === 0) {
    return <p className="empty-state">{t('msg_run_eval_first')}</p>;
  }

  const totalSegments = evaluationResults.reduce((sum, r) => sum + r.segments.length, 0);

  return (
    <>
      <div className="results-summary" style={{ marginBottom: '15px' }}>
        {t('suffix_segments_from', { count: totalSegments })}{' '}
        {t('suffix_objects', { count: evaluationResults.length })}
      </div>

      <div style={{ overflowX: 'auto', maxHeight: '500px', overflowY: 'auto' }}>
        <table className="results-table">
          <thead>
            <tr>
              <th>{t('col_object_id')}</th>
              <th>{t('col_segment_id')}</th>
              <th>{pixelsPerMm > 0 ? t('col_area_px_mm') : 'Area (px²)'}</th>
              <th>{pixelsPerMm > 0 ? t('col_position_px') : 'Position (x,y)'}</th>
              <th>{t('col_avg_rgb')}</th>
              <ThTip label={t('col_avg_hsl')} tip="HSL (CSS)\nH° = angle in RGB cube (R=0°, G=120°, B=240°)\nS% = (max-min)/(max+min) × 100\nL% = (max+min) / 2 × 100" />
              <ThTip label={t('col_avg_lab')} tip="CIELAB (D65)\nL* = 116×f(Y/Yn) − 16  (0=black, 100=white)\na* = 500×(f(X/Xn) − f(Y/Yn))  (+=red, −=green)\nb* = 200×(f(Y/Yn) − f(Z/Zn))  (+=yellow, −=blue)" />
              <ThTip label={t('col_avg_cielch')} tip="CIELCh (polar LAB)\nC = √(a*² + b*²)  (color intensity)\nh° = atan2(b*, a*) + 360°  (0°=+a*/red, 90°=+b*/yellow, 180°=−a*/green, 270°=−b*/blue)" />
              {hasLutData && <ThTip label={t('col_corrected_lab')} tip="L*/a*/b* after LUT 3D correction\nSame CIELAB formula, corrected values" />}
              {hasLutData && <ThTip label={t('col_corrected_cielch')} tip="CIELCh computed from corrected L*/a*/b*\nSame C/h° formula, corrected values" />}
              <th>{t('col_std_rgb')}</th>
              <th>{t('col_std_hsl')}</th>
              <th>{t('col_std_lab')}</th>
              {classConfig && <th>{t('col_classification')}</th>}
            </tr>
          </thead>
          <tbody>
            {evaluationResults.flatMap((evalResult, evalIdx) =>
              evalResult.segments.map((segment, segIdx) => (
                <tr key={segment.segment_id}>
                  <td>{evalIdx + 1}</td>
                  <td>{segIdx + 1}</td>
                  <td>{segment.area}{pixelsPerMm > 0 ? ` / ${(segment.area / (pixelsPerMm * pixelsPerMm)).toFixed(2)} mm²` : ''}</td>
                  <td>({segment.x},{segment.y}){pixelsPerMm > 0 ? ` (${(segment.x / pixelsPerMm).toFixed(1)},${(segment.y / pixelsPerMm).toFixed(1)}) mm` : ''}</td>
                  <td>R:{segment.avg_rgb.r} G:{segment.avg_rgb.g} B:{segment.avg_rgb.b}</td>
                  <td>H:{segment.avg_hsl.h}° S:{segment.avg_hsl.s}% L:{segment.avg_hsl.l}%</td>
                  <td>L:{segment.avg_lab.l} A:{segment.avg_lab.a} B:{segment.avg_lab.b}</td>
                  <td>{(() => { const c = Math.sqrt(segment.avg_lab.a * segment.avg_lab.a + segment.avg_lab.b * segment.avg_lab.b); const h = (Math.atan2(segment.avg_lab.b, segment.avg_lab.a) * 180 / Math.PI + 360) % 360; return `C:${c.toFixed(1)} h°:${h.toFixed(1)}`; })()}</td>
                  {hasLutData && (
                    <td className={segment.corrected_lab ? 'text-success' : 'text-disabled'}>
                      {segment.corrected_lab
                        ? `L:${segment.corrected_lab.l} A:${segment.corrected_lab.a} B:${segment.corrected_lab.b}`
                        : '—'}
                    </td>
                  )}
                  {hasLutData && (
                    <td className={segment.corrected_lab ? 'text-success' : 'text-disabled'}>
                      {segment.corrected_lab
                        ? (() => { const cl = segment.corrected_lab; const c = Math.sqrt(cl.a * cl.a + cl.b * cl.b); const h = (Math.atan2(cl.b, cl.a) * 180 / Math.PI + 360) % 360; return `C:${c.toFixed(1)} h°:${h.toFixed(1)}`; })()
                        : '—'}
                    </td>
                  )}
                  <td>R:{segment.std_rgb.r} G:{segment.std_rgb.g} B:{segment.std_rgb.b}</td>
                  <td>H:{segment.std_hsl.h} S:{segment.std_hsl.s} L:{segment.std_hsl.l}</td>
                  <td>L:{segment.std_lab.l} A:{segment.std_lab.a} B:{segment.std_lab.b}</td>
                  {classConfig && (
                    <td className={getShadeName(segment, segment.corrected_lab) ? 'text-success' : 'text-disabled'} style={{ fontWeight: 'bold' }}>
                      {getShadeName(segment, segment.corrected_lab) || '—'}
                    </td>
                  )}
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </>
  );
};
