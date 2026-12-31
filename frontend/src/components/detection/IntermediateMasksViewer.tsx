import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ChevronDown, ChevronRight } from 'lucide-react';
import type { IntermediateMask } from '../../types/analysis';

interface IntermediateMasksViewerProps {
  masks: IntermediateMask[];
}

export const IntermediateMasksViewer: React.FC<IntermediateMasksViewerProps> = ({ masks }) => {
  const { t } = useTranslation('detection');
  const [expandedIndex, setExpandedIndex] = useState<number | null>(null);

  if (!masks || masks.length === 0) {
    return null;
  }

  return (
    <section className="panel-section intermediate-masks-viewer">
      <h3>{t('heading_intermediate_masks')}</h3>
      <p className="text-xs mb-sm">{t('desc_intermediate_masks')}</p>

      <div className="masks-accordion">
        {masks.map((mask, idx) => (
          <div key={idx} className={`mask-item ${expandedIndex === idx ? 'expanded' : ''}`}>
            <button
              className="mask-toggle"
              onClick={() => setExpandedIndex(expandedIndex === idx ? null : idx)}
            >
              <span className="mask-step">{t('label_step', { num: idx + 1 })}</span>
              <span className="mask-description">{mask.description}</span>
              <span className="mask-chevron">{expandedIndex === idx ? <ChevronDown className="ui-icon ui-icon--bare" /> : <ChevronRight className="ui-icon ui-icon--bare" />}</span>
            </button>

            {expandedIndex === idx && (
              <div className="mask-image-container">
                <img
                  src={`data:image/png;base64,${mask.image_base64}`}
                  alt={mask.description}
                  className="intermediate-mask-img"
                />
              </div>
            )}
          </div>
        ))}
      </div>
    </section>
  );
};
