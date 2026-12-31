import { useMemo, useCallback } from 'react';
import type { ClassificationConfig, SegmentStats } from '../types/analysis';
import { buildEvalVars, evaluateCondition } from '../classification/evalCondition';

interface ClassificationResult {
  color: string;
  opacity: number;
}

function evalRule(
  conditions: string,
  lab: { l: number; a: number; b: number },
  rgb: { r: number; g: number; b: number }
): boolean {
  const vars = buildEvalVars(lab, rgb);
  return evaluateCondition(conditions, vars);
}

export interface ClassificationHooks {
  getClassificationColor: (segment: SegmentStats, correctedLab?: { l: number; a: number; b: number }) => ClassificationResult | null;
  getShadeName: (segment: SegmentStats, correctedLab?: { l: number; a: number; b: number }) => string | null;
}

export function useClassification(
  classConfig: ClassificationConfig | null,
  overlayMode: 'avg_rgb' | 'classification'
): ClassificationHooks {
  const sortedRules = useMemo(() => {
    if (!classConfig) return [];
    return [...classConfig.rules].sort((a, b) => a.priority - b.priority);
  }, [classConfig]);

  const getClassificationColor = useCallback(
    (segment: SegmentStats, correctedLab?: { l: number; a: number; b: number }) => {
      if (!classConfig || overlayMode !== 'classification') return null;
      const lab = correctedLab || segment.avg_lab;
      const { r, g, b } = segment.avg_rgb;
      for (const rule of sortedRules) {
        if (evalRule(rule.conditions, lab, { r, g, b })) {
          return { color: rule.color, opacity: rule.opacity };
        }
      }
      return null;
    },
    [classConfig, overlayMode, sortedRules]
  );

  const getShadeName = useCallback(
    (segment: SegmentStats, correctedLab?: { l: number; a: number; b: number }) => {
      if (!classConfig) return null;
      const lab = correctedLab || segment.avg_lab;
      const { r, g, b } = segment.avg_rgb;
      for (const rule of sortedRules) {
        if (evalRule(rule.conditions, lab, { r, g, b })) {
          return rule.name;
        }
      }
      return null;
    },
    [classConfig, sortedRules]
  );

  return { getClassificationColor, getShadeName };
}
