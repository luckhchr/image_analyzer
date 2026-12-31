import type { PreviewEvaluation, ReportTag } from '../types/report';
import {
  evaluationCategoricalValues,
  evaluationHistogramValues,
  segmentShadeLabel,
} from './histogram';

export interface PreviewChart {
  key: string;
  label: string;
  values: number[] | string[];
  categorical: boolean;
}

/** Display name for an object id: run0_obj_3 / obj_3 -> "ID 4". */
export function formatObjectId(id: string): string {
  // Handle run-prefixed IDs from collected entries: run0_obj_3 -> ID 4
  let m = id.match(/^run\d+_obj_(\d+)$/);
  if (!m) m = id.match(/^obj_(\d+)$/);
  if (m) return `ID ${parseInt(m[1]) + 1}`;
  return id.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

/** Collector tags as a display string, e.g. "side: top tray: 2" (as in the report). */
export function runTagString(tags?: ReportTag[]): string {
  return (tags || []).map(t => `${t.key}: ${t.value}`).join(' ');
}

function valuesFor(
  evals: PreviewEvaluation[],
  variable: string,
  isShade: boolean,
): number[] | string[] {
  return isShade
    ? evaluationCategoricalValues(evals, seg => segmentShadeLabel(seg)).flatMap(o => o.values)
    : evaluationHistogramValues(evals, variable).flatMap(o => o.values);
}

/**
 * Histogram charts for the template-builder preview — mirrors the generated
 * report (backend compute_section_histograms + chart labels):
 *  - aggregated scope: one chart per collected run (when more than one run),
 *    then the "All Objects" summary;
 *  - per-object scope: one chart per object, suffixed with the run's tags so
 *    same-ID objects from different runs stay distinguishable.
 */
export function buildPreviewHistogramCharts(
  evaluations: PreviewEvaluation[],
  variable: string,
  scope: string,
  isShade: boolean,
): PreviewChart[] {
  const runTagByObject: Record<string, string> = {};
  for (const ev of evaluations) {
    const tagStr = runTagString(ev.runTags);
    if (tagStr && ev.object_id && !(ev.object_id in runTagByObject)) {
      runTagByObject[ev.object_id] = tagStr;
    }
  }

  const charts: PreviewChart[] = [];

  if (scope === 'aggregated') {
    // Per-run charts come first (the primary comparison); the aggregate
    // follows as a summary — same as the backend report.
    const runOrder: string[] = [];
    const runs: Map<string, PreviewEvaluation[]> = new Map();
    for (const ev of evaluations) {
      const key = ev.runLabel ?? '_all';
      if (!runs.has(key)) {
        runs.set(key, []);
        runOrder.push(key);
      }
      runs.get(key)!.push(ev);
    }
    if (runOrder.length >= 2) {
      for (const key of runOrder) {
        const evals = runs.get(key)!;
        const tagStr = runTagString(evals[0].runTags);
        const runName = tagStr
          ? `${evals[0].runLabel} (${tagStr})`
          : (evals[0].runLabel ?? 'Run');
        const values = valuesFor(evals, variable, isShade);
        if (values.length > 0) {
          charts.push({ key, label: `${runName} (${variable})`, values, categorical: isShade });
        }
      }
    }
    const all = valuesFor(evaluations, variable, isShade);
    if (all.length > 0) {
      charts.push({ key: 'all', label: `All Objects (${variable})`, values: all, categorical: isShade });
    }
  } else {
    for (const ev of evaluations) {
      const values = valuesFor([ev], variable, isShade);
      if (values.length === 0) continue;
      const tagStr = runTagByObject[ev.object_id] || '';
      const tagSuffix = tagStr ? ` (${tagStr})` : '';
      charts.push({
        key: ev.object_id,
        label: `Object: ${formatObjectId(ev.object_id)}${tagSuffix} (${variable})`,
        values,
        categorical: isShade,
      });
    }
  }

  return charts;
}
