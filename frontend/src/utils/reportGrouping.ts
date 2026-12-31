import type { EvaluationResult, DetectionResult } from '../types/analysis';
import type { ReportGroup, ReportTag, ReportGroupingKey, SourceImageRef, ReportSettingsSnapshot } from '../types/report';
import type { WorkspaceState } from '../stores/workspaceStore';

/**
 * Slim detection geometry for server-side image rendering (run_detections).
 * Contour points are [x, y] pairs — the wire format the backend sanitizer
 * expects (NOT the {x, y} object format used in UI state).
 */
export interface SlimDetection {
  object_id: string;
  bounding_box: { x: number; y: number; width: number; height: number };
  contour_points?: [number, number][];
  inner_contour_points?: [number, number][];
  area: number;
}

export function slimDetection(d: DetectionResult): SlimDetection {
  return {
    object_id: d.object_id,
    bounding_box: d.bounding_box,
    contour_points: d.contour_points?.map(p => [p.x, p.y] as [number, number]),
    inner_contour_points: d.inner_contour_points?.map(p => [p.x, p.y] as [number, number]),
    area: d.area,
  };
}

interface TaggedEvaluation {
  evaluation: EvaluationResult;
  detection?: DetectionResult;
  tags: ReportTag[];
}

function tagsToRecord(tags: ReportTag[]): Record<string, string> {
  const record: Record<string, string> = {};
  for (const tag of tags) {
    record[tag.key] = tag.value;
  }
  return record;
}

function groupLabelFromTags(
  groupingKeys: string[],
  tagRecord: Record<string, string>
): string {
  return groupingKeys.map(key => {
    const val = tagRecord[key];
    return val !== undefined ? `${key}: ${val}` : `${key}: (none)`;
  }).join(' / ');
}

export function buildReportGroups(
  taggedEvaluations: TaggedEvaluation[],
  groupingKeys: ReportGroupingKey,
): ReportGroup[] {
  const groupMap = new Map<string, ReportGroup>();

  for (const { evaluation, detection, tags } of taggedEvaluations) {
    const tagRecord = tagsToRecord(tags);
    const label = groupLabelFromTags(groupingKeys, tagRecord);

    const keyParts = groupingKeys.map(k => tagRecord[k] ?? '(none)');
    const groupId = keyParts.join('|');

    if (!groupMap.has(groupId)) {
      groupMap.set(groupId, {
        id: groupId,
        label,
        tags: tagRecord,
        evaluationIds: [],
        evaluations: [],
        detections: [],
      });
    }

    const group = groupMap.get(groupId)!;
    group.evaluationIds.push(evaluation.object_id);
    group.evaluations.push(evaluation);

    if (detection) {
      group.detections.push(detection);
    }
  }

  return Array.from(groupMap.values());
}

export function getAvailableTagKeys(taggedEvaluations: TaggedEvaluation[]): string[] {
  const keySet = new Set<string>();
  for (const { tags } of taggedEvaluations) {
    for (const tag of tags) {
      keySet.add(tag.key);
    }
  }
  return Array.from(keySet).sort();
}

export function getTagValuesForKey(
  taggedEvaluations: TaggedEvaluation[],
  key: string,
): string[] {
  const valueSet = new Set<string>();
  for (const { tags } of taggedEvaluations) {
    const record = tagsToRecord(tags);
    if (key in record) {
      valueSet.add(record[key]);
    }
  }
  return Array.from(valueSet).sort();
}

export function parseFilenameTags(filename: string, patterns: RegexTagPattern[]): ReportTag[] {
  const tags: ReportTag[] = [];
  for (const pattern of patterns) {
    const match = filename.match(pattern.regex);
    if (match && match.groups) {
      for (const [groupName, value] of Object.entries(match.groups)) {
        if (value !== undefined) {
          tags.push({
            key: pattern.keyMap[groupName] ?? groupName,
            value,
          });
        }
      }
    }
  }
  return tags;
}

export interface RegexTagPattern {
  regex: RegExp;
  keyMap: Record<string, string>;
}

export const DEFAULT_FILENAME_PATTERNS: RegexTagPattern[] = [
  {
    regex: /^(?<tray>\d+)_(?<side>top|bottom)_(?<layer>\d+).*/i,
    keyMap: { tray: 'tray', side: 'side', layer: 'layer' },
  },
  {
    regex: /(?<side>top|bottom)_?(?<tray>t?\d*)/i,
    keyMap: { side: 'side', tray: 'tray' },
  },
];

export function tryExtractTagsFromFilename(filename: string): ReportTag[] {
  return parseFilenameTags(filename, DEFAULT_FILENAME_PATTERNS);
}

/**
 * Strip an evaluation to only the fields the backend report generator needs,
 * plus the geometry + source-image reference required for server-side
 * measurement verification. Display-only fields (std values, centers) are dropped.
 */
export function slimEvaluation(
  ev: EvaluationResult,
  imageRef?: SourceImageRef,
  entryMeta?: { id: string; label: string; tags?: ReportTag[] },
): Record<string, unknown> {
  // Mirror the client sampling clipping: square_grid clips to outer+inner ROI,
  // diametral_line clips to inner ROI only; other segment types clip to nothing
  // (their polygons are generated inside the contour).
  const segType = imageRef?.segmentationType;
  const contours = ev.roi_contours;
  const outer = segType === 'square_grid' ? (contours?.outer ?? null) : null;
  const inner = (segType === 'square_grid' || segType === 'diametral_line') ? (contours?.inner ?? null) : null;

  return {
    object_id: ev.object_id,
    // Original detection id (before the run renumbering) — the report
    // renderer uses it to match the detection overlay (object label, outline).
    detection_id: ev.detection_id,
    segments: (ev.segments || []).map(seg => ({
      area: seg.area,
      // Nominal (unclipped) size — the server uses it for the min-size % check
      nominal_area: seg.nominal_area,
      avg_lab: seg.avg_lab ? { l: seg.avg_lab.l, a: seg.avg_lab.a, b: seg.avg_lab.b } : undefined,
      avg_hsl: seg.avg_hsl ? { h: seg.avg_hsl.h, s: seg.avg_hsl.s, l: seg.avg_hsl.l } : undefined,
      classification: seg.classification ?? seg.shade_name,
      geometry: seg.polygon_points && seg.polygon_points.length > 0
        ? { polygon: seg.polygon_points.map(p => [p.x, p.y] as [number, number]) }
        : { rect: [seg.x, seg.y, seg.width, seg.height] as [number, number, number, number] },
    })),
    measurement: imageRef ? {
      image_path: imageRef.path,
      width: imageRef.width,
      height: imageRef.height,
      max_mp: imageRef.maxMp,
      lut_id: imageRef.lutId,
      // Server skips the per-segment LUT when the image was pre-converted
      // (avoids double correction in the verified measurements).
      lut_applied_to_image: imageRef.lutAppliedToImage === true,
      class_config: imageRef.classConfig,
      outer_contour: outer ? outer.map(p => [p.x, p.y] as [number, number]) : null,
      inner_contour: inner ? inner.map(p => [p.x, p.y] as [number, number]) : null,
      // Min-segment threshold (server re-applies it during verification)
      min_segment_mode: imageRef.minSegmentMode,
      min_segment_area: imageRef.minSegmentArea,
      min_segment_percent: imageRef.minSegmentPercent,
      // Run identity + overlay display settings (server renders the images)
      run_id: entryMeta?.id,
      run_label: entryMeta?.label,
      overlay_mode: imageRef.overlayMode,
      overlay_opacity: imageRef.overlayOpacity,
      show_corrected: imageRef.showCorrected,
      label_variable: imageRef.labelVariable,
    } : undefined,
    // The collected run's collector tags (e.g. side: top) — the report shows
    // them per object and per run so runs stay distinguishable.
    tags: entryMeta?.tags && entryMeta.tags.length > 0
      ? entryMeta.tags.map(tg => ({ key: tg.key, value: tg.value }))
      : undefined,
  };
}

/**
 * Pure builder for the full detection/evaluation settings snapshot that ships
 * with the report request (so report generation "considers" every setting and
 * the safety-net tests can assert completeness).
 */
export function buildReportSettingsSnapshot(state: Pick<
  WorkspaceState,
  | 'threshold'
  | 'detectionMethod'
  | 'cannySettings'
  | 'samSettings'
  | 'postProcessing'
  | 'excludeSidesCfg'
  | 'evaluationConfig'
  | 'overlay'
  | 'pixelConfig'
>): ReportSettingsSnapshot {
  return {
    detection: {
      method: state.detectionMethod,
      color_space: state.threshold.colorSpace,
      lower_threshold: [state.threshold.lowerH, state.threshold.lowerS, state.threshold.lowerV],
      upper_threshold: [state.threshold.upperH, state.threshold.upperS, state.threshold.upperV],
      min_area: state.threshold.minArea,
      max_area: state.threshold.maxArea,
      shrink_factor: state.threshold.shrinkFactor,
      inverse_shrink: state.threshold.inverseShrink,
      shrink_mode: state.threshold.shrinkMode,
      shrink_distance: state.threshold.shrinkDistance,
      shrink_unit: state.threshold.shrinkUnit,
      canny: state.cannySettings,
      sam: state.samSettings,
      post_processing: state.postProcessing,
      exclude_sides: state.excludeSidesCfg,
    },
    evaluation: { ...state.evaluationConfig },
    overlay: { ...state.overlay },
    pixel: { ...state.pixelConfig },
  };
}

/**
 * Check if the template has any visible image-related sections.
 */
export function templateNeedsImages(template: { sections?: Array<{ type: string; visible: boolean }> }): boolean {
  return (template.sections || []).some(
    s => s.visible && (s.type === 'images' || s.type === 'thumbnails')
  );
}
