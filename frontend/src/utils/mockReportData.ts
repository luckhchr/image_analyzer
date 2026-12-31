import type { EvaluationResult, DetectionResult } from '../types/analysis';
import type { TestdataValues, StatVariable, ReportTag, PreviewEvaluation } from '../types/report';

export interface MockPreviewData {
  testdata: Partial<TestdataValues>;
  evaluations: PreviewEvaluation[];
  detections: DetectionResult[];
  tags: ReportTag[];
  imageUris: Record<string, string>;
}

function seededRandom(seed: number) {
  let s = seed;
  return () => {
    s = (s * 16807 + 0) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

function createPlaceholderImage(label: string, color: string, width: number = 400, height: number = 300): string {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}">
    <rect width="100%" height="100%" fill="#${color}"/>
    <text x="50%" y="50%" dominant-baseline="middle" text-anchor="middle" font-family="sans-serif" font-size="14" fill="#fff">${label}</text>
  </svg>`;
  return `data:image/svg+xml;base64,${btoa(unescape(encodeURIComponent(svg)))}`;
}

const VARIANT_COLORS: Record<string, string> = {
  original: '4a6278',
  evaluated_labeled: '3a6b4a',
  evaluated_unlabeled: '5a4b6a',
};

export function generateMockPreviewData(numObjects: number = 4): MockPreviewData {
  const rng = seededRandom(42);

  const testdata: Partial<TestdataValues> = {
    date: new Date().toISOString().split('T')[0],
    operator: 'Test User',
    device: 'Camera X-51mm',
    testType: 'Color Inspection',
    lutInfo: { name: 'classic_24_mock_profile' } as any,
    lutAgeDays: 12.3,
  };

  // Two collected runs (side top / bottom) so the preview mirrors the report:
  // per-run histograms and per-object run tags.
  const runs: { label: string; tag: ReportTag }[] = [
    { label: 'Run 1', tag: { key: 'side', value: 'top' } },
    { label: 'Run 2', tag: { key: 'side', value: 'bottom' } },
  ];

  const tags: ReportTag[] = runs.map(r => ({ ...r.tag }));

  const evaluations: PreviewEvaluation[] = [];
  const detections: DetectionResult[] = [];

  for (let i = 0; i < numObjects; i++) {
    const run = runs[i % runs.length];
    const objectId = `obj_${i}`;
    const baseL = 45 + rng() * 20;
    const baseA = -2 + rng() * 8;
    const baseB = 15 + rng() * 20;

    const segments: EvaluationResult['segments'] = [];
    for (let s = 0; s < 4; s++) {
      segments.push({
        segment_id: `${objectId}_seg_${s}`,
        x: 50 + s * 80,
        y: 50 + (s % 2) * 60,
        width: 60,
        height: 40,
        area: 2400,
        avg_rgb: { r: Math.round(150 + rng() * 80), g: Math.round(130 + rng() * 70), b: Math.round(100 + rng() * 60) },
        avg_hsl: { h: Math.round(rng() * 360), s: Math.round(40 + rng() * 40), l: Math.round(baseL) },
        avg_lab: {
          l: baseL + (rng() - 0.5) * 4,
          a: baseA + (rng() - 0.5) * 3,
          b: baseB + (rng() - 0.5) * 5,
        },
        avg_cielch: { l: baseL, c: Math.round(10 + rng() * 20), h: Math.round(rng() * 360) },
        std_rgb: { r: Math.round(rng() * 10), g: Math.round(rng() * 10), b: Math.round(rng() * 10) },
        std_hsl: { h: Math.round(rng() * 5), s: Math.round(rng() * 5), l: Math.round(rng() * 3) },
        std_lab: { l: +(rng() * 2).toFixed(2), a: +(rng() * 1.5).toFixed(2), b: +(rng() * 2).toFixed(2) },
      });
    }

    evaluations.push({
      object_id: objectId,
      segments,
      geometric_center: { x: 200 + i * 100, y: 150 },
      center_of_mass: { x: 202 + i * 100, y: 148 },
      runLabel: run.label,
      runTags: [run.tag],
    });

    detections.push({
      object_id: objectId,
      bounding_box: { x: 150 + i * 100, y: 100, width: 100, height: 120 },
      area: 12000,
      confidence: 0.85 + rng() * 0.14,
    });
  }

  // Per-run images (as in the real report), keyed by the collector tag so the
  // captions read "Side Top — Original" / "Side Bottom — Original".
  const imageUris: Record<string, string> = {};
  for (const run of runs) {
    const prefix = `${run.tag.key}${run.tag.value}`;
    for (const [variant, color] of Object.entries(VARIANT_COLORS)) {
      const key = `${prefix}_${variant}`;
      imageUris[key] = createPlaceholderImage(
        `${run.label} (${run.tag.key}: ${run.tag.value}) — ${variant.replace('_', ' ')}`, color);
    }
  }

  return { testdata, evaluations, detections, tags, imageUris };
}

export function computePreviewStats(
  evaluations: EvaluationResult[],
  variables: StatVariable[],
): any[] {
  const stats: any[] = [];

  for (const eval_ of evaluations) {
    const objStats: any[] = [];

    for (const variable of variables) {
      if (variable === 'classification') {
        // Categorical: show the most frequent shade label (matches backend report)
        const freq = new Map<string, number>();
        for (const seg of eval_.segments) {
          const label = seg.shade_name || seg.classification;
          if (label) freq.set(label, (freq.get(label) || 0) + 1);
        }
        let mode: string | null = null;
        let best = 0;
        for (const [label, n] of freq) {
          if (n > best) { best = n; mode = label; }
        }
        const display = mode ?? 'Unlabeled';
        objStats.push({
          variable,
          count: eval_.segments.length,
          mean: display,
          median: display,
          min: '',
          max: '',
          stdDev: 0,
          range: 0,
          percentiles: {},
        });
        continue;
      }

      const labKey = variable === 'L*' ? 'l' : variable === 'a*' ? 'a' : variable === 'b*' ? 'b' : variable.toLowerCase();
      let values: number[];

      if (variable === 'C') {
        values = eval_.segments.map(seg => seg.avg_cielch.c).filter((v): v is number => typeof v === 'number');
      } else if (variable === 'h°') {
        values = eval_.segments.map(seg => seg.avg_cielch.h).filter((v): v is number => typeof v === 'number');
      } else if (variable === 'area') {
        values = eval_.segments.map(seg => seg.area).filter((v): v is number => typeof v === 'number');
      } else {
        values = eval_.segments
          .map(seg => seg.avg_lab[labKey as keyof typeof seg.avg_lab])
          .filter((v): v is number => typeof v === 'number');
      }

      if (values.length === 0) continue;

      const count = values.length;
      const mean = values.reduce((a, b) => a + b, 0) / count;
      const sorted = [...values].sort((a, b) => a - b);
      const median = count % 2 === 0 ? (sorted[count / 2 - 1] + sorted[count / 2]) / 2 : sorted[Math.floor(count / 2)];
      const min = sorted[0];
      const max = sorted[sorted.length - 1];
      const stdDev = Math.sqrt(values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / count);

      objStats.push({
        variable,
        count,
        mean: +mean.toFixed(2),
        median: +median.toFixed(2),
        min: +min.toFixed(2),
        max: +max.toFixed(2),
        stdDev: +stdDev.toFixed(2),
        range: +(max - min).toFixed(2),
        percentiles: {
          p5: +sorted[Math.max(0, Math.floor(count * 0.05))].toFixed(2),
          p95: +sorted[Math.min(count - 1, Math.floor(count * 0.95))].toFixed(2),
        },
      });
    }

    stats.push({ objectId: eval_.object_id, stats: objStats });
  }

  return stats;
}
