import type { DetectionResult, EvaluationResult } from '../../../types/analysis';
import { computeSegmentFillColor } from '../../../utils/segmentFill';
import { rgbToHsl, labToChroma, labToHue } from '../../../utils/color';

interface SegmentOverlaySVGProps {
  evaluationResults: EvaluationResult[];
  activeDetections: DetectionResult[];
  displayDimensions: { width: number; height: number };
  scaledDimensions: { width: number; height: number };
  segmentFillOptions: {
    overlayMode: 'avg_rgb' | 'classification';
    overlayOpacity: number;
    showCorrected: boolean;
    hasLutData: boolean;
    getClassificationColor: (segment: any, correctedLab?: any) => { color: string; opacity: number } | null;
    getShadeName?: (segment: any, correctedLab?: any) => string | null;
  };
  showSegmentOutlines: boolean;
  showLabels: boolean;
  overlayLabelVariable: string;
  activePixelsPerMm: number;
  showComOverlay: boolean;
  showCorrected: boolean;
  hasLutData: boolean;
  /** Per-layer visibility for the surface breakdown (whole / non-crack / crack). */
  surfaceLayerVisibility: { whole: boolean; nonCrack: boolean; crack: boolean };
}

export function SegmentOverlaySVG({
  evaluationResults,
  activeDetections,
  displayDimensions,
  scaledDimensions,
  segmentFillOptions,
  showSegmentOutlines,
  showLabels,
  overlayLabelVariable,
  activePixelsPerMm,
  showComOverlay,
  showCorrected,
  hasLutData,
  surfaceLayerVisibility,
}: SegmentOverlaySVGProps) {
  const colors = ['#FFD700', '#00FFFF', '#FF69B4', '#7FFF00', '#FF4500'];

  return (
    <svg
      className="segment-overlay"
      style={{
        position: 'absolute',
        left: 0,
        top: 0,
        width: `${scaledDimensions.width}px`,
        height: `${scaledDimensions.height}px`,
        pointerEvents: 'none'
      }}
    >
      {evaluationResults.map((evalResult, evalIdx) => {
        // Surface region objects (…_surface_crack / …_surface_non_crack) reference
        // their parent cake for geometry/masking; diametral lines keep per-line ids.
        const isLineSegment = /_line_\d+$/.test(evalResult.object_id);
        const parentId = evalResult.object_id
          .replace(/_surface_(non_crack|crack)$/, '')
          .replace(/_line_\d+$/, '');
        const det = activeDetections.find(d => d.object_id === parentId);
        if (!det) return null;

        // Per-layer visibility for the surface breakdown.
        const isNonCrack = /_surface_non_crack$/.test(evalResult.object_id);
        const isCrack = /_surface_crack$/.test(evalResult.object_id);
        const layerVisible = isNonCrack ? surfaceLayerVisibility.nonCrack
          : isCrack ? surfaceLayerVisibility.crack
          : surfaceLayerVisibility.whole;
        if (!layerVisible) return null;

        // Unique mask id per result so stacked layers each clip independently.
        const maskId = `mask_${evalResult.object_id}`;

        const totalR = evalResult.segments.reduce((sum, s) => sum + s.avg_rgb.r, 0);
        const totalG = evalResult.segments.reduce((sum, s) => sum + s.avg_rgb.g, 0);
        const totalB = evalResult.segments.reduce((sum, s) => sum + s.avg_rgb.b, 0);
        const count = evalResult.segments.length;
        const avgR = count > 0 ? Math.round(totalR / count) : 0;
        const avgG = count > 0 ? Math.round(totalG / count) : 0;
        const avgB = count > 0 ? Math.round(totalB / count) : 0;

        const borderColor = colors[evalIdx % colors.length];

        return (
          <g key={`eval_${evalResult.object_id}`}>
            {isLineSegment ? null : (<defs>
              <mask id={maskId} maskUnits="userSpaceOnUse" maskContentUnits="userSpaceOnUse">
                {det.contour_points && det.contour_points.length > 0 ? (
                  <>
                    <polygon
                      points={det.contour_points.map((pt) =>
                        `${(pt.x / displayDimensions.width) * scaledDimensions.width},${(pt.y / displayDimensions.height) * scaledDimensions.height}`
                      ).join(' ')}
                      fill="white"
                    />
                    {det.inner_contour_points && det.inner_contour_points.length > 0 && (
                      <polygon
                        points={det.inner_contour_points.map((pt) =>
                          `${(pt.x / displayDimensions.width) * scaledDimensions.width},${(pt.y / displayDimensions.height) * scaledDimensions.height}`
                        ).join(' ')}
                        fill="black"
                      />
                    )}
                  </>
                ) : (
                  <rect
                    x={(det.bounding_box.x / displayDimensions.width) * scaledDimensions.width}
                    y={(det.bounding_box.y / displayDimensions.height) * scaledDimensions.height}
                    width={(det.bounding_box.width / displayDimensions.width) * scaledDimensions.width}
                    height={(det.bounding_box.height / displayDimensions.height) * scaledDimensions.height}
                    fill="white"
                  />
                )}
              </mask>
            </defs>)}

            {!isLineSegment && (
              <>
                {det.contour_points && det.contour_points.length > 0 ? (
                  <polygon
                    points={det.contour_points.map((pt) =>
                      `${(pt.x / displayDimensions.width) * scaledDimensions.width},${(pt.y / displayDimensions.height) * scaledDimensions.height}`
                    ).join(' ')}
                    fill={`rgba(${avgR}, ${avgG}, ${avgB}, 0.3)`}
                    stroke={borderColor}
                    strokeWidth="3px"
                  />
                ) : (
                  <rect
                    x={(det.bounding_box.x / displayDimensions.width) * scaledDimensions.width}
                    y={(det.bounding_box.y / displayDimensions.height) * scaledDimensions.height}
                    width={(det.bounding_box.width / displayDimensions.width) * scaledDimensions.width}
                    height={(det.bounding_box.height / displayDimensions.height) * scaledDimensions.height}
                    fill={`rgba(${avgR}, ${avgG}, ${avgB}, 0.3)`}
                    stroke={borderColor}
                    strokeWidth="3px"
                  />
                )}

                {det.inner_contour_points && det.inner_contour_points.length > 0 && (
                  <polygon
                    points={det.inner_contour_points.map((pt) =>
                      `${(pt.x / displayDimensions.width) * scaledDimensions.width},${(pt.y / displayDimensions.height) * scaledDimensions.height}`
                    ).join(' ')}
                    fill="rgba(0,0,0,0.4)"
                    stroke="#ff4444"
                    strokeWidth="1.5px"
                    strokeDasharray="6,3"
                  />
                )}
              </>
            )}

            {isLineSegment ? (
              evalResult.segments.map((segment, segIdx) => {
                const segFill = computeSegmentFillColor(segment, segmentFillOptions, 'hex-alpha');
                if (segment.polygon_points && segment.polygon_points.length > 0) {
                  const pts = segment.polygon_points.map((pt) =>
                    `${(pt.x / displayDimensions.width) * scaledDimensions.width},${(pt.y / displayDimensions.height) * scaledDimensions.height}`
                  ).join(' ');
                  return (
                    <polygon
                      key={`${evalResult.object_id}_seg_${segIdx}`}
                      points={pts}
                      fill={segFill}
                      stroke={showSegmentOutlines ? "rgba(255, 255, 255, 0.7)" : "none"}
                      strokeWidth="1px"
                    />
                  );
                } else {
                  const left = (segment.x / displayDimensions.width) * scaledDimensions.width;
                  const top = (segment.y / displayDimensions.height) * scaledDimensions.height;
                  const width = (segment.width / displayDimensions.width) * scaledDimensions.width;
                  const height = (segment.height / displayDimensions.height) * scaledDimensions.height;
                  return (
                    <rect
                      key={`${evalResult.object_id}_seg_${segIdx}`}
                      x={left}
                      y={top}
                      width={width}
                      height={height}
                      fill={segFill}
                      stroke={showSegmentOutlines ? "rgba(255, 255, 255, 0.7)" : "none"}
                      strokeWidth="1px"
                    />
                  );
                }
              })
            ) : (
              <g mask={`url(#${maskId})`}>
                {evalResult.segments.map((segment, segIdx) => {
                  const segFill = computeSegmentFillColor(segment, segmentFillOptions, 'hex-alpha');
                  if (segment.polygon_points && segment.polygon_points.length > 0) {
                    const pts = segment.polygon_points.map((pt) =>
                      `${(pt.x / displayDimensions.width) * scaledDimensions.width},${(pt.y / displayDimensions.height) * scaledDimensions.height}`
                    ).join(' ');
                    return (
                      <polygon
                        key={`${evalResult.object_id}_seg_${segIdx}`}
                        points={pts}
                        fill={segFill}
                        stroke={showSegmentOutlines ? "rgba(255, 255, 255, 0.7)" : "none"}
                        strokeWidth="1px"
                      />
                    );
                  } else {
                    const left = (segment.x / displayDimensions.width) * scaledDimensions.width;
                    const top = (segment.y / displayDimensions.height) * scaledDimensions.height;
                    const width = (segment.width / displayDimensions.width) * scaledDimensions.width;
                    const height = (segment.height / displayDimensions.height) * scaledDimensions.height;
                    return (
                      <rect
                        key={`${evalResult.object_id}_seg_${segIdx}`}
                        x={left}
                        y={top}
                        width={width}
                        height={height}
                        fill={segFill}
                        stroke={showSegmentOutlines ? "rgba(255, 255, 255, 0.7)" : "none"}
                        strokeWidth="1px"
                      />
                    );
                  }
                })}
              </g>
            )}

            {showLabels && evalResult.segments.map((segment, segIdx) => {
              const seg = segment as any;
              const useCorrected = showCorrected && hasLutData && seg.corrected_lab;
              const lab = useCorrected ? seg.corrected_lab : segment.avg_lab;
              const rgb = seg.corrected_lab && useCorrected
                ? (() => {
                    const fy2 = (seg.corrected_lab.l + 16) / 116;
                    const fx2 = seg.corrected_lab.a / 500 + fy2;
                    const fz2 = fy2 - seg.corrected_lab.b / 200;
                    const delta2 = 6 / 29;
                    const finv2 = (t: number) => t > delta2 ? t * t * t : 3 * delta2 * delta2 * (t - 4 / 29);
                    const x2 = finv2(fx2) * 0.95047;
                    const y2 = finv2(fy2) * 1.0;
                    const z2 = finv2(fz2) * 1.08883;
                    let r2 = x2 * 3.2404542 + y2 * -1.5371385 + z2 * -0.4985314;
                    let g2 = x2 * -0.9692660 + y2 * 1.8760108 + z2 * 0.0415560;
                    let b2 = x2 * 0.0556434 + y2 * -0.2040259 + z2 * 1.0572252;
                    r2 = r2 > 0.0031308 ? 1.055 * Math.pow(r2, 1 / 2.4) - 0.055 : 12.92 * r2;
                    g2 = g2 > 0.0031308 ? 1.055 * Math.pow(g2, 1 / 2.4) - 0.055 : 12.92 * g2;
                    b2 = b2 > 0.0031308 ? 1.055 * Math.pow(b2, 1 / 2.4) - 0.055 : 12.92 * b2;
                    return {
                      r: Math.max(0, Math.min(255, Math.round(r2 * 255))),
                      g: Math.max(0, Math.min(255, Math.round(g2 * 255))),
                      b: Math.max(0, Math.min(255, Math.round(b2 * 255)))
                    };
                  })()
                : segment.avg_rgb;
              const [hslH, hslS] = rgbToHsl(rgb.r, rgb.g, rgb.b);
              const chroma = labToChroma(lab.a, lab.b);
              const hue = labToHue(lab.a, lab.b);
              let labelText: string;
              switch (overlayLabelVariable) {
                case 'R': labelText = `R:${rgb.r}`; break;
                case 'G': labelText = `G:${rgb.g}`; break;
                case 'B': labelText = `B:${rgb.b}`; break;
                case 'L*': labelText = `L*:${lab.l.toFixed(1)}`; break;
                case 'a*': labelText = `a*:${lab.a.toFixed(1)}`; break;
                case 'b*': labelText = `b*:${lab.b.toFixed(1)}`; break;
                case 'S': labelText = `S:${hslS}`; break;
                case 'H': labelText = `H:${hslH}`; break;
                case 'C': labelText = `C:${chroma.toFixed(1)}`; break;
                case 'h°': labelText = `h°:${hue.toFixed(1)}`; break;
                case 'Shade': {
                  const shade = segmentFillOptions.getShadeName?.(segment, useCorrected ? seg.corrected_lab : undefined);
                  labelText = shade || `L*:${lab.l.toFixed(1)}`;
                  break;
                }
                default: labelText = `L*:${lab.l.toFixed(1)}`;
              }

              let labelX: number, labelY: number;
              if (segment.polygon_points && segment.polygon_points.length > 0) {
                const pts = segment.polygon_points as { x: number, y: number }[];
                const cx = pts.reduce((s, p) => s + p.x, 0) / pts.length;
                const cy = pts.reduce((s, p) => s + p.y, 0) / pts.length;
                labelX = (cx / displayDimensions.width) * scaledDimensions.width;
                labelY = (cy / displayDimensions.height) * scaledDimensions.height;
              } else {
                const left = (segment.x / displayDimensions.width) * scaledDimensions.width;
                const top = (segment.y / displayDimensions.height) * scaledDimensions.height;
                const width = (segment.width / displayDimensions.width) * scaledDimensions.width;
                const height = (segment.height / displayDimensions.height) * scaledDimensions.height;
                labelX = left + width / 2;
                labelY = top + height / 2;
              }

              return (
                <text
                  key={`label_${evalResult.object_id}_${segIdx}`}
                  x={labelX}
                  y={labelY}
                  fill="white"
                  fontSize="10"
                  fontWeight="bold"
                  textAnchor="middle"
                  dominantBaseline="middle"
                  style={{
                    textShadow: '1px 1px 2px rgba(0,0,0,0.8)',
                    pointerEvents: 'none'
                  }}
                >
                  {labelText}
                </text>
              );
            })}

            {showComOverlay && evalResult.geometric_center && evalResult.center_of_mass && (() => {
              const gc = evalResult.geometric_center;
              const com = evalResult.center_of_mass;
              const dist = evalResult.com_distance_px ?? 0;
              const scaleX = scaledDimensions.width / displayDimensions.width;
              const scaleY = scaledDimensions.height / displayDimensions.height;
              const gcx = gc.x * scaleX;
              const gcy = gc.y * scaleY;
              const comx = com.x * scaleX;
              const comy = com.y * scaleY;
              const distText = activePixelsPerMm > 0
                ? `${(dist / activePixelsPerMm).toFixed(1)} mm`
                : `${dist.toFixed(1)} px`;
              return (
                <g>
                  <line x1={gcx} y1={gcy} x2={comx} y2={comy} stroke="#00ff00" strokeWidth="1" strokeDasharray="3,2" />
                  <circle cx={gcx} cy={gcy} r="4" fill="#00aaff" stroke="white" strokeWidth="1.5" />
                  <circle cx={comx} cy={comy} r="4" fill="#ff6600" stroke="white" strokeWidth="1.5" />
                  <text
                    x={(gcx + comx) / 2}
                    y={(gcy + comy) / 2 - 8}
                    fill="white"
                    fontSize="11"
                    fontWeight="bold"
                    textAnchor="middle"
                    style={{ textShadow: '1px 1px 2px rgba(0,0,0,0.9)' }}
                  >
                    {distText}
                  </text>
                </g>
              );
            })()}
          </g>
        );
      })}
    </svg>
  );
}
