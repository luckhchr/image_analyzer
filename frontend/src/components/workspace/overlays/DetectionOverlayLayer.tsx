import type { DetectionResult } from '../../../types/analysis';

interface DetectionOverlayLayerProps {
  detections: DetectionResult[];
  displayDimensions: { width: number; height: number };
  scaledDimensions: { width: number; height: number };
}

export function DetectionOverlayLayer({
  detections,
  displayDimensions,
  scaledDimensions,
}: DetectionOverlayLayerProps) {
  const colors = ['#FFD700', '#00FFFF', '#FF69B4', '#7FFF00', '#FF4500'];

  if (displayDimensions.width === 0 || displayDimensions.height === 0) return null;

  // Scale from natural image pixels to rendered CSS pixels.
  const scaleX = scaledDimensions.width / displayDimensions.width || 1;
  const scaleY = scaledDimensions.height / displayDimensions.height || 1;

  const rw = displayDimensions.width * scaleX;
  const rh = displayDimensions.height * scaleY;

  return (
    <svg
      className="detection-overlay-svg"
      style={{
        position: 'absolute',
        top: 0,
        left: 0,
        width: `${rw}px`,
        height: `${rh}px`,
        pointerEvents: 'none',
        overflow: 'visible',
      }}
    >
      {detections.map((det, idx) => {
        const borderColor = colors[idx % colors.length];

        if (det.contour_points && det.contour_points.length > 0) {
          const hasInner = det.inner_contour_points && det.inner_contour_points.length > 0;
          return (
            <g key={det.object_id}>
              {hasInner && (
                <polygon
                  points={det.contour_points.map((pt) => `${pt.x * scaleX},${pt.y * scaleY}`).join(' ')}
                  fill={`${borderColor}33`}
                  stroke="none"
                />
              )}
              <polygon
                points={det.contour_points.map((pt) => `${pt.x * scaleX},${pt.y * scaleY}`).join(' ')}
                fill="transparent"
                stroke={borderColor}
                strokeWidth={1.5}
              />
              {hasInner && (
                <>
                  <polygon
                    points={det.inner_contour_points!.map((pt) => `${pt.x * scaleX},${pt.y * scaleY}`).join(' ')}
                    fill="rgba(0,0,0,0.5)"
                    stroke="#ff4444"
                    strokeWidth={1}
                    strokeDasharray="6,3"
                  />
                  <text
                    x={det.inner_contour_points![0].x * scaleX}
                    y={det.inner_contour_points![0].y * scaleY}
                    fill="#ff4444"
                    fontSize="10"
                    fontWeight="bold"
                  >
                    excluded
                  </text>
                </>
              )}
              <text
                x={det.contour_points[0].x * scaleX}
                y={det.contour_points[0].y * scaleY - 16}
                fill="white"
                fontSize="12"
                fontWeight="bold"
              >
                #{idx + 1} ({Math.round(det.area)} px²)
              </text>
            </g>
          );
        } else {
          return (
            <g key={det.object_id}>
              <rect
                x={det.bounding_box.x * scaleX}
                y={det.bounding_box.y * scaleY}
                width={det.bounding_box.width * scaleX}
                height={det.bounding_box.height * scaleY}
                fill="transparent"
                stroke={borderColor}
                strokeWidth={3}
              />
              <text
                x={det.bounding_box.x * scaleX}
                y={det.bounding_box.y * scaleY - 8}
                fill="white"
                fontSize="12"
                fontWeight="bold"
              >
                #{idx + 1} ({Math.round(det.area)} px²)
              </text>
            </g>
          );
        }
      })}
    </svg>
  );
}
