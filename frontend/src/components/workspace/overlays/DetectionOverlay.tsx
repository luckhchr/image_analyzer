import type { DetectionResult } from '../../../types/analysis';

interface DetectionOverlayProps {
  detections: DetectionResult[];
  displayDimensions: { width: number; height: number };
  scaledDimensions: { width: number; height: number };
}

const DETECTION_COLORS = ['#FFD700', '#00FFFF', '#FF69B4', '#7FFF00', '#FF4500'];

export function DetectionOverlay({ detections, displayDimensions, scaledDimensions }: DetectionOverlayProps) {
  if (detections.length === 0 || displayDimensions.width === 0) return null;

  return (
    <div className="overlay-layer">
      {detections.map((det, idx) => {
        const borderColor = DETECTION_COLORS[idx % DETECTION_COLORS.length];

        if (det.contour_points && det.contour_points.length > 0) {
          const hasInner = det.inner_contour_points && det.inner_contour_points.length > 0;

          return (
            <svg
              key={det.object_id}
              className="detection-roi"
              style={{
                position: 'absolute',
                left: 0,
                top: 0,
                width: `${scaledDimensions.width}px`,
                height: `${scaledDimensions.height}px`
              }}
            >
              {hasInner && (
                <polygon
                  points={det.contour_points.map((pt: { x: number; y: number }) =>
                    `${(pt.x / displayDimensions.width) * scaledDimensions.width},${(pt.y / displayDimensions.height) * scaledDimensions.height}`
                  ).join(' ')}
                  style={{ fill: `${borderColor}33`, stroke: 'none' }}
                />
              )}
              <polygon
                points={det.contour_points.map((pt: { x: number; y: number }) =>
                  `${(pt.x / displayDimensions.width) * scaledDimensions.width},${(pt.y / displayDimensions.height) * scaledDimensions.height}`
                ).join(' ')}
                style={{ fill: 'transparent', stroke: borderColor, strokeWidth: '1.5px' }}
              />
              {hasInner && det.inner_contour_points && (
                <>
                  <polygon
                    points={det.inner_contour_points.map((pt: { x: number; y: number }) =>
                      `${(pt.x / displayDimensions.width) * scaledDimensions.width},${(pt.y / displayDimensions.height) * scaledDimensions.height}`
                    ).join(' ')}
                    style={{
                      fill: 'rgba(0,0,0,0.5)',
                      stroke: '#ff4444',
                      strokeWidth: '1px',
                      strokeDasharray: '6,3'
                    }}
                  />
                  <text
                    x={`${(det.inner_contour_points[0].x / displayDimensions.width) * scaledDimensions.width}px`}
                    y={`${(det.inner_contour_points[0].y / displayDimensions.height) * scaledDimensions.height}px`}
                    fill="#ff4444"
                    fontSize="10"
                    fontWeight="bold"
                  >
                    excluded
                  </text>
                </>
              )}
              <text
                x={`${(det.contour_points[0].x / displayDimensions.width) * scaledDimensions.width}px`}
                y={`${(det.contour_points[0].y / displayDimensions.height) * scaledDimensions.height - 16}px`}
                fill="white"
                fontSize="12"
                fontWeight="bold"
              >
                #{idx + 1} ({Math.round(det.area)} px²)
              </text>
            </svg>
          );
        } else {
          const left = (det.bounding_box.x / displayDimensions.width) * scaledDimensions.width;
          const top = (det.bounding_box.y / displayDimensions.height) * scaledDimensions.height;
          const width = (det.bounding_box.width / displayDimensions.width) * scaledDimensions.width;
          const height = (det.bounding_box.height / displayDimensions.height) * scaledDimensions.height;

          return (
            <div
              key={det.object_id}
              className="detection-box"
              style={{
                left: `${left}px`,
                top: `${top}px`,
                width: `${width}px`,
                height: `${height}px`,
                backgroundColor: 'transparent',
                border: `3px solid ${borderColor}`,
                borderRadius: '4px'
              }}
            >
              <div className="detection-label">
                #{idx + 1} ({Math.round(det.area)} px²)
              </div>
            </div>
          );
        }
      })}
    </div>
  );
}
