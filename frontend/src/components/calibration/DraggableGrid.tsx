import React, { useRef, useCallback, useState, useEffect } from 'react';

interface GridPoint {
  row: number;
  col: number;
  x: number;
  y: number;
}

interface DraggableGridProps {
  rows: number;
  cols: number;
  imageWidth: number;
  imageHeight: number;
  displayWidth: number;
  displayHeight: number;
  points: GridPoint[];
  onChange: (points: GridPoint[]) => void;
  patchColors?: Record<number, string>;
}

export function DraggableGrid({
  rows, cols, imageWidth, imageHeight, displayWidth,
  points, onChange, patchColors
}: DraggableGridProps) {
  const svgRef = useRef<SVGSVGElement>(null);
const dragRef = useRef<{
    index: number;
    lastMouse?: { x: number; y: number };
  } | null>(null);
  const [dragging, setDragging] = useState(false);

  // Classify point: corner, edge, or inner
  const classify = (row: number, col: number): 'corner' | 'edge' | 'inner' => {
    const isBorder = row === 0 || row === rows - 1 || col === 0 || col === cols - 1;
    if (!isBorder) return 'inner';
    const isCorner = (row === 0 || row === rows - 1) && (col === 0 || col === cols - 1);
    return isCorner ? 'corner' : 'edge';
  };

  const warpByCorner = (current: GridPoint[], ci: number, dx: number, dy: number) => {
    const p = current[ci];
    const cornerRow = p.row;
    const cornerCol = p.col;
    return current.map((pt, i) => {
      const rowFrac = pt.row / (rows - 1 || 1);
      const colFrac = pt.col / (cols - 1 || 1);
      const rowDist = (cornerRow === 0) ? (1 - rowFrac) : rowFrac;
      const colDist = (cornerCol === 0) ? (1 - colFrac) : colFrac;
      const factor = rowDist * colDist;
      return {
        ...pt,
        x: i === ci ? p.x + dx : pt.x + dx * factor * 0.3,
        y: i === ci ? p.y + dy : pt.y + dy * factor * 0.3
      };
    });
  };

  const stretchEdge = (current: GridPoint[], ei: number, dx: number, dy: number) => {
    const p = current[ei];
    const row = p.row;
    const col = p.col;
    return current.map((pt, i) => {
      let nx = pt.x;
      let ny = pt.y;
      if (row === 0 || row === rows - 1) {
        if (pt.col === col) {
          const frac = pt.row / (rows - 1 || 1);
          ny = (row === 0 ? p.y : p.y) + (pt.y - (row === 0 ? p.y : p.y)) + dy * frac;
          if (i === ei) ny = p.y + dy;
        }
      }
      if (col === 0 || col === cols - 1) {
        if (pt.row === row) {
          const frac = pt.col / (cols - 1 || 1);
          nx = (col === 0 ? p.x : p.x) + (pt.x - (col === 0 ? p.x : p.x)) + dx * frac;
          if (i === ei) nx = p.x + dx;
        }
      }
      if (i === ei) return { ...pt, x: p.x + dx, y: p.y + dy };
      return { ...pt, x: nx, y: ny };
    });
  };

  // Convert mouse screen coords to SVG user space (image pixel coords)
  const screenToSvg = useCallback((clientX: number, clientY: number): { x: number; y: number } => {
    const svg = svgRef.current;
    if (!svg) return { x: 0, y: 0 };
    const pt = svg.createSVGPoint();
    pt.x = clientX;
    pt.y = clientY;
    const ctm = svg.getScreenCTM();
    if (!ctm) return { x: 0, y: 0 };
    // Inverse of CTM: screen → SVG user space
    const inv = ctm.inverse();
    const transformed = pt.matrixTransform(inv);
    return { x: transformed.x, y: transformed.y };
  }, []);

  const handleMouseDown = useCallback((e: React.MouseEvent, index: number) => {
    e.preventDefault();
    e.stopPropagation();
    dragRef.current = { index };
    // Record initial mouse position in SVG coords
    const pt = screenToSvg(e.clientX, e.clientY);
    dragRef.current.lastMouse = { ...pt };
    setDragging(true);
  }, [screenToSvg]);

  // Use refs to avoid recreating the listener on every points change
  const pointsRef = useRef(points);
  pointsRef.current = points;
  const onChangeRef = useRef(onChange);
  onChangeRef.current = onChange;

  const handleMouseMove = useCallback((e: MouseEvent) => {
    if (!dragRef.current) return;
    e.preventDefault();

    // Current mouse position in image pixel coords
    const mouseNow = screenToSvg(e.clientX, e.clientY);

    if (!dragRef.current.lastMouse) return;

    const dx = mouseNow.x - dragRef.current.lastMouse.x;
    const dy = mouseNow.y - dragRef.current.lastMouse.y;
    dragRef.current.lastMouse = { ...mouseNow };

    const pts = pointsRef.current;
    const pt = pts[dragRef.current.index];
    const type = classify(pt.row, pt.col);

    let newPoints: GridPoint[];
    const dragIdx = dragRef.current!.index;
    if (type === 'corner') {
      newPoints = warpByCorner(pts, dragIdx, dx, dy);
    } else if (type === 'edge') {
      newPoints = stretchEdge(pts, dragIdx, dx, dy);
    } else {
      newPoints = pts.map((p, i) =>
        i === dragIdx ? { ...p, x: p.x + dx, y: p.y + dy } : p
      );
    }

    onChangeRef.current(newPoints);
  }, [screenToSvg, rows, cols]);

  const handleMouseUp = useCallback(() => {
    dragRef.current = null;
    setDragging(false);
  }, []);

  useEffect(() => {
    if (dragging) {
      window.addEventListener('mousemove', handleMouseMove, { passive: false });
      window.addEventListener('mouseup', handleMouseUp);
      return () => {
        window.removeEventListener('mousemove', handleMouseMove);
        window.removeEventListener('mouseup', handleMouseUp);
      };
    }
  }, [dragging, handleMouseMove, handleMouseUp]);

  // Scale factor: CSS pixels → SVG user units (image pixel coords)
  const factor = imageWidth / displayWidth;

  // Build lines in SVG user space (image pixel coords)
  const lines: React.ReactElement[] = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols - 1; c++) {
      const p1 = points.find(p => p.row === r && p.col === c);
      const p2 = points.find(p => p.row === r && p.col === c + 1);
      if (p1 && p2) {
        lines.push(
          <line key={`h_${r}_${c}`} x1={p1.x} y1={p1.y} x2={p2.x} y2={p2.y}
            stroke="rgba(0, 200, 255, 0.6)" strokeWidth={factor * 1.5} strokeDasharray={`${factor * 6},${factor * 3}`} />
        );
      }
    }
  }
  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < cols; c++) {
      const p1 = points.find(p => p.row === r && p.col === c);
      const p2 = points.find(p => p.row === r + 1 && p.col === c);
      if (p1 && p2) {
        lines.push(
          <line key={`v_${r}_${c}`} x1={p1.x} y1={p1.y} x2={p2.x} y2={p2.y}
            stroke="rgba(0, 200, 255, 0.6)" strokeWidth={factor * 1.5} strokeDasharray={`${factor * 6},${factor * 3}`} />
        );
      }
    }
  }

  return (
    <svg
      ref={svgRef}
      viewBox={`0 0 ${imageWidth} ${imageHeight}`}
      style={{
        position: 'absolute',
        left: 0, top: 0,
        width: '100%',
        height: '100%',
        pointerEvents: 'none',
        zIndex: 5
      }}
    >
      {lines}
      {points.map((pt, i) => {
        const type = classify(pt.row, pt.col);
        const color = patchColors?.[i] || '#00ccff';
        const r = type === 'corner' ? factor * 10 : type === 'edge' ? factor * 7 : factor * 5;
        const hitR = factor * 14;
        const strokeR = factor * 2.5;
        const fontSize = factor * 12;
        return (
          <g key={`pt_${i}`}>
            <circle
              cx={pt.x} cy={pt.y} r={hitR}
              fill="transparent" stroke="transparent"
              style={{ pointerEvents: 'all', cursor: 'move' }}
              onMouseDown={(e) => handleMouseDown(e, i)}
            />
            <circle
              cx={pt.x} cy={pt.y} r={r}
              fill={color}
              stroke="#fff"
              strokeWidth={strokeR}
              opacity={dragging ? 0.5 : 0.95}
            />
            <text
              x={pt.x} y={pt.y - r - factor * 4}
              fill="#fff"
              fontSize={fontSize}
              textAnchor="middle"
              fontWeight="bold"
              style={{ textShadow: `${factor}px ${factor}px ${factor * 2}px rgba(0,0,0,0.9)` }}
            >
              {i + 1}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
