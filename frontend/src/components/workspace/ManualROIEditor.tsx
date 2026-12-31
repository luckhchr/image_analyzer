import { useState, useEffect, useCallback } from 'react';
import { useTranslation } from 'react-i18next';
import { DetectionResult } from '../../types/analysis';
import { isPointInPolygon } from '../../utils/geometry';
import {
  circleToPolygon, finalizeShape as _finalizeShape,
  getResizeHandles, hitTestHandlesCss, resizeContourByHandle,
  Point as Pt, Bbox,
} from '../../utils/roi';

const SNAP_THRESHOLD = 12;

export interface ManualROIHookProps {
  imageRef: React.RefObject<HTMLImageElement | null>;
  displayDimensions: { width: number; height: number };
  zoomLevel: number;
  isPanning: boolean;
  onDetectionsChange: (detections: DetectionResult[]) => void;
  /** Called when Clear All is pressed */
  onClearResults: () => void;
  /** Called when Evaluate button is pressed — use a ref so it can be assigned after hook call */
  onEvaluateRef: React.MutableRefObject<(() => void) | null>;
  isEvaluating: boolean;
}

export interface ManualROIHandlers {
  onMouseDown?: (e: React.MouseEvent<HTMLDivElement>) => void;
  onMouseMove?: (e: React.MouseEvent<HTMLDivElement>) => void;
  onMouseUp?: (e: React.MouseEvent<HTMLDivElement>) => void;
  onDblClick?: (e: React.MouseEvent<HTMLDivElement>) => void;
  onContextMenu?: (e: React.MouseEvent<HTMLDivElement>) => void;
  cursor?: string;
}

export interface ManualROIResult {
  manualMode: boolean;
  handlers: ManualROIHandlers;
  toolbarJSX: React.ReactNode;
  overlaySVG: React.ReactNode | null;
}

export function useManualROI({
  imageRef, displayDimensions, zoomLevel, isPanning,
  onDetectionsChange, onClearResults, onEvaluateRef, isEvaluating,
}: ManualROIHookProps): ManualROIResult {
  const { t } = useTranslation('workspace');
  const [manualMode, setManualMode] = useState(false);
  const [activeTool, setActiveTool] = useState<'select' | 'rect' | 'circle' | 'polygon'>('rect');
  const [drawingShape, setDrawingShape] = useState(false);
  const [shapePoints, setShapePoints] = useState<Pt[]>([]);
  const [tempStart, setTempStart] = useState<Pt | null>(null);
  const [tempEnd, setTempEnd] = useState<Pt | null>(null);
  const [manualDetections, setManualDetections] = useState<DetectionResult[]>([]);

  // Selection & drag
  const [selectedShapeIndices, setSelectedShapeIndices] = useState<number[]>([]);
  const [shapeDragMode, setShapeDragMode] = useState<'none' | 'move' | 'resize'>('none');
  const [shapeDragStart, setShapeDragStart] = useState<Pt | null>(null);
  const [shapeDragCssStart, setShapeDragCssStart] = useState<Pt | null>(null);
  const [shapeDragHandle, setShapeDragHandle] = useState<number | null>(null);
  const [shapeDragOriginalPoints, setShapeDragOriginalPoints] = useState<Record<number, Pt[]>>({});
  const [shapeDragOriginalBboxes, setShapeDragOriginalBboxes] = useState<Record<number, Bbox>>({});
  const [shapeHoverCursor, setShapeHoverCursor] = useState('default');

  // Polygon snap-to-close
  const [snapToClose, setSnapToClose] = useState(false);

  // Box select
  const [boxSelecting, setBoxSelecting] = useState(false);
  const [boxStart, setBoxStart] = useState<Pt | null>(null);
  const [boxEnd, setBoxEnd] = useState<Pt | null>(null);

  // Undo stack
  const [undoStack, setUndoStack] = useState<DetectionResult[]>([]);

  // Notify parent when detections change
  useEffect(() => { onDetectionsChange(manualDetections); }, [manualDetections, onDetectionsChange]);

  // --- Coordinate helpers ---
  const cssToPixel = (clientX: number, clientY: number): Pt | null => {
    if (!imageRef.current || displayDimensions.width === 0) return null;
    const rect = imageRef.current.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return null;
    return { x: ((clientX - rect.left) / rect.width) * displayDimensions.width, y: ((clientY - rect.top) / rect.height) * displayDimensions.height };
  };

  const finalizeShape = useCallback((contourPoints: Pt[]): DetectionResult | null =>
    _finalizeShape(contourPoints, manualDetections.length), [manualDetections.length]);

  // Hit-test helpers
  const findHandleAtCss = (cssX: number, cssY: number, imgRect: DOMRect): { shapeIdx: number; handleIdx: number } | null => {
    const scaleX = imgRect.width / displayDimensions.width;
    const scaleY = imgRect.height / displayDimensions.height;
    for (let i = manualDetections.length - 1; i >= 0; i--) {
      const hIdx = hitTestHandlesCss(cssX - imgRect.left, cssY - imgRect.top, manualDetections[i].bounding_box, scaleX, scaleY, zoomLevel);
      if (hIdx >= 0) return { shapeIdx: i, handleIdx: hIdx };
    }
    return null;
  };

  const findShapeAtCss = (cssX: number, cssY: number, imgRect: DOMRect): number => {
    const scaleX = imgRect.width / displayDimensions.width;
    const scaleY = imgRect.height / displayDimensions.height;
    const pt = { x: cssX / scaleX, y: cssY / scaleY };
    for (let i = manualDetections.length - 1; i >= 0; i--) {
      const poly = manualDetections[i].contour_points;
      if (poly && poly.length > 0 && isPointInPolygon(pt, poly)) return i;
    }
    return -1;
  };

  // --- Keyboard shortcuts ---
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (!manualMode) return;
      if (e.key === 'Escape') {
        e.preventDefault();
        if (drawingShape && activeTool === 'polygon') { setDrawingShape(false); setShapePoints([]); setSnapToClose(false); }
        else if (drawingShape) { setDrawingShape(false); setTempStart(null); setTempEnd(null); }
        else if (boxSelecting) { setBoxSelecting(false); setBoxStart(null); setBoxEnd(null); }
        else { setSelectedShapeIndices([]); setShapeDragMode('none'); }
        return;
      }
      if ((e.key === 'Delete' || e.key === 'Backspace') && !drawingShape) {
        e.preventDefault();
        if (selectedShapeIndices.length > 0) { setManualDetections(prev => prev.filter((_, idx) => !selectedShapeIndices.includes(idx))); setSelectedShapeIndices([]); }
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key === 'z') {
        e.preventDefault();
        if (!drawingShape && manualDetections.length > 0) { const copy = [...manualDetections]; setManualDetections(copy.slice(0, -1)); setUndoStack(prev => [copy[copy.length - 1], ...prev]); setSelectedShapeIndices([]); }
        else if (drawingShape && activeTool === 'polygon' && shapePoints.length > 0) { setShapePoints(prev => prev.slice(0, -1)); }
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key === 'y' && undoStack.length > 0) {
        e.preventDefault();
        const copy = [...undoStack]; setManualDetections(prev => [...prev, copy[0]]); setUndoStack(copy.slice(1));
        return;
      }
      if (e.key === 'a' && activeTool === 'select' && !drawingShape) { setSelectedShapeIndices(manualDetections.map((_, idx) => idx)); }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [manualMode, drawingShape, activeTool, selectedShapeIndices, manualDetections.length, undoStack.length, shapePoints.length, boxSelecting]);

  // --- Mouse handlers ---
  const handleMouseDown = useCallback((e: React.MouseEvent<HTMLDivElement>) => {
    setShapeHoverCursor('default');
    if (!manualMode || isPanning) return;
    if (e.button !== 0) return;
    const imgRect = imageRef.current?.getBoundingClientRect();
    if (!imgRect || imgRect.width === 0) return;
    const pt = cssToPixel(e.clientX, e.clientY);
    if (!pt) return;

    if (activeTool === 'select') {
      const hit = findHandleAtCss(e.clientX, e.clientY, imgRect);
      if (hit && selectedShapeIndices.length === 1) {
        setSelectedShapeIndices([hit.shapeIdx]); setShapeDragMode('resize'); setShapeDragHandle(hit.handleIdx);
        setShapeDragStart(pt); setShapeDragCssStart({ x: e.clientX - imgRect.left, y: e.clientY - imgRect.top });
        setShapeDragOriginalPoints({ [hit.shapeIdx]: [...(manualDetections[hit.shapeIdx].contour_points || [])] });
        setShapeDragOriginalBboxes({ [hit.shapeIdx]: { ...manualDetections[hit.shapeIdx].bounding_box } });
        return;
      }
      const shapeIdx = findShapeAtCss(e.clientX - imgRect.left, e.clientY - imgRect.top, imgRect);
      if (shapeIdx >= 0) {
        if (e.shiftKey) { setSelectedShapeIndices(prev => prev.includes(shapeIdx) ? prev.filter(i => i !== shapeIdx) : [...prev, shapeIdx]); return; }
        if (!e.shiftKey && selectedShapeIndices.includes(shapeIdx)) {
          const origPts: Record<number, Pt[]> = {}, origBx: Record<number, Bbox> = {};
          for (const idx of selectedShapeIndices) { origPts[idx] = [...(manualDetections[idx].contour_points || [])]; origBx[idx] = { ...manualDetections[idx].bounding_box }; }
          setShapeDragMode('move'); setShapeDragStart(pt); setShapeDragCssStart({ x: e.clientX - imgRect.left, y: e.clientY - imgRect.top });
          setShapeDragOriginalPoints(origPts); setShapeDragOriginalBboxes(origBx);
          return;
        }
        setSelectedShapeIndices([shapeIdx]); setShapeDragMode('move');
        setShapeDragStart(pt); setShapeDragCssStart({ x: e.clientX - imgRect.left, y: e.clientY - imgRect.top });
        setShapeDragOriginalPoints({ [shapeIdx]: [...(manualDetections[shapeIdx].contour_points || [])] });
        setShapeDragOriginalBboxes({ [shapeIdx]: { ...manualDetections[shapeIdx].bounding_box } });
        return;
      }
      if (e.shiftKey) { const cssX = e.clientX - imgRect.left, cssY = e.clientY - imgRect.top; setBoxSelecting(true); setBoxStart({ x: cssX, y: cssY }); setBoxEnd({ x: cssX, y: cssY }); return; }
      setSelectedShapeIndices([]); return;
    }

    if (activeTool === 'polygon') {
      if (!drawingShape) { setDrawingShape(true); setShapePoints([pt]); setSelectedShapeIndices([]); setSnapToClose(false); }
      else if (shapePoints[0] && Math.hypot(pt.x - shapePoints[0].x, pt.y - shapePoints[0].y) < SNAP_THRESHOLD * 2) { setSnapToClose(true); setTempEnd(shapePoints[0]); }
      else { setSnapToClose(false); setShapePoints(prev => [...prev, pt]); setTempEnd(pt); }
    } else { setDrawingShape(true); setTempStart(pt); setTempEnd(pt); setSelectedShapeIndices([]); }
  }, [manualMode, isPanning, activeTool, drawingShape, shapePoints, selectedShapeIndices, manualDetections, snapToClose, cssToPixel]);

  const handleMouseMove = useCallback((e: React.MouseEvent<HTMLDivElement>) => {
    if (!manualMode || isPanning) return;
    const pt = cssToPixel(e.clientX, e.clientY);
    if (!pt) return;

    if (shapeDragMode === 'resize' && shapeDragStart && shapeDragHandle !== null && selectedShapeIndices.length === 1 && shapeDragCssStart && imageRef.current) {
      const idx = selectedShapeIndices[0]; const imgRect = imageRef.current.getBoundingClientRect();
      const scale = imageRef.current.offsetWidth / displayDimensions.width;
      const dx = (e.clientX - imgRect.left - shapeDragCssStart.x) / scale, dy = (e.clientY - imgRect.top - shapeDragCssStart.y) / scale;
      const newPoints = resizeContourByHandle(shapeDragOriginalPoints[idx] || [], shapeDragOriginalBboxes[idx] || { x: 0, y: 0, width: 1, height: 1 }, shapeDragHandle, { dx, dy });
      const newDet = finalizeShape(newPoints);
      if (newDet) setManualDetections(prev => { const c = [...prev]; c[idx] = newDet; return c; });
      return;
    }

    if (shapeDragMode === 'move' && shapeDragStart && selectedShapeIndices.length > 0 && shapeDragCssStart && imageRef.current) {
      const imgRect = imageRef.current.getBoundingClientRect();
      const scale = imageRef.current.offsetWidth / displayDimensions.width;
      const dx = (e.clientX - imgRect.left - shapeDragCssStart.x) / scale, dy = (e.clientY - imgRect.top - shapeDragCssStart.y) / scale;
      setManualDetections(prev => {
        const c = [...prev];
        for (const idx of selectedShapeIndices) { if (!shapeDragOriginalPoints[idx]) continue; c[idx] = finalizeShape(shapeDragOriginalPoints[idx].map(p => ({ x: p.x + dx, y: p.y + dy }))) || c[idx]; }
        return c;
      });
      return;
    }

    if (boxSelecting && boxStart) { const imgRect = imageRef.current?.getBoundingClientRect(); if (imgRect) setBoxEnd({ x: e.clientX - imgRect.left, y: e.clientY - imgRect.top }); return; }

    if (activeTool === 'select' && !drawingShape && shapeDragMode === 'none') {
      const imgRect = imageRef.current?.getBoundingClientRect();
      if (imgRect && imgRect.width > 0) {
        const handleHit = findHandleAtCss(e.clientX, e.clientY, imgRect);
        if (handleHit && selectedShapeIndices.length === 1) { setShapeHoverCursor(getResizeHandles(manualDetections[handleHit.shapeIdx].bounding_box)[handleHit.handleIdx].cursor); return; }
        const shapeIdx = findShapeAtCss(e.clientX - imgRect.left, e.clientY - imgRect.top, imgRect);
        if (shapeIdx >= 0) { setShapeHoverCursor('move'); return; }
      }
      setShapeHoverCursor('default'); return;
    }

    if (!drawingShape) return;
    if (activeTool === 'polygon' && drawingShape && shapePoints.length > 0) {
      const first = shapePoints[0];
      if (Math.hypot(pt.x - first.x, pt.y - first.y) < SNAP_THRESHOLD * 2) { setSnapToClose(true); setTempEnd(first); }
      else { setSnapToClose(false); setTempEnd(pt); }
    } else if (tempStart) { setTempEnd(pt); }
  }, [manualMode, isPanning, shapeDragMode, selectedShapeIndices, boxSelecting, activeTool, drawingShape, shapePoints, tempStart, cssToPixel, finalizeShape]);

  const handleMouseUp = useCallback((e: React.MouseEvent<HTMLDivElement>) => {
    if (!manualMode || isPanning) return;
    if (e.button !== 0) return;

    if (shapeDragMode !== 'none') { setShapeDragMode('none'); setShapeDragStart(null); setShapeDragCssStart(null); setShapeDragHandle(null); setShapeDragOriginalPoints({}); return; }

    if (boxSelecting && boxStart && boxEnd) {
      const imgRect = imageRef.current?.getBoundingClientRect();
      if (imgRect && displayDimensions.width > 0) {
        const scaleX = imgRect.width / displayDimensions.width, scaleY = imgRect.height / displayDimensions.height;
        const selX1 = Math.min(boxStart.x, boxEnd.x), selY1 = Math.min(boxStart.y, boxEnd.y);
        const selX2 = Math.max(boxStart.x, boxEnd.x), selY2 = Math.max(boxStart.y, boxEnd.y);
        if (Math.abs(selX2 - selX1) > 5 && Math.abs(selY2 - selY1) > 5) {
          const selected: number[] = [];
          for (let i = 0; i < manualDetections.length; i++) {
            const det = manualDetections[i]; if (!det.contour_points?.length) continue;
            const cx = (det.bounding_box.x + det.bounding_box.width / 2) * scaleX, cy = (det.bounding_box.y + det.bounding_box.height / 2) * scaleY;
            if (cx >= selX1 && cx <= selX2 && cy >= selY1 && cy <= selY2) { selected.push(i); }
            else for (const p of det.contour_points) { if (p.x * scaleX >= selX1 && p.x * scaleX <= selX2 && p.y * scaleY >= selY1 && p.y * scaleY <= selY2) { selected.push(i); break; } }
          }
          setSelectedShapeIndices(selected);
        }
      }
      setBoxSelecting(false); setBoxStart(null); setBoxEnd(null); return;
    }

    if (!drawingShape) return;
    if (activeTool === 'rect' || activeTool === 'circle') {
      if (!tempStart || !tempEnd) { setDrawingShape(false); setTempStart(null); setTempEnd(null); return; }
      if (activeTool === 'rect') {
        const w = Math.abs(tempEnd.x - tempStart.x), h = Math.abs(tempEnd.y - tempStart.y);
        if (w < 5 || h < 5) { setDrawingShape(false); setTempStart(null); setTempEnd(null); return; }
        const minX = Math.min(tempStart.x, tempEnd.x), minY = Math.min(tempStart.y, tempEnd.y);
        const det = finalizeShape([{ x: minX, y: minY }, { x: minX + w, y: minY }, { x: minX + w, y: minY + h }, { x: minX, y: minY + h }]);
        if (det) setManualDetections(prev => [...prev, det]);
      } else if (activeTool === 'circle') {
        const r = Math.sqrt(Math.pow(tempEnd.x - tempStart.x, 2) + Math.pow(tempEnd.y - tempStart.y, 2));
        if (r < 5) { setDrawingShape(false); setTempStart(null); setTempEnd(null); return; }
        const det = finalizeShape(circleToPolygon(tempStart.x, tempStart.y, r));
        if (det) setManualDetections(prev => [...prev, det]);
      }
    }
    if (activeTool !== 'polygon') { setDrawingShape(false); setTempStart(null); setTempEnd(null); }
  }, [manualMode, isPanning, shapeDragMode, boxSelecting, drawingShape, activeTool, tempStart, tempEnd, finalizeShape]);

  const handleDblClick = useCallback((_e: React.MouseEvent<HTMLDivElement>) => {
    if (!manualMode || activeTool !== 'polygon' || !drawingShape) return;
    if (snapToClose && shapePoints.length >= 3) {
      const det = finalizeShape(shapePoints); if (det) setManualDetections(prev => [...prev, det]);
      setDrawingShape(false); setShapePoints([]); setSnapToClose(false); return;
    }
    if (shapePoints.length < 3) { setDrawingShape(false); setShapePoints([]); setSnapToClose(false); return; }
    const det = finalizeShape(shapePoints); if (det) setManualDetections(prev => [...prev, det]);
    setDrawingShape(false); setShapePoints([]); setSnapToClose(false);
  }, [manualMode, activeTool, drawingShape, snapToClose, shapePoints, finalizeShape]);

  const handleContextMenu = useCallback((e: React.MouseEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (!manualMode) return;
    const pt = cssToPixel(e.clientX, e.clientY); if (!pt) return;
    if (selectedShapeIndices.length > 0) { setManualDetections(prev => prev.filter((_, idx) => !selectedShapeIndices.includes(idx))); setSelectedShapeIndices([]); return; }
    for (let i = manualDetections.length - 1; i >= 0; i--) {
      const poly = manualDetections[i].contour_points;
      if (poly && poly.length > 0 && isPointInPolygon(pt, poly)) { setManualDetections(prev => prev.filter((_, idx) => idx !== i)); setSelectedShapeIndices([]); return; }
    }
  }, [manualMode, selectedShapeIndices, manualDetections, cssToPixel]);

  const clearAll = useCallback(() => { setManualDetections([]); onClearResults(); setSelectedShapeIndices([]); setShapeDragMode('none'); setUndoStack([]); }, [onClearResults]);

  // Expose handlers to parent
  const handlers: ManualROIHandlers = { onMouseDown: handleMouseDown, onMouseMove: handleMouseMove, onMouseUp: handleMouseUp, onDblClick: handleDblClick, onContextMenu: handleContextMenu, cursor: shapeHoverCursor };

  // --- SVG overlay renderer ---
  const renderOverlay = () => {
    if (!manualMode || displayDimensions.width === 0) return null;
    const img = imageRef.current;
    if (!img) return null;
    const rect = img.getBoundingClientRect();
    const wrapperRect = img.parentElement?.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0 || !wrapperRect) return null;
    // Use getBoundingClientRect for consistent measurements under CSS transforms
    const scaleX = rect.width / displayDimensions.width, scaleY = rect.height / displayDimensions.height;
    const left = rect.left - wrapperRect.left, top = rect.top - wrapperRect.top;
    const colors = ['#FFD700', '#00FFFF', '#FF69B4', '#7FFF00', '#FF4500'];

    return (
      <svg key={`manual_overlay_${manualDetections.length}`} style={{ position: 'absolute', left, top, width: `${rect.width}px`, height: `${rect.height}px`, pointerEvents: 'none', zIndex: 10, overflow: 'visible' }}>
        {manualDetections.map((det, idx) => {
          const isSelected = selectedShapeIndices.includes(idx);
          if (!det.contour_points?.length) return null;
          const pts = det.contour_points.map(p => `${p.x * scaleX},${p.y * scaleY}`).join(' ');
          return (
            <g key={det.object_id}>
              <polygon points={pts} fill={isSelected ? 'rgba(230,126,34,0.15)' : 'none'} stroke={isSelected ? '#fff' : colors[idx % colors.length]} strokeWidth="1.5" strokeDasharray={isSelected ? 'none' : '6,3'} />
              <text x={`${det.contour_points[0].x * scaleX}`} y={`${det.contour_points[0].y * scaleY - 8}`} fill={isSelected ? '#fff' : colors[idx % colors.length]} fontSize="11" fontWeight="bold">M#{idx + 1}</text>
              {isSelected && selectedShapeIndices.length === 1 && getResizeHandles(det.bounding_box).map((h, hi) => (
                <rect key={hi} x={h.x * scaleX - 5} y={h.y * scaleY - 5} width="10" height="10" fill="#fff" stroke="#e67e22" strokeWidth="1.5" style={{ cursor: h.cursor }} />
              ))}
            </g>
          );
        })}

        {drawingShape && activeTool === 'rect' && tempStart && tempEnd && (() => { const x = Math.min(tempStart.x, tempEnd.x) * scaleX, y = Math.min(tempStart.y, tempEnd.y) * scaleY, w = Math.abs(tempEnd.x - tempStart.x) * scaleX, h = Math.abs(tempEnd.y - tempStart.y) * scaleY; return (w < 2 || h < 2) ? null : <rect key="preview" x={x} y={y} width={w} height={h} fill="rgba(230,126,34,0.2)" stroke="#e67e22" strokeWidth="1" strokeDasharray="4,2" />; })()}

        {drawingShape && activeTool === 'circle' && tempStart && tempEnd && (() => { const cx = tempStart.x * scaleX, cy = tempStart.y * scaleY, r = Math.sqrt(Math.pow((tempEnd.x - tempStart.x) * scaleX, 2) + Math.pow((tempEnd.y - tempStart.y) * scaleY, 2)); return r < 2 ? null : <circle key="preview" cx={cx} cy={cy} r={r} fill="rgba(230,126,34,0.2)" stroke="#e67e22" strokeWidth="1" strokeDasharray="4,2" />; })()}

        {drawingShape && activeTool === 'polygon' && shapePoints.length > 0 && (() => {
          const pts = shapePoints.map(p => `${p.x * scaleX},${p.y * scaleY}`).join(' ');
          const linePts = shapePoints.length > 1 ? [...shapePoints, tempEnd || shapePoints[shapePoints.length - 1]].map(p => `${p.x * scaleX},${p.y * scaleY}`).join(' ') : '';
          return (
            <g key="preview">
              {shapePoints.length >= 3 && <polygon points={pts} fill="rgba(230,126,34,0.15)" stroke="#e67e22" strokeWidth="1" />}
              {linePts && shapePoints.length >= 1 && <polyline points={linePts} fill="none" stroke="#e67e22" strokeWidth="1" strokeDasharray="4,2" />}
              {shapePoints.map((pt, i) => <circle key={i} cx={pt.x * scaleX} cy={pt.y * scaleY} r="4" fill="#e67e22" stroke="white" strokeWidth="1" />)}
              {snapToClose && shapePoints.length >= 3 && <g><circle cx={shapePoints[0].x * scaleX} cy={shapePoints[0].y * scaleY} r="8" fill="rgba(46,204,113,0.3)" stroke="#2ecc71" strokeWidth="2"><animate attributeName="r" values="6;9;6" dur="0.8s" repeatCount="indefinite" /></circle><circle cx={shapePoints[0].x * scaleX} cy={shapePoints[0].y * scaleY} r="3" fill="#2ecc71" /></g>}
            </g>
          );
        })()}

        {boxSelecting && boxStart && boxEnd && (() => { const x = Math.min(boxStart.x, boxEnd.x), y = Math.min(boxStart.y, boxEnd.y), w = Math.abs(boxEnd.x - boxStart.x), h = Math.abs(boxEnd.y - boxStart.y); return (w < 2 || h < 2) ? null : <rect key="box" x={x} y={y} width={w} height={h} fill="rgba(52,152,219,0.15)" stroke="#3498db" strokeWidth="1" strokeDasharray="4,2" />; })()}
      </svg>
    );
  };

  // --- Toolbar JSX ---
  const toolbarJSX = (
    <>
      <div style={{ display: 'flex', justifyContent: 'flex-start', padding: '0 10px', marginBottom: '10px' }}>
        <button onClick={() => setManualMode(!manualMode)} style={{ padding: '6px 16px', fontSize: '13px', backgroundColor: manualMode ? '#e67e22' : '#333', color: 'white', border: 'none', borderRadius: '4px', cursor: 'pointer', fontWeight: 'bold' }} title={manualMode ? t('tooltip_switch_auto_detect') : t('tooltip_switch_manual_roi')}>
          {manualMode ? t('btn_manual_roi_on') : t('btn_manual_roi_off')}
        </button>
      </div>

      {manualMode && (
        <div style={{ display: 'flex', gap: '6px', alignItems: 'center', padding: '0 10px 10px', flexWrap: 'wrap' }}>
          <span style={{ fontSize: '12px', color: '#888', marginRight: '4px' }}>{t('label_tool')}</span>
          {(['select', 'rect', 'circle', 'polygon'] as const).map(tool => (
            <button key={tool} onClick={() => { setActiveTool(tool); setDrawingShape(false); setShapePoints([]); setTempStart(null); setTempEnd(null); }} style={{ padding: '4px 12px', fontSize: '12px', backgroundColor: activeTool === tool ? '#e67e22' : '#333', color: 'white', border: 'none', borderRadius: '4px', cursor: 'pointer', fontWeight: 'bold', textTransform: 'capitalize' }}>
              {t(tool === 'rect' ? 'tool_box' : `tool_${tool}`)}
            </button>
          ))}
          {drawingShape && activeTool === 'polygon' && (
            <button onClick={() => shapePoints.length > 1 && setShapePoints(prev => prev.slice(0, -1))} style={{ padding: '4px 12px', fontSize: '12px', backgroundColor: '#666', color: 'white', border: 'none', borderRadius: '4px', cursor: 'pointer' }}>{t('btn_undo_point')}</button>
          )}
          <span style={{ fontSize: '12px', color: '#888', marginLeft: '8px' }}>
            {drawingShape && activeTool === 'polygon' ? (snapToClose ? t('help_polygon_snap') : t('help_polygon_draw'))
              : selectedShapeIndices.length > 1 ? t('help_multi_selected', { count: selectedShapeIndices.length })
              : activeTool === 'select' ? t('help_select_mode')
              : t('help_draw_mode', { tool: t(activeTool === 'rect' ? 'tool_box' : `tool_${activeTool}`) })}
          </span>
          <div style={{ flex: 1 }} />
          <span style={{ fontSize: '12px', color: '#888' }}>{t('label_shapes_count', { count: manualDetections.length })}{selectedShapeIndices.length > 0 && ` ${t('suffix_selected', { count: selectedShapeIndices.length })}`}{undoStack.length > 0 && ` | ${t('label_undo_stack', { count: undoStack.length })}`}</span>
          <button onClick={() => onEvaluateRef.current?.()} disabled={manualDetections.length === 0 || isEvaluating} style={{ padding: '4px 12px', fontSize: '12px', backgroundColor: manualDetections.length > 0 && !isEvaluating ? '#4caf50' : '#333', color: 'white', border: 'none', borderRadius: '4px', cursor: manualDetections.length > 0 && !isEvaluating ? 'pointer' : 'not-allowed', opacity: manualDetections.length > 0 && !isEvaluating ? 1 : 0.5 }}>
            {isEvaluating ? t('btn_evaluating_shapes') : t('btn_evaluate_shapes')}
          </button>
          <button onClick={clearAll} style={{ padding: '4px 12px', fontSize: '12px', backgroundColor: '#c0392b', color: 'white', border: 'none', borderRadius: '4px', cursor: 'pointer' }}>{t('btn_clear_all')}</button>
        </div>
      )}
    </>
  );

  return { manualMode, handlers, toolbarJSX, overlaySVG: renderOverlay() };
}
