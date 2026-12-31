import { RefObject, useCallback } from 'react';
import { useWorkspaceStore, type WorkspaceState } from '../stores/workspaceStore';

const ZOOM_STEP = 0.1;
const MIN_ZOOM = 0.1;
const MAX_ZOOM = 10;

interface UseZoomPanOptions {
  /** Ref to the preview wrapper for mouse-position-aware zoom */
  previewWrapperRef?: RefObject<HTMLDivElement | null>;
  /** Ref to the image element — pan only starts when clicking on it */
  imageRef?: RefObject<HTMLImageElement | null>;
}

export function useZoomPan({ previewWrapperRef, imageRef }: UseZoomPanOptions = {}) {
  const zoomLevel = useWorkspaceStore((s: WorkspaceState) => s.zoomPan.zoomLevel);
  const panOffset = useWorkspaceStore((s: WorkspaceState) => s.zoomPan.panOffset);
  const isPanning = useWorkspaceStore((s: WorkspaceState) => s.zoomPan.isPanning);
  const setZoomLevel = useWorkspaceStore((s: WorkspaceState) => s.setZoomLevel);
  const setPanOffset = useWorkspaceStore((s: WorkspaceState) => s.setPanOffset);
  const setIsPanning = useWorkspaceStore((s: WorkspaceState) => s.setIsPanning);
  const resetZoom = useWorkspaceStore((s: WorkspaceState) => s.resetZoom);

  const zoomIn = useCallback(() => {
    const current = useWorkspaceStore.getState().zoomPan.zoomLevel;
    setZoomLevel(Math.min(MAX_ZOOM, current + ZOOM_STEP));
  }, [setZoomLevel]);

  const zoomOut = useCallback(() => {
    const current = useWorkspaceStore.getState().zoomPan.zoomLevel;
    setZoomLevel(Math.max(MIN_ZOOM, current - ZOOM_STEP));
  }, [setZoomLevel]);

  const handleWheel = useCallback((e: React.WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    const delta = e.deltaY > 0 ? -ZOOM_STEP : ZOOM_STEP;
    const current = useWorkspaceStore.getState().zoomPan.zoomLevel;
    const newZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, current + delta));

    if (previewWrapperRef?.current) {
      const rect = previewWrapperRef.current.getBoundingClientRect();
      const mouseX = e.clientX - rect.left;
      const mouseY = e.clientY - rect.top;
      const currentPan = useWorkspaceStore.getState().zoomPan.panOffset;
      const scale = newZoom / current;
      setPanOffset({
        x: mouseX - scale * (mouseX - currentPan.x),
        y: mouseY - scale * (mouseY - currentPan.y),
      });
    }

    setZoomLevel(newZoom);
  }, [setZoomLevel, setPanOffset, previewWrapperRef]);

  const handlePanStart = useCallback((e: React.MouseEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    if (imageRef?.current && e.target === imageRef.current) {
      setIsPanning(true);
      return;
    }
    if (!imageRef && (e.target as HTMLElement).tagName === 'IMG') {
      setIsPanning(true);
      return;
    }
    if (!imageRef) setIsPanning(true);
  }, [setIsPanning, imageRef]);

  const handlePanMove = useCallback((e: React.MouseEvent<HTMLDivElement>) => {
    if (!isPanning) return;
    const current = useWorkspaceStore.getState().zoomPan.panOffset;
    setPanOffset({
      x: current.x + e.movementX,
      y: current.y + e.movementY,
    });
  }, [isPanning, setPanOffset]);

  const handlePanEnd = useCallback(() => {
    setIsPanning(false);
  }, [setIsPanning]);

  return {
    zoomLevel,
    panOffset,
    isPanning,
    zoomIn,
    zoomOut,
    resetZoom,
    handleWheel,
    handlePanStart,
    handlePanMove,
    handlePanEnd,
  };
}
