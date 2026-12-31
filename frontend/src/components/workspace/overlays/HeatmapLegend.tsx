import { useRef, useEffect } from 'react';
import type { ColormapMode, ClassificationConfig } from '../../../types/analysis';
import { valueToColor } from '../../../utils/colormap';

interface HeatmapLegendProps {
  minVal: number;
  maxVal: number;
  colormapMode: ColormapMode;
  gradientColors?: { from: string; to: string };
  normalizedView: boolean;
  metricVariable: string;
  activeClassConfig: ClassificationConfig | null;
}

export function HeatmapLegend({
  minVal,
  maxVal,
  colormapMode,
  gradientColors,
  normalizedView,
  metricVariable,
  activeClassConfig,
}: HeatmapLegendProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const isShadeMode = metricVariable === 'Shade';

  useEffect(() => {
    if (!canvasRef.current) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const width = 16;
    const height = 150;
    canvas.width = width;
    canvas.height = height;

    if (isShadeMode && activeClassConfig) {
      // Shade mode: show rule colors as blocks
      const rules = activeClassConfig.rules;
      if (rules.length === 0) return;
      const blockH = Math.max(1, height / rules.length);
      for (let i = 0; i < rules.length; i++) {
        ctx.fillStyle = rules[i].color;
        ctx.fillRect(0, i * blockH, width, blockH + 1);
      }
    } else {
      // Numeric mode: gradient bar
      for (let y = 0; y < height; y++) {
        const t = 1 - y / (height - 1);
        const value = minVal + t * (maxVal - minVal);
        const color = valueToColor(value, minVal, maxVal, colormapMode, normalizedView, gradientColors);
        ctx.fillStyle = color;
        ctx.fillRect(0, y, width, 1);
      }
    }
  }, [minVal, maxVal, colormapMode, gradientColors, normalizedView, isShadeMode, activeClassConfig]);

  const metricLabel = (metric: string) => {
    switch (metric) {
      case 'L*': return 'L*';
      case 'a*': return 'a*';
      case 'b*': return 'b*';
      case 'C': return 'C*';
      case 'h°': return 'h°';
      case 'R': return 'R';
      case 'G': return 'G';
      case 'B': return 'B';
      case 'Shade': return 'Rule';
      default: return metric;
    }
  };

  if (isShadeMode && activeClassConfig) {
    const rules = activeClassConfig.rules;
    return (
      <div style={{
        position: 'absolute',
        left: '10px',
        top: '10px',
        display: 'flex',
        alignItems: 'center',
        gap: '6px',
        background: 'rgba(0, 0, 0, 0.7)',
        borderRadius: '4px',
        padding: '6px 8px',
        pointerEvents: 'none',
      }}>
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
          <span style={{ color: '#ccc', fontSize: '9px', marginBottom: '2px' }}>{metricLabel(metricVariable)}</span>
          <canvas ref={canvasRef} style={{ display: 'block' }} />
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', justifyContent: 'space-between', height: '150px' }}>
          {rules.map((rule, i) => (
            <span key={i} style={{ color: '#ccc', fontSize: '9px', whiteSpace: 'nowrap' }}>{rule.name}</span>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div style={{
      position: 'absolute',
      left: '10px',
      top: '10px',
      display: 'flex',
      alignItems: 'center',
      gap: '6px',
      background: 'rgba(0, 0, 0, 0.7)',
      borderRadius: '4px',
      padding: '6px 8px',
      pointerEvents: 'none',
    }}>
      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
        <span style={{ color: '#ccc', fontSize: '9px', marginBottom: '2px' }}>{metricLabel(metricVariable)}</span>
        <canvas ref={canvasRef} style={{ display: 'block' }} />
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', justifyContent: 'space-between', height: '150px' }}>
        <span style={{ color: '#ccc', fontSize: '9px' }}>{maxVal.toFixed(1)}</span>
        <span style={{ color: '#888', fontSize: '8px' }}>{((minVal + maxVal) / 2).toFixed(1)}</span>
        <span style={{ color: '#ccc', fontSize: '9px' }}>{minVal.toFixed(1)}</span>
      </div>
    </div>
  );
}
