import React, { useState, useRef, useEffect, useCallback } from 'react';
import { useTranslation } from 'react-i18next';
import { DraggableGrid } from './DraggableGrid';
import {
  autoAlignTargets,
  sampleMultiTargets,
  getColorcheckerTypes,
  getColorchecker,
  getLuts,
  getLut,
  buildLut,
  saveLut,
  deleteLut,
  deleteChecker,
  type AutoAlignGridPoint,
  type SampleMultiResponse,
  type CheckerTypeSummary,
  type CheckerDef,
} from '../../api/calibrate';
import { uploadImage } from '../../api/acquire';
import { useWorkspaceStore } from '../../stores/workspaceStore';
import { TargetEditor } from './TargetEditor';

type CheckerType = CheckerTypeSummary;

const errDetail = (e: unknown): string => {
  if (typeof e === 'string') return e;
  if (e && typeof e === 'object') {
    const d = e as Record<string, unknown>;
    return String(d.detail || d.message || 'unknown error');
  }
  return 'unknown error';
};

interface GridPoint {
  row: number;
  col: number;
  x: number;
  y: number;
}

interface CalImage {
  path: string;
  preview: string;
  width?: number;
  height?: number;
}

type TargetStatus = 'pending' | 'aligning' | 'aligned' | 'failed';

interface TargetState {
  checkerId: string;
  patchSizeMm: number | null;
  imageIndex: number | null;
  gridPoints: GridPoint[];
  status: TargetStatus;
  diagnostics: {
    detected: number;
    expected: number;
    interpolated: string[];
    orientation: string;
    orientation_delta_e: number;
    fit_residual: number;
    cell_size_px: number;
    theta_deg: number;
  } | null;
  userAdjusted: boolean;
}

interface ReportRow {
  patch_id: number;
  name: string;
  measured_lab: number[];
  reference_lab: number[];
  delta_e00: number;
  delta_l_star: number;
}

interface Summary {
  mean_delta_e00: number;
  mean_delta_l_star: number;
  max_delta_e00: number;
  max_delta_l_star: number;
}

interface LUTInfo {
  id: string;
  name: string;
  colorchecker_type: string;
  created_at: string;
  patch_count: number;
  mean_delta_e00: number;
  pixels_per_mm?: number;
  patch_size_mm?: number;
}

type Step = 'upload' | 'grid' | 'sampling' | 'report' | 'lut' | 'saved';

function buildDefaultGrid(def: CheckerDef, w: number, h: number): GridPoint[] {
  const blanks = new Set((def.blank_cells || []).map(([r, c]) => `${r},${c}`));
  const marginX = w * 0.2;
  const marginY = h * 0.2;
  const gridW = w - 2 * marginX;
  const gridH = h - 2 * marginY;
  const cellW = gridW / (def.cols - 1 || 1);
  const cellH = gridH / (def.rows - 1 || 1);
  const points: GridPoint[] = [];
  for (let r = 0; r < def.rows; r++) {
    for (let c = 0; c < def.cols; c++) {
      if (blanks.has(`${r},${c}`)) continue;
      points.push({ row: r, col: c, x: marginX + c * cellW, y: marginY + r * cellH });
    }
  }
  return points;
}

const labToHex = (L: number, a: number, b: number): string => {
  const fy = (L + 16) / 116;
  const fx = a / 500 + fy;
  const fz = fy - b / 200;
  const delta = 6 / 29;
  const finv = (tt: number) => tt > delta ? tt * tt * tt : 3 * delta * delta * (tt - 4 / 29);
  const x = finv(fx) * 0.95047;
  const y = finv(fy) * 1.0;
  const z = finv(fz) * 1.08883;
  let r = x * 3.2404542 + y * -1.5371385 + z * -0.4985314;
  let g = x * -0.9692660 + y * 1.8760108 + z * 0.0415560;
  const bVal = x * 0.0556434 + y * -0.2040259 + z * 1.0572252;
  const toByte = (v: number) => Math.min(255, Math.max(0, Math.round(v * 255)));
  return `rgb(${toByte(r)}, ${toByte(g)}, ${toByte(bVal)})`;
};

export function ColorCheckerPanel({ onClose, isAdmin = false }: { onClose: () => void; isAdmin?: boolean }) {
  const { t } = useTranslation('calibration');

  const [step, setStep] = useState<Step>('upload');
  const [checkerTypes, setCheckerTypes] = useState<CheckerType[]>([]);
  const [checkerDefs, setCheckerDefs] = useState<Record<string, CheckerDef>>({});
  const [selectedTypes, setSelectedTypes] = useState<string[]>([]);
  const [images, setImages] = useState<CalImage[]>([]);
  const [targets, setTargets] = useState<TargetState[]>([]);
  const [currentImage, setCurrentImage] = useState(0);
  const [imageNatural, setImageNatural] = useState({ w: 0, h: 0 });
  const [imageDisplay, setImageDisplay] = useState({ w: 0, h: 0 });
  const [sampleData, setSampleData] = useState<SampleMultiResponse | null>(null);
  const [postReport, setPostReport] = useState<ReportRow[]>([]);
  const [postSummary, setPostSummary] = useState<Summary | null>(null);
  const [_correctedLabs, setCorrectedLabs] = useState<number[][]>([]);
  const [lutData, setLutData] = useState<any>(null);
  const [_saving, setSaving] = useState(false);
  const [savingName, setSavingName] = useState('');
  const [luts, setLuts] = useState<LUTInfo[]>([]);
  const [_loadedLut, setLoadedLut] = useState<any>(null);
  const [deletingLutId, setDeletingLutId] = useState<string | null>(null);
  const [showTargetEditor, setShowTargetEditor] = useState(false);
  const [editingTarget, setEditingTarget] = useState<CheckerDef | null>(null);
  const [editingBuiltin, setEditingBuiltin] = useState(false);
  const [msg, setMsg] = useState('');

  const imgRef = useRef<HTMLImageElement>(null);
  const autoSeq = useRef(0);

  const displayedImage = images[Math.min(currentImage, Math.max(images.length - 1, 0))];

  // Load checker types on mount
  useEffect(() => {
    (async () => {
      try {
        const r = await getColorcheckerTypes();
        const types: CheckerType[] = r.data.types || [];
        setCheckerTypes(types);
        if (types.length > 0) {
          setSelectedTypes([types[0].id]);
        }
      } catch (e) {
        setMsg(t('msg_failed_load_checkers'));
      }
    })();
  }, []);

  // Load checker defs for selected types
  useEffect(() => {
    for (const id of selectedTypes) {
      if (checkerDefs[id]) continue;
      (async () => {
        try {
          const r = await getColorchecker(id);
          if (r.data.checker) {
            setCheckerDefs(prev => ({ ...prev, [id]: r.data.checker }));
          }
        } catch { /* ignore */ }
      })();
    }
  }, [selectedTypes, checkerDefs]);

  // Sync targets with selected types
  useEffect(() => {
    setTargets(prev => {
      const next: TargetState[] = [];
      for (const id of selectedTypes) {
        const existing = prev.find(p => p.checkerId === id);
        if (existing) {
          next.push(existing);
        } else {
          next.push({
            checkerId: id,
            patchSizeMm: null,
            imageIndex: null,
            gridPoints: [],
            status: 'pending',
            diagnostics: null,
            userAdjusted: false,
          });
        }
      }
      return next;
    });
  }, [selectedTypes]);

  // Fill in default patch size once defs are loaded
  useEffect(() => {
    setTargets(prev => prev.map(t => {
      const def = checkerDefs[t.checkerId];
      if (def && t.patchSizeMm === null && typeof def.patch_size_mm === 'number') {
        return { ...t, patchSizeMm: def.patch_size_mm };
      }
      return t;
    }));
  }, [checkerDefs]);

  // Load LUTs
  useEffect(() => {
    (async () => {
      try {
        const r = await getLuts();
        setLuts((r.data.luts || []) as LUTInfo[]);
      } catch { /* ignore */ }
    })();
  }, []);

  // Measure displayed image
  useEffect(() => {
    if (!displayedImage) return;

    const update = () => {
      if (imgRef.current) {
        setImageNatural({ w: imgRef.current.naturalWidth, h: imgRef.current.naturalHeight });
        const rect = imgRef.current.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          setImageDisplay({ w: rect.width, h: rect.height });
        }
      }
    };

    let attempts = 0;
    let stopped = false;
    const tryUpdate = () => {
      if (stopped) return;
      update();
      attempts++;
      const hasDisplay = imgRef.current && imgRef.current.getBoundingClientRect().width > 0;
      if (attempts < 20 && !hasDisplay) {
        requestAnimationFrame(tryUpdate);
      }
    };
    requestAnimationFrame(tryUpdate);

    window.addEventListener('resize', update);
    return () => {
      stopped = true;
      window.removeEventListener('resize', update);
    };
  }, [displayedImage?.path]);

  // Re-measure on grid step
  useEffect(() => {
    if (step !== 'grid') return;
    const timer = setTimeout(() => {
      if (imgRef.current) {
        setImageNatural({ w: imgRef.current.naturalWidth, h: imgRef.current.naturalHeight });
        const rect = imgRef.current.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          setImageDisplay({ w: rect.width, h: rect.height });
        }
      }
    }, 100);
    return () => clearTimeout(timer);
  }, [step, currentImage]);

  // Build a default grid for targets on the displayed image (fallback for manual drag)
  useEffect(() => {
    if (step !== 'grid' || !imageNatural.w) return;
    setTargets(prev => prev.map(t => {
      const idx = t.imageIndex ?? 0;
      if (idx !== currentImage || t.gridPoints.length > 0) return t;
      const def = checkerDefs[t.checkerId];
      if (!def) return t;
      return { ...t, gridPoints: buildDefaultGrid(def, imageNatural.w, imageNatural.h) };
    }));
  }, [step, currentImage, imageNatural, checkerDefs]);

  const runAutoAlign = useCallback(async (manual: boolean) => {
    if (!images.length || !selectedTypes.length) return;
    const seq = ++autoSeq.current;
    setTargets(prev => prev.map(t => ({ ...t, status: 'aligning' as TargetStatus })));
    try {
      const r = await autoAlignTargets({
        images: images.map(i => i.path),
        target_types: selectedTypes,
      });
      if (seq !== autoSeq.current) return;
      const results = r.data.targets;
      setTargets(prev => prev.map(t => {
        const found = results.find(x => x.checker_id === t.checkerId);
        if (found && found.status === 'aligned' && found.grid_points?.length) {
          return {
            ...t,
            status: 'aligned' as TargetStatus,
            imageIndex: found.image_index ?? 0,
            gridPoints: t.userAdjusted && t.gridPoints.length > 0 ? t.gridPoints : found.grid_points,
            diagnostics: found.diagnostics,
          };
        }
        return { ...t, status: 'failed' as TargetStatus, diagnostics: found?.diagnostics ?? null };
      }));
    } catch (e) {
      if (seq !== autoSeq.current) return;
      setTargets(prev => prev.map(t => ({ ...t, status: 'failed' as TargetStatus })));
      if (manual) {
        setMsg(t('msg_sampling_error', { detail: errDetail(e) }));
      }
    }
  }, [images, selectedTypes, t]);

  // Debounced auto-align whenever images or targets change
  useEffect(() => {
    if (!images.length || !selectedTypes.length) return;
    const timer = setTimeout(() => { runAutoAlign(false); }, 400);
    return () => clearTimeout(timer);
  }, [images, selectedTypes, runAutoAlign]);

  // Auto-transition from upload to grid once the first image is in
  useEffect(() => {
    if (images.length > 0 && step === 'upload') {
      setStep('grid');
    }
  }, [images.length, step]);

  const toggleType = (id: string) => {
    setSelectedTypes(prev =>
      prev.includes(id) ? prev.filter(x => x !== id) : [...prev, id]
    );
  };

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []);
    e.target.value = '';
    for (const file of files) {
      try {
        const r = await uploadImage(file);
        if (r.data.success) {
          const preview = await new Promise<string>((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = (ev) => resolve(ev.target?.result as string);
            reader.onerror = () => reject(new Error('read failed'));
            reader.readAsDataURL(file);
          });
          setImages(prev => [...prev, { path: r.data.path, preview, width: r.data.width, height: r.data.height }]);
          setMsg('');
        }
      } catch (err) {
        setMsg(t('msg_upload_failed', { detail: errDetail(err) }));
      }
    }
  };

  const removeImage = (idx: number) => {
    setImages(prev => {
      const next = prev.filter((_, i) => i !== idx);
      setTargets(ts => ts.map(tgt => {
        const ti = tgt.imageIndex ?? 0;
        let ni = ti;
        if (ti === idx) ni = 0;
        else if (ti > idx) ni = ti - 1;
        const gridPoints = ti === idx ? [] : tgt.gridPoints;
        const status = ti === idx ? 'pending' as TargetStatus : tgt.status;
        return { ...tgt, imageIndex: ni, gridPoints, status };
      }));
      if (currentImage >= next.length) setCurrentImage(Math.max(next.length - 1, 0));
      return next;
    });
  };

  const handleTargetGridChange = (ti: number, pts: GridPoint[]) => {
    setTargets(prev => prev.map((t, i) =>
      i === ti ? { ...t, gridPoints: pts, userAdjusted: true } : t
    ));
  };

  const setTargetPatchSize = (ti: number, value: string) => {
    setTargets(prev => prev.map((t, i) =>
      i === ti ? { ...t, patchSizeMm: value === '' ? null : Number(value) } : t
    ));
  };

  const allTargetsHavePoints = targets.length > 0 && targets.every(t => t.gridPoints.length > 0);

  const handleSample = async () => {
    if (!images.length || !allTargetsHavePoints) return;
    setSaving(false);
    setMsg(t('msg_sampling_patches'));
    try {
      const payload = targets.map(tgt => {
        const idx = tgt.imageIndex ?? 0;
        return {
          checker_id: tgt.checkerId,
          image_path: images[idx]?.path || '',
          grid_points: tgt.gridPoints as AutoAlignGridPoint[],
          patch_size_mm: tgt.patchSizeMm,
        };
      }).filter(p => p.image_path && p.grid_points.length > 0);
      const r = await sampleMultiTargets({ targets: payload });
      if (r.data.success) {
        setSampleData(r.data);
        setStep('report');
        setMsg('');
      }
    } catch (e) {
      setMsg(t('msg_sampling_error', { detail: errDetail(e) }));
    }
  };

  const handleBuildLut = async () => {
    if (!sampleData) return;
    setMsg(t('msg_building_lut'));
    try {
      const firstKnown = targets.find(tgt => tgt.patchSizeMm)?.patchSizeMm || 0;
      const r = await buildLut({
        measured_labs: sampleData.measured_labs,
        reference_labs: sampleData.reference_labs,
        patch_names: sampleData.patch_names,
        resolution: 16,
        pixels_per_mm: sampleData.pixels_per_mm,
        patch_size_mm: firstKnown,
      });
      if (r.data.success) {
        setLutData(r.data.lut_data);
        setCorrectedLabs(r.data.corrected_labs);
        setPostReport(r.data.post_report as ReportRow[]);
        setPostSummary(r.data.post_summary as Summary);
        setStep('lut');
        setMsg('');
      }
    } catch (e) {
      setMsg(t('msg_lut_build_error', { detail: errDetail(e) }));
    }
  };

  const handleSaveLut = async () => {
    if (!lutData || !sampleData) return;
    setMsg(t('msg_saving_lut'));
    try {
      // Base image the pixels_per_mm was derived from — used later to warn
      // when an evaluated image of a different resolution is analyzed.
      const baseImg = images.find(img => img.width && img.height);
      // The color-checker chart photo (the image the first aligned target sits
      // on) is stored with the profile so a data package can bundle it.
      const chartTarget = targets.find(
        tgt => tgt.gridPoints.length > 0 && images[tgt.imageIndex ?? 0]?.path,
      );
      const chartPath = chartTarget
        ? images[chartTarget.imageIndex ?? 0]?.path || ''
        : baseImg?.path || '';
      const r = await saveLut({
        lut_data: lutData,
        colorchecker_type: selectedTypes.join('+'),
        user_name: savingName,
        patch_count: sampleData.measured_labs.length,
        mean_delta_e00: postSummary?.mean_delta_e00 || 0,
        pixels_per_mm: sampleData.pixels_per_mm,
        patch_size_mm: targets.find(tgt => tgt.patchSizeMm)?.patchSizeMm || 0,
        base_image_width: baseImg?.width || 0,
        base_image_height: baseImg?.height || 0,
        calibration_image_path: chartPath,
      });
      if (r.data.success) {
        setMsg(t('msg_lut_saved_as', { id: r.data.lut_id }));
        setStep('saved');
        const lr = await getLuts();
        setLuts((lr.data.luts || []) as LUTInfo[]);
      }
    } catch (e) {
      setMsg(t('msg_save_error', { detail: errDetail(e) }));
    }
  };

  const handleLoadLut = async (lutId: string) => {
    try {
      const r = await getLut(lutId);
      if (r.data.success) {
        setLoadedLut(r.data.lut);
        setMsg(t('msg_loaded_lut', { name: r.data.lut.metadata?.name || lutId }));
        onClose();
      }
    } catch (e) {
      setMsg(t('msg_load_error', { detail: errDetail(e) }));
    }
  };

  const handleDeleteLut = async (lutId: string) => {
    if (!window.confirm(t('confirm_delete_lut'))) return;
    setDeletingLutId(lutId);
    setMsg(t('msg_deleting_lut'));
    try {
      const r = await deleteLut(lutId);
      if (r.data.success) {
        const ws = useWorkspaceStore.getState();
        // If the deleted LUT is the one currently in use, clear it.
        if (ws.calibration.activeLutId === lutId) {
          ws.clearActiveLut();
        }
        // Refresh both the panel list and the workspace dropdown list.
        const lr = await getLuts();
        const fresh = (lr.data.luts || []) as LUTInfo[];
        setLuts(fresh);
        ws.setSavedLuts(fresh.map(l => ({ id: l.id, name: l.name, created_at: l.created_at, pixels_per_mm: l.pixels_per_mm || 0 })));
        setMsg(t('msg_lut_deleted'));
      }
    } catch (e) {
      setMsg(t('msg_delete_error', { detail: errDetail(e) }));
    } finally {
      setDeletingLutId(null);
    }
  };

  const refreshCheckerTypes = useCallback(async () => {
    try {
      const r = await getColorcheckerTypes();
      setCheckerTypes(r.data.types || []);
    } catch { /* ignore */ }
  }, []);

  const openNewTarget = () => {
    setEditingTarget(null);
    setEditingBuiltin(false);
    setShowTargetEditor(true);
  };

  const openEditTarget = async (checkerId: string) => {
    try {
      const r = await getColorchecker(checkerId);
      if (r.data.checker) {
        setEditingTarget(r.data.checker);
        setEditingBuiltin(!!checkerTypes.find(ct => ct.id === checkerId)?.builtin);
        setShowTargetEditor(true);
      }
    } catch { /* ignore */ }
  };

  const handleTargetSaved = (checker: CheckerDef) => {
    setCheckerDefs(prev => ({ ...prev, [checker.id]: checker }));
    refreshCheckerTypes();
  };

  const handleTargetDeleted = (checkerId: string) => {
    setCheckerDefs(prev => {
      const next = { ...prev };
      delete next[checkerId];
      return next;
    });
    setSelectedTypes(prev => prev.filter(id => id !== checkerId));
    refreshCheckerTypes();
  };

  const handleDeleteTargetFromList = async (checkerId: string) => {
    if (!window.confirm(t('te_confirm_delete'))) return;
    try {
      await deleteChecker(checkerId);
      handleTargetDeleted(checkerId);
    } catch (e) {
      setMsg(t('te_delete_error', { detail: errDetail(e) }));
    }
  };

  // Grid dot colors per target: reference colors before sampling, ΔE-based after
  const patchColorsFor = (tgt: TargetState): Record<number, string> => {
    const def = checkerDefs[tgt.checkerId];
    const colors: Record<number, string> = {};
    if (sampleData) {
      const tr = sampleData.targets.find(x => x.checker_id === tgt.checkerId);
      if (tr) {
        const deMax = Math.max(...tr.report.map(r => r.delta_e00), 1);
        tr.report.forEach((r: any, i: number) => {
          const tt = Math.min(r.delta_e00 / deMax, 1);
          colors[i] = `rgb(${Math.round(255 * tt)}, ${Math.round(255 * (1 - tt))}, 0)`;
        });
        return colors;
      }
    }
    if (def) {
      const sorted = [...def.patches].sort((a, b) => a.row - b.row || a.col - b.col);
      sorted.forEach((p, i) => {
        colors[i] = labToHex(p.lab[0], p.lab[1], p.lab[2]);
      });
    }
    return colors;
  };

  const targetName = (id: string) => checkerDefs[id]?.name || id;

  const imageIndexOfPath = (path: string) => images.findIndex(i => i.path === path);

  // A step tab is clickable only if it is part of the real flow and has the
  // data it renders. The 'sampling' step is a phantom (renders nothing) and the
  // report/LUT steps read sampleData / lutData which only exist later in the flow.
  const canGoToStep = (s: Step): boolean => {
    switch (s) {
      case 'upload': return true;
      case 'grid': return images.length > 0;
      case 'sampling': return false;
      case 'report': return !!sampleData;
      case 'lut': return !!lutData;
      case 'saved': return true;
    }
  };

  const renderStep = () => {
    switch (step) {
      case 'upload':
        return (
          <div className="p-md">
            <h3 className="section-heading">{t('heading_upload_targets')}</h3>
            <p className="text-sm mb-md">{t('desc_upload_targets')}</p>

            <p className="mb-md" style={{ marginTop: '-6px' }}>
              <button
                className="btn btn-secondary"
                style={{ padding: '8px 14px' }}
                onClick={() => setStep('saved')}
              >
                {t('link_manage_saved_luts', { count: luts.length })}
              </button>
            </p>

            <div className="mb-md">
              <label className="form-label">{t('label_targets')}</label>
              <div className="target-checkbox-list">
                {checkerTypes.map(ct => (
                  <div key={ct.id} className="checkbox-row" style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                    <label className="checkbox-row" style={{ display: 'flex', alignItems: 'center', gap: '6px', flex: 1, margin: 0 }}>
                      <input
                        type="checkbox"
                        checked={selectedTypes.includes(ct.id)}
                        onChange={() => toggleType(ct.id)}
                      />
                      <span>{ct.name}</span>
                    </label>
                    <div style={{ display: 'flex', gap: '4px' }}>
                      <button
                        className="btn btn-secondary btn-sm"
                        style={{ padding: '2px 8px' }}
                        title={t('te_btn_edit')}
                        onClick={() => openEditTarget(ct.id)}
                      >
                        {t('te_btn_edit')}
                      </button>
                      {!ct.builtin && (
                        <button
                          className="btn btn-danger btn-sm"
                          style={{ padding: '2px 8px' }}
                          title={t('te_btn_delete')}
                          onClick={() => handleDeleteTargetFromList(ct.id)}
                        >
                          {t('te_btn_delete')}
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
              <button
                className="btn btn-secondary"
                style={{ marginTop: '10px', padding: '8px 14px' }}
                onClick={openNewTarget}
              >
                {t('te_btn_new')}
              </button>
            </div>

            {selectedTypes.map(id => {
              const ti = targets.findIndex(tgt => tgt.checkerId === id);
              return (
                <div key={id} className="mb-xs text-sm">
                  <label className="form-label" style={{ display: 'inline' }}>
                    {targetName(id)} — {t('label_patch_size_mm')}{' '}
                    <input
                      type="number"
                      value={targets[ti]?.patchSizeMm ?? ''}
                      onChange={(e) => setTargetPatchSize(ti, e.target.value)}
                      min="1"
                      max="400"
                      className="th-input-sm"
                    />
                  </label>
                </div>
              );
            })}
            <p className="text-xs text-muted mb-md">{t('label_patch_size_hint')}</p>

            <label className="upload-button">
              {t('btn_add_images')}
              <input type="file" accept="image/*" multiple onChange={handleUpload} style={{ display: 'none' }} />
            </label>

            {images.length > 0 && (
              <div className="mt-md">
                <label className="form-label">{t('label_images')}</label>
                <div className="image-thumb-row">
                  {images.map((img, i) => (
                    <div key={img.path} className="image-thumb" style={{ position: 'relative' }}>
                      <img src={img.preview} alt={`img ${i + 1}`} style={{ width: '80px', height: '80px', objectFit: 'cover', borderRadius: '4px' }} />
                      <button
                        onClick={() => removeImage(i)}
                        className="image-thumb-remove"
                        title={t('btn_remove_image')}
                      >
                        ×
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="btn-row mt-md">
              <button
                onClick={() => setStep('grid')}
                disabled={images.length === 0 || selectedTypes.length === 0}
                className="btn btn-primary"
                style={{ padding: '10px 20px' }}
              >
                {t('btn_continue')}
              </button>
            </div>

            {msg && <div className="text-error mt-sm">{msg}</div>}
          </div>
        );

      case 'grid': {
        if (!displayedImage) return null;
        const onThisImage = targets.map((tgt, i) => ({ tgt, i })).filter(({ tgt }) => (tgt.imageIndex ?? 0) === currentImage);
        return (
          <div className="p-md">
            <h3 className="section-heading-sm mb-xs">{t('heading_align_grid')}</h3>
            <p className="text-xs mb-sm">{t('desc_align_grid')}</p>

            {images.length > 1 && (
              <div className="btn-row mb-sm">
                {images.map((img, i) => (
                  <button
                    key={img.path}
                    className={`btn btn-sm ${i === currentImage ? 'btn-primary' : 'btn-secondary'}`}
                    onClick={() => setCurrentImage(i)}
                  >
                    {t('label_image')} {i + 1}
                  </button>
                ))}
              </div>
            )}

            <div className="target-status-list mb-sm">
              {targets.map((tgt, i) => {
                const idx = tgt.imageIndex ?? 0;
                return (
                  <div key={tgt.checkerId} className="target-status-row" style={{ alignItems: 'center' }}>
                    <strong className="text-sm">{targetName(tgt.checkerId)}</strong>
                    <span className="text-xs text-muted">{t('label_image')} {idx + 1}</span>
                    {tgt.status === 'aligning' && (
                      <span className="text-info text-xs">{t('msg_auto_aligning')}</span>
                    )}
                    {tgt.status === 'aligned' && tgt.diagnostics && (
                      <span className="text-success text-xs">
                        {t('msg_auto_aligned', {
                          detected: tgt.diagnostics.detected,
                          expected: tgt.diagnostics.expected,
                          interpolated: tgt.diagnostics.interpolated.length,
                          de: tgt.diagnostics.orientation_delta_e.toFixed(1),
                        })}
                      </span>
                    )}
                    {tgt.status === 'failed' && (
                      <span className="text-error text-xs">{t('msg_auto_align_failed')}</span>
                    )}
                    <label className="form-label" style={{ marginLeft: 'auto', display: 'inline' }}>
                      {t('label_patch_size_mm')}{' '}
                      <input
                        type="number"
                        value={tgt.patchSizeMm ?? ''}
                        onChange={(e) => setTargetPatchSize(i, e.target.value)}
                        min="1"
                        max="400"
                        className="th-input-sm"
                      />
                    </label>
                  </div>
                );
              })}
            </div>

            <div style={{ position: 'relative', display: 'inline-block', maxWidth: '100%' }}>
              <img
                ref={imgRef}
                src={displayedImage.preview}
                alt={t('img_alt_colorchecker')}
                onLoad={() => {
                  requestAnimationFrame(() => {
                    if (imgRef.current) {
                      setImageNatural({ w: imgRef.current.naturalWidth, h: imgRef.current.naturalHeight });
                      const rect = imgRef.current.getBoundingClientRect();
                      if (rect.width > 0 && rect.height > 0) {
                        setImageDisplay({ w: rect.width, h: rect.height });
                      }
                    }
                  });
                }}
                style={{ maxWidth: '100%', maxHeight: '60vh', display: 'block', userSelect: 'none' }}
              />
              {imageNatural.w > 0 && onThisImage.map(({ tgt, i }) => (
                <DraggableGrid
                  key={tgt.checkerId}
                  rows={checkerDefs[tgt.checkerId]?.rows || 4}
                  cols={checkerDefs[tgt.checkerId]?.cols || 6}
                  imageWidth={imageNatural.w}
                  imageHeight={imageNatural.h}
                  displayWidth={imageDisplay.w || imageNatural.w}
                  displayHeight={imageDisplay.h || imageNatural.h}
                  points={tgt.gridPoints}
                  onChange={(pts) => handleTargetGridChange(i, pts)}
                  patchColors={patchColorsFor(tgt)}
                />
              ))}
            </div>

            <div className="btn-row mt-md">
              <button
                onClick={handleSample}
                disabled={!allTargetsHavePoints}
                className="btn btn-primary"
                style={{ padding: '10px 20px' }}
              >
                {t('btn_sample_patches')}
              </button>
              <button
                onClick={() => runAutoAlign(true)}
                disabled={targets.some(tgt => tgt.status === 'aligning')}
                className="btn btn-secondary"
                style={{ padding: '10px 20px' }}
              >
                {t('btn_retry_auto_align')}
              </button>
              <button
                onClick={() => setStep('upload')}
                className="btn btn-secondary"
                style={{ padding: '10px 20px' }}
              >
                {t('common:back', { defaultValue: 'Back' })}
              </button>
            </div>

            {msg && <div className="text-error mt-sm">{msg}</div>}
          </div>
        );
      }

      case 'report':
        if (!sampleData) return null;
        return (
          <div className="p-md">
            <h3 className="section-heading-sm mb-xs">{t('heading_pre_calibration_report')}</h3>

            {sampleData.summary && (
              <div className="info-card summary-stats-row mb-md">
                <span className="text-warning">{t('label_mean_de00')} <strong>{sampleData.summary.mean_delta_e00}</strong></span>
                <span className="text-warning">{t('label_mean_delta_l')}: <strong>{sampleData.summary.mean_delta_l_star}</strong></span>
                <span className="text-warning">{t('label_max_de00')} <strong>{sampleData.summary.max_delta_e00}</strong></span>
                <span className="text-warning">{t('label_max_delta_l')}: <strong>{sampleData.summary.max_delta_l_star}</strong></span>
              </div>
            )}

            {sampleData.mm_reference_available && sampleData.pixels_per_mm > 0 ? (
              <div className="info-card summary-stats-row mb-md">
                <span className="text-success">{t('label_pixels_per_mm')} <strong>{sampleData.pixels_per_mm.toFixed(4)}</strong></span>
                <span className="text-success">{t('label_std')} <strong>{sampleData.pixels_per_mm_std.toFixed(4)}</strong></span>
              </div>
            ) : (
              <div className="info-card mb-md">
                <span className="text-error text-sm">{t('label_mm_reference_missing')}</span>
              </div>
            )}

            {sampleData.targets.map((tr) => (
              <div key={tr.checker_id} className="mb-md" style={{ marginBottom: '20px' }}>
                <h4 className="section-heading-sm">
                  {targetName(tr.checker_id)}
                  <span className="text-xs text-muted">
                    {' — '}{t('label_image')} {imageIndexOfPath(tr.image_path) + 1}
                    {tr.pixels_per_mm > 0 && ` · ${t('label_pixels_per_mm')} ${tr.pixels_per_mm.toFixed(4)}`}
                    {` · ${t('label_radius')} ${tr.radius_px} ${t('label_radius_px')}`}
                  </span>
                </h4>

                <div className="summary-stats-row mb-sm">
                  {tr.summary && (
                    <>
                      <span className="text-warning">{t('label_mean_de00')} <strong>{tr.summary.mean_delta_e00}</strong></span>
                      <span className="text-warning">{t('label_mean_delta_l')}: <strong>{tr.summary.mean_delta_l_star}</strong></span>
                      <span className="text-warning">{t('label_max_de00')} <strong>{tr.summary.max_delta_e00}</strong></span>
                      <span className="text-warning">{t('label_max_delta_l')}: <strong>{tr.summary.max_delta_l_star}</strong></span>
                    </>
                  )}
                  {tr.pixels_per_mm > 0 && (
                    <>
                      <span className="text-warning">{t('label_mean_rotation')} <strong>{tr.mean_rotation_angle.toFixed(2)}°</strong></span>
                      <span className="text-warning">{t('label_rotation_std')} <strong>{tr.rotation_std.toFixed(2)}°</strong></span>
                      {tr.outlier_patches.length > 0 && (
                        <span className="text-error">
                          {t('label_outliers_excluded')}{' '}
                          <strong>{tr.outlier_patches.map(o => `R${o.row}C${o.col}`).join(', ')}</strong>
                        </span>
                      )}
                    </>
                  )}
                </div>

                <table className="results-table" style={{ fontSize: '12px', marginBottom: '10px' }}>
                  <thead>
                    <tr>
                      <th>{t('col_number')}</th>
                      <th>{t('col_patch')}</th>
                      <th>{t('col_measured_lab')}</th>
                      <th>{t('col_reference_lab')}</th>
                      <th>{t('col_de00')}</th>
                      <th>{t('col_delta_l')}</th>
                      {tr.pixels_per_mm > 0 && <th>{t('col_px_mm')}</th>}
                    </tr>
                  </thead>
                  <tbody>
                    {tr.report.map((r: any) => {
                      const isOutlier = tr.outlier_patches.some(o => o.row === r.row && o.col === r.col);
                      return (
                        <tr key={r.patch_id}>
                          <td>{r.patch_id}</td>
                          <td>{r.name}</td>
                          <td className="text-monospace">
                            {r.measured_lab.map((v: number) => v.toFixed(1)).join(', ')}
                          </td>
                          <td className="text-monospace">
                            {r.reference_lab.map((v: number) => v.toFixed(1)).join(', ')}
                          </td>
                          <td style={{ color: r.delta_e00 < 2 ? 'var(--color-icon-green)' : r.delta_e00 < 5 ? 'var(--color-icon-orange)' : 'var(--color-icon-pink)' }}>
                            {r.delta_e00}
                          </td>
                          <td>{r.delta_l_star}</td>
                          {tr.pixels_per_mm > 0 && (
                            <td>{isOutlier ? t('status_excluded') : (tr.per_patch_ppm[r.patch_id - 1] ? tr.per_patch_ppm[r.patch_id - 1].toFixed(4) : '-')}</td>
                          )}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ))}

            <div className="btn-row">
              <button
                onClick={handleBuildLut}
                className="btn btn-action"
                style={{ padding: '10px 20px' }}
              >
                {t('btn_build_lut')}
              </button>
              <button
                onClick={() => setStep('grid')}
                className="btn btn-secondary"
                style={{ padding: '10px 20px' }}
              >
                {t('btn_back_to_grid')}
              </button>
            </div>

            {msg && <div className="text-warning mt-sm">{msg}</div>}
          </div>
        );

      case 'lut':
        return (
          <div className="p-md">
            <h3 className="section-heading-sm mb-xs">{t('heading_post_calibration_report')}</h3>

            <div className="info-card summary-stats-row mb-md">
              {sampleData?.summary && (
                <>
                  <span className="text-error">{t('label_pre_lut_mean_de00')} <s>{sampleData.summary.mean_delta_e00}</s></span>
                  <span className="text-error">{t('label_pre_lut_mean_delta_l')}: <s>{sampleData.summary.mean_delta_l_star}</s></span>
                  <span className="text-error">{t('label_pre_lut_max_de00')} <s>{sampleData.summary.max_delta_e00}</s></span>
                  <span className="text-error">{t('label_pre_lut_max_delta_l')}: <s>{sampleData.summary.max_delta_l_star}</s></span>
                </>
              )}
              {postSummary && (
                <>
                  <span className="text-success">{t('label_post_lut_mean_de00')} <strong>{postSummary.mean_delta_e00}</strong></span>
                  <span className="text-success">{t('label_post_lut_mean_delta_l')}: <strong>{postSummary.mean_delta_l_star}</strong></span>
                  <span className="text-success">{t('label_post_lut_max_de00')} <strong>{postSummary.max_delta_e00}</strong></span>
                  <span className="text-success">{t('label_post_lut_max_delta_l')}: <strong>{postSummary.max_delta_l_star}</strong></span>
                </>
              )}
            </div>

            <table className="results-table" style={{ fontSize: '12px', marginBottom: '15px' }}>
              <thead>
                <tr>
                  <th>{t('col_number')}</th>
                  <th>{t('col_patch')}</th>
                  <th>{t('col_corrected_lab')}</th>
                  <th>{t('col_reference_lab')}</th>
                  <th>{t('col_de00')}</th>
                  <th>{t('col_delta_l')}</th>
                </tr>
              </thead>
              <tbody>
                {postReport.map(r => (
                  <tr key={r.patch_id}>
                    <td>{r.patch_id}</td>
                    <td>{r.name}</td>
                    <td className="text-monospace">
                      {r.measured_lab.map(v => v.toFixed(1)).join(', ')}
                    </td>
                    <td className="text-monospace">
                      {r.reference_lab.map(v => v.toFixed(1)).join(', ')}
                    </td>
                    <td style={{ color: r.delta_e00 < 2 ? 'var(--color-icon-green)' : r.delta_e00 < 5 ? 'var(--color-icon-orange)' : 'var(--color-icon-pink)' }}>
                      {r.delta_e00}
                    </td>
                    <td>{r.delta_l_star}</td>
                  </tr>
                ))}
              </tbody>
            </table>

            <div className="mb-md">
              <label className="form-label">
                {t('label_save_lut_suffix')}
              </label>
              <div className="btn-row">
                <input
                  type="text"
                  value={savingName}
                  onChange={(e) => setSavingName(e.target.value)}
                  placeholder={t('placeholder_lut_name')}
                  className="th-input flex-1"
                />
                <button
                  onClick={handleSaveLut}
                  className="btn btn-primary"
                  style={{ padding: '10px 20px' }}
                >
                  {t('btn_save_lut')}
                </button>
              </div>
            </div>

            <button
              onClick={() => setStep('report')}
              className="btn btn-secondary"
              style={{ padding: '10px 20px' }}
            >
              {t('common:back', { defaultValue: 'Back' })}
            </button>

            {msg && <div className="text-success mt-sm">{msg}</div>}
          </div>
        );

      case 'saved':
        return (
          <div className="p-md">
            <h3 style={{ margin: '0 0 10px 0', color: 'var(--color-accent-primary)' }}>{t('heading_lut_saved')}</h3>
            <p className="text-sm mb-md">
              {t('desc_lut_saved')}
            </p>

            <h4 className="section-heading-sm mt-md">{t('heading_saved_luts')}</h4>
            {luts.length === 0 ? (
              <p className="text-sm">{t('msg_no_saved_luts')}</p>
            ) : (
              <table className="results-table" style={{ fontSize: '12px', marginBottom: '15px' }}>
                <thead>
                  <tr>
                    <th>{t('col_name')}</th><th>{t('col_type')}</th><th>{t('col_created')}</th><th>{t('col_patches')}</th><th>{t('col_mean_de00')}</th><th>{t('col_px_mm')}</th><th></th>
                  </tr>
                </thead>
                <tbody>
                  {luts.map(l => (
                    <tr key={l.id}>
                      <td>{l.name}</td>
                      <td>{l.colorchecker_type}</td>
                      <td>{l.created_at ? l.created_at.slice(0, 16) : '-'}</td>
                      <td>{l.patch_count}</td>
                      <td>{l.mean_delta_e00}</td>
                      <td>{l.pixels_per_mm ? l.pixels_per_mm.toFixed(4) : '-'}</td>
                      <td>
                        <div style={{ display: 'flex', gap: '6px', justifyContent: 'flex-end' }}>
                          <button
                            onClick={() => handleLoadLut(l.id)}
                            className="btn btn-action btn-sm"
                          >
                            {t('btn_load_lut')}
                          </button>
                          {isAdmin && (
                            <button
                              onClick={() => handleDeleteLut(l.id)}
                              disabled={deletingLutId === l.id}
                              className="btn btn-danger btn-sm"
                            >
                              {t('btn_delete_lut')}
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}

            <div className="btn-row">
              <button
                onClick={onClose}
                className="btn btn-primary"
                style={{ padding: '10px 20px' }}
              >
                {t('btn_done_return_workspace')}
              </button>
              <button
                onClick={() => {
                  setStep('upload');
                  setImages([]);
                  setTargets([]);
                  setSelectedTypes(checkerTypes.length ? [checkerTypes[0].id] : []);
                  setCurrentImage(0);
                  setSampleData(null);
                  setPostReport([]);
                  setLutData(null);
                  setSavingName('');
                  setMsg('');
                }}
                className="btn btn-warning"
                style={{ padding: '10px 20px' }}
              >
                {t('btn_new_calibration')}
              </button>
            </div>

            {msg && <div className="text-success mt-sm">{msg}</div>}
          </div>
        );

      default:
        return null;
    }
  };

  return (
    <>
    <div className="modal-backdrop" style={{ zIndex: 2000 }}>
      <div className="modal-card-lg">
        <div className="modal-header">
          <h2 className="modal-title">
            {t('modal_title_colorchecker')}
          </h2>
          <button
            onClick={onClose}
            className="modal-close-btn"
          >
            ×
          </button>
        </div>

        <div className="step-tab-bar">
          {(['upload', 'grid', 'sampling', 'report', 'lut', 'saved'] as Step[]).map((s, i) => {
            const labels = [t('step_upload'), t('step_align_grid'), t('step_sample'), t('step_report'), t('step_build_lut'), t('step_done')];
            const currentIdx = ['upload', 'grid', 'sampling', 'report', 'lut', 'saved'].indexOf(step);
            const active = i <= currentIdx;
            const reachable = canGoToStep(s);
            return (
              <div
                key={s}
                className={`step-tab${active ? ' active' : ''}${reachable && s !== step ? ' clickable' : ''}`}
                onClick={() => { if (reachable && s !== step) setStep(s); }}
                title={reachable ? undefined : t('step_locked_hint')}
              >
                {i + 1}. {labels[i]}
              </div>
            );
          })}
        </div>

        {renderStep()}
      </div>
    </div>
      {showTargetEditor && (
        <TargetEditor
          initial={editingTarget}
          initialBuiltin={editingBuiltin}
          onClose={() => setShowTargetEditor(false)}
          onSaved={handleTargetSaved}
          onDelete={handleTargetDeleted}
        />
      )}
    </>
  );
}
