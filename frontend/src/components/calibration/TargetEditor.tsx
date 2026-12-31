import React, { useState, useRef, useEffect, useCallback } from 'react';
import { useTranslation } from 'react-i18next';
import { DraggableGrid } from './DraggableGrid';
import {
  saveChecker,
  deleteChecker,
  draftAlign,
  draftSample,
  type CheckerDef,
  type SaveCheckerPayload,
  type DraftGridPoint,
} from '../../api/calibrate';
import { uploadImage } from '../../api/acquire';

interface PatchCell {
  name: string;
  lab: [number, number, number];
  blank: boolean;
}
type PatchesMap = Record<string, PatchCell>;
type Mode = 'image' | 'grid' | 'json';

interface TargetEditorProps {
  initial?: CheckerDef | null;
  initialBuiltin?: boolean;
  onClose: () => void;
  onSaved: (checker: CheckerDef) => void;
  onDelete: (id: string) => void;
}

const key = (row: number, col: number) => `${row}-${col}`;

function labToHex(lab: [number, number, number]): string {
  const [L, a, b] = lab;
  const fy = (L + 16) / 116;
  const fx = a / 500 + fy;
  const fz = fy - b / 200;
  const finv = (t: number) => (t ** 3 > 0.008856 ? t ** 3 : (t - 16 / 116) / 7.787);
  const x = finv(fx) * 0.95047;
  const y = finv(fy) * 1.0;
  const z = finv(fz) * 1.08883;
  let r = x * 3.2404542 + y * -1.5371385 + z * -0.4985314;
  let g = x * -0.969266 + y * 1.8760108 + z * 0.041556;
  let bl = x * 0.0556434 + y * -0.2040259 + z * 1.0572252;
  const gam = (c: number) => {
    c = Math.max(0, Math.min(1, c));
    return Math.round(255 * (c > 0.0031308 ? 1.055 * c ** (1 / 2.4) - 0.055 : 12.92 * c));
  };
  return `rgb(${gam(r)}, ${gam(g)}, ${gam(bl)})`;
}

function emptyCell(idx: number): PatchCell {
  return { name: `P${idx + 1}`, lab: [50, 0, 0], blank: false };
}

function buildPatches(rows: number, cols: number, prev: PatchesMap): PatchesMap {
  const next: PatchesMap = {};
  let idx = 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const k = key(r, c);
      next[k] = prev[k] || emptyCell(idx);
      idx++;
    }
  }
  return next;
}

function defToPatches(def: CheckerDef): PatchesMap {
  const map: PatchesMap = buildPatches(def.rows, def.cols, {});
  for (const p of def.patches) {
    map[key(p.row, p.col)] = { name: p.name, lab: p.lab, blank: false };
  }
  return map;
}

function toPayload(meta: {
  id: string; name: string; description: string;
  rows: number; cols: number; patch_size_mm: number; sampling_diameter_mm: number;
}, patches: PatchesMap): SaveCheckerPayload {
  const ps: SaveCheckerPayload['patches'] = [];
  for (let r = 0; r < meta.rows; r++) {
    for (let c = 0; c < meta.cols; c++) {
      const cell = patches[key(r, c)];
      if (!cell || cell.blank) continue;
      ps.push({ row: r, col: c, name: cell.name, lab: cell.lab });
    }
  }
  return { ...meta, patches: ps };
}

function toJSON(meta: {
  id: string; name: string; description: string;
  rows: number; cols: number; patch_size_mm: number; sampling_diameter_mm: number;
}, patches: PatchesMap): string {
  return JSON.stringify(toPayload(meta, patches), null, 2);
}

const errDetail = (e: unknown): string => {
  if (typeof e === 'string') return e;
  if (e && typeof e === 'object') {
    const d = e as Record<string, unknown>;
    return String(d.detail || d.message || 'unknown error');
  }
  return 'unknown error';
};

export function TargetEditor({ initial, initialBuiltin, onClose, onSaved, onDelete }: TargetEditorProps) {
  const { t } = useTranslation('calibration');

  const [id, setId] = useState(initial?.id || '');
  const [name, setName] = useState(initial?.name || '');
  const [description, setDescription] = useState(initial?.description || '');
  const [rows, setRows] = useState(initial?.rows || 4);
  const [cols, setCols] = useState(initial?.cols || 6);
  const [patchSizeMm, setPatchSizeMm] = useState<number>(initial?.patch_size_mm || 51);
  const [samplingDiameterMm, setSamplingDiameterMm] = useState<number>(initial?.sampling_diameter_mm || 10);
  const [patches, setPatches] = useState<PatchesMap>(initial ? defToPatches(initial) : buildPatches(4, 6, {}));
  const [mode, setMode] = useState<Mode>('grid');
  const [selected, setSelected] = useState<string>(key(0, 0));
  const [msg, setMsg] = useState('');
  const [busy, setBusy] = useState(false);
  const [saving, setSaving] = useState(false);
  const [jsonText, setJsonText] = useState('');

  // From-image state
  const [img, setImg] = useState<{ path: string; preview: string; width: number; height: number } | null>(null);
  const [gridPoints, setGridPoints] = useState<DraftGridPoint[]>([]);
  const [alignMsg, setAlignMsg] = useState('');
  const [natural, setNatural] = useState({ w: 0, h: 0 });
  const [display, setDisplay] = useState({ w: 0, h: 0 });
  const imgRef = useRef<HTMLImageElement>(null);

  const meta = { id, name, description, rows, cols, patch_size_mm: patchSizeMm, sampling_diameter_mm: samplingDiameterMm };

  // Rebuild patches when the grid dimensions change.
  const changeDims = (r: number, c: number) => {
    const nr = Math.max(1, Math.min(30, r || 1));
    const nc = Math.max(1, Math.min(30, c || 1));
    setRows(nr);
    setCols(nc);
    setPatches(prev => buildPatches(nr, nc, prev));
    setSelected(key(0, 0));
  };

  const updateCell = (k: string, patch: Partial<PatchCell>) => {
    setPatches(prev => ({ ...prev, [k]: { ...prev[k], ...patch } }));
  };

  const refreshDisplay = useCallback(() => {
    if (imgRef.current) {
      setNatural({ w: imgRef.current.naturalWidth, h: imgRef.current.naturalHeight });
      const rect = imgRef.current.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) setDisplay({ w: rect.width, h: rect.height });
    }
  }, []);

  useEffect(() => {
    if (mode === 'image' && img) {
      requestAnimationFrame(refreshDisplay);
    }
  }, [mode, img, refreshDisplay]);

  const handleImageUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setMsg('');
    try {
      const r = await uploadImage(file);
      if (r.data.success) {
        const preview = await new Promise<string>((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = ev => resolve(ev.target?.result as string);
          reader.onerror = () => reject(new Error('read failed'));
          reader.readAsDataURL(file);
        });
        setImg({ path: r.data.path, preview, width: r.data.width, height: r.data.height });
        setGridPoints([]);
        setAlignMsg('');
      }
    } catch (err) {
      setMsg(t('msg_upload_failed', { detail: errDetail(err) }));
    }
  };

  const handleDetect = async () => {
    if (!img) return;
    setBusy(true);
    setAlignMsg('');
    try {
      const r = await draftAlign({ image_path: img.path, rows, cols });
      if (r.data.success) {
        // Adopt the detected orientation if it differs (e.g. a rotated chart).
        if (r.data.rows !== rows || r.data.cols !== cols) {
          const nr = r.data.rows;
          const nc = r.data.cols;
          setRows(nr);
          setCols(nc);
          setPatches(prev => buildPatches(nr, nc, prev));
        }
        setGridPoints(r.data.grid_points);
        const d = r.data.diagnostics;
        setAlignMsg(t('te_detected', { detected: d.detected, expected: d.expected, interp: d.interpolated.length }));
      }
    } catch (e) {
      setAlignMsg(t('te_detect_error', { detail: errDetail(e) }));
    } finally {
      setBusy(false);
    }
  };

  const handleSample = async () => {
    if (!img || gridPoints.length === 0) return;
    setBusy(true);
    setAlignMsg('');
    try {
      const r = await draftSample({
        image_path: img.path,
        grid_points: gridPoints,
        sampling_diameter_mm: samplingDiameterMm,
        patch_size_mm: patchSizeMm,
      });
      if (r.data.success) {
        const next = { ...patches };
        for (const p of r.data.patches) {
          next[key(p.row, p.col)] = { name: `P${p.row * cols + p.col + 1}`, lab: p.lab, blank: false };
        }
        setPatches(next);
        setAlignMsg(t('te_sampled', { n: r.data.patches.length }));
        setMode('grid');
      }
    } catch (e) {
      setAlignMsg(t('te_sample_error', { detail: errDetail(e) }));
    } finally {
      setBusy(false);
    }
  };

  const handleImportJson = (text: string) => {
    try {
      const parsed = JSON.parse(text);
      const chk = parsed as CheckerDef;
      if (!chk.rows || !chk.cols || !Array.isArray(chk.patches)) {
        throw new Error('missing rows/cols/patches');
      }
      setId(chk.id || '');
      setName(chk.name || '');
      setDescription(chk.description || '');
      setRows(chk.rows);
      setCols(chk.cols);
      if (chk.patch_size_mm != null) setPatchSizeMm(chk.patch_size_mm);
      if (chk.sampling_diameter_mm != null) setSamplingDiameterMm(chk.sampling_diameter_mm);
      setPatches(defToPatches(chk));
      setMsg(t('te_json_loaded'));
    } catch {
      setMsg(t('te_json_invalid'));
    }
  };

  const handleDownloadJson = () => {
    const blob = new Blob([toJSON(meta, patches)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${(id || name || 'target').replace(/[^a-z0-9_-]+/gi, '_')}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleJsonFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    const reader = new FileReader();
    reader.onload = ev => {
      const text = (ev.target?.result as string) || '';
      setJsonText(text);
      handleImportJson(text);
    };
    reader.onerror = () => setMsg(t('te_json_invalid'));
    reader.readAsText(file);
  };

  const handleSave = async () => {
    if (!name.trim()) {
      setMsg(t('te_name_required'));
      return;
    }
    setSaving(true);
    setMsg('');
    try {
      const r = await saveChecker(toPayload(meta, patches));
      if (r.data.success) {
        onSaved(r.data.checker);
        onClose();
      }
    } catch (e) {
      setMsg(t('te_save_error', { detail: errDetail(e) }));
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async () => {
    if (!initial?.id) return;
    if (!window.confirm(t('te_confirm_delete'))) return;
    setBusy(true);
    try {
      await deleteChecker(initial.id);
      onDelete(initial.id);
      onClose();
    } catch (e) {
      setMsg(t('te_delete_error', { detail: errDetail(e) }));
      setBusy(false);
    }
  };

  const selCell = patches[selected];

  return (
    <div className="modal-backdrop" style={{ zIndex: 2100 }}>
      <div className="modal-card-lg" style={{ maxWidth: '900px', maxHeight: '92vh', overflowY: 'auto' }}>
        <div className="modal-header">
          <h2 className="modal-title">{initial ? t('te_edit_title') : t('te_new_title')}</h2>
          <button onClick={onClose} className="modal-close-btn" aria-label="close">×</button>
        </div>

        {/* Metadata */}
        <div className="p-md" style={{ paddingBottom: 0 }}>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px 14px' }}>
            <div>
              <label className="form-label">{t('te_label_name')}</label>
              <input className="th-input" value={name} onChange={e => setName(e.target.value)} />
            </div>
            <div>
              <label className="form-label">{t('te_label_id')}</label>
              <input className="th-input" value={id} onChange={e => setId(e.target.value)} placeholder={t('te_id_placeholder')} />
            </div>
            <div style={{ gridColumn: '1 / -1' }}>
              <label className="form-label">{t('te_label_description')}</label>
              <input className="th-input" value={description} onChange={e => setDescription(e.target.value)} />
            </div>
            <div>
              <label className="form-label">{t('te_label_rows')}</label>
              <input className="th-input" type="number" min={1} max={30} value={rows} onChange={e => changeDims(parseInt(e.target.value, 10), cols)} />
            </div>
            <div>
              <label className="form-label">{t('te_label_cols')}</label>
              <input className="th-input" type="number" min={1} max={30} value={cols} onChange={e => changeDims(rows, parseInt(e.target.value, 10))} />
            </div>
            <div>
              <label className="form-label">{t('te_label_patch_size')}</label>
              <input className="th-input" type="number" min={1} max={400} value={patchSizeMm} onChange={e => setPatchSizeMm(parseFloat(e.target.value) || 0)} />
            </div>
            <div>
              <label className="form-label">{t('te_label_sampling_diameter')}</label>
              <input className="th-input" type="number" min={1} max={200} value={samplingDiameterMm} onChange={e => setSamplingDiameterMm(parseFloat(e.target.value) || 0)} />
            </div>
          </div>
        </div>

        {/* Mode tabs */}
        <div className="step-tab-bar">
          {(['image', 'grid', 'json'] as Mode[]).map(m => (
            <div
              key={m}
              className={`step-tab${mode === m ? ' active' : ' clickable'}`}
              onClick={() => setMode(m)}
            >
              {t(m === 'image' ? 'te_tab_image' : m === 'grid' ? 'te_tab_grid' : 'te_tab_json')}
            </div>
          ))}
        </div>

        <div className="p-md">
          {mode === 'image' && (
            <div>
              <p className="text-sm mb-md">{t('te_image_desc')}</p>
              {!img ? (
                <label className="upload-button">
                  {t('te_btn_upload_image')}
                  <input type="file" accept="image/*" onChange={handleImageUpload} style={{ display: 'none' }} />
                </label>
              ) : (
                <>
                  <div style={{ position: 'relative', display: 'inline-block', maxWidth: '100%' }}>
                    <img
                      ref={imgRef}
                      src={img.preview}
                      alt="reference"
                      onLoad={refreshDisplay}
                      style={{ maxWidth: '100%', maxHeight: '48vh', display: 'block', userSelect: 'none' }}
                    />
                    {natural.w > 0 && (
                      <DraggableGrid
                        rows={rows}
                        cols={cols}
                        imageWidth={natural.w}
                        imageHeight={natural.h}
                        displayWidth={display.w || natural.w}
                        displayHeight={display.h || natural.h}
                        points={gridPoints as any}
                        onChange={pts => setGridPoints(pts as DraftGridPoint[])}
                      />
                    )}
                  </div>
                  <div className="btn-row mt-md">
                    <label className="btn btn-secondary" style={{ padding: '8px 16px', cursor: 'pointer' }}>
                      {t('te_btn_change_image')}
                      <input type="file" accept="image/*" onChange={handleImageUpload} style={{ display: 'none' }} />
                    </label>
                    <button className="btn btn-primary" style={{ padding: '8px 16px' }} disabled={busy} onClick={handleDetect}>
                      {t('te_btn_detect')}
                    </button>
                    <button className="btn btn-primary" style={{ padding: '8px 16px' }} disabled={busy || gridPoints.length === 0} onClick={handleSample}>
                      {t('te_btn_sample')}
                    </button>
                  </div>
                </>
              )}
              {alignMsg && <div className="text-info mt-sm text-sm">{alignMsg}</div>}
            </div>
          )}

          {mode === 'grid' && (
            <div>
              <p className="text-sm mb-md">{t('te_grid_desc')}</p>
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))`,
                  gap: '4px',
                  marginBottom: '12px',
                }}
              >
                {Array.from({ length: rows }).map((_, r) =>
                  Array.from({ length: cols }).map((__, c) => {
                    const k = key(r, c);
                    const cell = patches[k];
                    if (!cell) return null;
                    const isSel = k === selected;
                    return (
                      <div
                        key={k}
                        onClick={() => setSelected(k)}
                        title={`R${r}C${c}`}
                        style={{
                          aspectRatio: '1 / 1',
                          borderRadius: '4px',
                          cursor: 'pointer',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          fontSize: '10px',
                          color: '#111',
                          background: cell.blank ? 'transparent' : labToHex(cell.lab),
                          border: isSel ? '2px solid var(--color-accent-primary)' : cell.blank ? '1px dashed var(--color-border-panel)' : '1px solid rgba(0,0,0,0.25)',
                          opacity: cell.blank ? 0.5 : 1,
                        }}
                      >
                        {cell.blank ? '' : c}
                      </div>
                    );
                  })
                )}
              </div>

              {selCell && (
                <div style={{ display: 'grid', gridTemplateColumns: '2fr 1fr 1fr 1fr auto', gap: '8px', alignItems: 'end' }}>
                  <div>
                    <label className="form-label">{t('te_label_patch_name')}</label>
                    <input className="th-input" value={selCell.name} onChange={e => updateCell(selected, { name: e.target.value })} />
                  </div>
                  <div>
                    <label className="form-label">L</label>
                    <input className="th-input" type="number" step="0.1" value={selCell.lab[0]} onChange={e => updateCell(selected, { lab: [parseFloat(e.target.value) || 0, selCell.lab[1], selCell.lab[2]] })} />
                  </div>
                  <div>
                    <label className="form-label">a</label>
                    <input className="th-input" type="number" step="0.1" value={selCell.lab[1]} onChange={e => updateCell(selected, { lab: [selCell.lab[0], parseFloat(e.target.value) || 0, selCell.lab[2]] })} />
                  </div>
                  <div>
                    <label className="form-label">b</label>
                    <input className="th-input" type="number" step="0.1" value={selCell.lab[2]} onChange={e => updateCell(selected, { lab: [selCell.lab[0], selCell.lab[1], parseFloat(e.target.value) || 0] })} />
                  </div>
                  <label className="checkbox-label" style={{ marginBottom: '8px' }}>
                    <input type="checkbox" checked={selCell.blank} onChange={e => updateCell(selected, { blank: e.target.checked })} />
                    {t('te_label_blank')}
                  </label>
                </div>
              )}
            </div>
          )}

          {mode === 'json' && (
            <div>
              <p className="text-sm mb-md">{t('te_json_desc')}</p>
              <textarea
                className="th-input"
                style={{ width: '100%', height: '300px', fontFamily: 'monospace', fontSize: '12px' }}
                value={jsonText}
                onChange={e => setJsonText(e.target.value)}
                placeholder={t('te_json_placeholder')}
              />
              <div className="btn-row mt-md">
                <button className="btn btn-primary" style={{ padding: '8px 16px' }} onClick={() => handleImportJson(jsonText)}>
                  {t('te_btn_load_json')}
                </button>
                <label className="btn btn-secondary" style={{ padding: '8px 16px', cursor: 'pointer' }}>
                  {t('te_btn_upload_json')}
                  <input type="file" accept=".json,application/json" onChange={handleJsonFile} style={{ display: 'none' }} />
                </label>
                <button className="btn btn-secondary" style={{ padding: '8px 16px' }} onClick={handleDownloadJson}>
                  {t('te_btn_download_json')}
                </button>
              </div>
            </div>
          )}

          {msg && <div className="text-error mt-md text-sm">{msg}</div>}

          <div className="btn-row mt-md" style={{ justifyContent: 'space-between' }}>
            <div>
              {initial && !initialBuiltin && (
                <button className="btn btn-danger" style={{ padding: '10px 20px' }} disabled={busy} onClick={handleDelete}>
                  {t('te_btn_delete')}
                </button>
              )}
            </div>
            <div className="btn-row">
              <button className="btn btn-secondary" style={{ padding: '10px 20px' }} onClick={onClose}>
                {t('te_btn_cancel')}
              </button>
              <button className="btn btn-primary" style={{ padding: '10px 20px' }} disabled={saving} onClick={handleSave}>
                {t('te_btn_save')}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
