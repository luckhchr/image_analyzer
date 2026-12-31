import { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ClipboardList, Download } from 'lucide-react';
import type { ReportTag } from '../../types/report';

interface RunLabelTileProps {
  tags: ReportTag[];
  onTagsChange: (tags: ReportTag[]) => void;
  onCollect: () => void;
  disabled: boolean;
  entryCount: number;
  /** Image base name (filename without extension) — prefills the Name field. */
  defaultName?: string;
}

const TAG_PRESETS: Record<string, string[]> = {
  tray: ['1', '2', '3'],
  side: ['top', 'bottom'],
};

export function RunLabelTile({ tags, onTagsChange, onCollect, disabled, entryCount, defaultName }: RunLabelTileProps) {
  const { t } = useTranslation('detection');

  // Prefill the Name field with the current image's base name.
  const [customValue, setCustomValue] = useState(defaultName ?? '');
  const lastDefaultRef = useRef(defaultName ?? '');

  // Re-prefill when a different image is loaded, but never clobber a name the
  // user has already typed (only overwrite an empty/unchanged field).
  useEffect(() => {
    const next = defaultName ?? '';
    if (lastDefaultRef.current !== next) {
      const prevDefault = lastDefaultRef.current;
      setCustomValue(prev => (prev === '' || prev === prevDefault ? next : prev));
      lastDefaultRef.current = next;
    }
  }, [defaultName]);

  function toggleTag(key: string, value: string) {
    const exists = tags.find(t => t.key === key);
    if (exists) {
      if (exists.value === value) {
        onTagsChange(tags.filter(t => t.key !== key));
      } else {
        onTagsChange(tags.map(t => t.key === key ? { key, value } : t));
      }
    } else {
      onTagsChange([...tags, { key, value }]);
    }
  }

  function addCustomTag() {
    const v = customValue.trim();
    if (!v) return;
    onTagsChange([...tags, { key: 'name', value: v }]);
    setCustomValue('');
  }

  function removeTag(key: string) {
    onTagsChange(tags.filter(t => t.key !== key));
  }

  const isActive = (key: string, value: string) => tags.find(t => t.key === key)?.value === value;

  return (
    <div className="run-label-tile">
      <div className="run-label-header">
        <span className="run-label-title"><ClipboardList className="ui-icon" />{t('heading_eval_collector')}</span>
        {entryCount > 0 && <span className="run-label-count">{t('suffix_collected', { count: entryCount })}</span>}
      </div>

      {/* Tag building blocks */}
      <div className="tag-presets">
        {Object.entries(TAG_PRESETS).map(([key, values]) => (
          <div key={key} className="tag-preset-group">
            <label className="tag-preset-label">{key}</label>
            <div className="tag-preset-buttons">
              {values.map(value => {
                const active = isActive(key, value);
                return (
                  <button
                    key={value}
                    className={`tag-chip${active ? ' tag-chip-active' : ''}`}
                    onClick={() => toggleTag(key, value)}
                    disabled={disabled}
                    title={`${key}: ${value}`}
                  >
                    {value}
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </div>

      {/* Active tags display */}
      {tags.length > 0 && (
        <div className="active-tags">
          {tags.map(tag => (
            <span key={tag.key} className="active-tag">
              {tag.key}: {tag.value}
              <button className="active-tag-remove" onClick={() => removeTag(tag.key)}>&times;</button>
            </span>
          ))}
        </div>
      )}

      {/* Name input */}
      <div className="custom-tag-row">
        <input
          type="text"
          placeholder={t('placeholder_name_tag')}
          value={customValue}
          onChange={e => setCustomValue(e.target.value)}
          className="custom-tag-input"
          disabled={disabled}
          onKeyDown={e => { if (e.key === 'Enter') addCustomTag(); }}
        />
        <button
          className="tag-add-btn"
          onClick={addCustomTag}
          disabled={disabled || !customValue.trim()}
        >
          {t('btn_add_rule')}
        </button>
      </div>

      {/* Collect button */}
      <button
        className="collect-run-btn"
        onClick={onCollect}
        disabled={disabled}
        title={disabled ? t('tooltip_run_eval_first') : t('tooltip_add_to_collector')}
      >
        <Download className="ui-icon" />{t('btn_collect_run')}
      </button>
    </div>
  );
}
