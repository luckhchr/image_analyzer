import React, { useState } from 'react';
import type { ReportTag } from '../../types/report';
import { tryExtractTagsFromFilename } from '../../utils/reportGrouping';

interface GroupingConfigProps {
  imageFiles: ImageFile[];
  onTagsChange: (tags: Map<string, ReportTag[]>) => void;
}

interface ImageFile {
  id: string;
  filename: string;
}

export function GroupingConfig({ imageFiles, onTagsChange }: GroupingConfigProps) {
  const [tagKey, setTagKey] = useState('');
  const [tagValue, setTagValue] = useState('');
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [tagsMap, setTagsMap] = useState<Map<string, ReportTag[]>>(new Map());

  React.useEffect(() => {
    imageFiles.forEach(file => {
      if (!tagsMap.has(file.id)) {
        const autoTags = tryExtractTagsFromFilename(file.filename);
        if (autoTags.length > 0) {
          setTagsMap(prev => new Map(prev).set(file.id, autoTags));
        }
      }
    });
  }, [imageFiles]);

  function toggleSelection(id: string) {
    setSelectedIds(prev => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id); else next.add(id);
      return next;
    });
  }

  function selectAll() {
    setSelectedIds(new Set(imageFiles.map(f => f.id)));
  }

  function clearSelection() {
    setSelectedIds(new Set());
  }

  function applyTag() {
    if (!tagKey.trim() || !tagValue.trim() || selectedIds.size === 0) return;

    setTagsMap(prev => {
      const next = new Map(prev);
      for (const id of selectedIds) {
        const existing = next.get(id) ?? [];
        next.set(id, [...existing, { key: tagKey.trim(), value: tagValue.trim() }]);
      }
      return next;
    });

    onTagsChange(tagsMap);
    setTagKey('');
    setTagValue('');
  }

  function removeTag(imageId: string, tagIndex: number) {
    setTagsMap(prev => {
      const next = new Map(prev);
      const tags = next.get(imageId);
      if (tags) {
        next.set(imageId, tags.filter((_, i) => i !== tagIndex));
      }
      return next;
    });
    onTagsChange(tagsMap);
  }

  function getAvailableKeys() {
    const keys = new Set<string>();
    for (const tags of tagsMap.values()) {
      for (const t of tags) keys.add(t.key);
    }
    return Array.from(keys).sort();
  }

  return (
    <div className="grouping-config">
      <style>{groupingConfigStyles}</style>

      <h4>Image Grouping</h4>
      <p className="gc-hint">
        Assign tags to images for report grouping. Tags extracted from filenames are shown automatically.
        Select images and apply custom tags below.
      </p>

      {getAvailableKeys().length > 0 && (
        <div className="gc-keys">
          <strong>Active tag keys:</strong>
          {getAvailableKeys().map(k => (
            <span key={k} className="gc-key-badge">{k}</span>
          ))}
        </div>
      )}

      <div className="gc-image-list">
        {imageFiles.map(file => {
          const tags = tagsMap.get(file.id) ?? [];
          return (
            <div key={file.id} className={`gc-image-row ${selectedIds.has(file.id) ? 'selected' : ''}`}>
              <label className="gc-checkbox">
                <input
                  type="checkbox"
                  checked={selectedIds.has(file.id)}
                  onChange={() => toggleSelection(file.id)}
                />
              </label>
              <span className="gc-filename">{file.filename}</span>
              <div className="gc-tags">
                {tags.map((tag, i) => (
                  <span key={i} className="gc-tag">
                    {tag.key}: {tag.value}
                    <button className="gc-remove" onClick={() => removeTag(file.id, i)}>&times;</button>
                  </span>
                ))}
              </div>
            </div>
          );
        })}
      </div>

      <div className="gc-selection-actions">
        <button className="gc-btn" onClick={selectAll}>Select All</button>
        <button className="gc-btn" onClick={clearSelection}>Clear Selection</button>
        <span>{selectedIds.size} selected</span>
      </div>

      <div className="gc-apply-tag">
        <input
          type="text"
          placeholder="Tag key (e.g. side)"
          value={tagKey}
          onChange={e => setTagKey(e.target.value)}
        />
        <input
          type="text"
          placeholder="Tag value (e.g. top)"
          value={tagValue}
          onChange={e => setTagValue(e.target.value)}
        />
        <button
          className="gc-btn gc-btn-primary"
          onClick={applyTag}
          disabled={!tagKey.trim() || !tagValue.trim() || selectedIds.size === 0}
        >
          Apply Tag
        </button>
      </div>
    </div>
  );
}

const groupingConfigStyles = `
.gc-hint { font-size: 12px; color: var(--color-text-label); margin-bottom: 12px; }

.gc-keys { display: flex; align-items: center; gap: 8px; margin-bottom: 12px; font-size: 13px; color: var(--color-text-secondary); }
.gc-key-badge {
  background: var(--color-bg-hover); color: var(--color-accent-secondary);
  border: 1px solid var(--color-border-divider);
  padding: 2px 8px; border-radius: 10px;
  font-size: 11px; font-weight: 600;
}

.gc-image-list { max-height: 300px; overflow-y: auto; border: 1px solid var(--color-border-divider); border-radius: 6px; margin-bottom: 12px; }

.gc-checkbox { display: flex; align-items: center; }

.gc-image-row {
  display: flex; align-items: center; gap: 8px; padding: 6px 10px;
  border-bottom: 1px solid var(--color-border-panel); font-size: 13px;
  color: var(--color-text-primary);
}
.gc-image-row.selected { background: var(--color-bg-hover); }
.gc-image-row:last-child { border-bottom: none; }

.gc-filename { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

.gc-tags { display: flex; gap: 4px; flex-wrap: wrap; }
.gc-tag {
  background: var(--color-bg-button-default); padding: 2px 6px; border-radius: 4px; font-size: 11px;
  display: flex; align-items: center; gap: 4px;
  color: var(--color-text-secondary);
}

.gc-remove {
  background: none; border: none; cursor: pointer; color: var(--color-text-disabled);
  font-size: 14px; line-height: 1; padding: 0;
}
.gc-remove:hover { color: var(--color-accent-tertiary); }

.gc-selection-actions { display: flex; align-items: center; gap: 8px; margin-bottom: 12px; font-size: 13px; color: var(--color-text-secondary); }

.gc-apply-tag { display: flex; gap: 6px; }
.gc-apply-tag input {
  padding: 5px 8px; border: 1px solid var(--color-border-panel); border-radius: 4px;
  font-size: 13px; background-color: var(--color-bg-input); color: var(--color-text-primary);
}

.gc-btn {
  padding: 5px 12px; background: var(--color-bg-button-default); color: var(--color-text-primary);
  border: 1px solid var(--color-border-divider);
  border-radius: 4px; cursor: pointer; font-size: 12px;
}
.gc-btn:hover { background: var(--color-border-divider); }

.gc-btn-primary {
  background: var(--color-accent-primary); color: #fff; border-color: var(--color-accent-primary);
}
.gc-btn-primary:hover { background: var(--color-accent-primary-hover); }
.gc-btn-primary:disabled { opacity: 0.5; cursor: not-allowed; }
`;
