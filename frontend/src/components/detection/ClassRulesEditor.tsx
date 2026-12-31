import React from 'react';
import { useTranslation } from 'react-i18next';
import { X } from 'lucide-react';
import type { ClassificationConfig } from '../../types/analysis';

interface ClassRulesEditorProps {
  selectedClassConfig: string;
  activeClassConfig: ClassificationConfig | null;
  setActiveClassConfig: (config: ClassificationConfig | null) => void;
  onSave: () => void;
  onClose: () => void;
}

export const ClassRulesEditor: React.FC<ClassRulesEditorProps> = ({
  selectedClassConfig,
  activeClassConfig,
  setActiveClassConfig,
  onSave,
  onClose,
}) => {
  const { t } = useTranslation('detection');

  const [newRuleName, setNewRuleName] = React.useState('');
  const [newRuleCondition, setNewRuleCondition] = React.useState('');
  const [newRuleColor, setNewRuleColor] = React.useState('#ff0000');
  const [newRuleOpacity, setNewRuleOpacity] = React.useState(0.5);

  const handleAddRule = () => {
    if (!newRuleName || !newRuleCondition) return;
    if (!activeClassConfig) return;
    const maxPriority = activeClassConfig.rules.reduce((m, r) => Math.max(m, r.priority), 0);
    setActiveClassConfig({
      ...activeClassConfig,
      rules: [...activeClassConfig.rules, {
        id: `rule_${Date.now()}`,
        name: newRuleName,
        conditions: newRuleCondition,
        color: newRuleColor,
        opacity: newRuleOpacity,
        priority: maxPriority + 1,
      }],
    });
    setNewRuleName('');
    setNewRuleCondition('');
  };

  return (
    <div className="modal-backdrop">
      <div className="modal-card-sm">
        <h3 className="section-heading-none">{t('heading_rules_editor', { name: selectedClassConfig })}</h3>

        {activeClassConfig && (
          <>
            <div className="mb-sm">
              <label className="form-label">{t('label_rule_name')}</label>
              <input type="text" value={activeClassConfig.name} onChange={(e) => setActiveClassConfig({ ...activeClassConfig, name: e.target.value })} className="th-input" />
            </div>

            <div className="mb-sm">
              <label className="form-label">{t('label_rule_description')}</label>
              <input type="text" value={activeClassConfig.description} onChange={(e) => setActiveClassConfig({ ...activeClassConfig, description: e.target.value })} className="th-input" />
            </div>

            <div className="mb-sm text-xs">
              {t('text_variables_docs')}<br />
              {t('text_example_condition')}<br />
              <i>{t('text_corrected_note')}</i>
            </div>

            <h4 className="section-heading-sm">{t('heading_rules_list')}</h4>

            <table className="results-table mb-sm">
              <thead>
                <tr><th>{t('col_rule_number')}</th><th>{t('col_rule_name')}</th><th>{t('col_rule_condition')}</th><th>{t('col_rule_color')}</th><th>{t('col_rule_opacity')}</th><th></th></tr>
              </thead>
              <tbody>
                {activeClassConfig.rules.sort((a, b) => a.priority - b.priority).map((rule) => (
                  <tr key={rule.id}>
                    <td>{rule.priority}</td>
                    <td>{rule.name}</td>
                    <td className="text-monospace">{rule.conditions}</td>
                    <td>
                      <input type="color" value={rule.color} onChange={(e) => setActiveClassConfig({ ...activeClassConfig, rules: activeClassConfig.rules.map(r => r.id === rule.id ? { ...r, color: e.target.value } : r) })} className="color-input" />
                    </td>
                    <td>{Math.round(rule.opacity * 100)}%</td>
                    <td>
                      <button onClick={() => setActiveClassConfig({ ...activeClassConfig, rules: activeClassConfig.rules.filter(r => r.id !== rule.id) })} className="delete-btn"><X className="ui-icon ui-icon--bare" /></button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>

            {/* Add Rule Form */}
            <div className="info-card mb-md">
              <h4 className="section-heading-sm">{t('heading_add_rule')}</h4>
              <div className="flex-wrap gap-sm items-flex-end">
                <div>
                  <label className="form-label-sm">{t('col_rule_name')}</label>
                  <br />
                  <input type="text" value={newRuleName} onChange={(e) => setNewRuleName(e.target.value)} placeholder={t('placeholder_rule_name')} className="th-input-fixed th-input-name" />
                </div>
                <div>
                  <label className="form-label-sm">{t('col_rule_condition')}</label>
                  <br />
                  <input type="text" value={newRuleCondition} onChange={(e) => setNewRuleCondition(e.target.value)} placeholder={t('placeholder_rule_condition')} className="th-input-fixed th-input-condition text-monospace" />
                </div>
                <div>
                  <label className="form-label-sm">{t('label_rule_color')}</label>
                  <br />
                  <input type="color" value={newRuleColor} onChange={(e) => setNewRuleColor(e.target.value)} className="color-input-lg" />
                </div>
                <div>
                  <label className="form-label-sm">{t('label_rule_opacity')}</label>
                  <br />
                  <input type="number" min="0" max="1" step="0.05" value={newRuleOpacity} onChange={(e) => setNewRuleOpacity(Number(e.target.value))} className="th-input-fixed th-input-opacity" />
                </div>
                <button onClick={handleAddRule} className="btn btn-primary btn-sm">{t('btn_add_rule')}</button>
              </div>
            </div>
          </>
        )}

        <div className="btn-row">
          <button onClick={onSave} className="btn btn-primary btn-stretch">{t('btn_save_rules')}</button>
          <button onClick={onClose} className="btn btn-secondary btn-stretch">{t('common:close', { defaultValue: 'Close' })}</button>
        </div>
      </div>
    </div>
  );
};
