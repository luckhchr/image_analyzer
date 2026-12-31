import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ArrowLeft, Check } from 'lucide-react';
import { useUserSettingsStore } from '../../stores/userSettingsStore';
import type { DefaultView } from '../../stores/userSettingsStore';
import { setAppLanguage } from '../../i18n';

interface UserProfileProps {
  username: string | null;
  onBack: () => void;
}

export function UserProfile({ username, onBack }: UserProfileProps) {
  const { t } = useTranslation('workspace');
  const { settings, updateSettings, resetToDefaults } = useUserSettingsStore();
  const [saved, setSaved] = useState(false);

  // Local draft state so changes are batched on Save
  const [draft, setDraft] = useState(settings);

  function handleSave() {
    updateSettings(draft);
    // Apply language change immediately and persist it for i18next
    if (draft.language !== settings.language) {
      setAppLanguage(draft.language);
    }
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  }

  function handleReset() {
    if (confirm(t('profile_confirm_reset') || 'Reset all settings to defaults?')) {
      resetToDefaults();
      const newSettings = useUserSettingsStore.getState().settings;
      setDraft(newSettings);
      setAppLanguage(newSettings.language);
    }
  }

  return (
    <div className="user-profile-page">
      <style>{userProfileStyles}</style>

      <div className="up-header">
        <button className="up-back-btn" onClick={onBack}><ArrowLeft className="ui-icon" />{t('profile_back') || 'Back to workspace'}</button>
        <h1>{t('profile_title') || 'User Profile & Settings'}</h1>
        {saved && <span className="up-saved-badge"><Check className="ui-icon" />Saved</span>}
      </div>

      <div className="up-content">
        {/* ── Profile Section ─────────────────────── */}
        <section className="up-section">
          <h2>{t('profile_section_profile') || 'Profile'}</h2>
          <p className="up-hint">{t('profile_hint_identity') || 'These values appear in generated reports.'}</p>

          <div className="up-field">
            <label>{t('profile_username') || 'Username'} (read-only)</label>
            <input type="text" value={username || ''} disabled />
          </div>

          <div className="up-field">
            <label htmlFor="displayName">{t('profile_display_name') || 'Display Name'}</label>
            <input
              id="displayName"
              type="text"
              value={draft.displayName}
              onChange={(e) => setDraft({ ...draft, displayName: e.target.value })}
              placeholder={username || ''}
            />
          </div>

          <div className="up-field">
            <label htmlFor="deviceName">{t('profile_device_name') || 'Device Name'}</label>
            <input
              id="deviceName"
              type="text"
              value={draft.deviceName}
              onChange={(e) => setDraft({ ...draft, deviceName: e.target.value })}
              placeholder="Camera X-51mm"
            />
          </div>

          <div className="up-field">
            <label htmlFor="defaultTestType">{t('profile_default_test_type') || 'Default Test Type'}</label>
            <input
              id="defaultTestType"
              type="text"
              value={draft.defaultTestType}
              onChange={(e) => setDraft({ ...draft, defaultTestType: e.target.value })}
              placeholder="Color Inspection"
            />
          </div>
        </section>

        {/* ── Preferences Section ─────────────── */}
        <section className="up-section">
          <h2>{t('profile_section_preferences') || 'Preferences'}</h2>

          <div className="up-field up-select-field">
            <label htmlFor="language">{t('profile_language') || 'Language'}</label>
            <select
              id="language"
              value={draft.language}
              onChange={(e) => setDraft({ ...draft, language: e.target.value as 'en' | 'de' })}
            >
              <option value="en">English</option>
              <option value="de">Deutsch</option>
            </select>
          </div>

          <div className="up-field up-select-field">
            <label htmlFor="theme">{t('profile_theme') || 'Theme'}</label>
            <select
              id="theme"
              value={draft.theme}
              onChange={(e) => setDraft({ ...draft, theme: e.target.value as 'dark' | 'light' })}
            >
              <option value="dark">Dark</option>
              <option value="light">Light</option>
            </select>
          </div>

          <div className="up-field up-select-field">
            <label htmlFor="defaultView">{t('profile_default_view') || 'Default View'}</label>
            <select
              id="defaultView"
              value={draft.defaultView}
              onChange={(e) => setDraft({ ...draft, defaultView: e.target.value as DefaultView })}
            >
              <option value="full">{t('profile_view_full') || 'Full'}</option>
              <option value="easy">{t('profile_view_easy') || 'Easy Mode'}</option>
            </select>
          </div>
        </section>

        {/* ── Actions ─────────────── */}
        <div className="up-actions">
          <button className="up-btn-primary" onClick={handleSave}>
            {t('profile_save') || 'Save Settings'}
          </button>
          <button className="up-btn-danger" onClick={handleReset}>
            {t('profile_reset_defaults') || 'Reset to Defaults'}
          </button>
        </div>
      </div>
    </div>
  );
}

// ── Inline Styles ───────────────────────

const userProfileStyles = `
.user-profile-page {
  min-height: 100vh;
  background: var(--color-bg-page, #18191a);
  color: var(--color-text-primary, #ffffff);
  padding: 24px 32px;
}

.up-header {
  display: flex;
  align-items: center;
  gap: 16px;
  margin-bottom: 32px;
}

.up-back-btn {
  background: none;
  border: 1px solid var(--color-border-divider, #455a64);
  color: var(--color-text-primary, #ffffff);
  padding: 6px 14px;
  border-radius: 6px;
  cursor: pointer;
  font-size: 13px;
}
.up-back-btn:hover { background: var(--color-bg-hover, rgba(79,195,247,0.08)); }

.up-header h1 {
  font-size: 22px;
  color: var(--color-text-heading, #e0e0e0);
}

.up-saved-badge {
  background: rgba(76, 175, 80, 0.15);
  color: #4caf50;
  padding: 4px 12px;
  border-radius: 12px;
  font-size: 13px;
  font-weight: 500;
}

.up-content {
  max-width: 680px;
}

.up-section {
  margin-bottom: 32px;
  padding-bottom: 24px;
  border-bottom: 1px solid var(--color-border-divider, #455a64);
}
.up-section:last-of-type { border-bottom: none; }

.up-section h2 {
  font-size: 16px;
  color: var(--color-text-heading, #e0e0e0);
  margin-bottom: 4px;
}

.up-hint {
  font-size: 12px;
  color: var(--color-text-secondary, #b0bec5);
  margin-bottom: 16px;
}

.up-field {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin-bottom: 14px;
}

.up-field label {
  font-size: 13px;
  color: var(--color-text-label, #b0bec5);
  font-weight: 500;
}

.up-field input[type="text"] {
  padding: 8px 10px;
  border: 1px solid var(--color-border-panel, #37474f);
  border-radius: 6px;
  font-size: 14px;
  background: var(--color-bg-input, #1c2833);
  color: var(--color-text-primary, #ffffff);
  outline: none;
}
.up-field input[type="text"]:focus {
  border-color: var(--color-accent-secondary, #4fc3f7);
  box-shadow: 0 0 0 2px rgba(79,195,247,0.15);
}
.up-field input[type="text"]:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.up-select-field select {
  padding: 8px 10px;
  border: 1px solid var(--color-border-panel, #37474f);
  border-radius: 6px;
  font-size: 14px;
  background: var(--color-bg-input, #1c2833);
  color: var(--color-text-primary, #ffffff);
  outline: none;
}

.up-actions {
  display: flex;
  gap: 12px;
  margin-top: 8px;
}

.up-btn-primary {
  padding: 9px 24px;
  background: var(--color-accent-secondary, #4fc3f7);
  color: #18191a;
  border: none;
  border-radius: 6px;
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
}
.up-btn-primary:hover { background: var(--color-accent-primary-hover, #66bb6a); }

.up-btn-danger {
  padding: 9px 24px;
  background: rgba(255,112,67,0.12);
  color: var(--color-icon-orange, #ff7043);
  border: 1px solid var(--color-border-divider, #455a64);
  border-radius: 6px;
  font-size: 14px;
  cursor: pointer;
}
.up-btn-danger:hover { background: rgba(255,112,67,0.25); }
`;
