import { create } from 'zustand';

export type DefaultView = 'easy' | 'full';

interface UserSettings {
  // Profile
  displayName: string;
  deviceName: string;
  defaultTestType: string;

  // Preferences
  language: 'en' | 'de';
  theme: 'dark' | 'light';
  defaultView: DefaultView;
}

const STORAGE_KEY = 'image-analyzer-user-settings';

const DEFAULT_SETTINGS: UserSettings = {
  displayName: '',
  deviceName: '',
  defaultTestType: 'Color Inspection',

  language: 'en',
  theme: 'dark',
  defaultView: 'full',
};

function loadSettings(): UserSettings {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored) {
      return { ...DEFAULT_SETTINGS, ...JSON.parse(stored) };
    }
  } catch { /* ignore */ }
  return DEFAULT_SETTINGS;
}

function persistSettings(settings: UserSettings): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
  } catch { /* ignore */ }
}

interface UserSettingsState {
  settings: UserSettings;
  updateSettings: (partial: Partial<UserSettings>) => void;
  resetToDefaults: () => void;
}

export const useUserSettingsStore = create<UserSettingsState>((set) => ({
  settings: loadSettings(),
  updateSettings: (partial) =>
    set((state) => {
      const next = { ...state.settings, ...partial };
      persistSettings(next);
      return { settings: next };
    }),
  resetToDefaults: () => {
    persistSettings(DEFAULT_SETTINGS);
    set({ settings: DEFAULT_SETTINGS });
  },
}));
