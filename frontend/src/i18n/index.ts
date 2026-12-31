import i18n from 'i18next';
import { initReactI18next } from 'react-i18next';
import LanguageDetector from 'i18next-browser-languagedetector';

import translationCommonEn from '../locales/en/common.json';
import translationWorkspaceEn from '../locales/en/workspace.json';
import translationDetectionEn from '../locales/en/detection.json';
import translationEvaluationEn from '../locales/en/evaluation.json';
import translationCalibrationEn from '../locales/en/calibration.json';
import translationResultsEn from '../locales/en/results.json';
import translationReportsEn from '../locales/en/reports.json';

import translationCommonDe from '../locales/de/common.json';
import translationWorkspaceDe from '../locales/de/workspace.json';
import translationDetectionDe from '../locales/de/detection.json';
import translationEvaluationDe from '../locales/de/evaluation.json';
import translationCalibrationDe from '../locales/de/calibration.json';
import translationResultsDe from '../locales/de/results.json';
import translationReportsDe from '../locales/de/reports.json';

// Sync i18n language with user settings store so the profile page controls it.
const USER_SETTINGS_KEY = 'image-analyzer-user-settings';

i18n
  .use(LanguageDetector)
  .use(initReactI18next)
  .init({
    resources: {
      en: {
        common: translationCommonEn,
        workspace: translationWorkspaceEn,
        detection: translationDetectionEn,
        evaluation: translationEvaluationEn,
        calibration: translationCalibrationEn,
        results: translationResultsEn,
        reports: translationReportsEn,
      },
      de: {
        common: translationCommonDe,
        workspace: translationWorkspaceDe,
        detection: translationDetectionDe,
        evaluation: translationEvaluationDe,
        calibration: translationCalibrationDe,
        results: translationResultsDe,
        reports: translationReportsDe,
      },
    },
    fallbackLng: 'en',
    interpolation: {
      escapeValue: false,
    },
    defaultNS: 'common',
  });

export function setAppLanguage(lang: 'en' | 'de'): void {
  // Persist language in user settings and switch i18n immediately
  try {
    const raw = localStorage.getItem(USER_SETTINGS_KEY);
    const settings = raw ? JSON.parse(raw) : {};
    settings.language = lang;
    localStorage.setItem(USER_SETTINGS_KEY, JSON.stringify(settings));
  } catch { /* ignore */ }

  // Also set the key i18next-browser-languagedetector reads so it persists across reloads
  try {
    localStorage.setItem('i18nextLng', lang);
  } catch { /* ignore */ }

  // Switch immediately without page reload
  if (i18n.language !== lang) {
    i18n.changeLanguage(lang);
  }
}

export default i18n;
