import { useState, useEffect } from 'react';
import { ImageWorkspace } from './components/workspace/ImageWorkspace';
import { ErrorBoundary } from './components/common/ErrorBoundary';
import { LoginPage } from './components/common/LoginPage';
import { checkAuth, type AuthStatus } from './api/auth';
import { setAppLanguage } from './i18n';
import './App.css';

export function App() {
  const [auth, setAuth] = useState<AuthStatus | null>(null);
  const [loading, setLoading] = useState(true);

  // Sync i18n language with user settings on startup
  useEffect(() => {
    try {
      const raw = localStorage.getItem('image-analyzer-user-settings');
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed?.language === 'en' || parsed?.language === 'de') {
          setAppLanguage(parsed.language);
        }
      }
    } catch { /* ignore */ }
  }, []);

  useEffect(() => {
    checkAuth()
      .then((status) => {
        setAuth(status);
      })
      .catch(() => {
        // Auth check failed — treat as not authenticated
        setAuth({ authenticated: false, username: null, isAdmin: false });
      })
      .finally(() => setLoading(false));
  }, []);

  const handleLoginSuccess = async () => {
    // Wait for browser to persist the cookie before re-checking auth
    await new Promise((r) => setTimeout(r, 300));
    try {
      const status = await checkAuth();
      setAuth(status);
    } catch {
      setAuth({ authenticated: false, username: null, isAdmin: false });
    }
  };

  if (loading) {
    return <div className="app" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100vh' }}>Loading…</div>;
  }

  if (!auth?.authenticated) {
    return (
      <ErrorBoundary>
        <LoginPage onLoginSuccess={handleLoginSuccess} />
      </ErrorBoundary>
    );
  }

  return (
    <div className="app">
      <ErrorBoundary>
        <ImageWorkspace />
      </ErrorBoundary>
    </div>
  );
}
