import api from './client';

export interface AuthStatus {
  authenticated: boolean;
  username: string | null;
  isAdmin: boolean;
}

export async function checkAuth(): Promise<AuthStatus> {
  const res = await api.get('/api/v1/auth/status');
  return res.data;
}

export async function login(username: string, password: string, remember: boolean): Promise<void> {
  const res = await api.post('/api/v1/auth/login', { username, password, remember });
  if (!res.data.success) {
    throw new Error(res.data.message || 'Login failed');
  }
}

export async function logout(): Promise<void> {
  await api.post('/api/v1/auth/logout');
}
