import axios from 'axios';
import API_BASE_URL from '../config';

const api = axios.create({
  baseURL: API_BASE_URL,
  withCredentials: true,
});

api.interceptors.response.use(
  r => r,
  err => {
    if (err.response?.status === 401) {
      // Not authenticated — redirect to login page
      window.location.href = '/login';
    }
    return Promise.reject(err.response?.data || err.message);
  },
);

export default api;
