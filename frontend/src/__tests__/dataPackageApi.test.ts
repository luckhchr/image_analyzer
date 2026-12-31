import { describe, it, expect } from 'vitest';
import { filenameFromDisposition, blobErrorMessage } from '../api/reports';

describe('filenameFromDisposition', () => {
  it('extracts a quoted filename', () => {
    expect(
      filenameFromDisposition('attachment; filename="data_package_20260101.zip"', 'fb.zip'),
    ).toBe('data_package_20260101.zip');
  });

  it('extracts an RFC 5987 filename*', () => {
    expect(
      filenameFromDisposition("attachment; filename*=UTF-8''data_package_x.zip", 'fb.zip'),
    ).toBe('data_package_x.zip');
  });

  it('falls back when the header is missing', () => {
    expect(filenameFromDisposition(undefined, 'fb.zip')).toBe('fb.zip');
  });

  it('falls back when no filename is present', () => {
    expect(filenameFromDisposition('attachment', 'fb.zip')).toBe('fb.zip');
  });
});

describe('blobErrorMessage', () => {
  it('parses a JSON detail from a Blob', async () => {
    const blob = new Blob(
      [JSON.stringify({ detail: 'Measurement verification failed' })],
      { type: 'application/json' },
    );
    await expect(blobErrorMessage(blob)).resolves.toBe('Measurement verification failed');
  });

  it('falls back to raw text for a non-JSON Blob', async () => {
    const blob = new Blob(['plain error text'], { type: 'text/plain' });
    await expect(blobErrorMessage(blob)).resolves.toBe('plain error text');
  });

  it('passes through a plain string', async () => {
    await expect(blobErrorMessage('boom')).resolves.toBe('boom');
  });

  it('reads detail/message from an object', async () => {
    await expect(blobErrorMessage({ detail: 'bad request' })).resolves.toBe('bad request');
    await expect(blobErrorMessage({ message: 'oops' })).resolves.toBe('oops');
  });

  it('returns unknown error for other shapes', async () => {
    await expect(blobErrorMessage(42)).resolves.toBe('unknown error');
  });
});
