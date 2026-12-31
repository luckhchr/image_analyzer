import { describe, it, expect } from 'vitest';
import { render, screen } from '@testing-library/react';
import { useToast, ToastContainer } from '../components/common/Toast';

describe('useToast', () => {
  it('initially has empty toasts array', () => {
    const TestComponent = () => {
      const { toasts } = useToast();
      return <div data-testid="count">{toasts.length}</div>;
    };
    render(<TestComponent />);
    expect(screen.getByTestId('count').textContent).toBe('0');
  });

  it('adds toast on addToast call', async () => {
    const TestComponent = () => {
      const { toasts, addToast } = useToast();
      return (
        <div>
          <button onClick={() => addToast('Test message', 'info')}>Add</button>
          <span data-testid="count">{toasts.length}</span>
        </div>
      );
    };
    render(<TestComponent />);

    const btn = screen.getByRole('button');
    await btn.click();

    expect(screen.getByTestId('count').textContent).toBe('1');
  });

  it('renders toast message', async () => {
    const TestComponent = () => {
      const { toasts, addToast } = useToast();
      return (
        <div>
          <button onClick={() => addToast('Hello toast', 'success')}>Add</button>
          <ToastContainer toasts={toasts} />
        </div>
      );
    };
    render(<TestComponent />);

    const btn = screen.getByRole('button');
    await btn.click();

    expect(screen.getByText('Hello toast')).toBeTruthy();
  });
});
