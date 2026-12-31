export function markTruncatedInputs(root: HTMLElement | null): void {
  if (!root) return;
  root.querySelectorAll<HTMLInputElement>('input[type="number"], input[type="text"]').forEach((el) => {
    const truncated = el.value.length > 0 && el.scrollWidth > el.clientWidth + 1;
    el.classList.toggle('input-truncated', truncated);
    if (truncated) {
      el.title = el.value;
    } else if (el.title === el.value) {
      el.title = '';
    }
  });
}
