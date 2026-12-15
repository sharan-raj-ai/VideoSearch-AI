import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import VideoPlayer from '../VideoPlayer';

describe('VideoPlayer', () => {
  it('seeks again when the same time is requested with a new nonce', () => {
    const setter = vi.fn();
    Object.defineProperty(HTMLMediaElement.prototype, 'currentTime', {
      configurable: true,
      get: () => 0,
      set: setter,
    });
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined);

    const { rerender } = render(<VideoPlayer videoId="v" seekTo={{ time: 8, nonce: 1 }} />);
    rerender(<VideoPlayer videoId="v" seekTo={{ time: 8, nonce: 2 }} />);

    expect(setter.mock.calls.filter(([t]) => t === 8)).toHaveLength(2);
  });

  it('does not put NaN in the range background when duration is 0', () => {
    render(<VideoPlayer videoId="v" seekTo={null} />);
    const range = screen.getByLabelText('Seek') as HTMLInputElement;
    expect(range.getAttribute('style') ?? '').not.toContain('NaN');
  });

  it('labels play buttons', () => {
    render(<VideoPlayer videoId="v" seekTo={null} />);
    expect(screen.getAllByRole('button', { name: 'Play' }).length).toBeGreaterThan(0);
  });
});
