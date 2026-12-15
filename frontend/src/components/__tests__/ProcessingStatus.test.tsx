import { act, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import ProcessingStatus from '../ProcessingStatus';
import { api, APIError } from '@/lib/api';

vi.mock('@/lib/api', async (orig) => {
  const actual = await orig<typeof import('@/lib/api')>();
  return { ...actual, api: { ...actual.api, getJobStatus: vi.fn() } };
});

const getJobStatus = vi.mocked(api.getJobStatus);

beforeEach(() => {
  vi.useFakeTimers();
  getJobStatus.mockReset();
});
afterEach(() => {
  vi.useRealTimers();
});

describe('ProcessingStatus', () => {
  it('shows a failure, offers restart and stops polling', async () => {
    getJobStatus.mockResolvedValue({
      job_id: 'j', video_id: 'v', status: 'failed', stage: 'x', progress: 0.3,
      frames_processed: 0, total_frames: 0, created_at: '', updated_at: '', error: 'ffmpeg exploded',
    });
    const onRestart = vi.fn();
    render(<ProcessingStatus videoId="v" onComplete={vi.fn()} onRestart={onRestart} />);

    await act(async () => { await vi.advanceTimersByTimeAsync(10_000); });

    expect(screen.getByText('Processing failed')).toBeInTheDocument();
    expect(screen.getByText('ffmpeg exploded')).toBeInTheDocument();
    expect(getJobStatus).toHaveBeenCalledTimes(1);
    const button = screen.getByRole('button', { name: 'Upload another video' });
    await act(async () => { button.click(); });
    expect(onRestart).toHaveBeenCalledTimes(1);
  });

  it('stops polling on 404 and says the video is gone', async () => {
    getJobStatus.mockRejectedValue(new APIError(404, 'Not found'));
    render(<ProcessingStatus videoId="v" onComplete={vi.fn()} onRestart={vi.fn()} />);

    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(screen.getByText('Video unavailable')).toBeInTheDocument();
    expect(screen.queryByText('Processing failed')).not.toBeInTheDocument();
    expect(screen.getByText(/This video is no longer available/)).toBeInTheDocument();
    const calls = getJobStatus.mock.calls.length;
    await act(async () => { await vi.advanceTimersByTimeAsync(10_000); });
    expect(getJobStatus).toHaveBeenCalledTimes(calls);
  });
});
