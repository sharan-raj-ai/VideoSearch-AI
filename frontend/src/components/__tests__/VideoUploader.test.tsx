import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import VideoUploader from '../VideoUploader';
import { api } from '@/lib/api';

class FakeXHR {
  static last: FakeXHR;
  upload: { onprogress: ((e: ProgressEvent) => void) | null } = { onprogress: null };
  onload: (() => void) | null = null;
  onerror: (() => void) | null = null;
  status = 0;
  responseText = '';
  open = vi.fn();
  send = vi.fn();
  constructor() {
    FakeXHR.last = this;
  }
}

const baseHealth = { status: 'healthy', qdrant: true, redis: true, missing_api_keys: [], timestamp: '' };

function pick(file: File) {
  const input = document.querySelector('input[type=file]') as HTMLInputElement;
  fireEvent.change(input, { target: { files: [file] } });
}

beforeEach(() => {
  vi.stubGlobal('XMLHttpRequest', FakeXHR);
  vi.spyOn(api, 'health').mockResolvedValue({ ...baseHealth, max_upload_mb: 500 });
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('VideoUploader', () => {
  it('shows real upload progress', async () => {
    render(<VideoUploader onUploadComplete={vi.fn()} />);
    pick(new File(['x'], 'a.mp4', { type: 'video/mp4' }));
    fireEvent.click(screen.getByRole('button', { name: /Start Processing/ }));

    act(() => {
      FakeXHR.last.upload.onprogress?.({ lengthComputable: true, loaded: 50, total: 100 } as ProgressEvent);
    });
    expect(await screen.findByText('50% complete')).toBeInTheDocument();
  });

  it('shows the server detail on 413 and resets progress', async () => {
    render(<VideoUploader onUploadComplete={vi.fn()} />);
    pick(new File(['x'], 'a.mp4', { type: 'video/mp4' }));
    fireEvent.click(screen.getByRole('button', { name: /Start Processing/ }));

    act(() => {
      FakeXHR.last.upload.onprogress?.({ lengthComputable: true, loaded: 50, total: 100 } as ProgressEvent);
      FakeXHR.last.status = 413;
      FakeXHR.last.responseText = JSON.stringify({ detail: 'Video exceeds 500 MB limit' });
      FakeXHR.last.onload?.();
    });
    expect(await screen.findByText('Video exceeds 500 MB limit')).toBeInTheDocument();
    expect(screen.queryByText(/% complete/)).not.toBeInTheDocument();
  });

  it('rejects files larger than max_upload_mb from /health', async () => {
    vi.spyOn(api, 'health').mockResolvedValue({ ...baseHealth, max_upload_mb: 1 });
    render(<VideoUploader onUploadComplete={vi.fn()} />);
    await waitFor(() => expect(api.health).toHaveBeenCalled());
    await act(async () => {});
    const big = new File(['x'], 'big.mp4', { type: 'video/mp4' });
    Object.defineProperty(big, 'size', { value: 2 * 1024 * 1024 });
    pick(big);
    expect(await screen.findByText('File size must be under 1 MB')).toBeInTheDocument();
  });
});
