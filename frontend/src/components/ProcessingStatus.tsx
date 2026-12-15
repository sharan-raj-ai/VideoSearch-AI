'use client';

import { useState, useEffect } from 'react';
import { api, APIError } from '@/lib/api';
import type { IndexStats, JobStatusResponse } from '@/types/api';

interface ProcessingStatusProps {
    videoId: string;
    onComplete: (stats: IndexStats | null) => void;
    onRestart: () => void;
}

export default function ProcessingStatus({ videoId, onComplete, onRestart }: ProcessingStatusProps) {
    const [status, setStatus] = useState<JobStatusResponse | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [notFound, setNotFound] = useState(false);

    useEffect(() => {
        let cancelled = false;
        let timer: ReturnType<typeof setTimeout> | undefined;

        const poll = async () => {
            try {
                const data = await api.getJobStatus(videoId);
                if (cancelled) return;
                setStatus(data);
                if (data.status === 'completed') {
                    onComplete(data.stats ?? null);
                    return;
                }
                if (data.status === 'failed') {
                    setError(data.error || 'Processing failed');
                    return;
                }
            } catch (err) {
                if (cancelled) return;
                if (err instanceof APIError && err.status === 404) {
                    setNotFound(true);
                    setError('This video is no longer available. It may have been deleted.');
                    return;
                }
                console.error('Failed to fetch status:', err);
            }
            if (!cancelled) timer = setTimeout(poll, 2000);
        };

        timer = setTimeout(poll, 0);
        return () => {
            cancelled = true;
            clearTimeout(timer);
        };
    }, [videoId, onComplete]);

    const progress = status?.progress ?? 0;

    return (
        <div className="card p-8">
            {/* Header */}
            <div className="flex items-center gap-4 mb-8">
                <div className="spinner-lg" />
                <div>
                    <h3 className="text-lg font-semibold">Processing your video</h3>
                    <p className="text-sm" style={{ color: 'var(--text-muted)' }}>
                        This may take a few minutes
                    </p>
                </div>
            </div>

            {/* Progress */}
            <div className="space-y-6">
                <div>
                    <div className="flex justify-between text-sm mb-2">
                        <span style={{ color: 'var(--text-secondary)' }}>Progress</span>
                        <span style={{ color: 'var(--accent)' }}>{Math.round(progress * 100)}%</span>
                    </div>
                    <div className="progress" style={{ height: '8px' }}>
                        <div className="progress-bar" style={{ width: `${progress * 100}%` }} />
                    </div>
                </div>

                {/* Current stage, as reported by the backend */}
                {status?.stage && !error && (
                    <p className="text-sm animate-pulse" style={{ color: 'var(--text-primary)' }} aria-live="polite">
                        {status.stage}
                    </p>
                )}
            </div>

            {/* Error */}
            {error && (
                <div
                    className="mt-6 p-4 rounded-lg"
                    style={{ background: 'rgba(239, 68, 68, 0.1)' }}
                >
                    <p className="font-medium" style={{ color: 'var(--error)' }}>{notFound ? 'Video unavailable' : 'Processing failed'}</p>
                    <p className="text-sm mt-1" style={{ color: 'var(--text-muted)' }}>{error}</p>
                    <button onClick={onRestart} className="btn btn-secondary mt-4">
                        Upload another video
                    </button>
                </div>
            )}
        </div>
    );
}
