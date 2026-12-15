'use client';

import { useState, useEffect } from 'react';
import { api, APIError } from '@/lib/api';
import type { JobStatusResponse } from '@/types/api';

interface ProcessingStatusProps {
    videoId: string;
    onComplete: () => void;
    onRestart: () => void;
}

// Thresholds follow the progress values reported by the backend worker.
const STEPS = [
    { id: 1, label: 'Validating video', threshold: 0.1 },
    { id: 2, label: 'Sampling frames, removing near-duplicates', threshold: 0.12 },
    { id: 3, label: 'Embedding frames', threshold: 0.65 },
    { id: 4, label: 'Transcribing and indexing audio', threshold: 1.0 },
];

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
                    onComplete();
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

    const getStepStatus = (threshold: number): 'done' | 'active' | 'pending' => {
        const prevThreshold = STEPS.find(s => s.threshold === threshold)?.id === 1
            ? 0
            : STEPS[STEPS.findIndex(s => s.threshold === threshold) - 1]?.threshold ?? 0;

        if (progress >= threshold) return 'done';
        if (progress > prevThreshold) return 'active';
        return 'pending';
    };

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

                {/* Steps */}
                <div className="space-y-3 pt-4">
                    {STEPS.map((step) => {
                        const stepStatus = getStepStatus(step.threshold);
                        return (
                            <div key={step.id} className="flex items-center gap-3">
                                <div
                                    className="w-7 h-7 rounded-full flex items-center justify-center text-xs font-medium"
                                    style={{
                                        background: stepStatus === 'done'
                                            ? 'var(--success)'
                                            : stepStatus === 'active'
                                                ? 'var(--accent)'
                                                : 'var(--bg-elevated)',
                                        color: stepStatus === 'pending' ? 'var(--text-muted)' : 'white'
                                    }}
                                >
                                    {stepStatus === 'done' ? '✓' : step.id}
                                </div>
                                <span
                                    className="text-sm"
                                    style={{
                                        color: stepStatus === 'pending'
                                            ? 'var(--text-muted)'
                                            : 'var(--text-primary)'
                                    }}
                                >
                                    {step.label}
                                </span>
                                {stepStatus === 'active' && (
                                    <span
                                        className="ml-auto text-xs animate-pulse"
                                        style={{ color: 'var(--accent)' }}
                                    >
                                        In progress...
                                    </span>
                                )}
                            </div>
                        );
                    })}
                </div>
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
