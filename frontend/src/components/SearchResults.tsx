'use client';

import Image from 'next/image';
import { api } from '@/lib/api';
import { formatRange, formatTime } from '@/lib/format';
import type { SearchResponse, SearchResult, Verification } from '@/types/api';

interface SearchResultsProps {
    response: SearchResponse;
    onSeek: (time: number) => void;
}

const BADGES: Record<Verification, { label: string; style: React.CSSProperties }> = {
    confirmed: {
        label: 'Confirmed',
        style: { background: 'rgba(34, 197, 94, 0.12)', color: 'var(--success)', border: 'none' },
    },
    possible: {
        label: 'Possible match',
        style: { background: 'var(--bg-elevated)', color: 'var(--text-secondary)', border: 'none' },
    },
    unverified: {
        label: 'Unverified',
        style: { background: 'transparent', color: 'var(--text-muted)', border: '1px solid var(--border)' },
    },
};

function ResultRow({ result, index, onSeek }: { result: SearchResult; index: number; onSeek: (t: number) => void }) {
    const badge = BADGES[result.verification];
    const range = formatRange(result.start, result.end);
    const body = result.explanation ?? result.text;
    return (
        <button
            onClick={() => onSeek(result.timestamp)}
            aria-label={`Jump to ${range}`}
            className="result-item w-full text-left animate-fade-in"
            style={{ animationDelay: `${index * 50}ms` }}
        >
            <div className="shrink-0">
                {result.thumbnail_url ? (
                    <div className="w-24 h-14 rounded-lg overflow-hidden bg-black">
                        <Image
                            unoptimized
                            width={96}
                            height={56}
                            src={api.getThumbnailUrl(result.thumbnail_url)}
                            alt=""
                            className="w-full h-full object-cover"
                        />
                    </div>
                ) : (
                    <div
                        className="w-24 h-14 rounded-lg flex items-center justify-center"
                        style={{ background: 'var(--bg-base)' }}
                    >
                        <svg className="w-6 h-6" style={{ color: 'var(--text-muted)' }} fill="none" viewBox="0 0 24 24" stroke="currentColor">
                            {result.kind === 'event' ? (
                                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z" />
                            ) : (
                                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 01-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z" />
                            )}
                        </svg>
                    </div>
                )}
            </div>

            <div className="flex-1 min-w-0">
                <div className="flex items-center gap-2 mb-1">
                    <span className="timestamp">{range}</span>
                    <span className="badge" style={{ fontSize: '10px', padding: '2px 6px', ...badge.style }}>
                        {badge.label}
                    </span>
                </div>
                {body && (
                    <p className="text-sm" style={{ color: 'var(--text-secondary)' }}>
                        {result.explanation ? body : <>&quot;{body}&quot;</>}
                    </p>
                )}
            </div>
        </button>
    );
}

export default function SearchResults({ response, onSeek }: SearchResultsProps) {
    const { found, results, indexed_until: indexedUntil } = response;
    const main = found ? results.filter((r) => r.verification !== 'possible') : [];
    const closest = found ? results.filter((r) => r.verification === 'possible') : results;

    const notFoundCopy = indexedUntil !== null
        ? `Not found in 0:00–${formatTime(indexedUntil)}`
        : 'Not found in this video';

    return (
        <div className="card p-6">
            {found ? (
                <p className="text-sm mb-4" style={{ color: 'var(--text-secondary)' }}>
                    <span className="font-medium" style={{ color: 'var(--text-primary)' }}>{main.length}</span>{' '}
                    {main.length === 1 ? 'match' : 'matches'} for &quot;{response.query}&quot;
                </p>
            ) : (
                <div className="mb-4">
                    <h3 className="font-semibold mb-1">{notFoundCopy}</h3>
                    <p className="text-sm" style={{ color: 'var(--text-muted)' }}>
                        Nothing matched &quot;{response.query}&quot;. Try describing it differently.
                    </p>
                </div>
            )}

            {main.length > 0 && (
                <div className="space-y-2">
                    {main.map((r, i) => (
                        <ResultRow key={`${r.kind}-${r.start}-${i}`} result={r} index={i} onSeek={onSeek} />
                    ))}
                </div>
            )}

            {closest.length > 0 && (
                <details className="mt-4">
                    <summary className="text-sm cursor-pointer" style={{ color: 'var(--text-secondary)' }}>
                        Closest possibilities
                    </summary>
                    <div className="space-y-2 mt-3">
                        {closest.map((r, i) => (
                            <ResultRow key={`${r.kind}-${r.start}-${i}`} result={r} index={i} onSeek={onSeek} />
                        ))}
                    </div>
                </details>
            )}
        </div>
    );
}
