import { formatTime } from '@/lib/format';
import type { IndexStats } from '@/types/api';

export default function IndexSummary({ stats }: { stats: IndexStats | null }) {
    if (!stats) return null;
    const parts: string[] = [];
    if (stats.camera && stats.events_found !== undefined) {
        const camera = stats.camera === 'static' ? 'Fixed camera' : 'Moving camera';
        parts.push(`${camera} detected · ${stats.events_found} ${stats.events_found === 1 ? 'event' : 'events'} found`);
        if (stats.events_described !== undefined && stats.events_described < stats.events_found) {
            parts.push(
                `${stats.events_described} of ${stats.events_found} events described (free-tier limit?) — run again later for better keyword search`,
            );
        }
    }
    const truncated = stats.indexed_until !== undefined && stats.duration !== undefined
        && stats.indexed_until < stats.duration;
    return (
        <div className="text-sm" style={{ color: 'var(--text-muted)' }}>
            {parts.map((p) => <p key={p}>{p}</p>)}
            {truncated && (
                <p>{`Indexed 0:00–${formatTime(stats.indexed_until!)} of ${formatTime(stats.duration!)}`}</p>
            )}
        </div>
    );
}
