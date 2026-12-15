import { formatTime } from '@/lib/format';
import type { IndexStats } from '@/types/api';

export default function IndexSummary({ stats }: { stats: IndexStats | null }) {
    if (!stats) return null;
    const parts: string[] = [];
    if (stats.camera && stats.events_found !== undefined) {
        const camera = stats.camera === 'static' ? 'Fixed camera' : 'Moving camera';
        parts.push(`${camera} detected · ${stats.events_found} events found`);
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
