/** Format seconds as m:ss. */
export function formatTime(seconds: number): string {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, '0')}`;
}

/** m:ss–m:ss, or a single m:ss when end is missing or equals start. */
export function formatRange(start: number, end: number | null): string {
    if (end === null || formatTime(end) === formatTime(start)) return formatTime(start);
    return `${formatTime(start)}–${formatTime(end)}`;
}
