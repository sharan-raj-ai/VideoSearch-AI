// API Types for VideoSearch AI

export interface UploadResponse {
    job_id: string;
    video_id: string;
    status: JobStatus;
    message: string;
}

/** Request to seek the player; a fresh nonce makes repeated seeks to the same time fire. */
export type SeekRequest = { time: number; nonce: number };

export type JobStatus = 'pending' | 'processing' | 'completed' | 'failed';

export interface IndexStats {
    camera?: 'static' | 'moving';
    events_found?: number;
    events_described?: number;
    indexed_until?: number;
    duration?: number;
    frames_sampled?: number;
    speech_segments?: number;
    api_calls?: Record<string, number>;
}

export interface JobStatusResponse {
    job_id: string;
    video_id: string;
    status: JobStatus;
    stage: string;
    progress: number;
    stats: IndexStats | null;
    frames_processed: number;
    total_frames: number;
    created_at: string;
    updated_at: string;
    error: string | null;
}

export type SearchMode = 'dense' | 'hybrid' | 'rerank' | 'verify';

export type Verification = 'confirmed' | 'possible' | 'unverified';

export interface SearchRequest {
    video_id: string;
    query: string;
    top_k?: number;
    mode?: SearchMode;
}

export interface SearchResult {
    kind: 'event' | 'speech';
    start: number;
    end: number | null;
    timestamp: number;
    score: number;
    verification: Verification;
    explanation: string | null;
    thumbnail_url: string | null;
    text: string | null;
    /** True when this row backs a "found" answer; other rows are only close possibilities. */
    supports_found: boolean;
}

export interface SearchResponse {
    query: string;
    video_id: string;
    mode: SearchMode;
    found: boolean;
    /** Non-null only when indexing was truncated. */
    indexed_until: number | null;
    duration: number | null;
    results: SearchResult[];
    total_results: number;
}

export interface HealthResponse {
    status: string;
    qdrant: boolean;
    redis: boolean;
    missing_api_keys: string[];
    max_upload_mb: number;
    timestamp: string;
}
