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

export interface JobStatusResponse {
    job_id: string;
    video_id: string;
    status: JobStatus;
    stage: string;
    progress: number;
    frames_processed: number;
    total_frames: number;
    created_at: string;
    updated_at: string;
    error: string | null;
}

export type SearchMode = 'dense' | 'hybrid' | 'rerank';

export interface SearchRequest {
    video_id: string;
    query: string;
    top_k?: number;
    mode?: SearchMode;
}

export interface SearchResult {
    timestamp: number;
    end: number | null;
    /** Relevance relative to the best hit (best = 1.0). */
    score: number;
    type: 'visual' | 'audio';
    thumbnail_url: string | null;
    transcript_snippet: string | null;
}

export interface SearchResponse {
    query: string;
    video_id: string;
    mode: SearchMode;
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
