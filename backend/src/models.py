"""API request and response schemas."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class JobStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


SearchMode = Literal["dense", "hybrid", "rerank", "verify"]


class SearchRequest(BaseModel):
    video_id: str = Field(..., description="ID of the video to search")
    query: str = Field(..., min_length=1, max_length=500, description="Natural language query")
    top_k: int = Field(default=5, ge=1, le=20)
    mode: SearchMode | None = Field(
        default=None, description="dense | hybrid | rerank | verify (default: verify if enabled, else rerank)"
    )

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be blank")
        return value


class UploadResponse(BaseModel):
    job_id: str
    video_id: str
    status: JobStatus = JobStatus.PENDING
    message: str


class JobStatusResponse(BaseModel):
    job_id: str
    video_id: str
    status: JobStatus
    stage: str = ""
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    frames_processed: int = 0
    total_frames: int = 0
    stats: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime
    error: str | None = None


class SearchResult(BaseModel):
    kind: Literal["event", "speech"]
    start: float = Field(..., description="Start of the moment, in seconds")
    end: float | None = Field(default=None, description="End of the moment")
    timestamp: float = Field(..., description="The jump point, in seconds")
    score: float = Field(..., ge=0.0, le=1.0, description="Relevance relative to the best hit (best = 1.0)")
    verification: Literal["confirmed", "possible", "unverified"]
    explanation: str | None = None
    thumbnail_url: str | None = None
    text: str | None = Field(default=None, description="Frame description, or transcript text")
    supports_found: bool = Field(default=False, description="May be listed as a match when found is true")


class SearchResponse(BaseModel):
    query: str
    video_id: str
    mode: SearchMode
    found: bool
    indexed_until: float | None = Field(default=None, description="Set only when indexing was truncated")
    duration: float | None = None
    results: list[SearchResult] = Field(default_factory=list)
    total_results: int = 0


class HealthResponse(BaseModel):
    status: str
    qdrant: bool
    redis: bool
    missing_api_keys: list[str] = Field(default_factory=list)
    max_upload_mb: int
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
