"""
Configuration for VideoSearch AI.

All settings come from environment variables (or backend/.env).
Only two free API keys are required: GROQ_API_KEY and JINA_API_KEY.
"""

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # --- API keys (both have free tiers, no card needed) ---
    groq_api_key: str = Field(default="", description="Groq API key (transcription + vision)")
    jina_api_key: str = Field(default="", description="Jina AI API key (embeddings + reranker)")

    # --- Models (override if a provider renames or retires a model) ---
    embedding_model: str = Field(default="jina-embeddings-v5-omni-small")
    embedding_dimension: int = Field(default=1024)
    rerank_model: str = Field(default="jina-reranker-v3.5")
    transcription_model: str = Field(default="whisper-large-v3-turbo")
    groq_vision_model: str = Field(default="qwen/qwen3.8-27b", description="Groq vision model (multi-image + JSON)")
    groq_text_model: str = Field(default="openai/gpt-oss-20b", description="Groq text model for query rewriting")
    groq_reasoning_format: str = Field(
        default="hidden",
        description=(
            "Sent as reasoning_format on the vision-model calls so reasoning stays out of replies. "
            "Set to 'none' to not send it (an empty value falls back to the default)"
        ),
    )
    groq_vision_reasoning_effort: str = Field(
        default="none",
        description=(
            "Sent as reasoning_effort on the vision-model calls; 'none' turns thinking off on Qwen3 models. "
            "Set to 'omit' to not send it"
        ),
    )

    # --- Pipeline behaviour ---
    analysis_fps: float = Field(default=2.0, gt=0, le=5, description="Frames sampled per second for event analysis")
    analysis_frame_width: int = Field(default=640, ge=64, description="Sampled frames are scaled to this width")
    motion_pixel_delta: int = Field(default=25, ge=1, description="Grey-level change that counts a pixel as moved")
    motion_area_threshold: float = Field(
        default=0.002, ge=0, description="Fraction of moved pixels that marks activity"
    )
    window_merge_gap: float = Field(default=2.0, ge=0)
    window_pad: float = Field(default=1.0, ge=0)
    static_max_window: float = Field(default=8.0, gt=0)
    moving_max_window: float = Field(default=6.0, gt=0)
    context_every: float = Field(default=60.0, gt=0)
    shot_cut_threshold: float = Field(default=0.5, ge=0)
    max_events_per_video: int = Field(default=80, ge=1)
    enable_query_rewrite: bool = Field(default=True)
    enable_verification: bool = Field(default=True)
    verify_top_n: int = Field(default=3, ge=1)
    sheet_max_frames: int = Field(default=8, ge=1)
    speech_min_score: float = Field(default=0.3)
    unverified_min_score: float = Field(default=0.3)
    groq_index_rpm: int = Field(default=20, ge=0, description="Groq requests/minute while indexing (0 = unlimited)")
    groq_search_rpm: int = Field(default=10, ge=0, description="Groq requests/minute while searching (0 = unlimited)")
    answer_cache_ttl: int = Field(default=86400, ge=0, description="Seconds to cache search answers")
    enable_rerank: bool = Field(default=True)
    embedding_batch_size: int = Field(default=8, ge=1, le=64)
    describe_batch_size: int = Field(default=4, ge=1, le=8, description="Event windows described per vision call")
    audio_chunk_seconds: int = Field(default=600, ge=60, description="Length of each audio chunk sent to Whisper")

    # --- Infrastructure ---
    qdrant_url: str = Field(default="http://localhost:6333")
    collection_name: str = Field(default="video_moments_v3")
    redis_url: str = Field(default="redis://localhost:6380/0")
    cors_origins: Annotated[list[str], NoDecode] = Field(default=["http://localhost:3000"])

    data_dir: Path = Field(
        default=Path(__file__).resolve().parent.parent / "data",
        description="Where uploads, thumbnails and temp files live",
    )

    # --- Limits ---
    max_video_size_mb: int = Field(default=500, gt=0)

    log_level: str = Field(default="INFO")

    # env_ignore_empty: a blank `GROQ_VISION_MODEL=` in .env must keep the default, not disable the feature
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True)

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value):
        if isinstance(value, str):
            return [o.strip() for o in value.split(",") if o.strip()]
        return value

    # --- Paths ---
    @property
    def reasoning_format_value(self) -> str | None:
        """The reasoning_format to send on vision calls, or None when set to 'none'."""
        value = self.groq_reasoning_format.strip()
        return None if not value or value.lower() == "none" else value.lower()

    @property
    def reasoning_effort_value(self) -> str | None:
        """The reasoning_effort to send on vision calls, or None when set to 'omit'."""
        value = self.groq_vision_reasoning_effort.strip()
        return None if not value or value.lower() == "omit" else value.lower()

    def _dir(self, name: str) -> Path:
        path = self.data_dir / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def upload_dir(self) -> Path:
        return self._dir("uploads")

    @property
    def temp_dir(self) -> Path:
        return self._dir("temp")

    @property
    def thumbnails_dir(self) -> Path:
        return self._dir("thumbnails")

    def frames_dir(self, video_id: str) -> Path:
        """Where a video's sampled frames are kept (created on first write)."""
        return self._dir("frames") / video_id

    def missing_keys(self) -> list[str]:
        """Names of required API keys that are not set."""
        missing = []
        if not self.groq_api_key:
            missing.append("GROQ_API_KEY")
        if not self.jina_api_key:
            missing.append("JINA_API_KEY")
        return missing


@lru_cache
def get_settings() -> Settings:
    return Settings()


SUPPORTED_VIDEO_FORMATS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
