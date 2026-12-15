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
    groq_api_key: str = Field(default="", description="Groq API key (transcription + optional captions)")
    jina_api_key: str = Field(default="", description="Jina AI API key (embeddings + reranker)")

    # --- Models (override if a provider renames or retires a model) ---
    embedding_model: str = Field(default="jina-embeddings-v5-omni-small")
    embedding_dimension: int = Field(default=1024)
    rerank_model: str = Field(default="jina-reranker-v3.5")
    transcription_model: str = Field(default="whisper-large-v3-turbo")
    caption_model: str = Field(default="meta-llama/llama-4-scout-17b-16e-instruct")
    groq_vision_model: str = Field(default="", description="Groq vision model for event search; empty = not chosen yet")
    groq_text_model: str = Field(default="openai/gpt-oss-20b", description="Groq text model for query rewriting")

    # --- Pipeline behaviour ---
    frame_extraction_fps: float = Field(default=1.0, gt=0, le=5)
    frame_dedup_threshold: int = Field(
        default=6,
        ge=0,
        le=64,
        description="Max Hamming distance (of 64) at which a frame counts as a near-duplicate of the last kept frame",
    )
    frame_max_gap_seconds: float = Field(
        default=10.0,
        gt=0,
        description="Keep at least one frame this often, even in static scenes",
    )
    enable_frame_captions: bool = Field(
        default=False,
        description="Caption kept frames with a vision LLM (keyword search + reranking for visuals)",
    )
    enable_rerank: bool = Field(default=True)
    embedding_batch_size: int = Field(default=8, ge=1, le=64)
    audio_chunk_seconds: int = Field(default=600, ge=60, description="Length of each audio chunk sent to Whisper")

    # --- Infrastructure ---
    qdrant_url: str = Field(default="http://localhost:6333")
    collection_name: str = Field(default="video_moments_v2")
    redis_url: str = Field(default="redis://localhost:6380/0")
    cors_origins: Annotated[list[str], NoDecode] = Field(default=["http://localhost:3000"])

    data_dir: Path = Field(
        default=Path(__file__).resolve().parent.parent / "data",
        description="Where uploads, thumbnails and temp files live",
    )

    # --- Limits ---
    max_video_size_mb: int = Field(default=500, gt=0)

    log_level: str = Field(default="INFO")

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value):
        if isinstance(value, str):
            return [o.strip() for o in value.split(",") if o.strip()]
        return value

    # --- Paths ---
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
