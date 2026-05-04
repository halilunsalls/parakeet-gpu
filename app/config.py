from __future__ import annotations

from typing import List

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── App ──────────────────────────────────────────────────────────────────
    app_title: str = "Parakeet STT"
    app_version: str = "1.0.0"
    debug: bool = False

    # ── Workers ──────────────────────────────────────────────────────────────
    # GPU version: 1 worker is enough — the GPU handles parallelism internally.
    # Increase only if you have multiple GPUs (one worker per GPU).
    num_workers: int = 1

    # ── GPU ──────────────────────────────────────────────────────────────────
    # CUDA device index (0 = first GPU). Set per-worker if multi-GPU.
    cuda_device_id: int = 0

    # ── Auth ─────────────────────────────────────────────────────────────────
    auth_enabled: bool = True
    api_keys: List[str] = []

    # ── File upload ───────────────────────────────────────────────────────────
    max_upload_mb: int = 200
    allowed_extensions: List[str] = [
        "wav", "mp3", "mp4", "ogg", "flac", "webm", "m4a", "aac", "opus",
    ]

    # ── Chunking / VAD ────────────────────────────────────────────────────────
    max_chunk_sec: int = 59
    vad_silence_db: str = "-40dB"
    vad_silence_dur: float = 0.3

    # ── Rate limiting ─────────────────────────────────────────────────────────
    rate_limit_per_minute: int = 60

    # ── CORS ──────────────────────────────────────────────────────────────────
    cors_origins: List[str] = ["*"]
    cors_allow_credentials: bool = False

    # ── Logging ───────────────────────────────────────────────────────────────
    log_level: str = "INFO"
    log_dir: str = "logs"

    # ── Validators ────────────────────────────────────────────────────────────
    @field_validator("api_keys", "cors_origins", "allowed_extensions", mode="before")
    @classmethod
    def _parse_list(cls, v: object) -> object:
        if isinstance(v, str):
            return [item.strip() for item in v.split(",") if item.strip()]
        return v


settings = Settings()
