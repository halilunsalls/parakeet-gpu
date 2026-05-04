from __future__ import annotations

import json
from typing import Any, List, Tuple, Type

from pydantic_settings import BaseSettings, EnvSettingsSource, SettingsConfigDict

_LIST_FIELDS = {"api_keys", "cors_origins", "allowed_extensions"}


class _CommaListEnvSource(EnvSettingsSource):
    """Env source that accepts comma-separated strings for List[str] fields.

    pydantic-settings ≥2.4 calls json.loads() on complex fields before
    field validators run, which breaks comma-separated values. This subclass
    intercepts those fields and converts them to proper lists first.
    """

    def prepare_field_value(
        self,
        field_name: str,
        field: Any,
        value: Any,
        value_is_complex: bool,
    ) -> Any:
        if field_name in _LIST_FIELDS and isinstance(value, str):
            v = value.strip()
            if not v:
                return []
            if v.startswith("["):
                return json.loads(v)
            return [item.strip() for item in v.split(",") if item.strip()]
        return super().prepare_field_value(field_name, field, value, value_is_complex)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: Type[BaseSettings],
        init_settings: Any,
        env_settings: Any,
        dotenv_settings: Any,
        file_secret_settings: Any,
    ) -> Tuple[Any, ...]:
        return (
            init_settings,
            _CommaListEnvSource(settings_cls),
            dotenv_settings,
            file_secret_settings,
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

settings = Settings()
