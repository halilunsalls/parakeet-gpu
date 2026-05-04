"""
Parakeet STT — GPU edition FastAPI entry point.

Security layers (in order):
  1. CORS          — restrict allowed origins via CORS_ORIGINS env var
  2. Security headers — nosniff, no-frame, HSTS, cache-control, etc.
  3. API-Key auth  — X-API-Key header validated on /transcribe
  4. Rate limiting — slowapi, per-IP, configurable via RATE_LIMIT_PER_MINUTE
  5. File validation — extension allowlist + size cap
"""
from __future__ import annotations

import logging
import logging.handlers
import os
import subprocess
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import onnxruntime as ort
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from app.config import settings
from app.limiter import limiter
from app.routes.health import router as health_router
from app.routes.transcribe import router as transcribe_router
from app.worker import initialize_workers, shutdown_workers


# ── Logging setup ─────────────────────────────────────────────────────────────

def _setup_logging() -> None:
    fmt = logging.Formatter(
        "%(asctime)s [PID %(process)d] [%(name)s] %(levelname)s: %(message)s"
    )
    console_h = logging.StreamHandler()
    console_h.setFormatter(fmt)

    os.makedirs(settings.log_dir, exist_ok=True)
    log_path = os.path.join(settings.log_dir, "app.log")
    file_h = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=20 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_h.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    root.handlers.clear()
    root.addHandler(console_h)
    root.addHandler(file_h)


_setup_logging()
logger = logging.getLogger(__name__)


def _log_gpu_info() -> None:
    """Log GPU availability at startup."""
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader,nounits", f"--id={settings.cuda_device_id}"],
                capture_output=True, text=True, timeout=10,
            )
            gpu_info = result.stdout.strip()
            logger.info("GPU detected: %s", gpu_info)
        except Exception:
            logger.info("GPU detected (nvidia-smi unavailable for details)")
    else:
        logger.warning(
            "CUDAExecutionProvider NOT available — inference will run on CPU. "
            "Ensure onnxruntime-gpu is installed and CUDA drivers are present."
        )


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    logger.info(
        "Starting %s v%s | workers=%d  auth=%s  debug=%s  cuda_device=%d",
        settings.app_title, settings.app_version,
        settings.num_workers, settings.auth_enabled,
        settings.debug, settings.cuda_device_id,
    )
    _log_gpu_info()

    if settings.auth_enabled and not settings.api_keys:
        logger.warning(
            "AUTH_ENABLED=true but API_KEYS is empty — "
            "all requests will pass without key validation!"
        )

    await initialize_workers(settings.num_workers)
    yield
    await shutdown_workers()
    logger.info("Application shutdown complete")


# ── App factory ───────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_title,
        version=settings.app_version,
        description=(
            "GPU-accelerated Speech-to-Text API powered by "
            "NeMo Parakeet TDT via ONNX Runtime + CUDA."
        ),
        docs_url="/docs" if settings.debug else None,
        redoc_url="/redoc" if settings.debug else None,
        openapi_url="/openapi.json" if settings.debug else None,
        lifespan=lifespan,
    )

    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]
    app.add_middleware(SlowAPIMiddleware)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=settings.cors_allow_credentials,
        allow_methods=["GET", "POST"],
        allow_headers=["X-API-Key", "Content-Type", "Accept"],
    )

    @app.middleware("http")
    async def _security_headers(request: Request, call_next: object) -> Response:
        response: Response = await call_next(request)  # type: ignore[operator]
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "microphone=(), camera=()"
        if not settings.debug:
            response.headers["Strict-Transport-Security"] = (
                "max-age=31536000; includeSubDomains"
            )
        return response

    app.include_router(health_router)
    app.include_router(transcribe_router)

    return app


app = create_app()
