from __future__ import annotations

import os
import subprocess

import onnxruntime as ort
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from app.config import settings
from app.worker import get_workers

router = APIRouter(tags=["Health"])

_templates = Jinja2Templates(
    directory=os.path.join(os.path.dirname(os.path.dirname(__file__)), "templates")
)


def _gpu_info() -> dict:
    """Return GPU metadata for status endpoints."""
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" not in available:
        return {"gpu": None, "cuda_available": False}

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
                f"--id={settings.cuda_device_id}",
            ],
            capture_output=True, text=True, timeout=5,
        )
        parts = [p.strip() for p in result.stdout.strip().split(",")]
        if len(parts) == 4:
            return {
                "cuda_available": True,
                "gpu": {
                    "name": parts[0],
                    "vram_total_mb": int(parts[1]),
                    "vram_used_mb": int(parts[2]),
                    "utilization_pct": int(parts[3]),
                },
            }
    except Exception:
        pass

    return {"cuda_available": True, "gpu": {"name": f"cuda:{settings.cuda_device_id}"}}


@router.get("/", response_class=HTMLResponse, summary="Web UI")
async def root(request: Request) -> HTMLResponse:
    return _templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"version": settings.app_version},
    )


@router.get("/api/status", summary="Service metadata (JSON)")
async def api_status() -> JSONResponse:
    workers = get_workers()
    return JSONResponse({
        "status": "ok",
        "service": settings.app_title,
        "version": settings.app_version,
        "num_workers": settings.num_workers,
        "workers_ready": len(workers),
        "workers": [{"id": w.worker_id, "device": w.device} for w in workers],
        **_gpu_info(),
    })


@router.get("/health", summary="Kubernetes-style readiness probe")
async def health_check() -> JSONResponse:
    workers = get_workers()
    ready = len(workers) == settings.num_workers
    return JSONResponse(
        content={
            "status": "ready" if ready else "initializing",
            "workers_ready": len(workers),
            "workers_expected": settings.num_workers,
        },
        status_code=200 if ready else 503,
    )
