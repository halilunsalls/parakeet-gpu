from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse

from app.auth import require_api_key
from app.config import settings
from app.limiter import limiter
from app.worker import TEMP_DIR, get_task_queue, get_workers

logger = logging.getLogger(__name__)
router = APIRouter(tags=["STT"])

_MAX_BYTES = settings.max_upload_mb * 1024 * 1024


@router.post(
    "/transcribe",
    summary="Transcribe an audio file to text",
    dependencies=[Depends(require_api_key)],
)
@limiter.limit(f"{settings.rate_limit_per_minute}/minute")
async def transcribe_audio(
    request: Request,
    file: UploadFile = File(...),
) -> JSONResponse:
    if not get_workers():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Workers are still initializing. Retry shortly.",
        )

    filename = file.filename or ""
    ext = Path(filename).suffix.lstrip(".").lower()
    if ext not in settings.allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{ext}'. Allowed: {settings.allowed_extensions}",
        )

    req_start = time.perf_counter()

    t_upload_start = time.perf_counter()
    content = await file.read()
    t_upload = time.perf_counter() - t_upload_start

    if len(content) > _MAX_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_mb} MB.",
        )

    session_id = str(uuid.uuid4())
    temp_input = os.path.join(TEMP_DIR, f"stt_in_{session_id}")
    temp_wav = os.path.join(TEMP_DIR, f"stt_out_{session_id}.wav")

    q = get_task_queue()
    logger.info(
        "REQ START | session=%s  file=%s  size=%.1fKB  upload=%.3fs  queue_depth=%d",
        session_id[:8], filename, len(content) / 1024, t_upload, q.qsize(),
    )

    try:
        t_save_start = time.perf_counter()
        with open(temp_input, "wb") as buf:
            buf.write(content)
        t_save = time.perf_counter() - t_save_start

        t_queue_start = time.perf_counter()
        loop = asyncio.get_event_loop()
        future: asyncio.Future = loop.create_future()
        await q.put((future, temp_input, temp_wav, session_id))

        w_id, w_device, text, n_samples, t_ffmpeg, t_librosa, t_infer, n_chunks = await future
        t_queue = time.perf_counter() - t_queue_start

        total = time.perf_counter() - req_start
        rtf = t_infer / (n_samples / 16000) if n_samples else 0.0
        logger.info(
            "REQ DONE | session=%s  W%d  device=%s  chunks=%d  "
            "total=%.3fs  upload=%.3fs  save=%.3fs  ffmpeg=%.3fs  librosa=%.3fs  infer=%.3fs  rtf=%.3f",
            session_id[:8], w_id, w_device, n_chunks,
            total, t_upload, t_save, t_ffmpeg, t_librosa, t_infer, rtf,
        )

        return JSONResponse(content={
            "text": text,
            "worker_id": w_id,
            "device": w_device,
            "chunks": n_chunks,
            "timings": {
                "upload_sec": round(t_upload, 3),
                "save_sec": round(t_save, 3),
                "queue_wait_sec": round(t_queue - t_ffmpeg - t_librosa - t_infer, 3),
                "ffmpeg_sec": round(t_ffmpeg, 3),
                "librosa_sec": round(t_librosa, 3),
                "infer_sec": round(t_infer, 3),
                "total_sec": round(total, 3),
            },
            "infer_sec": round(t_infer, 3),
            "total_sec": round(total, 3),
            "rtf": round(rtf, 3),
        })

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("REQ ERROR | session=%s  err=%s", session_id[:8], exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Transcription failed. Check server logs for details.",
        )

    finally:
        for f in (temp_input, temp_wav):
            try:
                if os.path.exists(f):
                    os.remove(f)
            except OSError:
                pass
