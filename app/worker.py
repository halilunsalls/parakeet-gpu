"""
Inference worker pool — GPU edition.

Key design choices vs CPU version:
- No CPU thread-affinity or BLAS thread caps.
- ort.InferenceSession is monkey-patched to inject CUDAExecutionProvider so
  onnx_asr automatically runs on GPU without any code changes to that library.
- NUM_WORKERS=1 is the recommended default; the GPU handles internal parallelism.
  Only increase if you have multiple physical GPUs.
- Each InferenceWorker still uses a dedicated single-thread ThreadPoolExecutor
  so inference never blocks the asyncio event loop.
- Warmup pass triggers CUDA JIT compilation before the first real request.

Chunking strategy (unchanged from CPU version):
- Audio duration measured via ffprobe after conversion.
- If duration > max_chunk_sec, ffmpeg silencedetect finds speech boundaries.
- Audio split into ≤ max_chunk_sec chunks at silence points (never mid-word).
- Each chunk transcribed independently; results joined with a space.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import re
import subprocess
import tempfile
import time
import wave

import librosa
import numpy as np

# ── ONNX monkey-patch: inject CUDA provider before onnx_asr import ────────────
import onnxruntime as ort

_OriginalInferenceSession = ort.InferenceSession

logger = logging.getLogger(__name__)

TEMP_DIR: str = tempfile.gettempdir()

_task_queue: asyncio.Queue = asyncio.Queue()
_workers: list[InferenceWorker] = []


def _get_gpu_name(device_id: int = 0) -> str:
    """Return GPU display name, e.g. 'NVIDIA GeForce RTX 4090'."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader,nounits",
             f"--id={device_id}"],
            capture_output=True, text=True, timeout=10,
        )
        name = result.stdout.strip()
        return name if name else f"cuda:{device_id}"
    except Exception:
        return f"cuda:{device_id}"


class GPUSession(_OriginalInferenceSession):
    """
    ort.InferenceSession subclass that routes inference to the CUDA device.
    Falls back to CPU if CUDA is unavailable (e.g. during local dev without GPU).

    Uses the explicit providers + provider_options split format required by
    onnxruntime >= 1.17 — mixing tuples and strings in a single providers list
    causes "Only string values for 'providers' are supported" errors.
    """

    def __init__(
        self,
        path_or_bytes: object,
        sess_options: object = None,
        providers: object = None,
        provider_options: object = None,  # accept and discard — we override
        **kwargs: object,
    ) -> None:
        from app.config import settings  # local import avoids circular at module load

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            gpu_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            gpu_provider_options = [{"device_id": settings.cuda_device_id}, {}]
            logger.debug("ONNX session → CUDAExecutionProvider (device %d)", settings.cuda_device_id)
        else:
            gpu_providers = ["CPUExecutionProvider"]
            gpu_provider_options = [{}]
            logger.warning("CUDAExecutionProvider not available — falling back to CPU")

        super().__init__(
            path_or_bytes,
            sess_options=opts,
            providers=gpu_providers,
            provider_options=gpu_provider_options,
            **kwargs,
        )


ort.InferenceSession = GPUSession  # type: ignore[assignment]

# ── Post-patch import (must come after the patch) ─────────────────────────────
import onnx_asr  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# Audio helpers
# ─────────────────────────────────────────────────────────────────────────────

def convert_to_wav(input_path: str, output_path: str) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-threads", "1",
            "-i", input_path,
            "-ar", "16000", "-ac", "1",
            output_path,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=120,
    )


def get_audio_duration(wav_path: str) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            wav_path,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    try:
        return float(result.stdout.strip())
    except (ValueError, AttributeError):
        return 0.0


def detect_silence_ends(wav_path: str, silence_db: str, silence_dur: float) -> list[float]:
    result = subprocess.run(
        [
            "ffmpeg", "-i", wav_path,
            "-af", f"silencedetect=n={silence_db}:d={silence_dur}",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = result.stderr + result.stdout
    ends = [float(m) for m in re.findall(r"silence_end:\s*([\d.]+)", output)]
    return sorted(ends)


def compute_chunk_boundaries(
    silence_ends: list[float],
    total_duration: float,
    max_chunk_sec: float,
) -> list[tuple[float, float]]:
    if total_duration <= max_chunk_sec:
        return [(0.0, total_duration)]

    chunks: list[tuple[float, float]] = []
    chunk_start = 0.0
    last_candidate: float | None = None

    for t in silence_ends:
        if t >= total_duration:
            break
        if t - chunk_start <= max_chunk_sec:
            last_candidate = t
        else:
            cut = last_candidate if last_candidate is not None else chunk_start + max_chunk_sec
            cut = min(cut, total_duration)
            chunks.append((chunk_start, cut))
            chunk_start = cut
            last_candidate = t if (t - chunk_start) <= max_chunk_sec else None

    if chunk_start < total_duration:
        chunks.append((chunk_start, total_duration))

    return chunks


def extract_chunk(wav_path: str, start: float, end: float, out_path: str) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-ss", str(start),
            "-t", str(end - start),
            "-i", wav_path,
            "-ar", "16000", "-ac", "1",
            out_path,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=120,
    )


# ─────────────────────────────────────────────────────────────────────────────
# InferenceWorker
# ─────────────────────────────────────────────────────────────────────────────

class InferenceWorker:
    def __init__(self, worker_id: int) -> None:
        self.worker_id = worker_id
        self.device: str = "cpu"  # updated after model load
        self.model: object = None
        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=f"infer_w{worker_id}",
        )

    def _load_model(self) -> object:
        logger.info("[W%d] Loading model…", self.worker_id)
        model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")
        # Detect which device the session ended up on
        available = ort.get_available_providers()
        self.device = _get_gpu_name() if "CUDAExecutionProvider" in available else "cpu"
        logger.info("[W%d] Model ready on %s", self.worker_id, self.device)
        return model

    def _warmup(self) -> None:
        """Run a silent 1-second audio through the model to trigger CUDA JIT."""
        wav_in = os.path.join(TEMP_DIR, f"stt_warmup_w{self.worker_id}.wav")
        wav_out = os.path.join(TEMP_DIR, f"stt_warmup_w{self.worker_id}_out.wav")
        with wave.open(wav_in, "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00" * 16000 * 2)
        try:
            self.inference_pipeline(wav_in, wav_out)
            logger.info("[W%d] Warmup complete", self.worker_id)
        finally:
            for f in (wav_in, wav_out):
                try:
                    os.remove(f)
                except OSError:
                    pass

    def _infer_waveform(self, waveform: np.ndarray) -> str:
        results = self.model.asr.recognize_batch(  # type: ignore[union-attr]
            np.expand_dims(waveform, 0),
            np.array([waveform.shape[0]], dtype=np.int64),
        )
        return next(iter(results)).text

    def inference_pipeline(
        self,
        temp_input: str,
        temp_wav: str,
    ) -> tuple[str, int, float, float, float, int]:
        """
        Full pipeline: ffmpeg → VAD chunking → librosa → ONNX (GPU) → joined text.

        Returns:
            (text, total_samples, t_ffmpeg, t_librosa, t_infer, num_chunks)
        """
        from app.config import settings

        t = time.perf_counter()
        convert_to_wav(temp_input, temp_wav)
        t_ffmpeg = time.perf_counter() - t

        duration = get_audio_duration(temp_wav)
        max_chunk = float(settings.max_chunk_sec)

        if duration > max_chunk:
            logger.info(
                "[W%d] Long audio %.1fs > %ds — running VAD chunking",
                self.worker_id, duration, settings.max_chunk_sec,
            )
            silence_ends = detect_silence_ends(
                temp_wav, settings.vad_silence_db, settings.vad_silence_dur
            )
            chunks = compute_chunk_boundaries(silence_ends, duration, max_chunk)
            logger.info("[W%d] %d chunks from VAD", self.worker_id, len(chunks))
        else:
            chunks = [(0.0, duration)]

        texts: list[str] = []
        total_samples = 0
        t_librosa_acc = 0.0
        t_infer_acc = 0.0
        num_chunks = len(chunks)

        for idx, (start, end) in enumerate(chunks):
            chunk_wav = os.path.join(
                TEMP_DIR, f"{os.path.basename(temp_wav)}_chunk{idx}.wav"
            )
            try:
                if num_chunks > 1:
                    extract_chunk(temp_wav, start, end, chunk_wav)
                    load_path = chunk_wav
                else:
                    load_path = temp_wav

                t = time.perf_counter()
                waveform, _ = librosa.load(load_path, sr=16000)
                t_librosa_acc += time.perf_counter() - t

                total_samples += int(waveform.shape[0])

                t = time.perf_counter()
                chunk_text = self._infer_waveform(waveform)
                t_infer_acc += time.perf_counter() - t

                texts.append(chunk_text.strip())
                logger.debug(
                    "[W%d] chunk %d/%d (%.1f-%.1fs) → %d chars",
                    self.worker_id, idx + 1, num_chunks, start, end, len(chunk_text),
                )
                del waveform

            finally:
                if num_chunks > 1:
                    try:
                        os.remove(chunk_wav)
                    except OSError:
                        pass

        full_text = " ".join(t for t in texts if t)
        return full_text, total_samples, t_ffmpeg, t_librosa_acc, t_infer_acc, num_chunks


# ─────────────────────────────────────────────────────────────────────────────
# Worker loop
# ─────────────────────────────────────────────────────────────────────────────

async def _worker_loop(worker: InferenceWorker) -> None:
    loop = asyncio.get_event_loop()
    logger.info("[W%d] Worker loop started (device: %s)", worker.worker_id, worker.device)

    while True:
        fut, temp_input, temp_wav, session_id = await _task_queue.get()
        logger.info("[W%d] Processing session=%s", worker.worker_id, session_id[:8])
        try:
            payload = await loop.run_in_executor(
                worker.executor,
                worker.inference_pipeline,
                temp_input,
                temp_wav,
            )
            w_id, w_device = worker.worker_id, worker.device
            text, n_samples, t_ffmpeg, t_librosa, t_infer, n_chunks = payload
            logger.info(
                "[W%d] Done session=%s  device=%s  chunks=%d  ffmpeg=%.3fs  librosa=%.3fs  infer=%.3fs",
                worker.worker_id, session_id[:8], w_device, n_chunks, t_ffmpeg, t_librosa, t_infer,
            )
            if not fut.done():
                fut.set_result((w_id, w_device, text, n_samples, t_ffmpeg, t_librosa, t_infer, n_chunks))
        except Exception as exc:
            logger.error("[W%d] Error session=%s: %s", worker.worker_id, session_id[:8], exc)
            if not fut.done():
                fut.set_exception(exc)


# ─────────────────────────────────────────────────────────────────────────────
# Public interface
# ─────────────────────────────────────────────────────────────────────────────

def get_workers() -> list[InferenceWorker]:
    return _workers


def get_task_queue() -> asyncio.Queue:
    return _task_queue


async def initialize_workers(num_workers: int) -> None:
    global _workers
    t0 = time.perf_counter()
    loop = asyncio.get_event_loop()
    logger.info("Initializing %d GPU inference worker(s)…", num_workers)

    for i in range(num_workers):
        worker = InferenceWorker(i)

        t = time.perf_counter()
        worker.model = await loop.run_in_executor(worker.executor, worker._load_model)
        logger.info("[W%d] Model loaded in %.2fs on %s", i, time.perf_counter() - t, worker.device)

        t = time.perf_counter()
        await loop.run_in_executor(worker.executor, worker._warmup)
        logger.info("[W%d] Warmup done in %.2fs", i, time.perf_counter() - t)

        _workers.append(worker)
        asyncio.create_task(_worker_loop(worker))

    logger.info("All workers ready — startup total: %.2fs", time.perf_counter() - t0)


async def shutdown_workers() -> None:
    for w in _workers:
        w.executor.shutdown(wait=False)
    logger.info("Worker executors shut down")
