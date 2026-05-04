"""
Gunicorn production config — GPU edition.

One Gunicorn process is intentional: the GPU model is loaded once in-process.
Concurrency is handled by NUM_WORKERS asyncio workers via asyncio.Queue.

Usage (TCP):
  gunicorn -c gunicorn.conf.py app.main:app

Usage (Unix socket, behind Nginx):
  BIND="unix:/run/stt/app.sock" gunicorn -c gunicorn.conf.py app.main:app
"""
import os

# Make pip-installed nvidia-cudnn-cu12 visible to onnxruntime-gpu.
# When cuDNN is installed via pip (not system), its shared libraries live inside
# the dist-packages/nvidia tree and are not on the default LD_LIBRARY_PATH.
_cudnn_lib = "/usr/local/lib/python3.11/dist-packages/nvidia/cudnn/lib"
if os.path.isdir(_cudnn_lib):
    os.environ["LD_LIBRARY_PATH"] = (
        _cudnn_lib + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    )

bind             = os.environ.get("BIND", "0.0.0.0:8000")
worker_class     = "uvicorn.workers.UvicornWorker"
workers          = 1          # single process — GPU model is not fork-safe
timeout          = 600        # long audio files can take several minutes
graceful_timeout = 30
keepalive        = 5
accesslog        = "-"
errorlog         = "-"
loglevel         = os.environ.get("LOG_LEVEL", "info").lower()


def worker_exit(server: object, worker: object) -> None:  # type: ignore[type-arg]
    server.log.warning(f"[MASTER] worker_exit → PID {worker.pid}")  # type: ignore[union-attr]
