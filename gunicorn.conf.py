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
