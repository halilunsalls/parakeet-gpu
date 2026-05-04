# Parakeet STT — GPU Edition

GPU-accelerated Speech-to-Text API powered by **NeMo Parakeet TDT 0.6B** via ONNX Runtime + CUDA.

| Metric | CPU (c7a.2xlarge) | GPU (RTX 4090) |
|---|---|---|
| RTF | ~0.22 | ~0.01–0.02 |
| 3-min audio | ~40s | ~2–4s |

---

## Requirements

- NVIDIA GPU with CUDA 12.x drivers
- Docker (for container deploy) **or** Python 3.11 + ffmpeg (for bare-metal)
- `onnxruntime-gpu` — do **not** install alongside plain `onnxruntime`

---

## Option A — RunPod Deploy (Recommended)

### 1. Create Pod

- Go to [RunPod](https://runpod.io) → **Pods** → **Deploy**
- GPU: **RTX 4090** ($0.69/hr) or **RTX 4000 Ada** ($0.26/hr)
- Template: `RunPod PyTorch 2.x` (CUDA pre-installed)
- Persistent Volume: mount **20 GB** at `/root/.cache` (model cache)
- Expose HTTP port: **8000**

### 2. Clone & Configure

```bash
git clone https://github.com/<your-org>/parakeet-gpu.git /workspace/parakeet-gpu
cd /workspace/parakeet-gpu

cp .env.example .env
nano .env  # set API_KEYS at minimum
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> On RunPod's PyTorch template, CUDA is already present. `onnxruntime-gpu` will
> auto-detect `CUDAExecutionProvider`.

### 4. Start the Server

```bash
gunicorn -c gunicorn.conf.py app.main:app
```

First startup downloads the Parakeet model (~1.2 GB) from HuggingFace.
With a persistent volume this only happens once.

### 5. Access

RunPod provides a proxy URL for each exposed port:

```
https://<pod-id>-8000.proxy.runpod.net
```

Health check:
```bash
curl https://<pod-id>-8000.proxy.runpod.net/health
```

Transcribe:
```bash
curl -X POST https://<pod-id>-8000.proxy.runpod.net/transcribe \
  -H "X-API-Key: <your-key>" \
  -F "file=@audio.mp3"
```

---

## Option B — Docker Deploy

```bash
# Build
docker build -t parakeet-stt-gpu .

# Run (expose GPU, mount model cache volume)
docker run --gpus all \
  -p 8000:8000 \
  -v parakeet-model-cache:/app/.cache/huggingface \
  --env-file .env \
  parakeet-stt-gpu
```

---

## Option C — Bare Metal (Ubuntu + CUDA drivers)

```bash
# System deps
sudo apt install ffmpeg python3.11 python3-pip -y

# Python deps
pip install -r requirements.txt

# Configure
cp .env.example .env && nano .env

# Run
gunicorn -c gunicorn.conf.py app.main:app
```

---

## Configuration (.env)

| Variable | Default | Description |
|---|---|---|
| `NUM_WORKERS` | `1` | Inference workers (1 per GPU recommended) |
| `CUDA_DEVICE_ID` | `0` | GPU device index |
| `AUTH_ENABLED` | `true` | Enable API key auth |
| `API_KEYS` | *(empty)* | Comma-separated accepted keys |
| `MAX_UPLOAD_MB` | `200` | Max file upload size |
| `RATE_LIMIT_PER_MINUTE` | `60` | Requests per IP per minute |
| `DEBUG` | `false` | Enable `/docs` and `/redoc` |

---

## API

### `POST /transcribe`

**Headers:** `X-API-Key: <key>`  
**Body:** `multipart/form-data` with `file` field

**Response:**
```json
{
  "text": "Transcribed text here…",
  "worker_id": 0,
  "device": "NVIDIA GeForce RTX 4090",
  "chunks": 3,
  "infer_sec": 3.241,
  "total_sec": 3.812,
  "rtf": 0.018
}
```

### `GET /health`

```json
{ "status": "ready", "workers_ready": 1, "workers_expected": 1 }
```

### `GET /api/status`

```json
{
  "status": "ok",
  "cuda_available": true,
  "gpu": {
    "name": "NVIDIA GeForce RTX 4090",
    "vram_total_mb": 24564,
    "vram_used_mb": 2048,
    "utilization_pct": 12
  }
}
```

---

## Key Differences vs CPU Version

| | CPU (`parakeet-cpu`) | GPU (`parakeet-gpu`) |
|---|---|---|
| `onnxruntime` | `onnxruntime` | `onnxruntime-gpu` |
| Session provider | CPUExecutionProvider | CUDAExecutionProvider |
| Thread affinity | Per-core pinning | Not applicable |
| `NUM_WORKERS` default | 4 | 1 |
| Response `core` field | CPU core index | `device` (GPU name) |
| `MAX_UPLOAD_MB` default | 50 | 200 |
| `timeout` (gunicorn) | 300s | 600s |
