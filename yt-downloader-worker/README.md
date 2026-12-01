# STW CUT — Dedicated YouTube Downloader Worker (Option A)

Standalone lightweight API service (`studio/yt_worker.py`) that runs on any Windows PC or unblocked server whose IP can reach YouTube. Your main STW CUT server sends YouTube links to this worker over Bearer-authenticated HTTP and streams back metadata, captions, audio, full video, or trimmed highlight slices.

---

## Files in This Folder

- `studio/yt_worker.py` — FastAPI server (`/healthz`, `/yt/info`, `/yt/words`, `/yt/audio`, `/yt/video`, `/yt/section`)
- `studio/media.py`, `studio/config.py`, `studio/__init__.py` — Core `yt-dlp` extraction & cleanup helpers
- `start.py` / `start.sh` / `start.bat` — One-command launchers (creates `.venv` + installs `requirements.txt` automatically)
- `Dockerfile` / `docker-compose.yml` — Ready-to-deploy container with `ffmpeg` + `deno`
- `.env.example` — Environment configuration template
- `requirements.txt` — Lightweight dependencies only (no GPU/ML/UI dependencies)

---

## 1. Configure Secret

Copy `.env.example` to `.env` in this folder and set a strong shared secret:

```env
PEAKCUT_YT_WORKER_TOKEN=your-long-random-secret-here
PEAKCUT_YT_WORKER_HOST=0.0.0.0
PEAKCUT_YT_WORKER_PORT=9100
```

*(Optional: drop a valid `cookies.txt` into this folder or `data/cookies.txt` if needed.)*

---

## 2. Start the Downloader Worker

### Windows PC
Double-click `start.bat` or run:
```powershell
.\start.bat
```

### Linux VPS / Server
Make sure `ffmpeg` is installed (`sudo apt install -y ffmpeg`), then run:
```bash
chmod +x start.sh
./start.sh
```

### Docker
```bash
docker compose up -d --build
```

Verify it is running:
```bash
curl http://127.0.0.1:9100/healthz
```

---

## 3. Connect Your Main STW CUT Server

In `.env` on your **main STW CUT server**:

```env
PEAKCUT_YT_WORKER_URL=http://<worker-ip-or-tunnel>:9100
PEAKCUT_YT_WORKER_TOKEN=your-long-random-secret-here
```

*(Recommended: connect the two machines privately via Tailscale or Cloudflare Tunnel instead of exposing port 9100 publicly, even though every `/yt/*` route requires your Bearer token.)*

Restart the main STW CUT server and run `python check_youtube.py` on the main server to test end-to-end.
