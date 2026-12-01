"""Dedicated YouTube download worker: a small stateless service for a machine that can reach YouTube cleanly
(e.g. a home PC or an unblocked VPS). The main STW CUT server sends YouTube links to this worker over HTTP
and streams back metadata, transcripts, audio, full videos, or trimmed clip sections.

Run with:  python -m studio.yt_worker
Settings:  PEAKCUT_YT_WORKER_TOKEN=<shared secret>
           PEAKCUT_YT_WORKER_PORT (9100), PEAKCUT_YT_WORKER_HOST (0.0.0.0)
           (Optionally PEAKCUT_YT_PROXY / PEAKCUT_YT_FORCE_IPV4 / cookies.txt on this worker)

It holds nothing permanently: no accounts, no database, and each downloaded temp folder is deleted as soon as
the file finishes streaming back to the main server."""
import hmac
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path

import anyio
import uvicorn
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from . import media

TOKEN = (os.environ.get("PEAKCUT_YT_WORKER_TOKEN") or os.environ.get("YT_WORKER_TOKEN") or "").strip()
PORT = int(os.environ.get("PEAKCUT_YT_WORKER_PORT", "9100"))
HOST = os.environ.get("PEAKCUT_YT_WORKER_HOST", "0.0.0.0")

# Prevent this worker from ever forwarding requests back to itself if .env contains PEAKCUT_YT_WORKER_URL.
media._FORCE_LOCAL = True

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
_stats = {"requests": 0, "files_sent": 0, "bytes_sent": 0, "errors": 0, "since": time.time()}
_slock = threading.Lock()


def _auth(request: Request):
    tok = (os.environ.get("PEAKCUT_YT_WORKER_TOKEN") or os.environ.get("YT_WORKER_TOKEN") or TOKEN).strip()
    if not tok or not hmac.compare_digest(request.headers.get("authorization", ""), "Bearer " + tok):
        raise HTTPException(401, "Unauthorized: invalid or missing worker token.")


def _check_url(url: str) -> str:
    u = str(url or "").strip()
    if not u or not media.site_allowed(u):
        raise HTTPException(400, "Only allowed video URLs can be fetched.")
    return u


def _bump(ok: bool = True, sent_bytes: int = 0):
    with _slock:
        _stats["requests"] += 1
        if not ok:
            _stats["errors"] += 1
        if sent_bytes > 0:
            _stats["files_sent"] += 1
            _stats["bytes_sent"] += int(sent_bytes)


def _error_response(exc: Exception):
    _bump(ok=False)
    if isinstance(exc, media.YouTubeBlocked):
        raise HTTPException(429, str(exc))
    raise HTTPException(502, str(exc)[-500:] or "YouTube worker download failed.")


@app.get("/healthz")
def healthz():
    try:
        import yt_dlp
        ver = yt_dlp.version.__version__
    except Exception:  # noqa: BLE001
        ver = "unknown"
    with _slock:
        s = dict(_stats)
    return {
        "ok": True,
        "yt_dlp": ver,
        "has_cookies": bool(media.cookies_file()),
        **s,
    }


@app.post("/yt/info")
async def yt_info(request: Request, body: dict = Body(...)):
    _auth(request)
    url = _check_url(body.get("url", ""))
    try:
        out = await anyio.to_thread.run_sync(media.info, url)
        _bump(ok=True)
        return out
    except Exception as e:  # noqa: BLE001
        _error_response(e)


@app.post("/yt/words")
async def yt_words(request: Request, body: dict = Body(...)):
    _auth(request)
    url = _check_url(body.get("url", ""))
    english = bool(body.get("english", False))
    try:
        if english:
            words = await anyio.to_thread.run_sync(media.youtube_english_words, url)
            _bump(ok=True)
            return {"words": words, "lang": "en"}
        res = await anyio.to_thread.run_sync(media.youtube_words, url)
        _bump(ok=True)
        if not res:
            return {"words": None, "lang": None}
        return {"words": res[0], "lang": res[1]}
    except Exception as e:  # noqa: BLE001
        _error_response(e)


def _cleanup_dir(d: Path):
    shutil.rmtree(d, ignore_errors=True)


@app.post("/yt/audio")
async def yt_audio(request: Request, body: dict = Body(...)):
    _auth(request)
    url = _check_url(body.get("url", ""))
    tmp = Path(tempfile.mkdtemp(prefix="ytw-a-")).resolve()
    try:
        path = await anyio.to_thread.run_sync(media.download_audio, url, tmp)
        size = path.stat().st_size
        _bump(ok=True, sent_bytes=size)
        return FileResponse(
            path,
            filename=path.name,
            media_type="application/octet-stream",
            headers={"X-Filename": path.name},
            background=BackgroundTask(_cleanup_dir, tmp),
        )
    except Exception as e:  # noqa: BLE001
        _cleanup_dir(tmp)
        _error_response(e)


@app.post("/yt/video")
async def yt_video(request: Request, body: dict = Body(...)):
    _auth(request)
    url = _check_url(body.get("url", ""))
    height = max(144, min(2160, int(body.get("height") or 720)))
    tmp = Path(tempfile.mkdtemp(prefix="ytw-v-")).resolve()
    try:
        path = await anyio.to_thread.run_sync(media.download, url, tmp, height)
        size = path.stat().st_size
        _bump(ok=True, sent_bytes=size)
        return FileResponse(
            path,
            filename=path.name,
            media_type="video/mp4",
            headers={"X-Filename": path.name},
            background=BackgroundTask(_cleanup_dir, tmp),
        )
    except Exception as e:  # noqa: BLE001
        _cleanup_dir(tmp)
        _error_response(e)


@app.post("/yt/section")
async def yt_section(request: Request, body: dict = Body(...)):
    _auth(request)
    url = _check_url(body.get("url", ""))
    start = max(0.0, float(body.get("start") or 0.0))
    end = max(start + 0.5, float(body.get("end") or (start + 10.0)))
    height = max(144, min(2160, int(body.get("height") or 720)))
    exact = bool(body.get("exact", False))
    tmp = Path(tempfile.mkdtemp(prefix="ytw-s-")).resolve()
    try:
        path = await anyio.to_thread.run_sync(media.download_section, url, tmp, "piece", start, end, height, exact)
        size = path.stat().st_size
        _bump(ok=True, sent_bytes=size)
        return FileResponse(
            path,
            filename=path.name,
            media_type="video/mp4",
            headers={"X-Filename": path.name},
            background=BackgroundTask(_cleanup_dir, tmp),
        )
    except Exception as e:  # noqa: BLE001
        _cleanup_dir(tmp)
        _error_response(e)


def main():
    if not (os.environ.get("PEAKCUT_YT_WORKER_TOKEN") or TOKEN):
        raise SystemExit("Set PEAKCUT_YT_WORKER_TOKEN: the YouTube downloader worker refuses to start without a shared secret.")
    print(f"STW CUT YouTube downloader worker ready on http://{HOST}:{PORT}", flush=True)
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
