#!/usr/bin/env python3
"""Hugging Face Spaces [Gradio SDK] entrypoint for PeakCut (CPU-only, no GPU)."""
import io
import os
import platform
import shutil
import sqlite3
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _ensure_deno():
    """Ensure deno JS runtime is available for yt-dlp YouTube downloads."""
    bin_dir = ROOT / "bin"
    bin_dir.mkdir(exist_ok=True)
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
    if shutil.which("deno"):
        return
    if platform.system().lower() != "linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        return
    try:
        url = "https://github.com/denoland/deno/releases/latest/download/deno-x86_64-unknown-linux-gnu.zip"
        print("Downloading deno runtime for yt-dlp...", flush=True)
        with urllib.request.urlopen(url, timeout=60) as resp:
            data = resp.read()
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            zf.extract("deno", bin_dir)
        deno_path = bin_dir / "deno"
        os.chmod(deno_path, 0o755)
        print("Deno installed:", deno_path, flush=True)
    except Exception as exc:
        print(f"Deno optional download skipped: {exc}", flush=True)


def _pick_data_dir() -> Path:
    """Use mounted /data bucket if writable, otherwise fall back to ./data."""
    bucket = Path("/data")
    if bucket.is_dir():
        probe = bucket / ".peakcut-write-test"
        try:
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            print("Using persistent storage bucket at /data", flush=True)
            return bucket
        except Exception as exc:
            print(f"/data not writable ({exc}); falling back to local ./data", flush=True)
    local = ROOT / "data"
    local.mkdir(parents=True, exist_ok=True)
    return local


def _configure_sqlite_journal(data_dir: Path):
    """Bucket/FUSE mounts sometimes disallow SQLite WAL mmap; fall back to DELETE if needed."""
    if os.environ.get("PEAKCUT_SQLITE_JOURNAL"):
        return
    probe_db = data_dir / ".sqlite-wal-probe.db"
    try:
        conn = sqlite3.connect(str(probe_db), timeout=5)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE IF NOT EXISTS _t (x INT)")
        conn.commit()
        conn.close()
    except Exception as exc:
        print(f"SQLite WAL unsupported on {data_dir} ({exc}); using DELETE journal mode.", flush=True)
        os.environ["PEAKCUT_SQLITE_JOURNAL"] = "DELETE"
    finally:
        for ext in ("", "-wal", "-shm"):
            Path(str(probe_db) + ext).unlink(missing_ok=True)


def main():
    port = os.environ.get("PORT") or os.environ.get("GRADIO_SERVER_PORT") or "7860"
    data_dir = Path(os.environ["PEAKCUT_DATA"]) if os.environ.get("PEAKCUT_DATA") else _pick_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    _configure_sqlite_journal(data_dir)

    defaults = {
        "PEAKCUT_HOST": "0.0.0.0",
        "PEAKCUT_PORT": str(port),
        "PEAKCUT_DATA": str(data_dir),
        "PEAKCUT_TRUST_PROXY": "1",
        "PEAKCUT_ALLOW_ANY_HOST": "1",
        "PEAKCUT_JOB_WORKERS": "2",
        "PEAKCUT_MAX_LIVE": "1",
        "PEAKCUT_BUSY_CPU": "85",
        "PEAKCUT_MIN_FREE_RAM_GB": "1.5",
        "PYTHONUNBUFFERED": "1",
    }
    for k, v in defaults.items():
        os.environ.setdefault(k, v)

    _ensure_deno()

    from studio import server as peakcut_server
    import uvicorn

    uvicorn.run(
        peakcut_server.app,
        host="0.0.0.0",
        port=int(port),
        log_level="warning",
        backlog=4096,
        proxy_headers=True,
        forwarded_allow_ips="*",
    )


if __name__ == "__main__":
    main()
