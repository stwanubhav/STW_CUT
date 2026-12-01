#!/usr/bin/env python3
"""Launcher for STW CUT's standalone YouTube Downloader Worker (Option A).

Loads `.env` if present, downloads the Deno JS runtime on Linux x86_64 if missing
(needed by yt-dlp for YouTube n-challenge solving), then starts `studio.yt_worker`.
"""
import io
import os
import platform
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _load_dotenv():
    f = ROOT / ".env"
    if not f.is_file():
        return
    for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _ensure_deno():
    bin_dir = ROOT / "bin"
    bin_dir.mkdir(exist_ok=True)
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
    if shutil.which("deno") or shutil.which("node"):
        return
    if platform.system().lower() != "linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        return
    try:
        url = "https://github.com/denoland/deno/releases/latest/download/deno-x86_64-unknown-linux-gnu.zip"
        print("Downloading Deno JS runtime for YouTube extraction...", flush=True)
        with urllib.request.urlopen(url, timeout=60) as resp:
            data = resp.read()
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            zf.extract("deno", bin_dir)
        deno_path = bin_dir / "deno"
        os.chmod(deno_path, 0o755)
        print(f"Deno installed to {deno_path}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"Deno optional download skipped: {exc}", flush=True)


def main():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    _load_dotenv()
    _ensure_deno()
    if not shutil.which("ffmpeg"):
        print("[WARNING] ffmpeg not found in PATH. Video/audio merging requires ffmpeg.", flush=True)
    from studio import yt_worker
    yt_worker.main()


if __name__ == "__main__":
    main()
