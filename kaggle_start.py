#!/usr/bin/env python3
"""Run PeakCut on Kaggle (CPU or GPU) with a free, public Cloudflare Tunnel.

Usage in a Kaggle Notebook code cell:
    !python kaggle_start.py
"""
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLOUDFLARED_BIN = ROOT / ("cloudflared.exe" if os.name == "nt" else "cloudflared")
PORT = int(os.environ.get("PEAKCUT_PORT") or 8765)


def check_internet() -> bool:
    """Verifies that the Kaggle notebook has Internet enabled."""
    for url in ("https://www.google.com", "https://github.com", "https://pypi.org"):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 PeakCut-Check"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status in (200, 301, 302):
                    return True
        except Exception:
            continue
    return False


def ensure_cloudflared() -> Path:
    """Download cloudflared binary if not present."""
    if CLOUDFLARED_BIN.is_file():
        if os.name != "nt":
            CLOUDFLARED_BIN.chmod(0o755)
        return CLOUDFLARED_BIN

    which_bin = shutil.which("cloudflared")
    if which_bin:
        return Path(which_bin)

    system = platform.system().lower()
    machine = platform.machine().lower()

    if "linux" in system:
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
        if "arm" in machine or "aarch64" in machine:
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64"
    elif "darwin" in system:
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-amd64"
    elif "windows" in system:
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
    else:
        raise RuntimeError(f"Unsupported OS: {system} {machine}")

    print(f"Downloading Cloudflare Tunnel binary ({url.split('/')[-1]})...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 PeakCut-Installer"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(CLOUDFLARED_BIN, "wb") as f:
        shutil.copyfileobj(resp, f)

    if os.name != "nt":
        CLOUDFLARED_BIN.chmod(0o755)

    print("Cloudflare Tunnel binary ready.", flush=True)
    return CLOUDFLARED_BIN


def setup_env():
    """Configure environment variables for Kaggle."""
    os.environ["PEAKCUT_HOST"] = "127.0.0.1"
    os.environ["PEAKCUT_PORT"] = str(PORT)
    os.environ["PEAKCUT_ALLOW_ANY_HOST"] = "1"
    os.environ["PEAKCUT_TRUST_PROXY"] = "1"
    os.environ["PEAKCUT_CLIENT_IP_HEADER"] = "CF-Connecting-IP"
    if os.path.exists("/kaggle/working"):
        data_dir = Path("/kaggle/working/peakcut_data")
        data_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("PEAKCUT_DATA", str(data_dir))
    os.environ.setdefault("PEAKCUT_JOB_WORKERS", str(max(2, min(4, os.cpu_count() or 4))))


def display_url(url: str):
    """Print and display the public link for Kaggle."""
    border = "=" * 66
    print("\n" + border, flush=True)
    print("  PEAKCUT IS RUNNING ON KAGGLE!", flush=True)
    print(f"  Public Web URL: {url}", flush=True)
    print(f"  Local Port:     http://127.0.0.1:{PORT}", flush=True)
    print(border + "\n", flush=True)

    try:
        from IPython.display import HTML, display
        display(HTML(f"""
        <div style="padding:16px 20px;border-radius:12px;background:#FFF6F0;border:2px solid #FF8B33;margin:16px 0;font-family:sans-serif;">
            <div style="font-size:18px;font-weight:bold;color:#2D1C13;margin-bottom:8px;">
                🚀 PeakCut is Live on Kaggle!
            </div>
            <div style="font-size:14px;color:#5E3A2A;margin-bottom:12px;">
                Click the button below to open the studio in a new tab:
            </div>
            <a href="{url}" target="_blank" rel="noopener" style="display:inline-block;padding:10px 22px;background:#FF8B33;color:#ffffff;text-decoration:none;border-radius:8px;font-weight:bold;font-size:15px;">
                Open PeakCut Studio →
            </a>
            <div style="font-size:12px;color:#8E5E48;margin-top:10px;">
                Note: Keep this Kaggle notebook running while you work.
            </div>
        </div>
        """))
    except Exception:
        pass


def main():
    os.chdir(ROOT)

    print("Checking Kaggle environment...", flush=True)
    if not check_internet():
        print("\n" + "!" * 66)
        print("WARNING: Could not connect to external sites.")
        print("Please ensure Internet is ON in the notebook Settings menu.")
        print("!" * 66 + "\n", flush=True)

    cf_bin = ensure_cloudflared()
    setup_env()

    # Pre-download speech model if needed
    try:
        from studio import fetch_model
        if not fetch_model.ready("en"):
            print("Downloading English speech model (~480 MB, one time)...", flush=True)
            fetch_model.fetch("en")
            print("Speech model ready.", flush=True)
    except Exception as e:
        print(f"Model check notice: {e}", flush=True)

    print(f"Starting PeakCut server on 127.0.0.1:{PORT}...", flush=True)
    server_proc = subprocess.Popen(
        [sys.executable, "-m", "studio.server"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=ROOT
    )

    time.sleep(2)

    print("Establishing Cloudflare Tunnel...", flush=True)
    tunnel_proc = subprocess.Popen(
        [str(cf_bin), "tunnel", "--url", f"http://127.0.0.1:{PORT}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=ROOT
    )

    tunnel_url = None
    for line in tunnel_proc.stdout:
        m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
        if m:
            tunnel_url = m.group(0)
            break
        if "error" in line.lower() or "failed" in line.lower():
            print(f"Tunnel notice: {line.strip()}", flush=True)

    if not tunnel_url:
        print("Failed to get Cloudflare tunnel URL.", flush=True)
        server_proc.terminate()
        tunnel_proc.terminate()
        sys.exit(1)

    display_url(tunnel_url)

    def shutdown(sig, frame):
        print("\nShutting down PeakCut and Cloudflare tunnel...", flush=True)
        server_proc.terminate()
        tunnel_proc.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # Stream server output
    try:
        for line in server_proc.stdout:
            print(line, end="", flush=True)
    except KeyboardInterrupt:
        shutdown(None, None)


if __name__ == "__main__":
    main()
