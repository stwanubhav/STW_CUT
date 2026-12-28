#!/usr/bin/env python3
"""Test script to check if this server can download YouTube videos with yt-dlp.

Usage:
  python check_youtube.py [YOUTUBE_URL]
"""
import os
import sys
from pathlib import Path

# Short 18-second first YouTube video ever (Me at the zoo) for quick testing
DEFAULT_URL = "https://www.youtube.com/watch?v=jNQXAC9IVRw"


def find_cookies() -> Path | None:
    root = Path(__file__).resolve().parent
    for name in ("cookies.txt", "youtube-cookies.txt", "youtube_cookies.txt"):
        for folder in (root, root / "data"):
            cand = folder / name
            if cand.is_file() and cand.stat().st_size > 0:
                return cand
    if os.environ.get("STWCUT_YT_COOKIES"):
        p = Path(os.environ["STWCUT_YT_COOKIES"])
        if p.is_file() and p.stat().st_size > 0:
            return p
    return None


def _ensure_deno():
    root = Path(__file__).resolve().parent
    bin_dir = root / 'bin'
    bin_dir.mkdir(exist_ok=True)
    os.environ['PATH'] = str(bin_dir) + os.pathsep + os.environ.get('PATH', '')
    import shutil
    if shutil.which('deno') or shutil.which('node'):
        return
    import platform
    if platform.system().lower() != 'linux' or platform.machine().lower() not in ('x86_64', 'amd64'):
        return
    try:
        import io, urllib.request, zipfile
        url = 'https://github.com/denoland/deno/releases/latest/download/deno-x86_64-unknown-linux-gnu.zip'
        print('Downloading Deno JS runtime for YouTube n-challenge solving...', flush=True)
        with urllib.request.urlopen(url, timeout=60) as resp:
            data = resp.read()
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            zf.extract('deno', bin_dir)
        deno_path = bin_dir / 'deno'
        os.chmod(deno_path, 0o755)
        print(f'Deno installed to {deno_path}', flush=True)
    except Exception as exc:
        print(f'Deno optional download skipped: {exc}', flush=True)


def _load_dotenv():
    env_file = Path(__file__).resolve().parent / ".env"
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main():
    _load_dotenv()
    _ensure_deno()
    url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL

    print("=" * 66)
    print("  STW CUT YouTube Download Test")
    print("=" * 66)
    print(f"Target URL: {url}\n")

    worker_url = (os.environ.get("STWCUT_YT_WORKER_URL") or "").strip().rstrip("/")
    worker_tok = (os.environ.get("STWCUT_YT_WORKER_TOKEN") or "").strip()
    if worker_url:
        print(f"[OK] Checking configured YouTube worker: {worker_url}")
        import httpx
        headers = {"Authorization": f"Bearer {worker_tok}"} if worker_tok else {}
        worker_ok = False
        try:
            hz = httpx.get(worker_url + "/healthz", timeout=10.0).json()
            print(f"[OK] Worker healthz: {hz}")
            info = httpx.post(worker_url + "/yt/info", json={"url": url}, headers=headers, timeout=45.0)
            if info.status_code >= 400:
                detail = ""
                try:
                    detail = info.json().get("detail", "")
                except Exception:
                    detail = info.text[:300]
                print(f"[FAIL] Remote worker returned HTTP {info.status_code}: {detail}")
                if not hz.get("has_cookies"):
                    print("       -> Worker has has_cookies=False and YouTube blocked its IP.")
                    print("          Add a valid cookies.txt (or STWCUT_YT_PROXY) on the worker host.")
            else:
                meta = info.json()
                print(f"[SUCCESS] Worker fetched metadata: {meta.get('title')} ({meta.get('duration')}s)")
                aud = httpx.post(worker_url + "/yt/audio", json={"url": url}, headers=headers, timeout=120.0)
                aud.raise_for_status()
                print(f"[SUCCESS] Worker streamed audio: {aud.headers.get('x-filename')} ({len(aud.content) / 1024:.1f} KB)")
                print("\nRESULT: REMOTE YOUTUBE WORKER LINK IS WORKING!")
                worker_ok = True
        except Exception as exc:
            print(f"[FAIL] Remote YouTube worker check failed: {exc}")
        if worker_ok:
            return
        print("\n--- Testing direct local yt-dlp fallback on THIS machine ---")

    # 1. Check yt-dlp library
    try:
        import yt_dlp
        print(f"[OK] yt-dlp is installed (version: {yt_dlp.version.__version__})")
    except ImportError:
        print("[FAIL] yt-dlp is not installed! Run: pip install yt-dlp")
        sys.exit(1)

    # 2. Check cookies
    cookies = find_cookies()
    if cookies:
        print(f"[OK] Using cookies file: {cookies} ({cookies.stat().st_size} bytes)")
    else:
        print("[INFO] No cookies.txt found (testing direct connection without cookies)")

    ydl_opts = {
        "quiet": False,
        "no_warnings": False,
        "extract_flat": False,
        "socket_timeout": 15,
        "remote_components": ["ejs:github"],
    }
    proxy = (os.environ.get("STWCUT_YT_PROXY") or os.environ.get("YT_PROXY") or "").strip()
    if proxy:
        ydl_opts["proxy"] = proxy
        print(f"[OK] Using proxy: {proxy}")
    if cookies:
        ydl_opts["cookiefile"] = str(cookies)

    # 3. Test Extracting Metadata (and diagnose 403 / stale cookies / IPv6 automatically)
    print("\n--- Step 1: Testing Metadata Extraction ---")
    info = None
    active_opts = dict(ydl_opts)
    try:
        with yt_dlp.YoutubeDL(active_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:
        msg = str(exc)
        print(f"[WARN] Primary check failed: {msg}")
        if cookies:
            print("\n--- Step 1b: Testing IPv4 + fallback clients (with cookies) ---")
            alt_opts = {**ydl_opts, "source_address": "0.0.0.0",
                        "extractor_args": {"youtube": {"player_client": ["mweb", "tv_simply", "web_safari", "web"]}}}
            try:
                with yt_dlp.YoutubeDL(alt_opts) as ydl:
                    info = ydl.extract_info(url, download=False)
                active_opts = alt_opts
                print("[OK] Fallback clients + IPv4 succeeded with cookies!")
            except Exception as e2:
                print(f"[WARN] With cookies fallback also failed: {e2}")
        if info is None:
            print("\n--- Step 1c: Testing IPv4 + android_vr WITHOUT cookies ---")
            nocookie_opts = {k: v for k, v in ydl_opts.items() if k != "cookiefile"}
            nocookie_opts.update(
                source_address="0.0.0.0",
                extractor_args={"youtube": {"player_client": ["android_vr", "web_safari", "tv_simply", "web"]}},
            )
            try:
                with yt_dlp.YoutubeDL(nocookie_opts) as ydl:
                    info = ydl.extract_info(url, download=False)
                active_opts = nocookie_opts
                if cookies:
                    print("[DIAGNOSIS] Works WITHOUT your cookies.txt -> your /data/cookies.txt is expired, incomplete, or rotated!")
                    print("            Remove or re-export cookies.txt cleanly using an Incognito browser window.")
            except Exception as e3:
                print(f"[FAIL] Could not fetch video info: {e3}")
                if "403" in msg or "403" in str(e3) or "no video formats" in (msg + str(e3)).lower():
                    print("\n" + "!" * 66)
                    print("  YOUTUBE RETURNED 403 FORBIDDEN ON PLAYER API FROM THIS SERVER IP.")
                    print("  Common causes & fixes:")
                    print("  1) Stale/partial cookies.txt (yours is " + (f"{cookies.stat().st_size} bytes" if cookies else "missing") + "):")
                    print("     - Open a fresh Incognito/Private browser window")
                    print("     - Log into YouTube, visit youtube.com, export ALL cookies as cookies.txt")
                    print("     - Close the Incognito window IMMEDIATELY so Google does not rotate them")
                    print("     - Upload the new cookies.txt in Settings -> YouTube cookies")
                    print("  2) Datacenter IP hard-blocked by YouTube:")
                    print("     - Set STWCUT_YT_PROXY=http://user:pass@host:port in .env (residential proxy)")
                    print("     - Or install a PO-token provider plugin for yt-dlp on this server.")
                    print("!" * 66)
                elif "bot" in msg.lower() or "sign in" in msg.lower() or "429" in msg:
                    print("\n" + "!" * 66)
                    print("  YOUTUBE IS BLOCKING THIS SERVER IP ('Sign in to confirm you're not a bot')")
                    print("  Solution: Upload fresh cookies.txt under Settings -> YouTube cookies.")
                    print("!" * 66)
                sys.exit(1)
    title = info.get("title", "Unknown")
    uploader = info.get("uploader", "Unknown")
    duration = info.get("duration", 0)
    print(f"[SUCCESS] Video found!")
    print(f"  Title:    {title}")
    print(f"  Channel:  {uploader}")
    print(f"  Duration: {duration} seconds")

    # 4. Test Downloading a Small Audio Segment
    print("\n--- Step 2: Testing Video/Audio Download ---")
    test_output = Path(__file__).resolve().parent / "test_download.%(ext)s"
    dl_opts = {
        **active_opts,
        "format": "ba/b[height<=360]/b",
        "outtmpl": str(test_output),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }

    try:
        with yt_dlp.YoutubeDL(dl_opts) as ydl:
            ydl.download([url])

        downloaded_files = list(Path(__file__).resolve().parent.glob("test_download.*"))
        if downloaded_files:
            target = downloaded_files[0]
            size_mb = target.stat().st_size / (1024 * 1024)
            print(f"[SUCCESS] Successfully downloaded media stream!")
            print(f"  Saved file: {target.name} ({size_mb:.2f} MB)")
            # Clean up test file
            target.unlink(missing_ok=True)
            print("  Cleaned up temporary test file.")
        else:
            print("[WARNING] Download completed but output file not found.")

        print("\n" + "=" * 66)
        print("  RESULT: YOUR SERVER CAN DOWNLOAD YOUTUBE VIDEOS SUCCESSFULLY!")
        print("=" * 66)
    except Exception as exc:
        msg = str(exc)
        print(f"[FAIL] Media download failed: {msg}")
        if "bot" in msg.lower() or "sign in" in msg.lower() or "429" in msg:
            print("\n" + "!" * 66)
            print("  YOUTUBE IS BLOCKING MEDIA DOWNLOAD FROM THIS SERVER IP.")
            print("  Solution: Add cookies.txt in STW Cut Settings -> YouTube cookies.")
            print("!" * 66)
        sys.exit(1)


if __name__ == "__main__":
    main()
