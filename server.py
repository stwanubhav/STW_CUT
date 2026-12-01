#!/usr/bin/env python3
"""PeakCut 24x7 Production Server Orchestrator.

Configured for: http://195.123.189.237:25812
Usage:
  python server.py
  (or ./start.sh or python start.py)
"""
import hashlib
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = Path(sys.executable)

# Ensure temporary directories use local disk (avoid small container /tmp tmpfs limits)
local_tmp = ROOT / '.tmp'
local_cache = ROOT / '.cache'
local_tmp.mkdir(parents=True, exist_ok=True)
local_cache.mkdir(parents=True, exist_ok=True)
os.environ['TMPDIR'] = str(local_tmp)
os.environ['TEMP'] = str(local_tmp)
os.environ['TMP'] = str(local_tmp)

# Ensure user-installed scripts (~/.local/bin) and site-packages are in PATH and sys.path
user_bin = Path.home() / '.local/bin'
os.environ['PATH'] = str(user_bin) + os.pathsep + str(ROOT / 'bin') + os.pathsep + os.environ.get('PATH', '')
try:
    import site
    user_site = site.getusersitepackages()
    if user_site and user_site not in sys.path:
        sys.path.insert(0, user_site)
except Exception:
    pass


def run(args, **kwargs):
    return subprocess.run([str(x) for x in args], check=True, **kwargs)


def configure():
    os.chdir(ROOT)
    dotenv = ROOT / '.env'
    if dotenv.is_file():
        for line in dotenv.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

    server_ip = os.environ.get('PEAKCUT_SERVER_IP', '195.123.189.237')
    port = os.environ.get('PEAKCUT_PORT') or os.environ.get('SERVER_PORT') or os.environ.get('PORT') or '25812'
    if not port.isdecimal() or not 1 <= int(port) <= 65535:
        port = '25812'
    os.environ['PEAKCUT_PORT'] = port

    public_url = os.environ.get('PEAKCUT_PUBLIC_URL') or f'http://{server_ip}:{port}'
    os.environ['PEAKCUT_PUBLIC_URL'] = public_url

    for key, value in {
        'PEAKCUT_HOST': '0.0.0.0',
        'PEAKCUT_ALLOW_ANY_HOST': '1',
        'PEAKCUT_ACCOUNTS': '0',
        'PEAKCUT_JOB_WORKERS': '2',
        'PEAKCUT_MAX_LIVE': '2',
        'PEAKCUT_MAX_LIVE_PER_USER': '2',
        'PEAKCUT_MAX_JOBS_PER_USER': '4',
        'PEAKCUT_MAX_UPLOAD_MB': '2048',
        'PEAKCUT_MAX_VIDEO_HOURS': '0',
        'PEAKCUT_MAX_LIVE_HOURS': '0',
        'PEAKCUT_MAX_USER_GB': '0',
        'PEAKCUT_AUTO_RESTART': '1',
        'PEAKCUT_CLOUDFLARE_TUNNEL': '0',
        'PYTHONUNBUFFERED': '1',
        'PIP_DISABLE_PIP_VERSION_CHECK': '1',
    }.items():
        os.environ.setdefault(key, value)

    # Keep temporary files inside the project directory
    tmp = ROOT / '.peakcut-tmp'
    tmp.mkdir(exist_ok=True)
    os.environ['TMPDIR'] = str(tmp)


def _packages_ready():
    try:
        import fastapi, httpx, numpy, soundfile, sqlalchemy, uvicorn, yt_dlp
        from PIL import Image
        return True
    except ImportError:
        return False


def install_requirements():
    requirements = ROOT / 'requirements.txt'
    if not requirements.is_file() or not (ROOT / 'studio/server.py').is_file():
        raise RuntimeError('Place server.py in the project folder beside requirements.txt and studio/.')

    if _packages_ready():
        print('All Python dependencies are already installed.', flush=True)
        return

    print('Installing Python dependencies directly (no venv)...', flush=True)

    # 1. Upgrade pip, setuptools, wheel to support modern binary wheels
    for flags in [['--break-system-packages'], []]:
        try:
            cmd = [sys.executable, '-m', 'pip', 'install', '--quiet', '--upgrade'] + flags + ['pip', 'setuptools', 'wheel']
            subprocess.run(cmd, check=False, timeout=60)
            break
        except Exception:
            pass

    # 2. Install requirements with binary preference and local cache
    success = False
    pip_env = dict(os.environ,
                   TMPDIR=str(local_tmp),
                   TEMP=str(local_tmp),
                   TMP=str(local_tmp))
    for flags in [['--break-system-packages'], []]:
        try:
            cmd = [sys.executable, '-m', 'pip', 'install',
                   '--cache-dir', str(local_cache),
                   '--prefer-binary',
                   '--no-warn-script-location'] + flags + ['-r', str(requirements)]
            res = subprocess.run(cmd, env=pip_env)
            if res.returncode == 0:
                success = True
                break
        except Exception as exc:
            print(f'Install attempt error: {exc}', flush=True)

    if not success and not _packages_ready():
        raise RuntimeError('Dependency installation failed. Check logs above.')

    print('Python dependencies successfully installed.', flush=True)


def _ensure_deno():
    """Ensure deno JS runtime is available for yt-dlp YouTube challenge solving."""
    bin_dir = ROOT / 'bin'
    bin_dir.mkdir(exist_ok=True)
    os.environ['PATH'] = str(bin_dir) + os.pathsep + os.environ.get('PATH', '')
    if shutil.which('deno') or shutil.which('node'):
        return
    if platform.system().lower() != 'linux' or platform.machine().lower() not in ('x86_64', 'amd64'):
        return
    try:
        url = 'https://github.com/denoland/deno/releases/latest/download/deno-x86_64-unknown-linux-gnu.zip'
        print('Downloading Deno JS runtime for YouTube extraction...', flush=True)
        import io, zipfile
        with urllib.request.urlopen(url, timeout=60) as resp:
            data = resp.read()
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            zf.extract('deno', bin_dir)
        deno_path = bin_dir / 'deno'
        os.chmod(deno_path, 0o755)
        print(f'Deno installed to {deno_path} for YouTube challenge solver.', flush=True)
    except Exception as exc:
        print(f'Deno optional download skipped: {exc}', flush=True)


def video_tools():
    for path in (ROOT / 'bin', ROOT / 'ffmpeg/bin', ROOT):
        os.environ['PATH'] = str(path) + os.pathsep + os.environ.get('PATH', '')
    if os.environ.get('PEAKCUT_FFMPEG_DIR'):
        os.environ['PATH'] = os.environ['PEAKCUT_FFMPEG_DIR'] + os.pathsep + os.environ['PATH']

    _ensure_deno()

    missing = [x for x in ('ffmpeg', 'ffprobe') if not shutil.which(x)]
    if missing and hasattr(os, 'geteuid') and os.geteuid() == 0 and shutil.which('apt-get'):
        print('Installing system FFmpeg via apt-get...', flush=True)
        try:
            env = dict(os.environ, DEBIAN_FRONTEND='noninteractive')
            run(['apt-get', 'update'], env=env)
            run(['apt-get', 'install', '-y', '--no-install-recommends', 'ffmpeg', 'ca-certificates'], env=env)
            missing = [x for x in ('ffmpeg', 'ffprobe') if not shutil.which(x)]
        except Exception as e:
            print(f'apt-get notice: {e}', flush=True)

    if missing:
        msg = (
            f"Missing {', '.join(missing)}.\n"
            "Please ensure FFmpeg is installed:\n"
            "  - Ubuntu/Debian: sudo apt update && sudo apt install -y ffmpeg\n"
            "  - CentOS/RHEL:   sudo yum install -y ffmpeg\n"
            "  - Or place ffmpeg and ffprobe executables into the 'bin/' folder."
        )
        print(f"\n[WARNING] {msg}\n", flush=True)
    else:
        print("FFmpeg and ffprobe found.", flush=True)


def _wait_for_port(port, timeout=120):
    import socket
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=2):
                return True
        except OSError:
            time.sleep(1)
    return False


def _cloudflared_path():
    exe = 'cloudflared.exe' if os.name == 'nt' else 'cloudflared'
    p = ROOT / 'bin' / exe
    if p.is_file():
        return p
    found = shutil.which('cloudflared')
    if found:
        return Path(found)
    return p


def _download_cloudflared(path):
    base = 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-'
    if os.name == 'nt':
        url = base + 'windows-amd64.exe'
    else:
        bits = 'amd64' if platform.machine().lower() in ('amd64', 'x86_64') else 'arm64'
        url = base + (f'linux-{bits}' if sys.platform.startswith('linux') else f'darwin-{bits}')
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f'Downloading Cloudflare tunnel tool ({url})...', flush=True)
    urllib.request.urlretrieve(url, path)
    if os.name != 'nt':
        os.chmod(path, 0o755)
    return path


def cloudflare_tunnel(port):
    """Optional Cloudflare tunnel runner."""
    try:
        cloudflared = _cloudflared_path()
        if not cloudflared.is_file():
            cloudflared = _download_cloudflared(cloudflared)

        cmd = [str(cloudflared), 'tunnel', '--url', f'http://127.0.0.1:{port}']
        flags = 0
        if os.name == 'nt':
            flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, creationflags=flags, start_new_session=(os.name != 'nt'))

        lines = []

        def _reader():
            for line in proc.stdout:
                lines.append(line.rstrip())

        threading.Thread(target=_reader, daemon=True).start()

        pattern = re.compile(r'https://[a-z0-9-]+\.trycloudflare\.com')
        url = None
        deadline = time.time() + 60
        while time.time() < deadline:
            for ln in lines:
                m = pattern.search(ln)
                if m:
                    url = m.group(0)
                    break
            if url:
                break
            time.sleep(0.3)

        if url:
            print(f'Cloudflare Tunnel URL: {url}', flush=True)
        return proc, url
    except Exception as exc:
        print(f'Note: Cloudflare tunnel could not start: {exc}', flush=True)
        return None, None


def main():
    if sys.version_info < (3, 10):
        raise RuntimeError('PeakCut needs Python 3.10 or newer.')

    configure()

    # Prevent concurrent duplicate startup processes
    if os.name == 'posix':
        try:
            import fcntl
            lock = (ROOT / '.peakcut-start.lock').open('a')
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.set_inheritable(lock.fileno(), True)
        except Exception:
            pass

    video_tools()
    install_requirements()

    port = int(os.environ.get('PEAKCUT_PORT', '25812'))
    public_url = os.environ.get('PEAKCUT_PUBLIC_URL', f'http://195.123.189.237:{port}')
    env = dict(os.environ,
               PEAKCUT_HOST='0.0.0.0',
               PEAKCUT_PORT=str(port),
               PEAKCUT_PUBLIC_URL=public_url,
               PEAKCUT_ALLOW_ANY_HOST='1')

    # Pre-download English speech model if needed
    try:
        from studio import fetch_model
        if not fetch_model.ready('en'):
            print('Downloading English speech model (about 480 MB, one time)...', flush=True)
            fetch_model.fetch('en')
            print('English speech model ready.', flush=True)
    except Exception as e:
        print(f'Model check: {e}', flush=True)

    # Optional Cloudflare tunnel
    tunnel = None
    if os.environ.get('PEAKCUT_CLOUDFLARE_TUNNEL', '0') == '1':
        tunnel, tunnel_url = cloudflare_tunnel(port)
        if tunnel_url:
            public_url = tunnel_url
            env['PEAKCUT_PUBLIC_URL'] = tunnel_url

    print('\n' + '=' * 68, flush=True)
    print('  PEAKCUT STUDIO 24x7 SERVER IS STARTING!', flush=True)
    print(f'  Web Address: {public_url}', flush=True)
    print(f'  Bound Port:  0.0.0.0:{port}', flush=True)
    print('  24x7 Mode:   Active (Auto-Restarts on crash or failure)', flush=True)
    print('=' * 68 + '\n', flush=True)

    # Accounts admin grant if accounts enabled
    if os.environ.get('PEAKCUT_ACCOUNTS') == '1':
        admin_email = os.environ.get('PEAKCUT_ADMIN_EMAIL', 'stwanubhav@gmail.com')
        try:
            subprocess.run([str(PYTHON), '-m', 'studio.admin', 'grant', admin_email], env=env, check=False)
        except Exception:
            pass

    auto_restart = os.environ.get('PEAKCUT_AUTO_RESTART', '1') in ('1', 'true', 'yes')
    shutdown_requested = False

    server_proc = None

    def _shutdown(sig=None, frame=None):
        nonlocal shutdown_requested
        shutdown_requested = True
        print('\n[24x7 Monitor] Stopping PeakCut server gracefully...', flush=True)
        if server_proc and server_proc.poll() is None:
            server_proc.terminate()
        if tunnel and tunnel.poll() is None:
            tunnel.terminate()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    while not shutdown_requested:
        print(f'Starting studio.server on 0.0.0.0:{port} ...', flush=True)
        server_proc = subprocess.Popen([str(PYTHON), '-u', '-m', 'studio.server'], env=env)

        try:
            code = server_proc.wait()
        except KeyboardInterrupt:
            _shutdown()
            break

        if shutdown_requested:
            print('[24x7 Monitor] Server shutdown complete.', flush=True)
            break

        if auto_restart and code != 0:
            print(f'\n[24x7 Monitor] Server exited with code {code}. Auto-restarting in 3 seconds...', flush=True)
            time.sleep(3)
        else:
            print(f'[24x7 Monitor] Server exited normally with code {code}.', flush=True)
            break


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print(f'\nSTARTUP FAILED: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
