#!/usr/bin/env python3
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

DIRNAME = os.path.dirname(os.path.abspath(__file__))

TUNNEL_NAME = "doughtdesk"
HOSTNAME = "doughtdesk.kdns.fr"
APP_PORT = 8000

HOME_DIR = os.path.expanduser("~")
CLOUDFLARED_DIR = os.path.join(HOME_DIR, ".cloudflared")
BIN_NAME = "cloudflared.exe" if os.name == "nt" else "cloudflared"
CLOUDFLARED_BIN = os.path.join(DIRNAME, BIN_NAME)
SETUP_FLAG = os.path.join(DIRNAME, ".cloudflare_setup_complete")
CONFIG_FILE = os.path.join(CLOUDFLARED_DIR, "config.yml")
APP_FILE = os.path.join(DIRNAME, "server.py")


def sleep(ms):
    time.sleep(ms / 1000.0)


def run(command, args=None, interactive=False):
    if args is None:
        args = []
    cmd = [str(command)] + [str(a) for a in args]
    print(f"Running: {' '.join(cmd)}", flush=True)

    try:
        if interactive:
            result = subprocess.run(cmd)
            if result.returncode != 0:
                return {"success": False, "stdout": ""}
            return {"success": True, "stdout": ""}
        else:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                errors="replace"
            )
            if result.returncode != 0:
                if result.stderr:
                    print(result.stderr, file=sys.stderr, end="", flush=True)
                return {"success": False, "stdout": result.stdout or ""}

            return {"success": True, "stdout": result.stdout or ""}
    except Exception as error:
        print(f"Command error: {error}", file=sys.stderr, flush=True)
        return {"success": False, "stdout": ""}


def run_interactive(command, args=None):
    if args is None:
        args = []
    return run(command, args, interactive=True)["success"]


def download_file(url, destination):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; cloudflared-installer)"}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as response, open(destination, "wb") as out_file:
            shutil.copyfileobj(response, out_file)
    except Exception as error:
        if os.path.exists(destination):
            try:
                os.remove(destination)
            except OSError:
                pass
        raise error


def install_cloudflared():
    global CLOUDFLARED_BIN

    # Check if already in script directory
    if os.path.exists(CLOUDFLARED_BIN):
        print("cloudflared already exists", flush=True)
        return True

    # Check without .exe or with .exe in case of mismatch
    alt_bin = os.path.join(DIRNAME, "cloudflared" if os.name == "nt" else "cloudflared.exe")
    if os.path.exists(alt_bin):
        CLOUDFLARED_BIN = alt_bin
        print("cloudflared already exists", flush=True)
        return True

    # Check project bin/ directory
    bin_folder_candidate = os.path.join(DIRNAME, "bin", BIN_NAME)
    if os.path.exists(bin_folder_candidate):
        CLOUDFLARED_BIN = bin_folder_candidate
        print("cloudflared already exists in bin/", flush=True)
        return True

    # Check system PATH
    which_cf = shutil.which("cloudflared")
    if which_cf:
        CLOUDFLARED_BIN = which_cf
        print(f"cloudflared found in PATH: {CLOUDFLARED_BIN}", flush=True)
        return True

    system = platform.system().lower()
    machine = platform.machine().lower()

    if system == "linux" and machine in ("x86_64", "amd64"):
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    elif system == "windows" and machine in ("x86_64", "amd64"):
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
    elif system == "darwin":
        bits = "amd64" if machine in ("x86_64", "amd64") else "arm64"
        url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-{bits}"
    elif system == "linux" and "arm" in machine:
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64"
    else:
        print(
            "Automatic installation supports Linux x64 and Windows x64. "
            "Install cloudflared manually for your operating system.",
            file=sys.stderr,
            flush=True
        )
        return False

    print("Downloading cloudflared...", flush=True)

    try:
        download_file(url, CLOUDFLARED_BIN)
        if os.name != "nt":
            os.chmod(CLOUDFLARED_BIN, 0o755)

        test = run(CLOUDFLARED_BIN, ["--version"])

        if not test["success"]:
            if os.path.exists(CLOUDFLARED_BIN):
                try:
                    os.remove(CLOUDFLARED_BIN)
                except OSError:
                    pass
            raise RuntimeError("Downloaded cloudflared could not run")

        print("cloudflared installed", flush=True)
        return True
    except Exception as error:
        print(f"Installation failed: {error}", file=sys.stderr, flush=True)
        return False


def login_if_needed():
    cert_file = os.path.join(CLOUDFLARED_DIR, "cert.pem")

    if os.path.exists(cert_file):
        print("Cloudflare login already exists", flush=True)
        return True

    print("\nCloudflare login required.", flush=True)
    print("Complete authentication in your browser.\n", flush=True)

    if not run_interactive(CLOUDFLARED_BIN, ["tunnel", "login"]):
        return False

    if not os.path.exists(cert_file):
        print("Login completed, but cert.pem was not found.", file=sys.stderr, flush=True)
        return False

    print("Cloudflare login successful", flush=True)
    return True


def get_tunnel_list():
    result = run(CLOUDFLARED_BIN, [
        "tunnel",
        "list",
        "--output",
        "json"
    ])

    if not result["success"]:
        return None

    try:
        return json.loads(result["stdout"])
    except Exception:
        return None


def create_tunnel_if_needed():
    tunnels = get_tunnel_list()

    if tunnels and isinstance(tunnels, list):
        existing = next(
            (tunnel for tunnel in tunnels if isinstance(tunnel, dict) and tunnel.get("name") == TUNNEL_NAME),
            None
        )

        if existing:
            print(f'Tunnel "{TUNNEL_NAME}" already exists', flush=True)
            return True
    else:
        fallback = run(CLOUDFLARED_BIN, ["tunnel", "list"])

        if not fallback["success"]:
            print("Unable to list existing tunnels.", file=sys.stderr, flush=True)
            return False

        if TUNNEL_NAME in fallback["stdout"]:
            print(f'Tunnel "{TUNNEL_NAME}" already exists', flush=True)
            return True

    print(f'Creating tunnel "{TUNNEL_NAME}"...', flush=True)

    return run_interactive(CLOUDFLARED_BIN, [
        "tunnel",
        "create",
        TUNNEL_NAME
    ])


def get_tunnel_id():
    tunnels = get_tunnel_list()

    if tunnels and isinstance(tunnels, list):
        tunnel = next(
            (item for item in tunnels if isinstance(item, dict) and item.get("name") == TUNNEL_NAME),
            None
        )

        if tunnel and tunnel.get("id"):
            tunnel_id = tunnel["id"]
            credentials = os.path.join(
                CLOUDFLARED_DIR,
                f"{tunnel_id}.json"
            )

            if os.path.exists(credentials):
                return tunnel_id

            raise RuntimeError(
                f"Credentials file not found: {credentials}"
            )

    raise RuntimeError(
        "Could not identify this tunnel's credentials. "
        "Check that the tunnel exists and its JSON credentials are available."
    )


def create_config(tunnel_id):
    credentials_file = os.path.join(
        CLOUDFLARED_DIR,
        f"{tunnel_id}.json"
    )

    if not os.path.exists(credentials_file):
        raise RuntimeError("Tunnel credentials JSON not found")

    creds_path = credentials_file.replace("\\", "/")

    config_content = "\n".join([
        f"tunnel: {tunnel_id}",
        f"credentials-file: {creds_path}",
        "",
        "ingress:",
        f"  - hostname: {HOSTNAME}",
        f"    service: http://localhost:{APP_PORT}",
        "",
        "  - service: http_status:404",
        ""
    ])

    os.makedirs(CLOUDFLARED_DIR, exist_ok=True)
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        f.write(config_content)

    print("Cloudflare configuration created", flush=True)


def create_dns():
    print("Creating DNS route...", flush=True)

    result = run_interactive(CLOUDFLARED_BIN, [
        "tunnel",
        "route",
        "dns",
        TUNNEL_NAME,
        HOSTNAME
    ])

    if not result:
        print(
            "DNS routing failed. Check your domain, Cloudflare permissions, and DNS records.",
            file=sys.stderr,
            flush=True
        )

    return result


def setup():
    os.makedirs(CLOUDFLARED_DIR, exist_ok=True)

    if not install_cloudflared():
        return False

    if os.path.exists(SETUP_FLAG):
        print("Setup flag found. Verifying configuration...", flush=True)

        try:
            tunnel_id = get_tunnel_id()
            create_config(tunnel_id)
            print("Setup verification completed", flush=True)
            return True
        except Exception as error:
            print(f"Setup verification failed: {error}", file=sys.stderr, flush=True)
            print("Retrying full setup...", flush=True)

    if not login_if_needed():
        return False

    if not create_tunnel_if_needed():
        return False

    try:
        tunnel_id = get_tunnel_id()
        create_config(tunnel_id)

        if not create_dns():
            return False

        with open(SETUP_FLAG, "w", encoding="utf-8") as f:
            f.write("done")

        print("Initial setup completed", flush=True)
        return True
    except Exception as error:
        print(f"Setup error: {error}", file=sys.stderr, flush=True)
        return False


def start_tunnel():
    print("Starting Cloudflare tunnel...", flush=True)

    cmd = [
        CLOUDFLARED_BIN,
        "tunnel",
        "--config",
        CONFIG_FILE,
        "run",
        TUNNEL_NAME
    ]

    try:
        tunnel = subprocess.Popen(
            cmd,
            cwd=DIRNAME
        )
        return tunnel
    except Exception as error:
        print(f"Tunnel startup error: {error}", file=sys.stderr, flush=True)
        raise


def start_app(tunnel=None):
    print("Starting server.py...", flush=True)

    if not os.path.exists(APP_FILE):
        raise RuntimeError(f"Application file not found: {APP_FILE}")

    # Determine Python executable (isolated project venv if present, otherwise current Python)
    py_exec = sys.executable
    for venv_dir in (".stwcut-venv", "venv", ".venv"):
        candidate = os.path.join(
            DIRNAME, venv_dir, "Scripts", "python.exe"
        ) if os.name == "nt" else os.path.join(DIRNAME, venv_dir, "bin", "python")
        if os.path.isfile(candidate):
            py_exec = candidate
            break

    env = os.environ.copy()
    env["PORT"] = str(APP_PORT)
    env["STWCUT_PORT"] = str(APP_PORT)

    cmd = [py_exec, APP_FILE]

    stopping = False
    app_proc = None

    def stop(sig_num=None, frame=None):
        nonlocal stopping
        if stopping:
            return
        stopping = True
        sig_name = "SIGINT" if sig_num == signal.SIGINT else (
            "SIGTERM" if sig_num == getattr(signal, "SIGTERM", None) else "signal"
        )
        print(f"\nStopping application and tunnel ({sig_name})...", flush=True)

        if app_proc and app_proc.poll() is None:
            try:
                app_proc.terminate()
            except Exception:
                pass

        if tunnel and tunnel.poll() is None:
            try:
                tunnel.terminate()
            except Exception:
                pass

    signal.signal(signal.SIGINT, stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, stop)

    try:
        app_proc = subprocess.Popen(cmd, cwd=DIRNAME, env=env)
    except Exception as error:
        print(f"Application startup error: {error}", file=sys.stderr, flush=True)
        raise

    exit_code = 1
    try:
        exit_code = app_proc.wait()
    except KeyboardInterrupt:
        stop(signal.SIGINT)
        try:
            exit_code = app_proc.wait(timeout=5)
        except Exception:
            exit_code = 130
    finally:
        print(f"server.py exited. Code: {exit_code}", flush=True)

    return exit_code


def main():
    tunnel = None

    try:
        if not os.path.exists(APP_FILE):
            raise RuntimeError(f"server.py not found at {APP_FILE}")

        if not setup():
            raise RuntimeError("Cloudflare setup failed")

        tunnel = start_tunnel()

        print("Waiting 5 seconds for tunnel...", flush=True)
        sleep(5000)

        exit_code = start_app(tunnel)
        sys.exit(exit_code)
    except Exception as error:
        print(f"\nError: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
    finally:
        if tunnel and tunnel.poll() is None:
            try:
                tunnel.terminate()
                tunnel.wait(timeout=5)
            except Exception:
                try:
                    tunnel.kill()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
