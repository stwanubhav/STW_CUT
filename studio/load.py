"""How busy the server really is, measured every second: processor, memory and disk.

Nothing here counts people. New heavy work (another video, another recording) starts only while the machine has
room, waits in line for a moment when it is nearly full, and is let through the second it frees up again. That is
what keeps a rush from slowing everyone down or crashing the server."""
import os
import platform
import shutil
import subprocess
import sys
import threading
import time

from . import config

BUSY_CPU = float(config.env("STWCUT_BUSY_CPU", "82"))          # percent: above this, no extra videos are started
MIN_FREE_RAM_GB = float(config.env("STWCUT_MIN_FREE_RAM_GB", "1.5"))
MIN_FREE_DISK_GB = float(config.env("STWCUT_MIN_FREE_DISK_GB", "3"))

_state = {"cpu": 0.0, "ram_free": 99.0, "disk_free": 99.0, "at": 0.0}
_force = None            # tests only: pretend the server is busy (True) or free (False)
_started = False
_started_at = time.time()
_lock = threading.Lock()
_mach = None             # macOS: libSystem and this machine's Mach host port, looked up once
_cpu_cached = None
_gpu_cache = {"at": 0.0, "gpus": []}
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _mach_numbers(flavor: int, words: int, call: str):
    """macOS: one of the kernel's statistics records, as `words` 32-bit numbers.

    macOS has no /proc, so the numbers come from the Mach kernel instead. It checks the length it is handed and
    refuses anything short, so `words` has to be the record's full width even when only the first few are wanted.
    Raises OSError if the kernel will not answer."""
    global _mach
    if _mach is None:
        import ctypes
        lib = ctypes.CDLL("/usr/lib/libSystem.dylib")
        lib.mach_host_self.restype = ctypes.c_uint
        _mach = (ctypes, lib, lib.mach_host_self())
    ctypes, lib, host = _mach
    got = (ctypes.c_uint * words)()
    n = ctypes.c_uint(words)
    if getattr(lib, call)(host, flavor, ctypes.byref(got), ctypes.byref(n)) != 0:    # 0 is KERN_SUCCESS
        raise OSError(f"the Mach kernel refused {call}, flavor {flavor}")
    return got


def _cpu_times():
    """(busy, total) processor time so far, in any unit."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        n = lambda f: (f.dwHighDateTime << 32) | f.dwLowDateTime          # noqa: E731
        total = n(kernel) + n(user)                                        # kernel time includes idle time
        return total - n(idle), total
    if sys.platform == "darwin":
        # HOST_CPU_LOAD_INFO: four running tick counts, in the order user, system, idle, nice
        c = _mach_numbers(3, 4, "host_statistics")
        total = c[0] + c[1] + c[2] + c[3]
        return total - c[2], total
    with open("/proc/stat", encoding="ascii") as f:
        v = [int(x) for x in f.readline().split()[1:9]]
    return sum(v) - v[3] - v[4], sum(v)                                    # everything except idle and waiting on disk


def _ram_stats() -> tuple[float, float]:
    """(total_gb, available_gb) of system memory."""
    if os.name == "nt":
        import ctypes

        class M(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "avail", "tpf", "apf", "tv", "av", "aev")]
        m = M()
        m.dwLength = ctypes.sizeof(M)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.total / 1e9, m.avail / 1e9
    if sys.platform == "darwin":
        # HOST_VM_INFO64 is 38 numbers wide; the 1st is pages free and the 3rd pages inactive. Inactive pages
        # hold cached file data the kernel takes back the moment something needs the room, so free + inactive is
        # what can be handed out without swapping: the same thing Linux means by MemAvailable.
        v = _mach_numbers(4, 38, "host_statistics64")
        avail = (v[0] + v[2]) * os.sysconf("SC_PAGESIZE") / 1e9
        try:
            total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) / 1e9
        except Exception:  # noqa: BLE001
            total = max(avail, 8.0)
        return total, avail
    total = avail = 0.0
    mem_free = 0.0
    with open("/proc/meminfo", encoding="ascii") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) / 1e6
            elif line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) / 1e6
            elif line.startswith("MemFree:"):
                mem_free = int(line.split()[1]) / 1e6
    if avail <= 0 and mem_free > 0:
        avail = mem_free
    if total > 0:
        return total, min(total, avail or mem_free)
    return 99.0, 99.0


def _ram_free_gb() -> float:
    return _ram_stats()[1]


def _cpu_meta() -> dict:
    global _cpu_cached
    if _cpu_cached is not None:
        return _cpu_cached
    name = ""
    try:
        if os.name == "nt":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                name = str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        elif sys.platform == "darwin":
            name = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2).strip()
        else:
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        name = line.split(":", 1)[1].strip()
                        break
    except Exception:  # noqa: BLE001
        pass
    if not name:
        name = (platform.processor() or platform.machine() or "CPU").strip()
    _cpu_cached = {
        "name": " ".join(name.split()),
        "cores": os.cpu_count() or 1,
        "arch": platform.machine() or "",
        "os": f"{platform.system()} {platform.release()}".strip(),
    }
    return _cpu_cached


def _gpu_stats() -> list[dict]:
    """Live NVIDIA GPU telemetry via nvidia-smi when present; [] on CPU-only machines. Cached for 2 seconds."""
    now = time.time()
    if now - _gpu_cache["at"] < 2.0:
        return list(_gpu_cache["gpus"])
    smi = shutil.which("nvidia-smi")
    gpus: list[dict] = []
    if smi:
        try:
            p = subprocess.run(
                [smi, "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,memory.free,temperature.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                creationflags=_NO_WINDOW, timeout=2.5,
            )
            if p.returncode == 0 and p.stdout.strip():
                for line in p.stdout.strip().splitlines():
                    parts = [x.strip() for x in line.split(",")]
                    if len(parts) < 5:
                        continue
                    def _num(val, default=0.0):
                        try:
                            return float(val)
                        except (TypeError, ValueError):
                            return default
                    idx = int(_num(parts[0], len(gpus)))
                    name = parts[1]
                    util = round(_num(parts[2]), 1)
                    used_mb = round(_num(parts[3]), 1)
                    total_mb = round(_num(parts[4]), 1)
                    free_mb = round(_num(parts[5]), 1) if len(parts) > 5 else round(max(0.0, total_mb - used_mb), 1)
                    temp_c = round(_num(parts[6]), 1) if len(parts) > 6 else None
                    mem_pct = round(100.0 * used_mb / total_mb, 1) if total_mb > 0 else 0.0
                    gpus.append({
                        "index": idx,
                        "name": name,
                        "utilization_percent": util,
                        "memory_used_mb": used_mb,
                        "memory_total_mb": total_mb,
                        "memory_free_mb": free_mb,
                        "memory_used_gb": round(used_mb / 1024.0, 2),
                        "memory_total_gb": round(total_mb / 1024.0, 2),
                        "memory_free_gb": round(free_mb / 1024.0, 2),
                        "memory_percent": mem_pct,
                        "temperature_c": temp_c,
                    })
        except Exception:  # noqa: BLE001
            gpus = []
    _gpu_cache.update(at=now, gpus=gpus)
    return list(gpus)


def _watch():
    try:
        last = _cpu_times()
    except Exception:  # noqa: BLE001 - a system whose processor we cannot measure (a Mac): leave that out, keep the rest
        last = None
    while True:
        time.sleep(1)
        if last is not None:
            try:
                now = _cpu_times()
                used, total = now[0] - last[0], now[1] - last[1]
                last = now
                if total > 0:
                    # smoothed over a few seconds, so one short spike neither holds people up nor lets too much in
                    _state["cpu"] = 0.55 * _state["cpu"] + 0.45 * (100.0 * used / total)
            except Exception:  # noqa: BLE001
                pass
        try:
            _state["ram_free"] = _ram_free_gb()
        except Exception:  # noqa: BLE001
            pass
        try:
            if time.time() - _state["at"] > 15:
                _state["disk_free"] = shutil.disk_usage(config.DATA_DIR).free / 1e9
                _state["at"] = time.time()
        except Exception:  # noqa: BLE001
            pass


def start():
    global _started
    with _lock:
        if not _started:
            _started = True
            threading.Thread(target=_watch, daemon=True, name="load").start()


def busy() -> bool:
    """True while the machine is close to full: nothing extra should start right now."""
    if _force is not None:
        return _force
    start()
    return _state["cpu"] >= BUSY_CPU or _state["ram_free"] < MIN_FREE_RAM_GB


def disk_full() -> bool:
    start()
    return _state["disk_free"] < MIN_FREE_DISK_GB


def _disk_stats() -> dict:
    du = shutil.disk_usage(config.DATA_DIR)
    total = round(du.total / 1e9, 1)
    free = round(du.free / 1e9, 1)
    used = round(max(0.0, (du.total - du.free) / 1e9), 1)
    pct = round(100.0 * (du.total - du.free) / max(1, du.total), 1)
    return {
        "total_gb": total,
        "used_gb": used,
        "free_gb": free,
        "used_percent": pct,
        "min_free_gb": MIN_FREE_DISK_GB,
        "full": free < MIN_FREE_DISK_GB,
        "drive": config.DATA_DIR.drive or "/",
        "data_dir": str(config.DATA_DIR),
    }


def brief() -> dict:
    """Compact summary sent with /api/status for the sidebar server card."""
    start()
    ram_total, ram_avail = _ram_stats()
    ram_used = max(0.0, ram_total - ram_avail)
    disk = _disk_stats()
    gpus = _gpu_stats()
    cpu_meta = _cpu_meta()
    return {
        "cpu_percent": round(_state["cpu"], 1),
        "cpu_cores": cpu_meta["cores"],
        "ram_used_gb": round(ram_used, 1),
        "ram_available_gb": round(ram_avail, 1),
        "ram_free_gb": round(ram_avail, 1),
        "ram_total_gb": round(ram_total, 1),
        "ram_percent": round(100.0 * ram_used / max(0.01, ram_total), 1),
        "disk_free_gb": disk["free_gb"],
        "disk_total_gb": disk["total_gb"],
        "gpu_available": bool(gpus),
        "gpu_count": len(gpus),
        "gpu_name": gpus[0]["name"] if gpus else "",
        "gpu_percent": gpus[0]["utilization_percent"] if gpus else None,
    }


def server_info() -> dict:
    """Full CPU, GPU (if available), memory, storage and worker details for the Server info page."""
    from . import jobs, render
    start()
    cpu_meta = _cpu_meta()
    ram_total, ram_avail = _ram_stats()
    ram_used = max(0.0, ram_total - ram_avail)
    disk = _disk_stats()
    gpus = _gpu_stats()
    if render._nvenc_ok:
        encoder = "NVIDIA NVENC GPU (h264_nvenc)"
    elif render._qsv_ok:
        encoder = "Intel QuickSync (h264_qsv)"
    elif gpus and render._nvenc_ok is None:
        encoder = f"NVENC ready / CPU libx264 ({render.X264_PRESET})"
    else:
        encoder = f"CPU libx264 ({render.X264_PRESET})"
    return {
        "cpu": {
            **cpu_meta,
            "usage_percent": round(_state["cpu"], 1),
            "busy": busy(),
            "busy_threshold_percent": BUSY_CPU,
        },
        "gpu": {
            "available": bool(gpus),
            "count": len(gpus),
            "gpus": gpus,
            "encoder": encoder,
        },
        "memory": {
            "total_gb": round(ram_total, 2),
            "used_gb": round(ram_used, 2),
            "available_gb": round(ram_avail, 2),
            "used_percent": round(100.0 * ram_used / max(0.01, ram_total), 1),
            "min_free_gb": MIN_FREE_RAM_GB,
            "low": ram_avail < MIN_FREE_RAM_GB,
        },
        "storage": disk,
        "runtime": {
            "running_jobs": jobs.running_now(),
            "waiting_jobs": jobs.waiting_total(),
            "max_job_workers": config.JOB_WORKERS,
            "render_seconds_limit": render.RENDER_SECONDS,
            "x264_preset": render.X264_PRESET,
            "python": platform.python_version(),
            "uptime_seconds": max(0, int(time.time() - _started_at)),
        },
    }


def state() -> dict:
    start()
    return {"cpu": round(_state["cpu"]), "ram_free_gb": round(_state["ram_free"], 1), "disk_free_gb": round(_state["disk_free"], 1),
            "busy": busy(), "busy_cpu": BUSY_CPU}
