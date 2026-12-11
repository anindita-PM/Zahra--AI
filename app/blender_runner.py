import asyncio
import ctypes
import gc
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional
from app.config import settings

WORKER_SCRIPT = Path(__file__).resolve().parent.parent / "blender_scripts" / "blender_worker.py"
_ROOT_DIR = Path(__file__).resolve().parent.parent


def _read_dotenv_value(key: str) -> Optional[str]:
    env_path = _ROOT_DIR / ".env"
    if not env_path.is_file():
        return None
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key:
                return v.strip().strip('"').strip("'")
    except OSError:
        return None
    return None


def _host_ram_gb() -> Optional[float]:
    if os.name == "nt":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return float(stat.ullTotalPhys) / (1024.0 ** 3)
        except Exception:
            return None
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return float(pages * page_size) / (1024.0 ** 3)
    except Exception:
        pass
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = float(line.split()[1])
                    return kb / (1024.0 ** 2)
        except Exception:
            pass
    return None


def resolve_max_concurrent_blender_jobs() -> int:
    raw = os.environ.get("MAX_CONCURRENT_BLENDER_JOBS") or _read_dotenv_value("MAX_CONCURRENT_BLENDER_JOBS")
    if raw is not None and raw != "":
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    ram_gb = _host_ram_gb()
    if ram_gb is not None:
        if ram_gb <= 8.5:
            return 1
        return max(1, int(ram_gb // 4.0))
    return max(1, int(getattr(settings, "max_concurrent_jobs", 1)))


MAX_CONCURRENT_BLENDER_JOBS = resolve_max_concurrent_blender_jobs()
_semaphore = asyncio.Semaphore(MAX_CONCURRENT_BLENDER_JOBS)


def _run_blender_blocking(payload: dict) -> tuple[int, str, str]:
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as tmp:
        json.dump(payload, tmp)
        tmp_path = tmp.name

    try:
        gc.collect()
        proc = subprocess.run(
            [
                settings.blender_bin,
                "--background",
                "--python-exit-code",
                "1",
                "--python",
                str(WORKER_SCRIPT),
                "--",
                "--input-json",
                tmp_path,
            ],
            capture_output=True,
            text=True,
            timeout=settings.blender_timeout_sec,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return 124, "", f"Blender worker timed out after {settings.blender_timeout_sec}s"
    finally:
        Path(tmp_path).unlink(missing_ok=True)


async def run_blender_job(payload: dict) -> tuple[int, str, str]:
    async with _semaphore:
        return await asyncio.to_thread(_run_blender_blocking, payload)


def check_blender_version() -> tuple[bool, str]:
    proc = subprocess.run(
        [settings.blender_bin, "--background", "--version"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    first_line = proc.stdout.splitlines()[0] if proc.stdout else "unknown"
    return proc.returncode == 0, first_line
