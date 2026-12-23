import asyncio
import ctypes
import gc
import json
import os
import subprocess
import tempfile
import logging
from pathlib import Path
from typing import Tuple
from typing import Optional
from app.config import settings

from app.config import settings

logger = logging.getLogger(__name__)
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


def _run_blender_blocking(payload: dict) -> Tuple[int, str, str]:

    tmp_path = None
    timeout_sec = int(settings.blender_timeout_sec)

    realistic_base_path = payload.get("realistic_base_path")

    if realistic_base_path:
        timeout_sec = max(timeout_sec, 300)

    try:
        # -----------------------------------------------------
        # 1. Validate payload
        # -----------------------------------------------------
        if not isinstance(payload, dict):
            return 1, "", "Invalid Blender payload: expected dictionary"

        # -----------------------------------------------------
        # 2. Validate Blender executable
        # -----------------------------------------------------
        blender_bin = str(settings.blender_bin)

        if not blender_bin:
            return 1, "", "Blender executable is not configured"

        # -----------------------------------------------------
        # 3. Validate worker script
        # -----------------------------------------------------
        worker_script = Path(WORKER_SCRIPT)

        if not worker_script.is_file():
            return (
                1,
                "",
                f"Blender worker script not found: {worker_script}",
            )

        # -----------------------------------------------------
        # 4. Validate realistic base when provided
        # -----------------------------------------------------
        if realistic_base_path:

            base_path = Path(realistic_base_path)

            if not base_path.is_file():
                return (
                    1,
                    "",
                    f"Realistic base model not found: {base_path}",
                )

        # -----------------------------------------------------
        # 5. Write payload to temporary JSON
        # -----------------------------------------------------
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".json",
            prefix="avatar_job_",
            delete=False,
            encoding="utf-8",
        ) as tmp:

            json.dump(
                payload,
                tmp,
                ensure_ascii=False,
                allow_nan=False,
            )

            tmp.flush()
            tmp_path = tmp.name

        # -----------------------------------------------------
        # 6. Release unused Python memory
        # -----------------------------------------------------
        gc.collect()

        # -----------------------------------------------------
        # 7. Execute Blender
        # -----------------------------------------------------
        command = [
            blender_bin,
            "--background",
            "--python-exit-code",
            "1",
            "--python",
            str(worker_script),
            "--",
            "--input-json",
            tmp_path,
        ]

        logger.info(
            "Starting Blender avatar job. Realistic base: %s | Timeout: %s seconds",
            bool(realistic_base_path),
            timeout_sec,
        )

        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            cwd=str(worker_script.parent),
            check=False,
        )

        stdout = proc.stdout or ""
        stderr = proc.stderr or ""

        if proc.returncode != 0:

            logger.error(
                "Blender worker failed. Return code: %s\nSTDOUT:\n%s\nSTDERR:\n%s",
                proc.returncode,
                stdout[-12000:],
                stderr[-12000:],
            )

        else:

            logger.info(
                "Blender avatar job completed successfully."
            )

        return proc.returncode, stdout, stderr

    except subprocess.TimeoutExpired as exc:

        stdout = exc.stdout or ""
        stderr = exc.stderr or ""

        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")

        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")

        error_message = (
            f"Blender worker timed out after {timeout_sec} seconds"
        )

        logger.error(
            "%s\nSTDOUT:\n%s\nSTDERR:\n%s",
            error_message,
            stdout[-12000:],
            stderr[-12000:],
        )

        return 124, stdout, f"{error_message}\n{stderr}"

    except (OSError, ValueError, TypeError) as exc:

        logger.exception("Unable to execute Blender worker")

        return 1, "", str(exc)

    finally:

        if tmp_path:

            try:
                Path(tmp_path).unlink(missing_ok=True)

            except OSError:
                logger.warning(
                    "Could not remove temporary Blender payload: %s",
                    tmp_path,
                )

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
