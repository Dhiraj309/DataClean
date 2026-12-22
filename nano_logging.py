"""Native, flushed, secret-safe structured logging for DataClean's nano pipeline.

Stdlib-only: uses ``logging``, ``threading``, ``time``, ``shutil``, ``re``, ``os``,
``sys``, ``resource`` (where available), and ``/proc`` with graceful fallbacks.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import logging
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from typing import Iterator

try:
    import resource as _resource
except ImportError:  # pragma: no cover - non-POSIX fallback
    _resource = None  # type: ignore[assignment]

LOG_FORMAT = "[%(asctime)s] [%(levelname)s] [%(stage)s] [pid=%(process)d] %(message)s"
LOG_DATEFMT = "%H:%M:%S"

_SECRET_ENV_SUBSTRINGS = ("TOKEN", "SECRET", "KEY", "PASSWORD")
_HF_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{10,}")
_BEARER_RE = re.compile(r"Bearer\s+\S+", re.IGNORECASE)
_REDACTED = "[REDACTED]"

_LOGGER_NAME = "dataclean.nano"
_NANO_HANDLER_TAG = "_dataclean_nano_handler"

_stage_lock = threading.Lock()
_active_stage: str = "INIT"
_stage_start_ts: float = time.monotonic()
_stage_stack: list[tuple[str, float]] = []
_file_handler_ref: logging.FileHandler | None = None
_run_start_ts: float = time.monotonic()
_log_file_path: Path | None = None


def _iter_secret_values() -> list[str]:
    """Collect non-empty env var values whose names suggest credentials (len >= 6)."""
    vals: list[str] = []
    for name, val in os.environ.items():
        if not val or len(val) < 6:
            continue
        upper = name.upper()
        if any(sub in upper for sub in _SECRET_ENV_SUBSTRINGS):
            vals.append(val)
    # Longest first so partial overlaps don't leave suffixes behind.
    vals.sort(key=len, reverse=True)
    return vals


def redact_text(text: str) -> str:
    """Redact known credential env-var values and common token/Bearer patterns."""
    if not text:
        return text
    out = str(text)
    for secret in _iter_secret_values():
        if secret in out:
            out = out.replace(secret, _REDACTED)
    out = _HF_TOKEN_RE.sub(_REDACTED, out)
    out = _BEARER_RE.sub(f"Bearer {_REDACTED}", out)
    return out


class SecretRedactingFilter(logging.Filter):
    """Logging filter that scrubs credentials from formatted log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        cleaned = redact_text(rendered)
        if cleaned != rendered:
            record.msg = cleaned
            record.args = ()
        return True


class _StageContextFilter(logging.Filter):
    """Inject ``record.stage`` from explicit extra or active stage stack."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(record, "stage", None):
            record.stage = get_current_stage()
        return True


class FlushingStreamHandler(logging.StreamHandler):
    """StreamHandler that flushes immediately on every log record."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        try:
            self.flush()
        except Exception:
            pass


class FlushingFileHandler(logging.FileHandler):
    """FileHandler that flushes immediately so live tailing works on Colab/Kaggle."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        try:
            self.flush()
        except Exception:
            pass


def get_logger() -> logging.Logger:
    return logging.getLogger(_LOGGER_NAME)


def get_current_stage() -> str:
    with _stage_lock:
        return _active_stage


def get_log_file_path() -> Path | None:
    return _log_file_path


def get_process_rss_mb() -> float | None:
    """Return current process RSS in MB via /proc/self/statm, else resource.getrusage."""
    try:
        statm = Path("/proc/self/statm").read_text(encoding="utf-8").split()
        if len(statm) >= 2:
            rss_pages = int(statm[1])
            page_size = os.sysconf("SC_PAGE_SIZE")
            return (rss_pages * page_size) / (1024.0 * 1024.0)
    except Exception:
        pass
    if _resource is not None:
        try:
            rss = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss
            # Linux reports KiB; macOS reports bytes.
            divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
            return rss / divisor
        except Exception:
            pass
    return None


def get_peak_rss_mb() -> float | None:
    """Return peak process RSS in MB via resource.getrusage."""
    if _resource is None:
        return get_process_rss_mb()
    try:
        rss = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss
        divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        return rss / divisor
    except Exception:
        return get_process_rss_mb()


def _get_system_ram_mb() -> tuple[float, float] | None:
    """Return (available_mb, total_mb) from /proc/meminfo, or None if unavailable."""
    try:
        avail_kb: int | None = None
        total_kb: int | None = None
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                elif line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                if avail_kb is not None and total_kb is not None:
                    break
        if avail_kb is not None and total_kb is not None:
            return (avail_kb / 1024.0, total_kb / 1024.0)
    except Exception:
        pass
    return None


def _count_child_workers() -> int | None:
    """Count direct child processes by scanning /proc/*/status PPid."""
    proc = Path("/proc")
    if not proc.is_dir():
        return None
    my_pid = str(os.getpid())
    count = 0
    try:
        for entry in proc.iterdir():
            if not entry.name.isdigit():
                continue
            status_file = entry / "status"
            try:
                with status_file.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        if line.startswith("PPid:"):
                            if line.split()[1] == my_pid:
                                count += 1
                            break
            except OSError:
                continue
        return count
    except Exception:
        return None


def _summarize_dir(target: Path, *, max_files: int = 2000) -> tuple[float, int, bool]:
    """Return (size_mb, file_count, truncated) for target directory."""
    total_bytes = 0
    file_count = 0
    truncated = False
    try:
        for root, _, files in os.walk(target):
            for name in files:
                file_count += 1
                if file_count > max_files:
                    truncated = True
                    return (total_bytes / (1024.0 * 1024.0), file_count - 1, True)
                try:
                    total_bytes += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
    except OSError:
        pass
    return (total_bytes / (1024.0 * 1024.0), file_count, truncated)


def log_stage(
    stage: str,
    message: str,
    *,
    level: int = logging.INFO,
    exc_info: bool = False,
) -> None:
    """Emit a structured log record tagged with an explicit stage."""
    get_logger().log(level, message, extra={"stage": stage}, exc_info=exc_info)


@contextmanager
def stage_scope(stage: str, message: str | None = None) -> Iterator[None]:
    """Context manager emitting START, END (with elapsed_s), or FAILED + traceback."""
    global _active_stage, _stage_start_ts
    t0 = time.monotonic()
    with _stage_lock:
        _stage_stack.append((_active_stage, _stage_start_ts))
        _active_stage = stage
        _stage_start_ts = t0
    start_msg = f"START {message}" if message else "START"
    log_stage(stage, start_msg)
    try:
        yield
    except BaseException as exc:
        elapsed = time.monotonic() - t0
        log_stage(
            stage,
            f"FAILED ({type(exc).__name__}: {exc}) elapsed_s={elapsed:.2f}",
            level=logging.ERROR,
            exc_info=True,
        )
        raise
    else:
        elapsed = time.monotonic() - t0
        log_stage(stage, f"END elapsed_s={elapsed:.2f}")
    finally:
        with _stage_lock:
            if _stage_stack:
                _active_stage, _stage_start_ts = _stage_stack.pop()


def _remove_nano_handlers(logger: logging.Logger) -> None:
    for h in list(logger.handlers):
        if getattr(h, _NANO_HANDLER_TAG, False):
            logger.removeHandler(h)
            try:
                h.flush()
                h.close()
            except Exception:
                pass


def setup_nano_logging(
    output_dir: str | Path,
    stage: str,
    *,
    log_level: str = "INFO",
    log_interval_seconds: float = 15.0,
) -> tuple[logging.Logger, Path]:
    """Configure dual stdout + file structured logging with secret redaction."""
    global _run_start_ts, _log_file_path, _file_handler_ref, _active_stage, _stage_start_ts
    _ = log_interval_seconds  # kept in signature for caller symmetry

    level = getattr(logging, str(log_level).upper(), logging.INFO)
    out_root = Path(output_dir).expanduser().resolve()
    logs_dir = out_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs_dir / f"{stage}_{ts}.log"

    _run_start_ts = time.monotonic()
    _log_file_path = log_path
    with _stage_lock:
        _stage_stack.clear()
        _active_stage = "INIT"
        _stage_start_ts = _run_start_ts

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=LOG_DATEFMT)
    redactor = SecretRedactingFilter()
    stage_filter = _StageContextFilter()

    logger = get_logger()
    _remove_nano_handlers(logger)
    logger.setLevel(level)
    logger.propagate = False

    stdout_handler = FlushingStreamHandler(stream=sys.stdout)
    stdout_handler.setLevel(level)
    stdout_handler.setFormatter(formatter)
    stdout_handler.addFilter(stage_filter)
    stdout_handler.addFilter(redactor)
    setattr(stdout_handler, _NANO_HANDLER_TAG, True)
    logger.addHandler(stdout_handler)

    file_handler = FlushingFileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(stage_filter)
    file_handler.addFilter(redactor)
    setattr(file_handler, _NANO_HANDLER_TAG, True)
    logger.addHandler(file_handler)
    _file_handler_ref = file_handler

    # Capture Python warnings cleanly and keep third-party HTTP chatter quiet.
    try:
        logging.captureWarnings(True)
    except Exception:
        pass
    for name in ("huggingface_hub", "datasets"):
        logging.getLogger(name).setLevel(logging.INFO)
    for noisy in ("urllib3", "httpcore", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return logger, log_path


def flush_and_close_file_handler() -> None:
    """Flush and close the active log file handler before final upload."""
    global _file_handler_ref
    logger = get_logger()
    if _file_handler_ref is not None:
        try:
            _file_handler_ref.flush()
            _file_handler_ref.close()
        except Exception:
            pass
        if _file_handler_ref in logger.handlers:
            logger.removeHandler(_file_handler_ref)
        _file_handler_ref = None


class HeartbeatMonitor:
    """Background daemon emitting periodic resource & stage-elapsed heartbeats."""

    def __init__(self, output_dir: str | Path, *, interval_seconds: float = 15.0) -> None:
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.interval_seconds = max(0.5, float(interval_seconds))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="nano-heartbeat",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    @property
    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def emit_once(self) -> None:
        now = time.monotonic()
        with _stage_lock:
            cur_stage = _active_stage
            stage_elapsed = now - _stage_start_ts
        total_elapsed = now - _run_start_ts

        parts = [
            f"active={cur_stage}",
            f"stage_elapsed={stage_elapsed:.1f}s",
            f"total_elapsed={total_elapsed:.1f}s",
        ]
        rss = get_process_rss_mb()
        if rss is not None:
            parts.append(f"rss={rss:.1f}MB")
        children = _count_child_workers()
        if children is not None:
            parts.append(f"children={children}")
        sys_ram = _get_system_ram_mb()
        if sys_ram is not None:
            parts.append(f"sys_ram={sys_ram[0]:.0f}/{sys_ram[1]:.0f}MB_avail")
        try:
            du = shutil.disk_usage(self.output_dir)
            parts.append(f"disk_free={du.free / (1024.0 ** 3):.2f}GB")
        except OSError:
            pass
        size_mb, nfiles, truncated = _summarize_dir(self.output_dir)
        suffix = "+" if truncated else ""
        parts.append(f"out_dir={size_mb:.1f}MB/{nfiles}{suffix}_files")
        log_stage("HEARTBEAT", " ".join(parts))

    def _run(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            try:
                self.emit_once()
            except Exception:
                pass


class PeriodicProgress:
    """Rate-limited progress logger computing items/s, percent, and ETA."""

    def __init__(
        self,
        stage: str,
        *,
        total: int | None = None,
        unit: str = "items",
        interval_seconds: float = 15.0,
        every_n: int = 0,
    ) -> None:
        self.stage = stage
        self.total = int(total) if total is not None and total > 0 else None
        self.unit = unit
        self.interval_seconds = max(0.1, float(interval_seconds))
        self.every_n = max(0, int(every_n))
        self._start_ts = time.monotonic()
        self._last_ts = self._start_ts
        self._last_count = 0

    def maybe_log(self, count: int, extra: str = "", *, force: bool = False) -> bool:
        now = time.monotonic()
        due_time = (now - self._last_ts) >= self.interval_seconds
        due_count = self.every_n > 0 and (count - self._last_count) >= self.every_n
        if not force and not due_time and not due_count:
            return False
        elapsed = max(1e-6, now - self._start_ts)
        rate = count / elapsed
        parts = [f"PROGRESS {count}"]
        if self.total is not None:
            pct = min(100.0, 100.0 * count / self.total)
            eta = (self.total - count) / rate if rate > 0 and count < self.total else 0.0
            parts = [f"PROGRESS {count}/{self.total} ({pct:.1f}%)"]
            parts.append(f"rate={rate:.1f}_{self.unit}/s")
            parts.append(f"eta={eta:.1f}s")
        else:
            parts.append(f"rate={rate:.1f}_{self.unit}/s")
        if extra:
            parts.append(extra)
        log_stage(self.stage, " ".join(parts))
        self._last_ts = now
        self._last_count = count
        return True


__all__ = [
    "HeartbeatMonitor",
    "LOG_DATEFMT",
    "LOG_FORMAT",
    "PeriodicProgress",
    "SecretRedactingFilter",
    "flush_and_close_file_handler",
    "get_current_stage",
    "get_log_file_path",
    "get_logger",
    "get_peak_rss_mb",
    "get_process_rss_mb",
    "log_stage",
    "redact_text",
    "setup_nano_logging",
    "stage_scope",
]
