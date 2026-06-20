"""Structured logging + lightweight timing/rate helpers for the advanced subpackage.

Phase-2 modules are long-running (pipeline loops, dashboards, evaluation sweeps), so they
need a consistent way to (a) configure the ``boomber`` logger tree once, (b) time blocks of
work, and (c) measure throughput (FPS) / latency without dragging in a metrics dependency.

Everything here is **stdlib only** (the :mod:`logging`, :mod:`time`, :mod:`json` modules),
so the module is always import-safe. The public surface intentionally provides both the
short names used elsewhere in the spec (``configure_logging``, ``RateCounter``) and the
architect's aliases (``setup_logging``, ``RateLimitedLogger``, ``Timer``, ``timed``,
``get_logger``) so any caller in the advanced package resolves cleanly.

Conventions:

* All advanced logging hangs off the root ``"boomber"`` logger; :func:`get_logger`
  returns a child of it by default.
* Timers report elapsed time in milliseconds (``elapsed_ms``) to match the
  ``latency_ms`` fields used across :mod:`boomber.advanced.contracts`.
"""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from contextlib import ContextDecorator
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Deque, Optional

# The single root logger every advanced module logs under.
ROOT_LOGGER_NAME = "boomber"

__all__ = [
    "configure_logging",
    "setup_logging",
    "get_logger",
    "JsonFormatter",
    "Timer",
    "timed",
    "RateCounter",
    "RateLimitedLogger",
]


# --------------------------------------------------------------------------------------
# Formatters
# --------------------------------------------------------------------------------------
class JsonFormatter(logging.Formatter):
    """Render a :class:`logging.LogRecord` as a single-line JSON object.

    Emits the common fields plus any ``extra=`` keys the caller attached to the record,
    so structured log shippers can parse it without a regex.
    """

    # Record attributes that are intrinsic to LogRecord and should not be treated as
    # user-supplied ``extra`` payload.
    _RESERVED = frozenset(
        vars(logging.makeLogRecord({})).keys()
        | {"message", "asctime", "taskName"}
    )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": record.created,
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        # Surface any structured extras attached via logger.x(..., extra={...}).
        for key, val in record.__dict__.items():
            if key not in self._RESERVED and not key.startswith("_"):
                try:
                    json.dumps(val)  # only keep JSON-serializable extras
                    payload[key] = val
                except (TypeError, ValueError):
                    payload[key] = repr(val)
        return json.dumps(payload, default=str)


def _make_handler(stream_or_file: Optional[Path], json_format: bool) -> logging.Handler:
    """Build a configured handler; ``None`` path -> ``StreamHandler`` (stderr)."""
    handler: logging.Handler
    if stream_or_file is None:
        handler = logging.StreamHandler()
    else:
        stream_or_file.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(stream_or_file)
    if json_format:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)-7s %(name)s | %(message)s",
                datefmt="%H:%M:%S",
            )
        )
    return handler


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
def configure_logging(
    level: str | int = "INFO",
    json_format: bool = False,
    logfile: str | Path | None = None,
) -> logging.Logger:
    """Configure (idempotently) the root ``boomber`` logger and return it.

    ``level`` may be a name (``"INFO"``) or numeric level. ``json_format`` switches the
    console handler to :class:`JsonFormatter`. When ``logfile`` is given an additional
    file handler is attached. Existing handlers on the ``boomber`` logger are cleared first
    so repeated calls (tests, re-entry) do not stack duplicate handlers.
    """
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    if isinstance(level, str):
        level = logging.getLevelName(level.upper())
        if not isinstance(level, int):  # unknown name -> sane default
            level = logging.INFO
    logger.setLevel(level)

    # Reset to avoid duplicate handlers across repeated configuration calls.
    for h in list(logger.handlers):
        logger.removeHandler(h)
        try:
            h.close()
        except Exception:  # pragma: no cover - handler close is best-effort
            pass

    logger.addHandler(_make_handler(None, json_format))
    if logfile is not None:
        logger.addHandler(_make_handler(Path(logfile), json_format))

    # Don't propagate to the (often noisy) global root logger.
    logger.propagate = False
    return logger


# Architect-spec alias.
setup_logging = configure_logging


def get_logger(name: str = "boomber.advanced") -> logging.Logger:
    """Return a logger under the ``boomber`` tree (so it inherits configured handlers)."""
    if name == ROOT_LOGGER_NAME or name.startswith(ROOT_LOGGER_NAME + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")


# --------------------------------------------------------------------------------------
# Timing
# --------------------------------------------------------------------------------------
class Timer(ContextDecorator):
    """Measure a wall-clock block; usable as a context manager *or* a decorator.

    On exit it records :attr:`elapsed_s` / :attr:`elapsed_ms` and (if a logger is given,
    or a ``name`` is set) logs a debug line. Uses :func:`time.perf_counter` for monotonic,
    high-resolution timing.

    Example::

        with Timer("detect", logger) as t:
            run_detector()
        print(t.elapsed_ms)

        @Timer("step")
        def step(): ...
    """

    def __init__(self, name: str = "", logger: logging.Logger | None = None) -> None:
        self.name = name
        self.logger = logger
        self.elapsed_s: float = 0.0
        self._start: float | None = None

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> bool:
        # Guard against __exit__ without __enter__ (shouldn't happen, but be safe).
        start = self._start if self._start is not None else time.perf_counter()
        self.elapsed_s = time.perf_counter() - start
        if self.logger is not None:
            label = self.name or "block"
            self.logger.debug("%s took %.2f ms", label, self.elapsed_ms)
        return False  # never suppress exceptions

    @property
    def elapsed_ms(self) -> float:
        """Elapsed time of the last completed block, in milliseconds."""
        return self.elapsed_s * 1000.0


def timed(name: str = "", logger: logging.Logger | None = None) -> Callable[[Callable], Callable]:
    """Decorator wrapping a function call in a :class:`Timer` (logs elapsed on return)."""

    def decorator(fn: Callable) -> Callable:
        label = name or getattr(fn, "__name__", "fn")

        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with Timer(label, logger):
                return fn(*args, **kwargs)

        return wrapper

    return decorator


# --------------------------------------------------------------------------------------
# Throughput / latency measurement
# --------------------------------------------------------------------------------------
class RateCounter:
    """Sliding-window throughput (FPS) + per-event latency tracker.

    Call :meth:`tick` once per processed event (e.g. per pipeline frame). The counter keeps
    the last ``window`` tick timestamps and derives:

    * :attr:`fps` — events per second over the window (0.0 until 2 ticks are seen).
    * :attr:`mean_latency_ms` — mean inter-tick interval over the window, in ms.

    Optionally feed an explicit per-event compute time to :meth:`tick(latency_s=...)` to
    track *work* latency separately from wall-clock spacing. Uses an injectable ``clock``
    for deterministic tests. Pure stdlib, allocation-light (bounded deques).
    """

    def __init__(self, window: int = 30, clock: Callable[[], float] = time.perf_counter) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self.window = int(window)
        self._clock = clock
        self._stamps: Deque[float] = deque(maxlen=self.window)
        self._latencies: Deque[float] = deque(maxlen=self.window)
        self._count = 0

    def tick(self, latency_s: float | None = None) -> None:
        """Register one processed event at the current clock time.

        ``latency_s`` (optional) is the explicit compute time for this event; when omitted
        the inter-tick wall-clock spacing is used as the latency proxy.
        """
        t = self._clock()
        if latency_s is None and self._stamps:
            latency_s = t - self._stamps[-1]
        if latency_s is not None:
            self._latencies.append(max(0.0, float(latency_s)))
        self._stamps.append(t)
        self._count += 1

    @property
    def count(self) -> int:
        """Total number of ticks observed (across all windows)."""
        return self._count

    @property
    def fps(self) -> float:
        """Events per second over the current window (0.0 with fewer than 2 ticks)."""
        if len(self._stamps) < 2:
            return 0.0
        span = self._stamps[-1] - self._stamps[0]
        if span <= 0.0:
            return 0.0
        # (n-1) intervals across n stamps.
        return (len(self._stamps) - 1) / span

    @property
    def mean_latency_ms(self) -> float:
        """Mean per-event latency over the window, in milliseconds (0.0 if none)."""
        if not self._latencies:
            return 0.0
        return 1000.0 * sum(self._latencies) / len(self._latencies)

    def reset(self) -> None:
        """Clear the window (keeps the configured ``window`` size)."""
        self._stamps.clear()
        self._latencies.clear()
        self._count = 0


class RateLimitedLogger:
    """Throttle log emission to at most one message every ``every_s`` seconds (per level).

    Wraps an existing logger so hot loops can log progress without flooding. Suppressed
    calls are silently dropped; the next call after ``every_s`` elapses goes through. Each
    level (info/warning/...) is throttled independently. Injectable ``clock`` for tests.
    """

    def __init__(
        self,
        logger: logging.Logger,
        every_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.logger = logger
        self.every_s = float(every_s)
        self._clock = clock
        self._last: dict[int, float] = {}

    def _allowed(self, level: int) -> bool:
        t = self._clock()
        last = self._last.get(level)
        if last is None or (t - last) >= self.every_s:
            self._last[level] = t
            return True
        return False

    def log(self, level: int, msg: str, *args: Any, **kwargs: Any) -> bool:
        """Emit ``msg`` at ``level`` if the throttle window has elapsed; return True if so."""
        if self._allowed(level):
            self.logger.log(level, msg, *args, **kwargs)
            return True
        return False

    def debug(self, msg: str, *args: Any, **kwargs: Any) -> bool:
        return self.log(logging.DEBUG, msg, *args, **kwargs)

    def info(self, msg: str, *args: Any, **kwargs: Any) -> bool:
        return self.log(logging.INFO, msg, *args, **kwargs)

    def warning(self, msg: str, *args: Any, **kwargs: Any) -> bool:
        return self.log(logging.WARNING, msg, *args, **kwargs)

    def error(self, msg: str, *args: Any, **kwargs: Any) -> bool:
        return self.log(logging.ERROR, msg, *args, **kwargs)

    def reset(self) -> None:
        """Forget all throttle timestamps (next call at every level passes)."""
        self._last.clear()
