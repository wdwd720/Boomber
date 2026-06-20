"""Tests for boomber.advanced.logging_setup (deterministic, hardware-free, stdlib-only)."""

from __future__ import annotations

import json
import logging
import time

from boomber.advanced.logging_setup import (
    JsonFormatter,
    RateCounter,
    RateLimitedLogger,
    Timer,
    configure_logging,
    get_logger,
    setup_logging,
    timed,
)


# --------------------------------------------------------------------------------------
# Import / configuration safety
# --------------------------------------------------------------------------------------
def test_import_is_safe():
    # Module must import with only stdlib (no heavy top-level imports).
    import boomber.advanced.logging_setup as m  # noqa: F401


def test_configure_logging_does_not_raise():
    logger = configure_logging("DEBUG")
    assert isinstance(logger, logging.Logger)
    assert logger.name == "boomber"
    assert logger.level == logging.DEBUG


def test_configure_logging_numeric_and_unknown_level():
    assert configure_logging(logging.WARNING).level == logging.WARNING
    # Unknown name falls back to INFO rather than raising.
    assert configure_logging("NOPE").level == logging.INFO


def test_setup_logging_is_configure_logging_alias():
    assert setup_logging is configure_logging


def test_configure_logging_is_idempotent_no_handler_stacking():
    configure_logging("INFO")
    n1 = len(logging.getLogger("boomber").handlers)
    configure_logging("INFO")
    n2 = len(logging.getLogger("boomber").handlers)
    # Repeated configuration must not pile up duplicate handlers.
    assert n1 == n2 == 1


def test_configure_logging_json_handler_attached():
    logger = configure_logging("INFO", json_format=True)
    assert any(isinstance(h.formatter, JsonFormatter) for h in logger.handlers)


def test_configure_logging_writes_to_logfile(tmp_path):
    logfile = tmp_path / "sub" / "boomber.log"
    logger = configure_logging("INFO", json_format=True, logfile=logfile)
    logger.info("hello-file")
    for h in logger.handlers:
        h.flush()
    assert logfile.exists()
    line = logfile.read_text().strip().splitlines()[-1]
    payload = json.loads(line)  # JSON formatter -> parseable line
    assert payload["msg"] == "hello-file"
    assert payload["level"] == "INFO"
    # tidy up file handler so the temp dir can be removed cleanly
    configure_logging("INFO")


def test_get_logger_under_boomber_tree():
    assert get_logger("foo").name == "boomber.foo"
    assert get_logger("boomber.bar").name == "boomber.bar"
    assert get_logger("boomber").name == "boomber"


# --------------------------------------------------------------------------------------
# JsonFormatter
# --------------------------------------------------------------------------------------
def test_json_formatter_emits_parseable_line_with_extra():
    fmt = JsonFormatter()
    rec = logging.LogRecord(
        name="boomber.test", level=logging.INFO, pathname=__file__, lineno=1,
        msg="m=%d", args=(7,), exc_info=None,
    )
    rec.fps = 29.5  # structured extra
    payload = json.loads(fmt.format(rec))
    assert payload["msg"] == "m=7"
    assert payload["level"] == "INFO"
    assert payload["logger"] == "boomber.test"
    assert payload["fps"] == 29.5


# --------------------------------------------------------------------------------------
# Timer
# --------------------------------------------------------------------------------------
def test_timer_measures_positive_elapsed():
    with Timer("work") as t:
        # Tiny real sleep so the elapsed time is strictly > 0 on any clock.
        s = 0.0
        for i in range(10000):
            s += i
    assert t.elapsed_s > 0.0
    assert t.elapsed_ms > 0.0
    assert abs(t.elapsed_ms - t.elapsed_s * 1000.0) < 1e-9


def test_timer_elapsed_matches_monkeypatched_clock(monkeypatch):
    seq = iter([1.0, 1.250])
    monkeypatch.setattr(time, "perf_counter", lambda: next(seq))
    with Timer("blk") as t:
        pass
    assert abs(t.elapsed_ms - 250.0) < 1e-9


def test_timer_does_not_suppress_exceptions():
    raised = False
    try:
        with Timer("boom"):
            raise ValueError("x")
    except ValueError:
        raised = True
    assert raised


def test_timer_logs_when_logger_given(caplog):
    logger = logging.getLogger("boomber.timer_test")
    logger.setLevel(logging.DEBUG)
    # Attach caplog's handler directly so capture is independent of the boomber
    # tree's propagate flag (configure_logging sets boomber.propagate = False).
    logger.addHandler(caplog.handler)
    try:
        with Timer("named-block", logger):
            pass
    finally:
        logger.removeHandler(caplog.handler)
    assert any("named-block" in r.message for r in caplog.records)


def test_timed_decorator_times_function():
    @timed("compute")
    def compute(a, b):
        return a + b

    assert compute(2, 3) == 5  # decorator preserves return value


# --------------------------------------------------------------------------------------
# RateCounter
# --------------------------------------------------------------------------------------
def test_rate_counter_computes_rate_with_fake_clock():
    # Ticks 0.0, 0.1, 0.2, ... -> 10 fps exactly.
    clock = {"t": 0.0}
    rc = RateCounter(window=30, clock=lambda: clock["t"])
    rc.tick()
    for _ in range(9):
        clock["t"] += 0.1
        rc.tick()
    assert abs(rc.fps - 10.0) < 1e-6
    assert rc.count == 10


def test_rate_counter_zero_until_two_ticks():
    rc = RateCounter(clock=lambda: 0.0)
    assert rc.fps == 0.0  # no ticks
    rc.tick()
    assert rc.fps == 0.0  # single tick still has no interval


def test_rate_counter_mean_latency_explicit():
    rc = RateCounter(clock=lambda: 0.0)
    rc.tick(latency_s=0.02)
    rc.tick(latency_s=0.04)
    assert abs(rc.mean_latency_ms - 30.0) < 1e-9  # mean(20ms, 40ms)


def test_rate_counter_mean_latency_from_spacing():
    clock = {"t": 0.0}
    rc = RateCounter(clock=lambda: clock["t"])
    rc.tick()           # no interval yet
    clock["t"] = 0.05
    rc.tick()           # spacing 50ms
    clock["t"] = 0.15
    rc.tick()           # spacing 100ms
    assert abs(rc.mean_latency_ms - 75.0) < 1e-9  # mean(50, 100)


def test_rate_counter_window_is_bounded():
    clock = {"t": 0.0}
    rc = RateCounter(window=3, clock=lambda: clock["t"])
    for _ in range(10):
        clock["t"] += 0.1
        rc.tick()
    # Only the last `window` stamps are retained; fps still computed over the window.
    assert rc.count == 10
    assert abs(rc.fps - 10.0) < 1e-6


def test_rate_counter_reset():
    rc = RateCounter(clock=lambda: 0.0)
    rc.tick(latency_s=0.01)
    rc.reset()
    assert rc.count == 0
    assert rc.fps == 0.0
    assert rc.mean_latency_ms == 0.0


def test_rate_counter_rejects_bad_window():
    import pytest

    with pytest.raises(ValueError):
        RateCounter(window=0)


# --------------------------------------------------------------------------------------
# RateLimitedLogger
# --------------------------------------------------------------------------------------
def test_rate_limited_logger_throttles(caplog):
    clock = {"t": 0.0}
    base = logging.getLogger("boomber.ratelimit_test")
    base.setLevel(logging.INFO)
    rl = RateLimitedLogger(base, every_s=1.0, clock=lambda: clock["t"])
    # Attach caplog's handler directly (independent of boomber tree propagation,
    # which configure_logging sets to False).
    base.addHandler(caplog.handler)
    try:
        assert rl.info("first") is True        # first always passes
        assert rl.info("suppressed") is False  # within window -> dropped
        clock["t"] = 1.5
        assert rl.info("second") is True       # window elapsed -> passes
    finally:
        base.removeHandler(caplog.handler)

    messages = [r.message for r in caplog.records]
    assert "first" in messages
    assert "second" in messages
    assert "suppressed" not in messages


def test_rate_limited_logger_levels_independent():
    clock = {"t": 0.0}
    base = logging.getLogger("boomber.ratelimit_levels")
    rl = RateLimitedLogger(base, every_s=10.0, clock=lambda: clock["t"])
    # Different levels are throttled independently.
    assert rl.info("i") is True
    assert rl.warning("w") is True
    assert rl.info("i2") is False  # info still throttled
    assert rl.warning("w2") is False  # warning still throttled


def test_rate_limited_logger_reset():
    clock = {"t": 0.0}
    base = logging.getLogger("boomber.ratelimit_reset")
    rl = RateLimitedLogger(base, every_s=10.0, clock=lambda: clock["t"])
    assert rl.info("a") is True
    assert rl.info("b") is False
    rl.reset()
    assert rl.info("c") is True  # reset clears throttle state
