"""Tests for :mod:`boomber.advanced.evaluation`.

Deterministic, hardware-free, installed-deps-only (numpy + core boomber). Asserts that a
seeded scenario suite runs through the real pipeline and produces a populated
:class:`EvalReport` with finite, sensible metrics, and that results are reproducible.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from boomber.config import AppConfig
from boomber.advanced import evaluation as ev
from boomber.advanced.contracts import EvalMetrics, EvalReport


# Metric fields that must be reproducible across identical seeded runs (latency_ms is
# wall-clock timing and is intentionally excluded).
DETERMINISTIC_FIELDS = (
    "scenario",
    "hit",
    "feasible",
    "threw",
    "intercept_error_m",
    "aim_error_deg",
    "track_rmse_m",
    "detection_rate",
    "n_frames",
)


def _cfg() -> AppConfig:
    return AppConfig()


def _metrics_equal(a: EvalMetrics, b: EvalMetrics) -> bool:
    for f in DETERMINISTIC_FIELDS:
        va, vb = getattr(a, f), getattr(b, f)
        if isinstance(va, float) and isinstance(vb, float):
            if math.isnan(va) and math.isnan(vb):
                continue
            if not math.isclose(va, vb, rel_tol=0, abs_tol=1e-12):
                return False
        elif va != vb:
            return False
    return True


# --------------------------------------------------------------------------------------
# Scenario generation
# --------------------------------------------------------------------------------------
def test_standard_suite_is_curated_and_named():
    gen = ev.ScenarioGenerator(seed=0)
    suite = gen.standard_suite(_cfg())
    assert len(suite) >= 4
    names = [s.name for s in suite]
    assert len(names) == len(set(names))  # unique names
    assert "far_infeasible" in names      # the infeasible-but-aims case is present
    for s in suite:
        assert isinstance(s, ev.Scenario)
        assert s.duration_s > 0 and s.fps > 0
        # extrinsic is well-formed
        R, C = s.extrinsic()
        assert R.shape == (3, 3) and C.shape == (3,)


def test_random_scenarios_are_seed_reproducible():
    a = ev.ScenarioGenerator(seed=7).random(6, _cfg())
    b = ev.ScenarioGenerator(seed=7).random(6, _cfg())
    assert len(a) == len(b) == 6
    for sa, sb in zip(a, b):
        assert sa.name == sb.name
        assert np.allclose(sa.target.p0, sb.target.p0)
        assert np.allclose(sa.target.v0, sb.target.v0)
    # A different seed gives a different draw.
    c = ev.ScenarioGenerator(seed=8).random(6, _cfg())
    assert not np.allclose(a[0].target.v0, c[0].target.v0)


# --------------------------------------------------------------------------------------
# Running + scoring
# --------------------------------------------------------------------------------------
def test_run_scenario_returns_finite_populated_metrics():
    cfg = _cfg()
    scn = ev.ScenarioGenerator(seed=0).standard_suite(cfg)[0]  # the "lob" case
    m = ev.run_scenario(scn, cfg)

    assert isinstance(m, EvalMetrics)
    assert m.scenario == scn.name
    assert m.n_frames > 0
    # The lob is framed and reachable: it should detect, track well, and find a throw.
    assert 0.0 < m.detection_rate <= 1.0
    assert math.isfinite(m.track_rmse_m) and m.track_rmse_m < 0.05
    assert math.isfinite(m.aim_error_deg) and m.aim_error_deg < 5.0
    assert math.isfinite(m.latency_ms) and m.latency_ms >= 0.0
    assert m.feasible and m.threw
    assert math.isfinite(m.intercept_error_m)
    # extra bookkeeping is populated
    assert "time_to_first_feasible_s" in m.extra
    assert m.extra["n_detections"] >= 1
    assert math.isfinite(m.extra["time_to_first_feasible_s"])


def test_far_target_is_infeasible_but_still_tracked():
    cfg = _cfg()
    suite = ev.ScenarioGenerator(seed=0).standard_suite(cfg)
    far = next(s for s in suite if s.name == "far_infeasible")
    m = ev.run_scenario(far, cfg)
    assert not m.feasible
    assert not m.threw
    assert not m.hit
    # Intercept error is undefined when never feasible.
    assert math.isnan(m.intercept_error_m)
    # It is still detected and aimed at (finite aim error).
    assert m.detection_rate > 0.0
    assert math.isfinite(m.aim_error_deg)


def test_evaluate_builds_populated_report():
    cfg = _cfg()
    suite = ev.ScenarioGenerator(seed=0).standard_suite(cfg)
    report = ev.evaluate(suite, cfg, config_name="standard")

    assert isinstance(report, EvalReport)
    assert report.config_name == "standard"
    assert report.n == len(suite)
    assert 0.0 <= report.hit_rate <= 1.0
    assert 0.0 <= report.feasible_rate <= 1.0
    # At least one scenario is feasible and at least one is not -> a meaningful spread.
    assert any(m.feasible for m in report.metrics)
    assert any(not m.feasible for m in report.metrics)

    summary = report.summary()
    for key in (
        "n",
        "hit_rate",
        "feasible_rate",
        "mean_aim_error_deg",
        "mean_track_rmse_m",
        "mean_detection_rate",
        "mean_latency_ms",
    ):
        assert key in summary
    # Mean aggregates over real runs are finite.
    assert math.isfinite(summary["mean_aim_error_deg"])
    assert math.isfinite(summary["mean_track_rmse_m"])
    assert 0.0 < summary["mean_detection_rate"] <= 1.0
    assert math.isfinite(summary["mean_latency_ms"])


def test_report_is_deterministic_for_fixed_seed():
    cfg = _cfg()

    def build() -> EvalReport:
        suite = ev.ScenarioGenerator(seed=3).standard_suite(cfg)
        return ev.evaluate(suite, cfg, config_name="det")

    a, b = build(), build()
    assert a.n == b.n
    assert a.hit_rate == b.hit_rate
    assert a.feasible_rate == b.feasible_rate
    for ma, mb in zip(a.metrics, b.metrics):
        assert _metrics_equal(ma, mb), f"non-deterministic metrics for {ma.scenario}"


def test_run_scenario_accepts_injected_pipeline_builder():
    cfg = _cfg()
    scn = ev.ScenarioGenerator(seed=0).standard_suite(cfg)[0]

    calls = {"n": 0}
    default_builder = ev._build_default_pipeline

    def builder(scenario, c):
        calls["n"] += 1
        return default_builder(scenario, c)

    m = ev.run_scenario(scn, cfg, build_pipeline=builder)
    assert calls["n"] == 1
    assert m.n_frames > 0


# --------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------
def test_print_report_renders_card_with_all_scenarios():
    cfg = _cfg()
    report = ev.evaluate(
        ev.ScenarioGenerator(seed=0).standard_suite(cfg), cfg, config_name="card"
    )

    captured: list[str] = []
    text = ev.print_report(report, printer=captured.append)

    assert captured and captured[0] == text
    assert "card" in text
    # Every scenario appears in the table.
    for m in report.metrics:
        assert m.scenario in text
    # Headline aggregates are present.
    assert "hit_rate" in text and "feasible_rate" in text


def test_empty_report_summary_is_safe():
    report = EvalReport(metrics=[], config_name="empty")
    assert report.n == 0
    assert report.hit_rate == 0.0
    assert report.feasible_rate == 0.0
    s = report.summary()
    assert s["n"] == 0
    # No metrics -> mean aggregates are NaN, not a crash.
    assert math.isnan(s["mean_aim_error_deg"])
    # print_report tolerates an empty report.
    text = ev.print_report(report, printer=lambda _s: None)
    assert "empty" in text


def test_evaluation_imports_without_heavy_deps():
    # Importing the module must not pull in matplotlib/fastapi/torch/etc.
    import importlib
    import sys

    mod = importlib.import_module("boomber.advanced.evaluation")
    assert mod is not None
    for heavy in ("matplotlib", "fastapi", "uvicorn", "torch", "ultralytics", "open3d", "lerobot"):
        assert heavy not in sys.modules, f"{heavy} should not be imported by evaluation"
