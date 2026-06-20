"""Tests for boomber.advanced.dashboard.

The headless data plane (TelemetryHub history/latest/publish + JSON serialization) is
exercised with stdlib + numpy only. The FastAPI/websocket server path is guarded with
``pytest.importorskip("fastapi")`` so it is skipped in the minimal test env.
"""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest

from boomber.advanced import dashboard
from boomber.advanced.contracts import (
    Detection,
    InterceptSolution,
    SessionFrame,
    TelemetrySink,
    TrackState,
)


# ---------------------------------------------------------------------------- helpers
def _track_state(pos, vel=(0.0, 0.0, 0.0), t=0.0) -> TrackState:
    return TrackState(
        position=np.asarray(pos, float),
        velocity=np.asarray(vel, float),
        acceleration=np.zeros(3),
        timestamp=t,
        covariance=np.eye(9),
    )


def _solution(feasible=True) -> InterceptSolution:
    return InterceptSolution(
        feasible=feasible,
        turn_to_deg=12.0,
        elevation_deg=5.0,
        intercept_point=np.array([0.4, 0.05, 0.45]),
        intercept_time=0.3,
        throw_time=0.1,
        launch_speed=4.0,
        reason="" if feasible else "out of range",
    )


def _frame(i: int = 0, feasible=True, threw=False) -> SessionFrame:
    return SessionFrame(
        timestamp=0.1 * i,
        detection=Detection(u=320.0, v=240.0, width=20.0, height=20.0,
                            confidence=0.9, timestamp=0.1 * i, class_name="ball"),
        state=_track_state([0.1 * i, 0.0, 0.5 + 0.01 * i], vel=(1.0, 0.0, 0.5), t=0.1 * i),
        solution=_solution(feasible),
        threw=threw,
    )


class _FakeWS:
    """Minimal async websocket stand-in capturing send_text payloads."""

    def __init__(self, fail: bool = False) -> None:
        self.sent: list[str] = []
        self.fail = fail

    async def send_text(self, text: str) -> None:
        if self.fail:
            raise RuntimeError("socket closed")
        self.sent.append(text)


# ------------------------------------------------------------------ import safety / data
def test_import_is_safe_without_fastapi():
    import importlib

    mod = importlib.import_module("boomber.advanced.dashboard")
    assert hasattr(mod, "TelemetryHub")
    assert hasattr(mod, "DASHBOARD_HTML")


def test_hub_satisfies_telemetry_sink_protocol():
    hub = dashboard.TelemetryHub()
    assert isinstance(hub, TelemetrySink)


def test_publish_and_latest():
    hub = dashboard.TelemetryHub()
    assert hub.latest() is None
    assert hub.history() == []

    hub.publish(_frame(0))
    hub.publish(_frame(1, feasible=False))

    latest = hub.latest()
    assert latest is not None
    assert latest["solution"]["feasible"] is False
    assert len(hub.history()) == 2


def test_history_is_bounded_by_max_history():
    hub = dashboard.TelemetryHub(max_history=5)
    for i in range(20):
        hub.publish(_frame(i))
    hist = hub.history()
    assert len(hist) == 5
    # Oldest dropped: the retained window is the last 5 timestamps.
    times = [round(h["timestamp"], 5) for h in hist]
    assert times == [round(0.1 * i, 5) for i in range(15, 20)]


def test_telemetry_dict_is_json_dumpable():
    # Core requirement: a published telemetry payload must be plain-JSON serializable.
    hub = dashboard.TelemetryHub()
    hub.publish(_frame(3, threw=True))
    payload = hub.latest()

    text = json.dumps(payload)  # must not raise
    back = json.loads(text)
    assert back["threw"] is True
    assert back["state"]["position"][0] == pytest.approx(0.3)
    assert back["detection"]["class_name"] == "ball"

    # And the whole history dumps too.
    json.dumps(hub.history())


def test_history_payloads_contain_no_numpy():
    hub = dashboard.TelemetryHub()
    hub.publish(_frame(1))
    payload = hub.latest()
    pos = payload["state"]["position"]
    assert isinstance(pos, list)
    assert all(isinstance(x, float) for x in pos)


def test_record_adapts_pipeline_result():
    # A PipelineResult-shaped object should adapt + publish without importing pipeline heavy.
    class _Result:
        timestamp = 0.5
        frame = np.zeros((4, 4, 3), dtype=np.uint8)  # image is dropped on adapt
        detection = Detection(u=1.0, v=2.0, width=3.0, height=4.0,
                              confidence=0.8, timestamp=0.5, class_name="ball")
        observation = None
        state = _track_state([0.2, 0.1, 0.6], t=0.5)
        trajectory = None
        solution = _solution(True)
        threw = True

    hub = dashboard.TelemetryHub()
    hub.record(_Result())
    payload = hub.latest()
    assert payload is not None
    assert "frame" not in payload  # raw image not serialized
    assert payload["threw"] is True
    json.dumps(payload)  # still JSON-safe


def test_result_to_session_frame_drops_image():
    class _Result:
        timestamp = 1.0
        frame = np.zeros((2, 2, 3))
        detection = None
        observation = None
        state = None
        trajectory = None
        solution = None
        threw = False

    sf = dashboard.result_to_session_frame(_Result())
    assert isinstance(sf, SessionFrame)
    assert sf.timestamp == 1.0
    assert sf.detection is None


def test_clear_empties_history():
    hub = dashboard.TelemetryHub()
    hub.publish(_frame(0))
    hub.clear()
    assert hub.history() == []
    assert hub.latest() is None


# ------------------------------------------------------------------ websocket fanout
def test_broadcast_helper_sends_to_all_clients():
    a, b = _FakeWS(), _FakeWS()
    clients = {a, b}
    payload = _frame(0).to_dict()
    asyncio.run(dashboard._broadcast(clients, payload))
    assert len(a.sent) == 1 and len(b.sent) == 1
    # The sent text is exactly the JSON payload.
    assert json.loads(a.sent[0])["timestamp"] == pytest.approx(0.0)
    # No client dropped.
    assert clients == {a, b}


def test_broadcast_helper_drops_failing_client():
    good, bad = _FakeWS(), _FakeWS(fail=True)
    clients = {good, bad}
    asyncio.run(dashboard._broadcast(clients, _frame(0).to_dict()))
    assert good.sent  # good client still received
    assert bad not in clients  # failing client pruned


def test_hub_broadcast_method_fans_out():
    hub = dashboard.TelemetryHub()
    ws = _FakeWS()
    hub._clients.add(ws)
    asyncio.run(hub._broadcast(_frame(2).to_dict()))
    assert len(ws.sent) == 1
    assert json.loads(ws.sent[0])["timestamp"] == pytest.approx(0.2)


def test_fanout_noop_without_loop_or_clients():
    # No running loop / no clients -> publish must not raise and must not need a server.
    hub = dashboard.TelemetryHub()
    hub.publish(_frame(0))  # _loop is None, _clients empty -> silent
    assert hub.latest() is not None


# ------------------------------------------------------------------ FastAPI server path
def test_build_app_routes_and_html():
    pytest.importorskip("fastapi")
    starlette_testclient = pytest.importorskip("starlette.testclient")

    hub = dashboard.TelemetryHub()
    hub.publish(_frame(0))
    hub.publish(_frame(1, threw=True))

    app = hub.build_app()
    client = starlette_testclient.TestClient(app)

    # Index serves the bundled HTML page with a canvas.
    r = client.get("/")
    assert r.status_code == 200
    assert "<canvas" in r.text

    # History + latest endpoints return the JSON-safe payloads.
    rh = client.get("/api/history")
    assert rh.status_code == 200
    assert len(rh.json()) == 2

    rl = client.get("/api/latest")
    assert rl.status_code == 200
    assert rl.json()["threw"] is True


def test_websocket_streams_history_and_live_frames():
    pytest.importorskip("fastapi")
    starlette_testclient = pytest.importorskip("starlette.testclient")

    hub = dashboard.TelemetryHub()
    hub.publish(_frame(0))  # pre-existing history replayed on connect

    app = hub.build_app()
    client = starlette_testclient.TestClient(app)

    with client.websocket_connect("/ws") as ws:
        first = ws.receive_json()  # replayed history frame
        assert first["timestamp"] == pytest.approx(0.0)
        # A newly published frame is fanned out live to the connected client.
        hub.publish(_frame(1, threw=True))
        live = ws.receive_json()
        assert live["threw"] is True
