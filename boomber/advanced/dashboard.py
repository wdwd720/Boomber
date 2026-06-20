"""Live telemetry hub + FastAPI/websocket dashboard for Boomber sessions.

Two concerns, split so the data plane is testable without any web dep:

* :class:`TelemetryHub` is the **headless** data plane — it satisfies the
  :class:`~boomber.advanced.contracts.TelemetrySink` protocol, keeps a bounded ring of the
  most recent :class:`~boomber.advanced.contracts.SessionFrame` snapshots (already serialized
  via :meth:`SessionFrame.to_dict`), and fans each new frame out to any connected websocket
  clients. It works perfectly with *no* web framework installed: you can ``publish`` frames
  and read :meth:`history`/:meth:`latest` as plain JSON-safe dicts.
* The web plane — :meth:`TelemetryHub.build_app` (FastAPI app) and :meth:`TelemetryHub.serve`
  (uvicorn) — imports ``fastapi``/``uvicorn`` *lazily inside the methods*, so importing this
  module never requires them. The app serves a single self-contained HTML page that renders
  the live telemetry on a ``<canvas>`` (top-down arm-frame view) and streams frames over a
  ``/ws`` websocket.

Everything on the wire is a :class:`SessionFrame.to_dict` payload (arm frame, x-forward /
y-left / z-up, metres) — the same JSON contract used by recording/replay, so a dashboard, a
recorder, and a log all consume identical dicts.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections import deque
from typing import TYPE_CHECKING, Any, Optional

from boomber.advanced.contracts import SessionFrame

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    from boomber.pipeline import PipelineResult


def result_to_session_frame(result: "PipelineResult") -> SessionFrame:
    """Adapt a core :class:`~boomber.pipeline.PipelineResult` to a :class:`SessionFrame`.

    The raw camera ``frame`` image is intentionally dropped (sessions stay lightweight); only
    the targeting artefacts that serialize cleanly are carried over. Shared with the recorder
    via the identical mapping so telemetry and recordings round-trip the same way.
    """
    return SessionFrame(
        timestamp=float(result.timestamp),
        detection=result.detection,
        state=result.state,
        solution=result.solution,
        threw=bool(result.threw),
    )


class TelemetryHub:
    """Collects :class:`SessionFrame` telemetry and (optionally) serves a live dashboard.

    Satisfies :class:`~boomber.advanced.contracts.TelemetrySink`. The hub is fully usable
    headless: construct it, :meth:`publish` frames, and inspect :meth:`history`/:meth:`latest`
    without ever importing fastapi/uvicorn. The web surface is created on demand.
    """

    def __init__(self, max_history: int = 500) -> None:
        self.max_history = int(max_history)
        # Store already-serialized dicts so history()/the websocket never re-touch numpy.
        self._history: deque[dict[str, Any]] = deque(maxlen=self.max_history)
        self._lock = threading.Lock()
        # Connected websocket clients. Populated only on the FastAPI path.
        self._clients: set[Any] = set()
        # The event loop the server runs on, captured in build_app's startup, used to
        # marshal publish() calls (which may arrive from a worker thread) onto the loop.
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    # ------------------------------------------------------------------ data plane
    def publish(self, frame: SessionFrame) -> None:
        """Store ``frame`` (as a JSON-safe dict) and fan it out to websocket clients."""
        payload = frame.to_dict()
        with self._lock:
            self._history.append(payload)
        self._fanout(payload)

    def record(self, result: "PipelineResult") -> None:
        """Adapt a core :class:`~boomber.pipeline.PipelineResult` and publish it.

        Convenience so a hub can be dropped straight into ``TargetingPipeline(on_update=...)``.
        """
        self.publish(result_to_session_frame(result))

    def history(self) -> list[dict[str, Any]]:
        """Snapshot of the retained frames, oldest first (JSON-safe dicts)."""
        with self._lock:
            return list(self._history)

    def latest(self) -> Optional[dict[str, Any]]:
        """The most recently published frame dict, or ``None`` if nothing yet."""
        with self._lock:
            return self._history[-1] if self._history else None

    def clear(self) -> None:
        """Drop all retained history (clients stay connected)."""
        with self._lock:
            self._history.clear()

    # --------------------------------------------------------------- websocket fanout
    def _fanout(self, payload: dict[str, Any]) -> None:
        """Push ``payload`` to all connected websocket clients (best-effort, non-blocking).

        Marshals onto the server's event loop when called from another thread (the common
        case: the pipeline runs in a worker and publishes here). A no-op when no clients /
        no running server.
        """
        loop = self._loop
        if loop is None or not self._clients:
            return
        coro = self._broadcast(payload)
        try:
            if loop.is_running():
                asyncio.run_coroutine_threadsafe(coro, loop)
            else:  # pragma: no cover - defensive: loop not yet/anymore running
                coro.close()
        except RuntimeError:  # pragma: no cover - loop closing during shutdown
            coro.close()

    async def _broadcast(self, payload: dict[str, Any]) -> None:
        """Send ``payload`` as JSON text to every client; drop any that error out."""
        if not self._clients:
            return
        text = json.dumps(payload)
        dead: list[Any] = []
        for ws in list(self._clients):
            try:
                await ws.send_text(text)
            except Exception:  # noqa: BLE001 - a dropped client must not kill the loop
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)

    # ------------------------------------------------------------------- web plane
    def build_app(self):
        """Build and return a FastAPI app exposing the dashboard (fastapi imported lazily).

        Routes:

        * ``GET /``            — the bundled single-page HTML dashboard (canvas + websocket).
        * ``GET /api/history`` — JSON list of retained frame dicts.
        * ``GET /api/latest``  — the latest frame dict (or ``null``).
        * ``WS  /ws``          — streams each newly published frame as JSON text.
        """
        from contextlib import asynccontextmanager

        from fastapi import FastAPI, WebSocket, WebSocketDisconnect
        from fastapi.responses import HTMLResponse, JSONResponse

        @asynccontextmanager
        async def _lifespan(_app):
            # Capture the running loop so publish() from worker threads can fan out.
            self._loop = asyncio.get_running_loop()
            try:
                yield
            finally:
                self._loop = None

        app = FastAPI(title="Boomber Telemetry", lifespan=_lifespan)

        @app.get("/", response_class=HTMLResponse)
        async def index() -> str:  # pragma: no cover - static asset
            return DASHBOARD_HTML

        @app.get("/api/history")
        async def api_history() -> Any:
            return JSONResponse(self.history())

        @app.get("/api/latest")
        async def api_latest() -> Any:
            return JSONResponse(self.latest())

        async def ws_endpoint(websocket) -> None:  # pragma: no cover - live ws
            await websocket.accept()
            # Replay current history so a late client is immediately in sync.
            for payload in self.history():
                await websocket.send_text(json.dumps(payload))
            self._clients.add(websocket)
            try:
                while True:
                    # We only push; reads keep the socket alive / detect disconnect.
                    await websocket.receive_text()
            except WebSocketDisconnect:
                pass
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._clients.discard(websocket)

        # ``from __future__ import annotations`` stringizes signatures, which defeats
        # FastAPI's dependency resolution (it would treat ``websocket`` as a query param).
        # Bind the *real* WebSocket class so it is recognised as the socket parameter.
        ws_endpoint.__annotations__ = {"websocket": WebSocket, "return": None}
        app.add_api_websocket_route("/ws", ws_endpoint)

        return app

    def serve(self, host: str = "127.0.0.1", port: int = 8000) -> None:
        """Run the dashboard with uvicorn (blocking). uvicorn imported lazily."""
        import uvicorn

        uvicorn.run(self.build_app(), host=host, port=port)


# Internal coroutine name kept at module scope per the spec (``_broadcast``). The hub's bound
# method is the real implementation; this thin wrapper lets callers/tests reference it too.
async def _broadcast(clients: set[Any], payload: dict[str, Any]) -> None:
    """Send ``payload`` (JSON text) to every websocket in ``clients``; drop failures."""
    text = json.dumps(payload)
    dead: list[Any] = []
    for ws in list(clients):
        try:
            await ws.send_text(text)
        except Exception:  # noqa: BLE001
            dead.append(ws)
    for ws in dead:
        clients.discard(ws)


# --------------------------------------------------------------------------------------
# Bundled single-page dashboard. Pure HTML/JS, no external assets — renders the live
# telemetry stream onto a <canvas> as a top-down (x-forward, y-left) arm-frame view.
# --------------------------------------------------------------------------------------
DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Boomber Telemetry</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; background: #0c0f14; color: #d6deeb; font: 14px/1.4 system-ui, sans-serif; }
  header { padding: 12px 16px; background: #11151c; border-bottom: 1px solid #1f2733; }
  header h1 { margin: 0; font-size: 16px; font-weight: 600; }
  #wrap { display: flex; gap: 16px; padding: 16px; flex-wrap: wrap; }
  #view { background: #0a0d12; border: 1px solid #1f2733; border-radius: 8px; }
  #stats { min-width: 240px; }
  .stat { display: flex; justify-content: space-between; padding: 4px 0; border-bottom: 1px solid #161c25; }
  .stat span:last-child { color: #8fd6ff; font-variant-numeric: tabular-nums; }
  #status { font-size: 12px; color: #7c8aa0; }
  .ok { color: #5ad17a !important; }
  .no { color: #e06c75 !important; }
</style>
</head>
<body>
<header>
  <h1>Boomber Telemetry</h1>
  <div id="status">connecting...</div>
</header>
<div id="wrap">
  <canvas id="view" width="520" height="520"></canvas>
  <div id="stats">
    <div class="stat"><span>time</span><span id="s-time">-</span></div>
    <div class="stat"><span>target (x,y,z) m</span><span id="s-pos">-</span></div>
    <div class="stat"><span>speed m/s</span><span id="s-spd">-</span></div>
    <div class="stat"><span>turn_to deg</span><span id="s-turn">-</span></div>
    <div class="stat"><span>elevation deg</span><span id="s-elev">-</span></div>
    <div class="stat"><span>feasible</span><span id="s-feas">-</span></div>
    <div class="stat"><span>threw</span><span id="s-threw">-</span></div>
    <div class="stat"><span>frames</span><span id="s-n">0</span></div>
  </div>
</div>
<script>
(function () {
  var cv = document.getElementById('view');
  var ctx = cv.getContext('2d');
  var W = cv.width, H = cv.height, CX = W / 2, CY = H * 0.85;
  var SCALE = 110;            // pixels per metre
  var track = [];             // recent target positions (arm frame)
  var n = 0;

  function set(id, v) { document.getElementById(id).textContent = v; }
  function fmt(x) { return (x === null || x === undefined) ? '-' : (+x).toFixed(3); }

  // Arm frame -> canvas: x forward = up the screen, y left = left on screen.
  function proj(p) { return [CX - p[1] * SCALE, CY - p[0] * SCALE]; }

  function draw(frame) {
    ctx.clearRect(0, 0, W, H);
    // grid
    ctx.strokeStyle = '#161c25';
    for (var g = 0; g <= W; g += 52) { ctx.beginPath(); ctx.moveTo(g, 0); ctx.lineTo(g, H); ctx.stroke(); }
    for (var h = 0; h <= H; h += 52) { ctx.beginPath(); ctx.moveTo(0, h); ctx.lineTo(W, h); ctx.stroke(); }
    // arm base
    var b = proj([0, 0, 0]);
    ctx.fillStyle = '#d6deeb';
    ctx.beginPath(); ctx.arc(b[0], b[1], 6, 0, 7); ctx.fill();
    // track path
    if (track.length) {
      ctx.strokeStyle = '#5aa9ff'; ctx.lineWidth = 2; ctx.beginPath();
      for (var i = 0; i < track.length; i++) {
        var q = proj(track[i]);
        if (i === 0) ctx.moveTo(q[0], q[1]); else ctx.lineTo(q[0], q[1]);
      }
      ctx.stroke();
      var last = proj(track[track.length - 1]);
      ctx.fillStyle = '#8fd6ff'; ctx.beginPath(); ctx.arc(last[0], last[1], 5, 0, 7); ctx.fill();
    }
    // intercept point + aim ray
    if (frame && frame.solution) {
      var sol = frame.solution;
      if (sol.intercept_point) {
        var ip = proj(sol.intercept_point);
        ctx.fillStyle = sol.feasible ? '#5ad17a' : '#e06c75';
        ctx.beginPath(); ctx.arc(ip[0], ip[1], 6, 0, 7); ctx.fill();
      }
      var rad = (sol.turn_to_deg || 0) * Math.PI / 180;
      ctx.strokeStyle = '#ffcf5a'; ctx.lineWidth = 1.5; ctx.beginPath();
      ctx.moveTo(b[0], b[1]);
      ctx.lineTo(b[0] - Math.sin(rad) * SCALE * 1.6, b[1] - Math.cos(rad) * SCALE * 1.6);
      ctx.stroke();
    }
  }

  function speed(st) {
    if (!st || !st.velocity) return null;
    var v = st.velocity; return Math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
  }

  function ingest(frame) {
    n += 1; set('s-n', n);
    set('s-time', fmt(frame.timestamp));
    var st = frame.state, sol = frame.solution;
    if (st && st.position) {
      track.push(st.position); if (track.length > 300) track.shift();
      set('s-pos', st.position.map(fmt).join(', '));
      set('s-spd', fmt(speed(st)));
    }
    if (sol) {
      set('s-turn', fmt(sol.turn_to_deg));
      set('s-elev', fmt(sol.elevation_deg));
      var fe = document.getElementById('s-feas');
      fe.textContent = sol.feasible ? 'yes' : 'no';
      fe.className = sol.feasible ? 'ok' : 'no';
    }
    var te = document.getElementById('s-threw');
    te.textContent = frame.threw ? 'yes' : 'no';
    te.className = frame.threw ? 'ok' : '';
    draw(frame);
  }

  function connect() {
    var proto = location.protocol === 'https:' ? 'wss' : 'ws';
    var ws = new WebSocket(proto + '://' + location.host + '/ws');
    ws.onopen = function () { set('status', 'connected'); };
    ws.onclose = function () { set('status', 'disconnected - retrying'); setTimeout(connect, 1500); };
    ws.onmessage = function (ev) { try { ingest(JSON.parse(ev.data)); } catch (e) {} };
  }
  connect();
})();
</script>
</body>
</html>
"""
