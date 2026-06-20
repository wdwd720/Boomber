"""Live cv2 overlay for the targeting pipeline.

A :class:`Visualizer` consumes one :class:`~boomber.pipeline.PipelineResult` per frame
(it is designed to be plugged straight into ``TargetingPipeline(on_update=...)``) and draws
a debug HUD: the detection bbox + centre, a fading trail of recent detected centres, the
predicted trajectory and intercept point reprojected into the image, and a text panel with
the current aim/feasibility/target-speed and a big ``THROW!`` flash when the arm fired.

``cv2`` is imported lazily and treated as optional: if it is missing (or fails to open a
window in a headless environment) the visualizer degrades to a no-op after emitting a single
warning, so importing this module and wiring it up never breaks the headless/test path.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

from boomber import geometry
from boomber.config import AppConfig
from boomber.pipeline import PipelineResult

# Window name and a small, dependency-light colour palette (BGR, matching cv2).
_WINDOW = "Boomber"
_TRAIL_LEN = 32

_C_BBOX = (0, 220, 0)  # green
_C_CENTER = (0, 0, 255)  # red
_C_TRAIL = (0, 200, 255)  # amber
_C_TRAJ = (255, 180, 0)  # cyan-blue
_C_INTERCEPT = (255, 0, 255)  # magenta
_C_TEXT = (255, 255, 255)  # white
_C_THROW = (0, 0, 255)  # red


class Visualizer:
    """Draws a live overlay from :class:`PipelineResult`\\ s using OpenCV.

    Stateless across the pipeline contract except for an internal trail of recent detection
    centres. Safe to construct even when ``cv2`` is unavailable.
    """

    def __init__(self, cfg: AppConfig, window: str = _WINDOW):
        self.cfg = cfg
        self.window = window
        self._w = int(cfg.camera.width)
        self._h = int(cfg.camera.height)
        self._K = cfg.camera.K
        try:
            # Extrinsic is static for the run; precompute (arm->camera R, camera centre C).
            self._R, self._C = geometry.build_extrinsic(cfg.camera)
        except Exception:  # never let geometry setup break construction
            self._R, self._C = None, None
        self._trail: deque[tuple[int, int]] = deque(maxlen=_TRAIL_LEN)

        # Lazy cv2 handling: resolve once, degrade to a no-op on failure.
        self._cv2 = None
        self._disabled = False
        self._warned = False

    # -- cv2 plumbing -------------------------------------------------------------------

    def _cv(self):
        """Return the cv2 module, or ``None`` if unavailable (warning once)."""
        if self._disabled:
            return None
        if self._cv2 is None:
            try:
                import cv2  # lazy: optional dependency

                self._cv2 = cv2
            except Exception as exc:  # ImportError or a broken build
                self._warn(f"cv2 unavailable ({exc}); visualizer disabled")
                self._disabled = True
                return None
        return self._cv2

    def _warn(self, msg: str) -> None:
        if not self._warned:
            import warnings

            warnings.warn(f"Visualizer: {msg}", stacklevel=2)
            self._warned = True

    def _project(self, p_arm: np.ndarray) -> Optional[tuple[int, int]]:
        """Arm-frame point -> integer pixel, or ``None`` if behind/uncomputable."""
        if self._R is None:
            return None
        try:
            p_cam = geometry.arm_to_camera(np.asarray(p_arm, float), self._R, self._C)
            if p_cam[2] <= 1e-6:  # at/behind the image plane -> skip
                return None
            u, v = geometry.project(p_cam, self._K)
        except Exception:
            return None
        return int(round(u)), int(round(v))

    # -- public API ---------------------------------------------------------------------

    def update(self, result: PipelineResult) -> None:
        """Render one frame's overlay. Never raises; degrades to a no-op without cv2."""
        cv2 = self._cv()
        if cv2 is None:
            return
        try:
            canvas = self._render(cv2, result)
            cv2.imshow(self.window, canvas)
            cv2.waitKey(1)
        except Exception as exc:  # a single bad frame must not kill the run
            self._warn(f"render failed ({exc}); visualizer disabled")
            self._disabled = True

    def close(self) -> None:
        """Tear down the OpenCV window (safe to call repeatedly / when never opened)."""
        cv2 = self._cv2
        if cv2 is None:
            return
        try:
            cv2.destroyWindow(self.window)
            cv2.waitKey(1)
        except Exception:
            pass

    # -- drawing ------------------------------------------------------------------------

    def _render(self, cv2, result: PipelineResult) -> np.ndarray:
        # Draw on a copy of the live frame, or a blank canvas sized to the camera config.
        if result.frame is not None:
            canvas = np.ascontiguousarray(result.frame).copy()
        else:
            canvas = np.zeros((self._h, self._w, 3), dtype=np.uint8)

        h, w = canvas.shape[:2]

        # Detection bbox + centre, and update the trail.
        det = result.detection
        if det is not None:
            cu, cv = int(round(det.u)), int(round(det.v))
            x0 = int(round(det.u - det.width / 2.0))
            y0 = int(round(det.v - det.height / 2.0))
            x1 = int(round(det.u + det.width / 2.0))
            y1 = int(round(det.v + det.height / 2.0))
            cv2.rectangle(canvas, (x0, y0), (x1, y1), _C_BBOX, 2)
            cv2.circle(canvas, (cu, cv), 4, _C_CENTER, -1)
            self._trail.append((cu, cv))

        # Fading trail of recent detected centres.
        self._draw_trail(cv2, canvas)

        # Predicted trajectory + intercept point reprojected into the image.
        self._draw_trajectory(cv2, canvas, result)
        self._draw_intercept(cv2, canvas, result)

        # Text HUD.
        self._draw_hud(cv2, canvas, result, w, h)
        return canvas

    def _draw_trail(self, cv2, canvas: np.ndarray) -> None:
        pts = list(self._trail)
        for i in range(1, len(pts)):
            # Older segments are dimmer.
            f = i / len(pts)
            color = tuple(int(c * (0.3 + 0.7 * f)) for c in _C_TRAIL)
            cv2.line(canvas, pts[i - 1], pts[i], color, 1)

    def _draw_trajectory(self, cv2, canvas: np.ndarray, result: PipelineResult) -> None:
        traj = result.trajectory
        if traj is None or self._R is None:
            return
        positions = np.asarray(traj.positions, float)
        if positions.ndim != 2 or positions.shape[0] == 0:
            return
        prev: Optional[tuple[int, int]] = None
        for p in positions:
            px = self._project(p)
            if px is None:  # behind the camera / unprojectable -> break the polyline
                prev = None
                continue
            cv2.circle(canvas, px, 2, _C_TRAJ, -1)
            if prev is not None:
                cv2.line(canvas, prev, px, _C_TRAJ, 1)
            prev = px

    def _draw_intercept(self, cv2, canvas: np.ndarray, result: PipelineResult) -> None:
        sol = result.solution
        if sol is None or sol.intercept_point is None:
            return
        px = self._project(sol.intercept_point)
        if px is None:
            return
        cv2.drawMarker(canvas, px, _C_INTERCEPT, cv2.MARKER_CROSS, 18, 2)
        cv2.circle(canvas, px, 9, _C_INTERCEPT, 2)

    def _draw_hud(
        self, cv2, canvas: np.ndarray, result: PipelineResult, w: int, h: int
    ) -> None:
        lines: list[str] = []
        sol = result.solution
        if sol is not None:
            lines.append(f"turn_to: {sol.turn_to_deg:+.1f} deg")
            if sol.feasible:
                lines.append("feasible: YES")
            else:
                reason = sol.reason or "n/a"
                lines.append(f"feasible: NO ({reason})")
        else:
            lines.append("no solution")

        state = result.state
        if state is not None:
            lines.append(f"target speed: {state.speed:.2f} m/s")
        else:
            lines.append("target speed: --")

        det = result.detection
        if det is None:
            lines.append("no detection")

        font = cv2.FONT_HERSHEY_SIMPLEX
        x, y = 10, 24
        for text in lines:
            # Cheap drop-shadow for legibility over a live frame.
            cv2.putText(canvas, text, (x + 1, y + 1), font, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, text, (x, y), font, 0.6, _C_TEXT, 1, cv2.LINE_AA)
            y += 26

        if result.threw:
            txt = "THROW!"
            scale = 1.6
            thick = 3
            (tw, th), _ = cv2.getTextSize(txt, font, scale, thick)
            tx = (w - tw) // 2
            ty = (h + th) // 2
            cv2.putText(canvas, txt, (tx + 2, ty + 2), font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
            cv2.putText(canvas, txt, (tx, ty), font, scale, _C_THROW, thick, cv2.LINE_AA)
