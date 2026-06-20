"""On-screen / headless simulated arm — runs the full pipeline with no hardware.

Headless by default: it records aim history and throw events so tests can assert the arm
was commanded correctly. If ``render=True`` and OpenCV is available, it also draws a simple
top-down turret that rotates to ``turn_to``.
"""

from __future__ import annotations

from boomber.arm.driver import ArmDriver
from boomber.config import ArmConfig
from boomber.types import ArmState, InterceptSolution, now


class SimDriver(ArmDriver):
    name = "sim"

    def __init__(self, arm: ArmConfig | None = None, render: bool = False):
        self.arm = arm or ArmConfig()
        self.render = render
        self._pan_cmd = self.arm.pan_command(0.0)
        self._yaw_bearing = 0.0
        self._throws: list[dict] = []
        self._aim_history: list[tuple[float, float]] = []  # (time, bearing)
        self._connected = False
        self._win = None

    # -- ArmDriver interface -------------------------------------------------
    def connect(self) -> None:
        self._connected = True
        if self.render:
            self._init_window()

    def home(self) -> None:
        self.aim(0.0)
        self._yaw_bearing = self.arm.bearing_from_pan(self.arm.pan_command(0.0))

    def aim(self, turn_to_deg: float) -> None:
        self._pan_cmd = self.arm.pan_command(turn_to_deg)
        self._yaw_bearing = self.arm.bearing_from_pan(self._pan_cmd)
        self._aim_history.append((now(), self._yaw_bearing))
        if self.render:
            self._draw()

    def throw(self, solution: InterceptSolution | None = None) -> None:
        self._throws.append(
            {
                "time": now(),
                "bearing": self._yaw_bearing,
                "solution": solution,
            }
        )
        if self.render:
            self._draw(flash=True)

    def get_state(self) -> ArmState:
        return ArmState(
            base_yaw_deg=self._yaw_bearing,
            is_aiming=self._connected,
            last_throw_time=self._throws[-1]["time"] if self._throws else None,
            joints={"shoulder_pan.pos": self._pan_cmd},
        )

    def disconnect(self) -> None:
        self._connected = False
        if self._win is not None:
            try:
                import cv2

                cv2.destroyWindow(self._win)
            except Exception:
                pass
            self._win = None

    # -- introspection for tests/demo ---------------------------------------
    @property
    def commanded_bearing(self) -> float:
        return self._yaw_bearing

    @property
    def throws(self) -> list[dict]:
        return self._throws

    @property
    def aim_history(self) -> list[tuple[float, float]]:
        return self._aim_history

    # -- optional rendering --------------------------------------------------
    def _init_window(self) -> None:
        try:
            import cv2  # noqa: F401

            self._win = "Boomber SimDriver"
        except Exception:
            self.render = False  # no cv2 -> stay headless

    def _draw(self, flash: bool = False) -> None:
        try:
            import cv2
            import numpy as np
        except Exception:
            return
        size = 400
        img = np.full((size, size, 3), 30, np.uint8)
        cx, cy = size // 2, size - 40
        length = 150
        ang = np.radians(self._yaw_bearing)
        # bearing 0 = up (forward); +bearing = left (CCW).
        ex = int(cx - length * np.sin(ang))
        ey = int(cy - length * np.cos(ang))
        color = (0, 180, 255) if not flash else (0, 0, 255)
        cv2.line(img, (cx, cy), (ex, ey), color, 6)
        cv2.circle(img, (cx, cy), 10, (200, 200, 200), -1)
        cv2.putText(
            img,
            f"turn_to={self._yaw_bearing:+.1f} deg  throws={len(self._throws)}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        cv2.imshow(self._win, img)
        cv2.waitKey(1)
