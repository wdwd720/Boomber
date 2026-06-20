"""3D scene state + an optional matplotlib viewer for Boomber sessions.

Two concerns, cleanly split so the geometry is testable without any plotting dep:

* :class:`Scene3D` is **headless** — a pure-numpy container of the arm-frame points worth
  drawing (base origin, camera centres, ground-truth target path, the estimated track path,
  the predicted ballistic arc, and the intercept point). It can be assembled incrementally
  from :class:`~boomber.advanced.contracts.SessionFrame` snapshots, or in one shot from a
  recorded session via :func:`scene_from_session`.
* :class:`Viewer3D` renders a :class:`Scene3D` with matplotlib's 3D axes. matplotlib is an
  optional dep, so it is imported *lazily* inside ``render``/``show``/``save`` — importing
  this module never requires it.

Everything lives in the arm frame (x-forward / y-left / z-up, metres) — the same frame as
:mod:`boomber.types` / :mod:`boomber.geometry`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from boomber.advanced.contracts import (
    CameraView,
    SessionFrame,
    Trajectory,
    Vec3,
)


def _as_point(v) -> np.ndarray:
    """Coerce a 3-vector-like to a contiguous float ``(3,)`` array."""
    return np.asarray(v, float).reshape(3)


def _append_point(arr: np.ndarray | None, point: np.ndarray) -> np.ndarray:
    """Append a ``(3,)`` point to an ``(N,3)`` array (creating it if ``None``)."""
    row = point.reshape(1, 3)
    if arr is None or len(arr) == 0:
        return row.copy()
    return np.vstack([arr, row])


@dataclass
class Scene3D:
    """Headless geometric state of one targeting scene, in the arm frame (metres).

    All path attributes are ``(N, 3)`` float arrays (or ``None`` when empty). The scene is
    deliberately plot-library-free so its contents can be asserted in tests without
    matplotlib; :class:`Viewer3D` consumes it for visualisation.
    """

    target_path: np.ndarray | None = None      # (N,3) ground-truth arm-frame target path
    track_path: np.ndarray | None = None        # (N,3) estimated (Kalman) track path
    trajectory: Trajectory | None = None         # predicted ballistic arc (latest)
    intercept_point: Vec3 | None = None          # solved intercept point (latest)
    camera_views: list[CameraView] = field(default_factory=list)
    arm_joints: dict[str, float] | None = None   # latest arm joint snapshot (deg)

    #: Arm base sits at the origin of the arm frame, by definition.
    base: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))

    def add_target_point(self, point: Vec3) -> None:
        """Append a ground-truth target position to :attr:`target_path`."""
        self.target_path = _append_point(self.target_path, _as_point(point))

    def add_track_point(self, point: Vec3) -> None:
        """Append an estimated track position to :attr:`track_path`."""
        self.track_path = _append_point(self.track_path, _as_point(point))

    def add_frame(self, frame: SessionFrame) -> None:
        """Fold one :class:`SessionFrame` into the scene.

        Pulls the estimated position from ``frame.state`` (track path), and the predicted
        arc + intercept point from ``frame.solution``. The ground-truth target path is not
        carried by a ``SessionFrame`` (recordings store estimates, not truth), so it is left
        untouched here — populate it explicitly via :meth:`add_target_point` when known.
        """
        if frame.state is not None:
            self.add_track_point(frame.state.position)

        sol = frame.solution
        if sol is not None and sol.intercept_point is not None:
            self.intercept_point = _as_point(sol.intercept_point)

    @property
    def camera_centers(self) -> np.ndarray:
        """``(M, 3)`` array of camera centres in the arm frame (empty -> ``(0,3)``)."""
        if not self.camera_views:
            return np.empty((0, 3), dtype=float)
        return np.vstack([_as_point(v.C) for v in self.camera_views])

    def _all_points(self) -> np.ndarray:
        """Stack every drawable point (for bounds); always includes the base origin."""
        chunks: list[np.ndarray] = [self.base.reshape(1, 3)]
        if self.target_path is not None and len(self.target_path):
            chunks.append(self.target_path)
        if self.track_path is not None and len(self.track_path):
            chunks.append(self.track_path)
        if self.trajectory is not None and len(self.trajectory.positions):
            chunks.append(np.asarray(self.trajectory.positions, float).reshape(-1, 3))
        if self.intercept_point is not None:
            chunks.append(_as_point(self.intercept_point).reshape(1, 3))
        cc = self.camera_centers
        if len(cc):
            chunks.append(cc)
        return np.vstack(chunks)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """``(min, max)`` arm-frame corners enclosing every drawable point.

        Useful for setting equal-aspect 3D axis limits. With only the base present this
        collapses to ``([0,0,0], [0,0,0])``; callers should pad as needed.
        """
        pts = self._all_points()
        return pts.min(axis=0), pts.max(axis=0)


def scene_from_session(frames: list[SessionFrame]) -> Scene3D:
    """Build a :class:`Scene3D` from an ordered list of recorded :class:`SessionFrame`.

    The track path is the sequence of estimated positions; the intercept point and predicted
    arc reflect the *last* frame that carried them (recordings don't persist the predicted
    arc samples, so :attr:`Scene3D.trajectory` stays ``None`` unless set by a caller).
    """
    scene = Scene3D()
    for frame in frames:
        scene.add_frame(frame)
    return scene


class Viewer3D:
    """matplotlib-3D renderer for a :class:`Scene3D` (matplotlib imported lazily).

    Construction is dependency-free; matplotlib is only needed when something is actually
    drawn (:meth:`render` / :meth:`show` / :meth:`save`).
    """

    def __init__(self, scene: Scene3D) -> None:
        self.scene = scene

    def render(self, ax=None):
        """Draw the scene onto a Matplotlib ``Axes3D`` and return it.

        Lazily imports matplotlib (and ``mpl_toolkits.mplot3d`` for the 3D projection). If
        ``ax`` is ``None`` a fresh figure + 3D axes are created. Draws: the arm base, camera
        centres, ground-truth target path, estimated track path, predicted arc, and the
        intercept point.
        """
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers '3d' projection)

        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection="3d")

        s = self.scene

        # Arm base origin.
        b = s.base
        ax.scatter([b[0]], [b[1]], [b[2]], c="black", marker="^", s=80, label="arm base")

        # Camera centres.
        cc = s.camera_centers
        if len(cc):
            ax.scatter(cc[:, 0], cc[:, 1], cc[:, 2], c="purple", marker="s", s=50,
                       label="cameras")

        # Ground-truth target path.
        if s.target_path is not None and len(s.target_path):
            tp = s.target_path
            ax.plot(tp[:, 0], tp[:, 1], tp[:, 2], c="green", lw=1.5, label="target (truth)")

        # Estimated track path.
        if s.track_path is not None and len(s.track_path):
            kp = s.track_path
            ax.plot(kp[:, 0], kp[:, 1], kp[:, 2], c="blue", lw=1.5, ls="--",
                    label="track (estimate)")

        # Predicted ballistic arc.
        if s.trajectory is not None and len(s.trajectory.positions):
            pa = np.asarray(s.trajectory.positions, float).reshape(-1, 3)
            ax.plot(pa[:, 0], pa[:, 1], pa[:, 2], c="orange", lw=1.0, label="predicted arc")

        # Intercept point.
        if s.intercept_point is not None:
            ip = _as_point(s.intercept_point)
            ax.scatter([ip[0]], [ip[1]], [ip[2]], c="red", marker="*", s=160,
                       label="intercept")

        ax.set_xlabel("x (forward, m)")
        ax.set_ylabel("y (left, m)")
        ax.set_zlabel("z (up, m)")
        ax.legend(loc="best", fontsize="small")
        self._set_equal_aspect(ax)
        return ax

    def _set_equal_aspect(self, ax) -> None:
        """Give the 3D axes a roughly cubic aspect around the scene bounds."""
        lo, hi = self.scene.bounds()
        center = 0.5 * (lo + hi)
        span = float(np.max(hi - lo))
        if span <= 0.0:
            span = 1.0  # degenerate scene (base only): pad to a unit cube
        half = 0.5 * span
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_zlim(center[2] - half, center[2] + half)

    def show(self) -> None:
        """Render (if needed) and pop up an interactive window via ``plt.show``."""
        import matplotlib.pyplot as plt

        self.render()
        plt.show()

    def save(self, path: str) -> None:
        """Render to a fresh figure and write it to ``path`` (``savefig``)."""
        import matplotlib.pyplot as plt

        ax = self.render()
        ax.figure.savefig(path)
        plt.close(ax.figure)
