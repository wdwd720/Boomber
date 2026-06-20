"""Multi-view (stereo) triangulation of a target into the arm frame.

The core single-camera pipeline resolves depth from the ball's *known size*
(:class:`~boomber.depth.DepthEstimator`). When two (or more) calibrated views see the
same target, we can instead recover the 3D point geometrically — no size prior needed —
by intersecting the back-projected pixel rays.

Two estimators are provided and cross-checked:

* **Linear DLT** (the default; pure numpy): stack the projection constraints
  ``u * P[2] - P[0] = 0`` and ``v * P[2] - P[1] = 0`` from every view and solve the
  homogeneous system by SVD. Works for any number of views ``>= 2``.
* **Midpoint of rays** (two-view): the closest point between the two pixel rays. Used as
  an independent geometric sanity refinement for the stereo (exactly-two-view) case.

All 3D points are in the **arm frame** (x-forward / y-left / z-up), matching
:mod:`boomber.geometry` and :class:`~boomber.advanced.contracts.CameraView` (whose ``.P``
encodes ``K @ [R | -R C]`` with ``p_cam = R @ (p_arm - C)``).

Import-safe: numpy + stdlib only at module scope; ``cv2`` is imported lazily and only as an
optional refinement path (the default pure-numpy DLT never needs it).
"""

from __future__ import annotations

import numpy as np

from boomber import geometry
from boomber.config import CameraConfig
from boomber.depth import DepthEstimator
from boomber.types import Detection, Observation3D, Vec3
from boomber.advanced.contracts import CameraView

__all__ = [
    "triangulate",
    "triangulate_detections",
    "StereoDepthEstimator",
]


def _ray(view: CameraView, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (origin, unit-direction) of the back-projected pixel ray in the arm frame."""
    R = np.asarray(view.R, float)
    C = np.asarray(view.C, float).reshape(3)
    ray_cam = geometry.backproject(u, v, 1.0, np.asarray(view.K, float))
    direction = R.T @ ray_cam
    n = np.linalg.norm(direction)
    if n < 1e-12:
        raise ValueError("degenerate pixel ray")
    return C, direction / n


def _midpoint_two_rays(
    o1: np.ndarray, d1: np.ndarray, o2: np.ndarray, d2: np.ndarray
) -> np.ndarray:
    """Closest midpoint between two (origin, unit-direction) rays in 3D.

    Solves the 2x2 least-squares for the parameters that minimise the squared distance
    between the rays, then averages the two closest points. Falls back to the average of
    the origins if the rays are (near-)parallel.
    """
    d1d2 = float(d1 @ d2)
    denom = 1.0 - d1d2 * d1d2
    w0 = o1 - o2
    if abs(denom) < 1e-12:  # parallel rays
        return 0.5 * (o1 + o2)
    a = float(d1 @ w0)
    b = float(d2 @ w0)
    s = (d1d2 * b - a) / denom  # param along ray 1
    t = (b - d1d2 * a) / denom  # param along ray 2
    p1 = o1 + s * d1
    p2 = o2 + t * d2
    return 0.5 * (p1 + p2)


def triangulate(views: list[CameraView], pixels: list[tuple[float, float]]) -> Vec3:
    """Linear-DLT triangulate ``>= 2`` ``(u, v)`` correspondences into an arm-frame point.

    Each view contributes two rows to the homogeneous system ``A X = 0`` where
    ``X = [x, y, z, 1]`` is the arm-frame point in homogeneous coordinates. The solution is
    the right singular vector of ``A`` with the smallest singular value, dehomogenised.

    For exactly two views the result is additionally refined toward the geometric
    midpoint-of-rays (the two agree to machine precision for noise-free, perfectly
    calibrated input; the average is robust to tiny numerical asymmetries).

    Raises ``ValueError`` if fewer than two correspondences are given or the counts of
    ``views`` and ``pixels`` differ.
    """
    if len(views) != len(pixels):
        raise ValueError(
            f"views/pixels length mismatch: {len(views)} != {len(pixels)}"
        )
    if len(views) < 2:
        raise ValueError("triangulation needs at least 2 views")

    rows: list[np.ndarray] = []
    for view, (u, v) in zip(views, pixels):
        P = view.P  # (3,4)
        rows.append(u * P[2] - P[0])
        rows.append(v * P[2] - P[1])
    A = np.asarray(rows, float)

    # Smallest right singular vector solves A X = 0 in the total-least-squares sense.
    _, _, vh = np.linalg.svd(A)
    X = vh[-1]
    if abs(X[3]) < 1e-12:
        raise ValueError("triangulation failed: point at infinity (degenerate views)")
    p_dlt = X[:3] / X[3]

    if len(views) == 2:
        o1, d1 = _ray(views[0], *pixels[0])
        o2, d2 = _ray(views[1], *pixels[1])
        p_mid = _midpoint_two_rays(o1, d1, o2, d2)
        return 0.5 * (np.asarray(p_dlt, float) + p_mid)

    return np.asarray(p_dlt, float)


def triangulate_detections(
    views: list[CameraView],
    dets: list[Detection],
    camera: CameraConfig,
    timestamp: float | None = None,
) -> Observation3D:
    """Triangulate per-view :class:`Detection` centres into an :class:`Observation3D`.

    ``views[i]`` must correspond to ``dets[i]`` (same target, same order). The observation
    confidence is the minimum detection confidence; its timestamp defaults to the minimum
    detection timestamp (the views are assumed near-synchronous) unless ``timestamp`` is
    given. ``camera`` is accepted for parity with the single-view API / future size cues.
    """
    if len(views) != len(dets):
        raise ValueError(
            f"views/dets length mismatch: {len(views)} != {len(dets)}"
        )
    pixels = [det.center for det in dets]
    p_arm = triangulate(views, pixels)
    conf = float(min(d.confidence for d in dets)) if dets else 1.0
    ts = timestamp if timestamp is not None else float(min(d.timestamp for d in dets))
    return Observation3D(position=p_arm, timestamp=ts, confidence=conf)


class StereoDepthEstimator:
    """A :class:`~boomber.advanced.contracts.DepthBackend` backed by multi-view triangulation.

    Satisfies the single-detection ``locate`` contract for the *primary* view by falling
    back to known-size pinhole depth (so it is a drop-in for the core
    :class:`~boomber.depth.DepthEstimator`), and adds :meth:`locate_stereo` for the full
    multi-view solve.
    """

    def __init__(
        self,
        views: list[CameraView],
        camera: CameraConfig,
        primary: int = 0,
    ) -> None:
        if not views:
            raise ValueError("StereoDepthEstimator needs at least one CameraView")
        if not (0 <= primary < len(views)):
            raise ValueError(f"primary index {primary} out of range for {len(views)} views")
        self.views = views
        self.camera = camera
        self.primary = primary
        pv = views[primary]
        # Known-size single-view fallback uses the primary view's extrinsic.
        self._primary_depth = DepthEstimator(
            camera, R=np.asarray(pv.R, float), C=np.asarray(pv.C, float).reshape(3)
        )

    def locate(self, det: Detection) -> Observation3D:
        """Single-view fallback: known-size pinhole depth through the primary view."""
        return self._primary_depth.locate(det)

    def locate_stereo(self, dets: list[Detection]) -> Observation3D:
        """Full multi-view triangulation of one :class:`Detection` per configured view."""
        if len(dets) != len(self.views):
            raise ValueError(
                f"expected one detection per view ({len(self.views)}), got {len(dets)}"
            )
        return triangulate_detections(self.views, dets, self.camera)

    def reprojection_error(
        self, p_arm: Vec3, pixels: list[tuple[float, float]]
    ) -> float:
        """RMS pixel reprojection error of ``p_arm`` against the given per-view ``pixels``.

        Projects ``p_arm`` through every configured view's ``.P`` and compares to the
        observed pixel. Returns ``inf`` if the point falls behind any camera.
        """
        if len(pixels) != len(self.views):
            raise ValueError(
                f"expected one pixel per view ({len(self.views)}), got {len(pixels)}"
            )
        p_h = np.append(np.asarray(p_arm, float).reshape(3), 1.0)
        sq = 0.0
        for view, (u, v) in zip(self.views, pixels):
            x = view.P @ p_h
            if abs(x[2]) < 1e-9 or x[2] < 0:
                return float("inf")
            uu, vv = x[0] / x[2], x[1] / x[2]
            sq += (uu - u) ** 2 + (vv - v) ** 2
        return float(np.sqrt(sq / len(pixels)))
