"""YOLO-backed target detector — the real eyes of the pipeline.

Wraps Ultralytics YOLO tracking into the :class:`~boomber.interfaces.Detector` protocol:
each frame is run through ``model.track`` (so detections carry stable ``track_id``s across
frames via ByteTrack), filtered to the configured :attr:`CameraConfig.target_classes` and
:attr:`CameraConfig.min_confidence`, and the single best box is mapped to a
:class:`~boomber.types.Detection`.

The heavy ``ultralytics`` (and ``cv2``) imports happen lazily in :meth:`__init__`, so
``import boomber.detect`` stays cheap and succeeds even without YOLO installed.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from boomber.config import CameraConfig
from boomber.types import Detection


class YOLODetector:
    """Detect the target with Ultralytics YOLO + ByteTrack.

    Implements the :class:`~boomber.interfaces.Detector` protocol. The model and class-name
    map are loaded once at construction; :meth:`detect` is called per frame.
    """

    def __init__(self, camera: CameraConfig):
        self.camera = camera
        # Lazy heavy imports: keep module import safe when ultralytics isn't installed.
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover - depends on optional dep
            raise ImportError(
                "ultralytics is required for YOLODetector. Install with "
                "`pip install ultralytics` (or use --source synthetic)."
            ) from e
        import cv2  # noqa: F401  # ensure the OpenCV backend YOLO relies on is present

        self.model = YOLO(camera.yolo_model)
        # int class id -> class name (e.g. {32: 'sports ball'}).
        self.names: dict[int, str] = dict(self.model.names)
        # Pre-resolve which class names we accept (case-sensitive, matching model.names).
        self._targets = set(camera.target_classes)

    def detect(self, frame: Optional[np.ndarray], timestamp: float) -> Optional[Detection]:
        """Run tracking on ``frame`` and return the best matching :class:`Detection`.

        Best = highest confidence, ties broken by largest bbox area. Returns ``None`` when
        the frame is empty or no box passes the class/confidence filters.
        """
        if frame is None:
            return None

        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
        )
        if not results:
            return None

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return None

        # Pull tensors to plain numpy/Python so we don't depend on torch directly.
        xywh = boxes.xywh.cpu().numpy()  # (N, 4): cx, cy, w, h (pixels)
        conf = boxes.conf.cpu().numpy()  # (N,)
        cls = boxes.cls.cpu().numpy().astype(int)  # (N,)
        ids = (
            boxes.id.cpu().numpy().astype(int)
            if getattr(boxes, "id", None) is not None
            else None
        )

        best_i: int | None = None
        best_key: tuple[float, float] = (-1.0, -1.0)  # (confidence, area)
        for i in range(len(conf)):
            c = float(conf[i])
            if c < self.camera.min_confidence:
                continue
            name = self.names.get(int(cls[i]))
            if self._targets and name not in self._targets:
                continue
            w, h = float(xywh[i][2]), float(xywh[i][3])
            area = w * h
            key = (c, area)
            if key > best_key:
                best_key = key
                best_i = i

        if best_i is None:
            return None

        cx, cy, w, h = (float(v) for v in xywh[best_i])
        return Detection(
            u=cx,
            v=cy,
            width=w,
            height=h,
            confidence=float(conf[best_i]),
            timestamp=timestamp,
            track_id=int(ids[best_i]) if ids is not None else None,
            class_name=self.names.get(int(cls[best_i])),
        )
