"""Duck-typed protocols wiring the pipeline together.

``pipeline.py`` consumes a :class:`FrameSource` (capture) and a :class:`Detector`
(detection). Real implementations live in ``capture.py`` / ``detect.py``; synthetic ones in
``synthetic.py``. Keeping the protocols here lets every implementation agree without
importing heavy deps (cv2, ultralytics).
"""

from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

import numpy as np

from boomber.types import Detection


@runtime_checkable
class FrameSource(Protocol):
    """Yields timestamped frames. ``frame`` may be ``None`` for synthetic sources."""

    fps: float

    def read(self) -> tuple[float, Optional[np.ndarray]]:
        """Return ``(timestamp_seconds, frame_bgr_or_None)``. Blocks until a frame is ready."""
        ...

    def close(self) -> None:
        ...


@runtime_checkable
class Detector(Protocol):
    """Turns a frame into at most one target :class:`Detection`."""

    def detect(self, frame: Optional[np.ndarray], timestamp: float) -> Optional[Detection]:
        """Return the best target detection for this frame, or ``None`` if none found.

        YOLO-backed detectors use ``frame`` and ignore ``timestamp``; the synthetic
        detector ignores ``frame`` and projects ground truth at ``timestamp``.
        """
        ...
