"""Live frame capture from an iPhone (RTSP / IP-webcam) or any OpenCV device.

A background thread continuously pulls frames from ``cv2.VideoCapture`` and keeps only the
*latest* one (dropping stale frames), so detection never blocks on a slow consumer and we
always act on the freshest view of the scene. :meth:`CameraFrameSource.read` returns
``(now(), frame_copy)`` and blocks until the first frame arrives.

:func:`make_source` is the factory the rest of the app uses: it returns a
:class:`~boomber.synthetic.SyntheticFrameSource` for ``source == 'synthetic'`` and a
:class:`CameraFrameSource` otherwise. ``cv2`` is imported lazily so ``import
boomber.capture`` stays safe when OpenCV isn't installed.
"""

from __future__ import annotations

import threading
from typing import Optional, Union

import numpy as np

from boomber.config import CameraConfig
from boomber.interfaces import FrameSource
from boomber.types import now


class CameraFrameSource:
    """Threaded :class:`~boomber.interfaces.FrameSource` over ``cv2.VideoCapture``.

    ``source`` is an RTSP URL string or an OpenCV device index (int). A daemon thread keeps
    the most recent frame; :meth:`read` hands out a copy timestamped at read time.
    """

    def __init__(
        self,
        source: Union[str, int],
        fps: float = 30.0,
        width: int | None = None,
        height: int | None = None,
        first_frame_timeout_s: float = 10.0,
    ):
        import cv2  # lazy: keep module import safe without OpenCV

        self.source = source
        self.fps = float(fps)
        self._first_frame_timeout_s = float(first_frame_timeout_s)

        self._cap = cv2.VideoCapture(source)
        # Minimise driver-side buffering so we read the freshest frame, not a backlog.
        try:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:  # some backends reject this property
            pass
        if width:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        if height:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))

        self._latest: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._frame_ready = threading.Event()
        self._stopped = threading.Event()
        # True once the stream is permanently exhausted/closed (read() -> StopIteration).
        self._exhausted = False

        self._thread = threading.Thread(target=self._reader, name="boomber-capture", daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        """Background loop: grab frames, retain only the newest."""
        consecutive_failures = 0
        while not self._stopped.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                consecutive_failures += 1
                # Tolerate transient hiccups (RTSP); give up after a sustained outage.
                if consecutive_failures >= 50:
                    self._exhausted = True
                    self._frame_ready.set()  # unblock any waiting read()
                    break
                continue
            consecutive_failures = 0
            with self._lock:
                self._latest = frame
            self._frame_ready.set()

    def read(self) -> tuple[float, Optional[np.ndarray]]:
        """Return ``(timestamp, latest_frame_copy)``; block until the first frame.

        Raises :class:`StopIteration` if the stream is permanently closed/exhausted.
        """
        if self._stopped.is_set():
            raise StopIteration

        if self._latest is None:
            # Wait for the very first frame (or a permanent failure / close).
            if not self._frame_ready.wait(timeout=self._first_frame_timeout_s):
                raise StopIteration  # never received a frame within the timeout

        if self._exhausted or self._stopped.is_set():
            raise StopIteration

        with self._lock:
            frame = None if self._latest is None else self._latest.copy()
        if frame is None:
            raise StopIteration
        return now(), frame

    def close(self) -> None:
        """Stop the reader thread and release the capture device."""
        self._stopped.set()
        self._frame_ready.set()  # wake the reader / any blocked read()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        try:
            self._cap.release()
        except Exception:
            pass


def make_source(camera: CameraConfig) -> FrameSource:
    """Build the right :class:`FrameSource` for ``camera.source``.

    * ``'synthetic'`` -> the deterministic demo source from :mod:`boomber.synthetic`.
    * numeric string (e.g. ``'0'``) -> ``CameraFrameSource`` on that device index.
    * anything else (e.g. an RTSP URL) -> ``CameraFrameSource`` on that URL string.
    """
    if camera.source == "synthetic":
        # Imported here so synthetic stays the zero-dependency default path.
        from boomber.synthetic import default_demo_scene

        return default_demo_scene(camera=camera, fps=float(camera.fps)).source

    source: Union[str, int] = camera.source
    if isinstance(source, str) and source.strip().lstrip("+-").isdigit():
        source = int(source)  # coerce "0" / "1" to a device index

    return CameraFrameSource(
        source=source,
        fps=float(camera.fps),
        width=camera.width,
        height=camera.height,
    )
