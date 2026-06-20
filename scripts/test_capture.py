#!/usr/bin/env python3
"""Smoke-test the live video feed (iPhone RTSP / IP-webcam / device index).

Opens the configured camera source via :func:`boomber.capture.make_source`, displays each
frame with OpenCV, overlays a running FPS counter, and quits on ``q``. Use ``--source`` to
override ``camera.yaml`` (e.g. an RTSP URL or a device index like ``0``).

Examples
--------
    python scripts/test_capture.py
    python scripts/test_capture.py --source "rtsp://192.168.1.50:554/live"
    python scripts/test_capture.py --source 0

``cv2`` is imported lazily inside :func:`main` so ``python scripts/test_capture.py --help``
works even without OpenCV installed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python scripts/test_capture.py` without installing the package:
# put the repo root (the parent of scripts/) on sys.path before importing boomber.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from boomber.config import load_config  # noqa: E402


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="test_capture",
        description="Display the configured camera feed with an FPS counter (q to quit).",
    )
    p.add_argument("--config", default=None, help="config dir (default: ./config)")
    p.add_argument(
        "--source",
        default=None,
        help="override camera.source: an RTSP URL, a device index ('0'), or 'synthetic'.",
    )
    p.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="stop after this many frames (default: run until q / stream end)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    # Lazy: keep --help working without OpenCV, and give a clear message if it's missing.
    try:
        import cv2  # noqa: WPS433
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"[error] OpenCV (cv2) is required for test_capture: {exc}", file=sys.stderr)
        return 2

    from boomber.capture import make_source  # lazy: pulls cv2 for live sources

    cfg = load_config(args.config)
    if args.source is not None:
        cfg.camera.source = args.source

    print(f"[capture] opening source={cfg.camera.source!r} (configured fps={cfg.camera.fps})")
    print("[capture] press 'q' in the window to quit")

    try:
        source = make_source(cfg.camera)
    except Exception as exc:
        print(f"[error] failed to open source {cfg.camera.source!r}: {exc}", file=sys.stderr)
        return 1

    win = "boomber: capture test"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    # Smoothed FPS over a short window of inter-frame intervals.
    fps_est = 0.0
    last_t: float | None = None
    frames = 0
    try:
        while True:
            try:
                ts, frame = source.read()
            except StopIteration:
                print("[capture] stream ended.")
                break

            if frame is None:
                # Synthetic sources yield no image; nothing to show.
                print(
                    "[capture] source returned no frame (synthetic source?). "
                    "Use a real --source to view video.",
                    file=sys.stderr,
                )
                break

            if last_t is not None:
                dt = ts - last_t
                if dt > 0:
                    inst = 1.0 / dt
                    fps_est = inst if fps_est == 0.0 else 0.9 * fps_est + 0.1 * inst
            last_t = ts
            frames += 1

            label = f"{fps_est:5.1f} FPS  {frame.shape[1]}x{frame.shape[0]}  #{frames}"
            cv2.putText(
                frame,
                label,
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(win, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[capture] quit requested.")
                break
            if args.max_frames is not None and frames >= args.max_frames:
                print(f"[capture] reached --max-frames={args.max_frames}.")
                break
    except KeyboardInterrupt:
        print("\n[capture] interrupted.")
    finally:
        source.close()
        cv2.destroyAllWindows()

    print(f"[capture] displayed {frames} frame(s), last FPS estimate {fps_est:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
