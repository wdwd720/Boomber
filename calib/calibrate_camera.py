"""Chessboard intrinsic calibration for the iPhone "Detector" camera.

Captures (or loads) chessboard images, runs OpenCV's planar calibration, and writes the
resulting pinhole intrinsics ``fx, fy, cx, cy`` back into ``config/camera.yaml`` (preserving
every other key). The intrinsics feed :class:`boomber.config.CameraConfig` and, through it,
the depth/projection math in :mod:`boomber.geometry`.

Usage examples::

    # Live capture from an iPhone IP-webcam RTSP stream (press SPACE to grab, q to finish):
    python calib/calibrate_camera.py --source rtsp://192.168.1.50:554/live --rows 6 --cols 9 --square-size 0.025

    # Continuity Camera / USB webcam by device index:
    python calib/calibrate_camera.py --source 0 --rows 6 --cols 9 --square-size 0.025

    # Re-use a folder of already-captured images (no camera needed):
    python calib/calibrate_camera.py --source ./calib_imgs --rows 6 --cols 9 --square-size 0.025

``--rows``/``--cols`` are the number of *inner* corners (one fewer than the squares along
each side). ``--square-size`` is the printed square edge length in metres (it does not change
the intrinsics, but keeps the units physical for the reprojection error report).

Heavy deps (cv2) are imported lazily so ``import``-ing this module never fails.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

# Extensions we treat as still images when --source is a directory.
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _open_capture(cv2, source: str):
    """Open an OpenCV VideoCapture from an RTSP URL or a device index string."""
    # A bare integer means an OpenCV device index (Continuity Camera / USB webcam).
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"could not open video source {source!r}")
    # Keep only the freshest frame so the preview is not laggy.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _load_directory_images(cv2, directory: Path) -> list[np.ndarray]:
    """Read every image file in ``directory`` (sorted) as a BGR frame."""
    paths = sorted(p for p in directory.iterdir() if p.suffix.lower() in _IMAGE_EXTS)
    if not paths:
        raise RuntimeError(f"no images ({sorted(_IMAGE_EXTS)}) found in {directory}")
    frames: list[np.ndarray] = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print(f"  warning: could not read {p}, skipping")
            continue
        frames.append(img)
    return frames


def _capture_interactive(cv2, source: str, pattern: tuple[int, int]) -> list[np.ndarray]:
    """Live preview: SPACE captures the current frame, ENTER accepts only frames with a
    detected board, ``q``/ESC finishes. Returns the list of grabbed BGR frames."""
    cap = _open_capture(cv2, source)
    grabbed: list[np.ndarray] = []
    print(
        "Live calibration capture:\n"
        "  SPACE / c : grab the current frame\n"
        "  q / ESC   : finish and calibrate\n"
        "Aim for 10-20 views with the board tilted at varied angles and filling the frame."
    )
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("  warning: dropped frame from source")
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, pattern, None)
            preview = frame.copy()
            if found:
                cv2.drawChessboardCorners(preview, pattern, corners, found)
            label = f"grabbed: {len(grabbed)}   board: {'YES' if found else 'no'}"
            cv2.putText(
                preview, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0) if found else (0, 0, 255), 2,
            )
            cv2.imshow("calibrate_camera (SPACE=grab, q=done)", preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or ESC
                break
            if key in (ord(" "), ord("c")):
                if found:
                    grabbed.append(frame.copy())
                    print(f"  grabbed view {len(grabbed)} (board detected)")
                else:
                    print("  no board detected in this frame; not grabbing")
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return grabbed


def _detect_corners(cv2, frames: list[np.ndarray], pattern: tuple[int, int]):
    """Find sub-pixel chessboard corners in each frame. Returns (image_points, image_size)."""
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    image_points: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None  # (width, height)
    for i, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = (gray.shape[1], gray.shape[0])
        found, corners = cv2.findChessboardCorners(gray, pattern, None)
        if not found:
            print(f"  view {i}: no chessboard found, skipping")
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        image_points.append(corners)
    return image_points, image_size


def _object_grid(pattern: tuple[int, int], square_size: float) -> np.ndarray:
    """Planar (z=0) object-point grid for one board view, scaled to metres."""
    cols, rows = pattern
    grid = np.zeros((cols * rows, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    grid *= float(square_size)
    return grid


def _reprojection_error(cv2, obj_points, img_points, rvecs, tvecs, K, dist) -> float:
    """Mean per-corner reprojection error in pixels (RMS-style mean of L2 distances)."""
    total_err = 0.0
    total_pts = 0
    for op, ip, rvec, tvec in zip(obj_points, img_points, rvecs, tvecs):
        proj, _ = cv2.projectPoints(op, rvec, tvec, K, dist)
        err = cv2.norm(ip, proj, cv2.NORM_L2)
        total_err += err * err
        total_pts += len(proj)
    return float(np.sqrt(total_err / total_pts)) if total_pts else float("nan")


def _update_camera_yaml(config_path: Path, fx: float, fy: float, cx: float, cy: float) -> None:
    """Load ``camera.yaml``, overwrite only the intrinsic keys, dump preserving other keys."""
    if config_path.exists():
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}
    else:
        print(f"  note: {config_path} did not exist; creating it")
        data = {}
    data["fx"] = round(float(fx), 4)
    data["fy"] = round(float(fy), 4)
    data["cx"] = round(float(cx), 4)
    data["cy"] = round(float(cy), 4)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        yaml.safe_dump(data, f, default_flow_style=None, sort_keys=False)
    print(f"  wrote intrinsics to {config_path}")


def calibrate(args: argparse.Namespace) -> int:
    import cv2  # lazy: keeps `import calib.calibrate_camera` cheap & dep-free

    # OpenCV's findChessboardCorners takes the pattern as (inner_corners_per_row,
    # inner_corners_per_col) == (cols, rows). We accept rows/cols and order them here.
    pattern = (args.cols, args.rows)

    source = args.source
    src_path = Path(source)
    if src_path.is_dir():
        print(f"Loading chessboard images from directory {src_path} ...")
        frames = _load_directory_images(cv2, src_path)
    else:
        frames = _capture_interactive(cv2, source, pattern)

    if len(frames) < 3:
        print(
            f"ERROR: only {len(frames)} usable view(s); need at least 3 (ideally 10-20)."
        )
        return 2

    print(f"Detecting corners in {len(frames)} view(s) (pattern {pattern[0]}x{pattern[1]} inner corners) ...")
    img_points, image_size = _detect_corners(cv2, frames, pattern)
    if len(img_points) < 3:
        print(f"ERROR: chessboard detected in only {len(img_points)} view(s); need >= 3.")
        return 2

    obj_grid = _object_grid(pattern, args.square_size)
    obj_points = [obj_grid for _ in img_points]

    print(f"Running cv2.calibrateCamera on {len(img_points)} view(s) at {image_size[0]}x{image_size[1]} ...")
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, image_size, None, None
    )

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    mean_err = _reprojection_error(cv2, obj_points, img_points, rvecs, tvecs, K, dist)

    print("\n=== Calibration result ===")
    print(f"  views used         : {len(img_points)}")
    print(f"  image size (w x h) : {image_size[0]} x {image_size[1]}")
    print(f"  fx, fy             : {fx:.4f}, {fy:.4f}")
    print(f"  cx, cy             : {cx:.4f}, {cy:.4f}")
    print(f"  distortion coeffs  : {np.ravel(dist).round(5).tolist()}")
    print(f"  RMS reproj error   : {rms:.4f} px  (cv2 overall)")
    print(f"  mean reproj error  : {mean_err:.4f} px")
    if mean_err > 1.0:
        print("  warning: reprojection error > 1 px; recapture with more varied board angles.")

    _update_camera_yaml(Path(args.config), fx, fy, cx, cy)
    print(
        "\nNote: the pipeline uses an ideal pinhole model (no distortion). If your iPhone\n"
        "lens shows visible distortion, undistort frames before detection or keep the board\n"
        "near the image centre."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Chessboard intrinsic calibration -> writes fx,fy,cx,cy into config/camera.yaml.",
    )
    p.add_argument(
        "--source",
        required=True,
        help="RTSP URL, OpenCV device index (e.g. '0'), or a directory of chessboard images.",
    )
    p.add_argument("--rows", type=int, required=True, help="number of INNER corners per column")
    p.add_argument("--cols", type=int, required=True, help="number of INNER corners per row")
    p.add_argument(
        "--square-size",
        type=float,
        default=0.025,
        help="printed chessboard square edge length, metres (default 0.025)",
    )
    p.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent.parent / "config" / "camera.yaml"),
        help="path to camera.yaml to update (default: <repo>/config/camera.yaml)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return calibrate(args)
    except Exception as exc:  # surface a clean message instead of a traceback
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
