"""Guided extrinsic calibration: set the iPhone camera's pose in the arm frame.

Writes ``cam_translation_m`` and ``cam_euler_deg`` into ``config/camera.yaml`` in exactly
the convention :mod:`boomber.geometry` consumes. Two modes:

* ``--pnp`` (default): solve :func:`cv2.solvePnP` from >= 3 correspondences between known
  arm-frame 3D reference points and their pixel locations. Pixels can be supplied on the
  command line / from a file, or clicked interactively on an image.
* ``--measure``: no detection needed. Give a tape-measured camera position and a look-at
  target (both arm-frame metres); orientation is derived with
  :func:`boomber.geometry.look_at_rotation`.

CONVENTION (must match boomber.geometry / boomber.types):
  * Arm frame: x forward, y left, z up; origin at the SO-101 base rotation axis.
  * Camera frame: optical convention x right, y down, z forward (along the optical axis).
  * The stored extrinsic is the camera *pose in the arm frame*:
        R = euler_xyz_to_matrix(*cam_euler_deg)   # rotation arm -> camera
        C = cam_translation_m                      # camera optical centre in arm frame
        p_cam = R @ (p_arm - C)
  * cam_euler_deg are INTRINSIC XYZ Euler angles (roll about x, pitch about y, yaw about z),
    degrees, with R = Rx(roll) @ Ry(pitch) @ Rz(yaw)  (see geometry.euler_xyz_to_matrix).

  OpenCV's solvePnP returns (rvec, tvec) with  p_cam = R_cv @ p_world + tvec, using the SAME
  camera optical convention. We pass arm-frame points as the "world", so R_cv == R (arm->cam)
  and C = -R.T @ tvec. No axis flip is needed because both frames already use x-right/y-down/
  z-forward for the camera.

Usage examples::

    # PnP from a file of correspondences (X Y Z u v per line) + an image, no clicking:
    python calib/calibrate_extrinsics.py --pnp --image view.jpg --points points.txt

    # PnP, click the pixels for each listed 3D point on the image:
    python calib/calibrate_extrinsics.py --pnp --image view.jpg \
        --object-points "0,0,0; 0.3,0,0; 0,0.2,0; 0.15,0.15,0.1" --click

    # Tape-measure mode: camera 0.5 m left, 0.3 m up, aimed at the arm base:
    python calib/calibrate_extrinsics.py --measure \
        --translation 0.0,0.5,0.3 --look-at 0.0,0.0,0.0

cv2 is imported lazily and only when PnP / clicking is actually used.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import yaml

# Allow running as `python calib/calibrate_extrinsics.py` without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from boomber import geometry
from boomber.config import CameraConfig


def matrix_to_euler_xyz(R: np.ndarray) -> tuple[float, float, float]:
    """Inverse of :func:`geometry.euler_xyz_to_matrix`.

    Recovers (roll, pitch, yaw) in degrees from R = Rx(roll) @ Ry(pitch) @ Rz(yaw).
    Handles the pitch = +/-90 deg gimbal-lock case by pinning yaw = 0.
    """
    R = np.asarray(R, float)
    sp = float(np.clip(R[0, 2], -1.0, 1.0))  # R[0,2] == sin(pitch)
    pitch = np.arcsin(sp)
    if abs(np.cos(pitch)) > 1e-7:
        roll = np.arctan2(-R[1, 2], R[2, 2])
        yaw = np.arctan2(-R[0, 1], R[0, 0])
    else:  # gimbal lock: cos(pitch) ~ 0
        roll = np.arctan2(R[2, 1], R[1, 1])
        yaw = 0.0
    return tuple(float(a) for a in np.degrees([roll, pitch, yaw]))


def _parse_vec3(text: str) -> np.ndarray:
    parts = [float(x) for x in text.replace(";", ",").split(",") if x.strip() != ""]
    if len(parts) != 3:
        raise ValueError(f"expected 3 comma-separated numbers, got {text!r}")
    return np.array(parts, float)


def _parse_object_points(text: str) -> np.ndarray:
    """Parse 'X,Y,Z; X,Y,Z; ...' into an (N,3) array of arm-frame points."""
    rows = [r for r in text.split(";") if r.strip()]
    pts = [_parse_vec3(r) for r in rows]
    return np.asarray(pts, float)


def _read_points_file(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Read correspondences from a whitespace/comma file.

    Each non-comment line is either ``X Y Z`` (3D only) or ``X Y Z u v`` (3D + pixel).
    Returns (object_points (N,3), image_points (N,2) or None if no pixels given).
    """
    obj: list[list[float]] = []
    img: list[list[float]] = []
    have_pixels = True
    with open(path) as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip().replace(",", " ")
            if not line:
                continue
            nums = [float(x) for x in line.split()]
            if len(nums) == 3:
                obj.append(nums)
                have_pixels = False
            elif len(nums) >= 5:
                obj.append(nums[:3])
                img.append(nums[3:5])
            else:
                raise ValueError(f"bad line in {path}: {raw!r} (need 3 or 5 numbers)")
    object_points = np.asarray(obj, float)
    image_points = np.asarray(img, float) if (have_pixels and img) else None
    if not have_pixels:
        image_points = None
    return object_points, image_points


def _click_pixels(cv2, image_path: Path, object_points: np.ndarray) -> np.ndarray:
    """Show ``image_path`` and collect one click per object point, in order."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f"could not read image {image_path}")
    clicks: list[tuple[float, float]] = []

    def on_mouse(event, x, y, flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < len(object_points):
            clicks.append((float(x), float(y)))
            print(f"  point {len(clicks)}/{len(object_points)} "
                  f"({object_points[len(clicks) - 1].tolist()}) -> pixel ({x}, {y})")

    win = "calibrate_extrinsics: click each 3D point in order (u=undo, q=done)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    print(
        f"Click the pixel for each of the {len(object_points)} arm-frame points, in order.\n"
        "  left-click : place next point   u : undo last   q/ENTER : finish"
    )
    try:
        while True:
            disp = img.copy()
            for i, (cx, cy) in enumerate(clicks):
                cv2.circle(disp, (int(cx), int(cy)), 6, (0, 255, 0), 2)
                cv2.putText(disp, str(i + 1), (int(cx) + 8, int(cy) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            nxt = len(clicks)
            if nxt < len(object_points):
                cv2.putText(disp, f"click point {nxt + 1}: {object_points[nxt].tolist()}",
                            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow(win, disp)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 13):  # q or ENTER
                break
            if key == ord("u") and clicks:
                clicks.pop()
                print("  undid last point")
    finally:
        cv2.destroyAllWindows()
    if len(clicks) != len(object_points):
        raise RuntimeError(
            f"got {len(clicks)} clicks for {len(object_points)} points; need exactly one each."
        )
    return np.asarray(clicks, float)


def _solve_pnp(cv2, object_points: np.ndarray, image_points: np.ndarray,
               camera: CameraConfig) -> tuple[np.ndarray, np.ndarray, float]:
    """Run solvePnP. Returns (R arm->cam, C camera centre in arm frame, mean reproj px)."""
    obj = np.ascontiguousarray(object_points.reshape(-1, 1, 3), np.float64)
    img = np.ascontiguousarray(image_points.reshape(-1, 1, 2), np.float64)
    K = camera.K
    dist = np.zeros((5, 1))  # pipeline assumes an ideal pinhole (no distortion)

    # ITERATIVE's DLT initialization needs >= 6 points; SQPNP works for any N >= 3, so use it
    # for the small-correspondence case and refine with ITERATIVE when we have plenty of points.
    flag = cv2.SOLVEPNP_ITERATIVE if len(object_points) >= 6 else cv2.SOLVEPNP_SQPNP
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=flag)
    if not ok:
        raise RuntimeError("cv2.solvePnP failed to find a pose")

    R_cv, _ = cv2.Rodrigues(rvec)            # p_cam = R_cv @ p_arm + tvec
    R = np.asarray(R_cv, float)              # arm -> camera (same as geometry's R)
    tvec = np.asarray(tvec, float).reshape(3)
    C = (-R.T @ tvec)                        # camera optical centre in arm frame

    # Reprojection error in pixels.
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    mean_err = float(np.mean(np.linalg.norm(proj - image_points.reshape(-1, 2), axis=1)))
    return R, C, mean_err


def _load_camera(config_path: Path) -> CameraConfig:
    """Build a :class:`CameraConfig` from the exact ``--config`` YAML file (for K).

    Unlike :func:`boomber.config.load_config` (which always reads ``camera.yaml`` from a
    directory), this honours an arbitrary file name so PnP uses the matching intrinsics.
    Tolerates extra keys; missing keys fall back to :class:`CameraConfig` defaults.
    """
    valid = {f.name for f in fields(CameraConfig)}
    data: dict = {}
    if config_path.exists():
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}
    return CameraConfig(**{k: v for k, v in data.items() if k in valid})


def _update_camera_yaml(config_path: Path, C: np.ndarray, euler_deg: tuple[float, float, float]) -> None:
    """Load ``camera.yaml``, overwrite only the extrinsic keys, preserve everything else."""
    if config_path.exists():
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}
    else:
        print(f"  note: {config_path} did not exist; creating it")
        data = {}
    data["cam_translation_m"] = [round(float(v), 5) for v in np.asarray(C, float).reshape(3)]
    data["cam_euler_deg"] = [round(float(v), 4) for v in euler_deg]
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        yaml.safe_dump(data, f, default_flow_style=None, sort_keys=False)
    print(f"  wrote extrinsics to {config_path}")


def _report(R: np.ndarray, C: np.ndarray, euler_deg: tuple[float, float, float]) -> None:
    """Sanity-print the recovered pose and verify the Euler round-trips to R."""
    R_check = geometry.euler_xyz_to_matrix(*euler_deg)
    roundtrip_err = float(np.max(np.abs(R - R_check)))
    optical_axis_arm = R[2, :]  # camera +z expressed in arm coordinates (row 2 of R)
    print("\n=== Extrinsic result ===")
    print(f"  cam_translation_m (C) : {[round(float(v), 4) for v in C]}")
    print(f"  cam_euler_deg (rpy)   : {[round(float(v), 3) for v in euler_deg]}")
    print(f"  optical axis (arm xyz): {optical_axis_arm.round(4).tolist()}  (camera looks this way)")
    print(f"  euler->R round-trip   : {roundtrip_err:.2e} max abs error")
    if roundtrip_err > 1e-6:
        print("  warning: Euler decomposition did not round-trip; pose may be near gimbal lock.")


def calibrate(args: argparse.Namespace) -> int:
    camera = _load_camera(Path(args.config))

    if args.measure:
        # ---- Tape-measure mode: no image, no cv2. ----
        if args.translation is None or args.look_at is None:
            raise ValueError("--measure needs both --translation and --look-at")
        C = _parse_vec3(args.translation)
        target = _parse_vec3(args.look_at)
        up = _parse_vec3(args.up) if args.up else None
        R = geometry.look_at_rotation(C, target, up)  # arm -> camera
        euler = matrix_to_euler_xyz(R)
        _report(R, C, euler)
        _update_camera_yaml(Path(args.config), C, euler)
        return 0

    # ---- PnP mode (default). ----
    import cv2  # lazy: only needed for solvePnP / clicking

    if args.object_points:
        object_points = _parse_object_points(args.object_points)
        image_points = None
    elif args.points:
        object_points, image_points = _read_points_file(Path(args.points))
    else:
        raise ValueError("PnP mode needs --object-points or --points (a correspondences file)")

    if image_points is None:
        if not args.image:
            raise ValueError(
                "no pixel coordinates given; supply --image with --click, or put 'X Y Z u v' "
                "rows in the --points file."
            )
        if not args.click:
            raise ValueError("pixels missing; pass --click to click them on --image.")
        image_points = _click_pixels(cv2, Path(args.image), object_points)

    if len(object_points) < 3 or len(image_points) < 3:
        raise ValueError(f"need >= 3 correspondences, got {len(object_points)} 3D / {len(image_points)} 2D")
    if len(object_points) != len(image_points):
        raise ValueError(
            f"object/image point counts differ: {len(object_points)} vs {len(image_points)}"
        )

    print(f"Solving PnP from {len(object_points)} correspondences "
          f"(K from fx={camera.fx}, fy={camera.fy}, cx={camera.cx}, cy={camera.cy}) ...")
    R, C, mean_err = _solve_pnp(cv2, object_points, image_points, camera)
    print(f"  mean reprojection error: {mean_err:.3f} px")
    if mean_err > 5.0:
        print("  warning: large reprojection error; check point order / intrinsics / clicks.")
    euler = matrix_to_euler_xyz(R)
    _report(R, C, euler)
    _update_camera_yaml(Path(args.config), C, euler)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Set the camera pose in the arm frame (PnP or tape-measure) and write "
                    "cam_translation_m / cam_euler_deg into config/camera.yaml.",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--pnp", action="store_true", help="solve cv2.solvePnP from correspondences (default)")
    mode.add_argument("--measure", action="store_true", help="derive pose from tape-measured translation + look-at target")

    # PnP inputs
    p.add_argument("--image", help="image file to click pixels on (PnP mode)")
    p.add_argument("--click", action="store_true", help="click pixels for each 3D point on --image")
    p.add_argument("--object-points", help="arm-frame 3D points 'X,Y,Z; X,Y,Z; ...' (metres)")
    p.add_argument("--points", help="file with 'X Y Z' or 'X Y Z u v' rows (arm metres / pixels)")

    # Measure inputs
    p.add_argument("--translation", help="measure mode: camera position in arm frame 'x,y,z' metres")
    p.add_argument("--look-at", dest="look_at", help="measure mode: arm-frame point the camera aims at 'x,y,z'")
    p.add_argument("--up", help="measure mode: optional up vector 'x,y,z' (default arm +z)")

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
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
