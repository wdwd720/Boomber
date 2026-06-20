"""Empirically calibrate the SO-101 throw to discover its achievable launch speed.

The intercept solver (``boomber.intercept``) trusts ``InterceptConfig.launch_speed_mps`` —
the projectile speed the arm can actually impart. That number is a guess (~4 m/s) until it
is *measured*. This script measures it.

Procedure
---------
For each trial we build a perturbed :class:`~boomber.config.ArmConfig` whose **swing**
keyframe (the one just before release) has its ``shoulder_lift`` / ``elbow_flex`` angles and
the release keyframe's ``dt`` (release timing) varied around the nominal values. The arm
performs the throw via the *real* :class:`~boomber.arm.so101_driver.SO101Driver`, and we
watch the ball with the *same* vision pipeline used for live targeting
(``make_source`` -> :class:`~boomber.detect.YOLODetector` ->
:class:`~boomber.depth.DepthEstimator` -> :class:`~boomber.track.TargetTracker`). The tracker
recovers a smoothed arm-frame velocity; the largest speed seen in the short window right
after release is that trial's measured launch speed, and the velocity direction gives the
launch bearing/elevation.

We then fit a linear model with :func:`numpy.linalg.lstsq` mapping the three release
parameters -> measured launch speed (and, separately, the launch direction angles), report
the best achievable ``launch_speed_mps``, and suggest the value to drop into
``config/intercept.yaml``.

Hardware safety
---------------
Everything that touches hardware (the SO-101 driver, OpenCV capture, YOLO) is imported
lazily and only when *not* in ``--dry-run``. ``--dry-run`` needs no hardware and no optional
deps: it prints the full procedure and writes a CSV template you can fill in by hand if you
prefer to measure landing points with a tape measure instead of the camera.

Usage
-----
    # Explain the procedure + write a CSV template (no hardware, no optional deps):
    python -m calib.calibrate_throw --dry-run

    # Run N real throws and fit the model (needs SO-101 + iPhone feed + ultralytics):
    python -m calib.calibrate_throw --source "rtsp://192.168.1.50:554/live" --trials 9

    # Re-fit from a previously recorded CSV (no hardware):
    python -m calib.calibrate_throw --from-csv calib/throw_calibration.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import numpy as np

from boomber.config import AppConfig, ArmConfig, load_config
from boomber.depth import DepthEstimator
from boomber.geometry import bearing_deg, elevation_deg
from boomber.track import TargetTracker
from boomber.types import now

# Columns of the recorded/template CSV. Keep these stable: --from-csv reads them by name.
CSV_FIELDS = [
    "trial",
    "swing_shoulder_lift_deg",
    "swing_elbow_flex_deg",
    "release_dt_s",
    "measured_launch_speed_mps",
    "launch_bearing_deg",
    "launch_elevation_deg",
    "notes",
]


@dataclass
class ReleaseParams:
    """The three throw parameters we sweep, plus their resulting keyframe edits."""

    swing_shoulder_lift_deg: float
    swing_elbow_flex_deg: float
    release_dt_s: float

    def as_vector(self) -> np.ndarray:
        return np.array(
            [self.swing_shoulder_lift_deg, self.swing_elbow_flex_deg, self.release_dt_s],
            dtype=float,
        )


@dataclass
class TrialResult:
    """One throw's outcome: the inputs we set and the launch we measured."""

    params: ReleaseParams
    launch_speed_mps: float
    bearing_deg: float
    elevation_deg: float
    notes: str = ""


# --------------------------------------------------------------------------------------
# Sweep generation + keyframe editing (pure; no hardware)
# --------------------------------------------------------------------------------------
def _swing_keyframe_index(arm: ArmConfig) -> int:
    """Index of the 'swing' keyframe — the one immediately before the release keyframe."""
    return max(0, int(arm.release_keyframe_index) - 1)


def _nominal_release_params(arm: ArmConfig) -> ReleaseParams:
    """Read the current swing angles + release dt out of the configured throw keyframes."""
    kf = arm.throw_keyframes
    swing = kf[_swing_keyframe_index(arm)]["joints"] if kf else {}
    rel = kf[arm.release_keyframe_index] if kf else {"dt": 0.04}
    return ReleaseParams(
        swing_shoulder_lift_deg=float(swing.get("shoulder_lift.pos", 40.0)),
        swing_elbow_flex_deg=float(swing.get("elbow_flex.pos", -10.0)),
        release_dt_s=float(rel.get("dt", 0.04)),
    )


def build_sweep(arm: ArmConfig, trials: int) -> list[ReleaseParams]:
    """A small factorial-ish sweep around the nominal swing angles + release timing.

    The point is to span a range wide enough for ``lstsq`` to see how each parameter pushes
    launch speed, while staying near the (presumably safe) nominal pose. Magnitudes are
    deliberately modest — tune the deltas below once you've seen the arm move.
    """
    base = _nominal_release_params(arm)
    # Per-parameter offsets to explore (degrees, degrees, seconds).
    lift_deltas = [-15.0, 0.0, +15.0]
    elbow_deltas = [-15.0, 0.0, +15.0]
    dt_deltas = [-0.01, 0.0, +0.01]

    sweep: list[ReleaseParams] = []
    # Always include the nominal point first so trial 0 reproduces the shipped throw.
    sweep.append(base)
    # One-at-a-time perturbations give a clean main-effects design for lstsq.
    for d in lift_deltas:
        if d == 0.0:
            continue
        sweep.append(replace(base, swing_shoulder_lift_deg=base.swing_shoulder_lift_deg + d))
    for d in elbow_deltas:
        if d == 0.0:
            continue
        sweep.append(replace(base, swing_elbow_flex_deg=base.swing_elbow_flex_deg + d))
    for d in dt_deltas:
        if d == 0.0:
            continue
        sweep.append(replace(base, release_dt_s=max(0.01, base.release_dt_s + d)))

    # Repeat/trim to exactly ``trials`` entries (extra trials repeat the design for averaging).
    if trials <= 0:
        return sweep
    out = [sweep[i % len(sweep)] for i in range(trials)]
    return out


def apply_release_params(arm: ArmConfig, params: ReleaseParams) -> ArmConfig:
    """Return a copy of ``arm`` whose throw keyframes encode ``params`` (no mutation)."""
    # Deep-ish copy the keyframe list so we never touch the loaded config's objects.
    new_kf = [
        {"dt": float(k["dt"]), "joints": dict(k.get("joints", {}))}
        for k in arm.throw_keyframes
    ]
    if new_kf:
        swing = new_kf[_swing_keyframe_index(arm)]["joints"]
        swing["shoulder_lift.pos"] = params.swing_shoulder_lift_deg
        swing["elbow_flex.pos"] = params.swing_elbow_flex_deg
        new_kf[arm.release_keyframe_index]["dt"] = params.release_dt_s
    return replace(arm, throw_keyframes=new_kf)


# --------------------------------------------------------------------------------------
# Measurement (real vision pipeline; reuses existing modules)
# --------------------------------------------------------------------------------------
def measure_launch(
    cfg: AppConfig,
    source,
    detector,
    depth: DepthEstimator,
    *,
    settle_s: float,
    window_s: float,
) -> tuple[float, float, float, str]:
    """Watch the ball for ``window_s`` after a throw and return the launch kinematics.

    Returns ``(launch_speed_mps, bearing_deg, elevation_deg, notes)``. The launch is taken
    as the *fastest* smoothed velocity the tracker reports in the window — the ball is
    quickest just after release and then decelerates/falls, so the peak is a robust proxy
    for launch speed. Reuses :class:`DepthEstimator` + :class:`TargetTracker` exactly as the
    live pipeline does; we do not re-implement any tracking here.
    """
    tracker = TargetTracker()
    best_speed = 0.0
    best_state = None
    n_detections = 0
    t_start = now()
    deadline = t_start + settle_s + window_s

    while now() < deadline:
        try:
            ts, frame = source.read()
        except StopIteration:
            break
        det = detector.detect(frame, ts)
        if det is None:
            continue
        n_detections += 1
        obs = depth.locate(det)
        state = tracker.update(obs)
        # Ignore the settling phase (arm still moving / ball not yet free).
        if now() - t_start < settle_s:
            continue
        if state.speed > best_speed:
            best_speed = state.speed
            best_state = state

    if best_state is None:
        return 0.0, 0.0, 0.0, f"no track ({n_detections} raw detections)"
    v = best_state.velocity
    return (
        float(best_speed),
        bearing_deg(v),
        elevation_deg(v),
        f"peak of {n_detections} detections",
    )


# --------------------------------------------------------------------------------------
# Model fitting (numpy.linalg.lstsq)
# --------------------------------------------------------------------------------------
@dataclass
class ThrowModel:
    """Linear models: release params -> launch speed / bearing / elevation.

    Each ``*_coef`` is ``[c_lift, c_elbow, c_dt, intercept]`` for the affine fit
    ``y = c_lift*lift + c_elbow*elbow + c_dt*dt + intercept``.
    """

    speed_coef: np.ndarray
    bearing_coef: np.ndarray
    elevation_coef: np.ndarray
    speed_rmse: float
    n: int

    def predict_speed(self, params: ReleaseParams) -> float:
        row = np.append(params.as_vector(), 1.0)
        return float(row @ self.speed_coef)


def fit_model(results: list[TrialResult]) -> Optional[ThrowModel]:
    """Least-squares fit of the affine release-params -> launch models.

    Returns ``None`` if there are too few valid (positive-speed) trials to fit the 4
    unknowns of the affine model.
    """
    valid = [r for r in results if r.launch_speed_mps > 0.0]
    if len(valid) < 4:
        return None
    X = np.array([np.append(r.params.as_vector(), 1.0) for r in valid], dtype=float)
    y_speed = np.array([r.launch_speed_mps for r in valid], dtype=float)
    y_bear = np.array([r.bearing_deg for r in valid], dtype=float)
    y_elev = np.array([r.elevation_deg for r in valid], dtype=float)

    speed_coef, *_ = np.linalg.lstsq(X, y_speed, rcond=None)
    bearing_coef, *_ = np.linalg.lstsq(X, y_bear, rcond=None)
    elevation_coef, *_ = np.linalg.lstsq(X, y_elev, rcond=None)

    resid = X @ speed_coef - y_speed
    rmse = float(np.sqrt(np.mean(resid**2)))
    return ThrowModel(
        speed_coef=speed_coef,
        bearing_coef=bearing_coef,
        elevation_coef=elevation_coef,
        speed_rmse=rmse,
        n=len(valid),
    )


# --------------------------------------------------------------------------------------
# CSV I/O
# --------------------------------------------------------------------------------------
def write_csv(path: Path, results: list[TrialResult]) -> None:
    """Write measured trials (or, with empty ``results``, a blank-row template)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for i, r in enumerate(results):
            w.writerow(
                {
                    "trial": i,
                    "swing_shoulder_lift_deg": f"{r.params.swing_shoulder_lift_deg:.3f}",
                    "swing_elbow_flex_deg": f"{r.params.swing_elbow_flex_deg:.3f}",
                    "release_dt_s": f"{r.params.release_dt_s:.4f}",
                    "measured_launch_speed_mps": f"{r.launch_speed_mps:.4f}",
                    "launch_bearing_deg": f"{r.bearing_deg:.2f}",
                    "launch_elevation_deg": f"{r.elevation_deg:.2f}",
                    "notes": r.notes,
                }
            )


def write_template(path: Path, sweep: list[ReleaseParams]) -> None:
    """Write a CSV pre-filled with the planned release params and blank measurements."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for i, p in enumerate(sweep):
            w.writerow(
                {
                    "trial": i,
                    "swing_shoulder_lift_deg": f"{p.swing_shoulder_lift_deg:.3f}",
                    "swing_elbow_flex_deg": f"{p.swing_elbow_flex_deg:.3f}",
                    "release_dt_s": f"{p.release_dt_s:.4f}",
                    "measured_launch_speed_mps": "",  # fill in after each throw
                    "launch_bearing_deg": "",
                    "launch_elevation_deg": "",
                    "notes": "",
                }
            )


def read_csv(path: Path) -> list[TrialResult]:
    """Load filled-in trials from a CSV (rows without a measured speed are skipped)."""
    results: list[TrialResult] = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            speed_raw = (row.get("measured_launch_speed_mps") or "").strip()
            if not speed_raw:
                continue
            try:
                params = ReleaseParams(
                    swing_shoulder_lift_deg=float(row["swing_shoulder_lift_deg"]),
                    swing_elbow_flex_deg=float(row["swing_elbow_flex_deg"]),
                    release_dt_s=float(row["release_dt_s"]),
                )
                results.append(
                    TrialResult(
                        params=params,
                        launch_speed_mps=float(speed_raw),
                        bearing_deg=float(row.get("launch_bearing_deg") or 0.0),
                        elevation_deg=float(row.get("launch_elevation_deg") or 0.0),
                        notes=row.get("notes", ""),
                    )
                )
            except (KeyError, ValueError) as exc:
                print(f"[warn] skipping malformed CSV row: {exc}", file=sys.stderr)
    return results


# --------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------
def report(results: list[TrialResult], model: Optional[ThrowModel]) -> float:
    """Print the summary + suggested config. Returns the suggested ``launch_speed_mps``."""
    speeds = [r.launch_speed_mps for r in results if r.launch_speed_mps > 0.0]
    print("\n=== Throw calibration results ===")
    print(f"valid trials: {len(speeds)} / {len(results)}")
    if not speeds:
        print("No valid launch-speed measurements. Re-run with the camera tracking the ball,")
        print("or fill in the CSV template manually (--dry-run writes one).")
        return 0.0

    arr = np.array(speeds)
    achievable = float(arr.max())
    print(f"measured launch speed (m/s): mean={arr.mean():.2f}  "
          f"median={np.median(arr):.2f}  max={achievable:.2f}")

    if model is not None:
        c = model.speed_coef
        print("\nlstsq model  launch_speed = "
              f"{c[0]:+.4f}*lift {c[1]:+.4f}*elbow {c[2]:+.4f}*release_dt {c[3]:+.3f}")
        print(f"  fit RMSE = {model.speed_rmse:.3f} m/s over {model.n} trials")
        best = max(
            (r for r in results if r.launch_speed_mps > 0.0),
            key=lambda r: r.launch_speed_mps,
        )
        print("  best release params: "
              f"shoulder_lift={best.params.swing_shoulder_lift_deg:.1f} deg, "
              f"elbow_flex={best.params.swing_elbow_flex_deg:.1f} deg, "
              f"release_dt={best.params.release_dt_s:.3f} s")
    else:
        print("\n(too few valid trials to fit a model; reporting the measured max)")

    # Suggest a slightly conservative value: the solver uses launch_speed_mps as a hard
    # ceiling, so quoting the absolute max would make marginal throws look feasible. 90% of
    # the best observed speed is a safe, repeatable target.
    suggested = round(0.90 * achievable, 2)
    print("\n--- Suggested config/intercept.yaml ---")
    print(f"launch_speed_mps: {suggested}   # 90% of measured max ({achievable:.2f} m/s)")
    print("(Paste this into config/intercept.yaml; do not edit it programmatically here.)")
    return suggested


# --------------------------------------------------------------------------------------
# Hardware run
# --------------------------------------------------------------------------------------
def _build_vision(cfg: AppConfig, source_str: str):
    """Lazily construct (source, detector, depth) for the live camera path.

    These live modules (``boomber.capture`` / ``boomber.detect``) and their heavy deps
    (opencv, ultralytics) are imported here, not at module top level, so ``--dry-run`` and
    ``--from-csv`` work with only the core install.
    """
    cfg.camera.source = source_str
    try:
        # Imports AND construction can raise ImportError (the heavy deps load lazily inside
        # YOLODetector.__init__ / make_source), so guard the whole block.
        from boomber.capture import make_source
        from boomber.detect import YOLODetector

        source = make_source(cfg.camera)
        detector = YOLODetector(cfg.camera)
    except ImportError as exc:  # modules or their optional deps not present
        raise RuntimeError(
            "Live capture/detection unavailable. The camera path needs boomber.capture + "
            "boomber.detect with opencv-python + ultralytics installed. "
            f"Original error: {exc}"
        ) from exc
    depth = DepthEstimator(cfg.camera)
    return source, detector, depth


def run_hardware(args, cfg: AppConfig) -> list[TrialResult]:
    """Drive the SO-101 through the sweep, measuring each throw with the vision pipeline."""
    # Lazy hardware imports — never at module top level (keeps `import` cheap/safe).
    try:
        from boomber.arm.so101_driver import SO101Driver
    except ImportError as exc:
        raise RuntimeError(
            "boomber.arm.so101_driver.SO101Driver is unavailable (needs lerobot installed "
            f"and the SO-101 driver module present). Original error: {exc}"
        ) from exc

    source_str = args.source or cfg.camera.source
    if source_str == "synthetic":
        raise RuntimeError(
            "Throw calibration needs a real camera watching a real thrown ball; "
            "pass --source <rtsp-url-or-device-index>. Use --dry-run to preview the plan."
        )

    sweep = build_sweep(cfg.arm, args.trials)
    source, detector, depth = _build_vision(cfg, source_str)
    results: list[TrialResult] = []

    print(f"Calibrating SO-101 throw over {len(sweep)} trials. "
          "Keep the area clear; the arm WILL throw.")
    if not args.yes:
        try:
            input("Press Enter to begin (Ctrl-C to abort)... ")
        except (EOFError, KeyboardInterrupt):
            print("\nAborted.")
            return results

    try:
        for i, params in enumerate(sweep):
            print(f"\n--- trial {i + 1}/{len(sweep)}: lift="
                  f"{params.swing_shoulder_lift_deg:.1f} elbow="
                  f"{params.swing_elbow_flex_deg:.1f} release_dt={params.release_dt_s:.3f}")
            trial_arm = apply_release_params(cfg.arm, params)
            # Each trial gets a fresh driver bound to the perturbed throw keyframes.
            with SO101Driver(trial_arm) as arm:  # __enter__ calls connect()
                arm.home()
                if not args.yes:
                    input("  Load a ball, then press Enter to throw... ")
                arm.throw()  # scripted keyframe throw (uses trial_arm.throw_keyframes)
                speed, bear, elev, notes = measure_launch(
                    cfg, source, detector, depth,
                    settle_s=args.settle, window_s=args.window,
                )
            print(f"  measured: speed={speed:.2f} m/s  bearing={bear:+.1f}  "
                  f"elevation={elev:+.1f}  ({notes})")
            results.append(TrialResult(params, speed, bear, elev, notes))
            time.sleep(args.between)
    finally:
        try:
            source.close()
        except Exception:  # best-effort cleanup
            pass
    return results


def print_dry_run(cfg: AppConfig, template_path: Path, trials: int) -> None:
    """Explain the procedure and write the CSV template — no hardware, no optional deps."""
    sweep = build_sweep(cfg.arm, trials)
    base = _nominal_release_params(cfg.arm)
    print(__doc__)
    print("=== DRY RUN — no hardware will move ===\n")
    print("Nominal throw (from config/arm.yaml):")
    print(f"  swing shoulder_lift = {base.swing_shoulder_lift_deg:.1f} deg")
    print(f"  swing elbow_flex    = {base.swing_elbow_flex_deg:.1f} deg")
    print(f"  release dt          = {base.release_dt_s:.3f} s")
    print(f"  (release keyframe index = {cfg.arm.release_keyframe_index})\n")
    print(f"Planned sweep ({len(sweep)} trials):")
    print("  trial | shoulder_lift | elbow_flex | release_dt")
    for i, p in enumerate(sweep):
        print(f"  {i:5d} | {p.swing_shoulder_lift_deg:13.1f} | "
              f"{p.swing_elbow_flex_deg:10.1f} | {p.release_dt_s:10.3f}")
    write_template(template_path, sweep)
    print(f"\nWrote CSV template -> {template_path}")
    print("Fill in measured_launch_speed_mps (and optionally bearing/elevation) per row,")
    print("either from this script's camera measurement or a manual tape-measure landing,")
    print(f"then re-fit with:  python -m calib.calibrate_throw --from-csv {template_path}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="calibrate_throw",
        description="Empirically calibrate the SO-101 throw's achievable launch speed.",
    )
    p.add_argument("--config", default=None, help="config dir (default: ./config)")
    p.add_argument(
        "--source",
        default=None,
        help="iPhone feed: RTSP URL or device index. Overrides camera.yaml. "
        "(Not 'synthetic' — calibration needs a real thrown ball.)",
    )
    p.add_argument("--trials", type=int, default=9, help="number of throws to run")
    p.add_argument("--dry-run", action="store_true",
                   help="explain the procedure and write a CSV template; touch no hardware")
    p.add_argument("--from-csv", default=None,
                   help="skip hardware; re-fit the model from a filled-in CSV")
    p.add_argument("--out-csv", default="calib/throw_calibration.csv",
                   help="where to write measured trials / the dry-run template")
    p.add_argument("--settle", type=float, default=0.15,
                   help="seconds to ignore after a throw while the arm/ball settle")
    p.add_argument("--window", type=float, default=0.8,
                   help="seconds to track the ball after settling")
    p.add_argument("--between", type=float, default=1.0,
                   help="seconds to pause between trials (reload time)")
    p.add_argument("--yes", action="store_true",
                   help="don't prompt between throws (assume the area is clear)")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    out_csv = Path(args.out_csv)

    if args.from_csv:
        results = read_csv(Path(args.from_csv))
        model = fit_model(results)
        report(results, model)
        return 0

    if args.dry_run:
        print_dry_run(cfg, out_csv, args.trials)
        return 0

    try:
        results = run_hardware(args, cfg)
    except RuntimeError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        print("Tip: run with --dry-run to preview the plan and write a CSV template.",
              file=sys.stderr)
        return 1

    if results:
        write_csv(out_csv, results)
        print(f"\nWrote measured trials -> {out_csv}")
    model = fit_model(results)
    report(results, model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
