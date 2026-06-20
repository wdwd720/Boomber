#!/usr/bin/env python3
"""End-to-end Boomber demo launcher.

A thin wrapper over :func:`boomber.main.main` that defaults to the *live rig* — the real
SO-101 (``--driver so101``) reading the camera source from ``camera.yaml`` — with
visualization on. Pass ``--sim`` for the hardware-free path (synthetic ballistic target +
on-screen simulated turret), which is the right choice for laptops without the arm/iPhone.

All wiring (source -> detector -> depth -> track -> predict -> intercept -> arm) lives in
:mod:`boomber.main`; this script only chooses sensible demo defaults and forwards the rest of
the flags through, so there is a single source of truth for the pipeline assembly.

Examples
--------
    python scripts/demo.py                    # live: so101 + configured camera, viz on
    python scripts/demo.py --sim              # synthetic target + simulated turret
    python scripts/demo.py --source rtsp://192.168.1.50:554/live
    python scripts/demo.py --driver policy --policy-path policy/ckpt
    python scripts/demo.py --no-throw --max-steps 300
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python scripts/demo.py` without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from boomber.main import main as boomber_main  # noqa: E402


def _parse_args(argv: list[str] | None) -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(
        prog="demo",
        description="Run the full Boomber targeting demo (live rig by default).",
    )
    p.add_argument(
        "--sim",
        action="store_true",
        help="hardware-free: synthetic target + simulated turret (no iPhone/SO-101 needed)",
    )
    p.add_argument("--config", default=None, help="config dir (default: ./config)")
    p.add_argument(
        "--driver",
        default=None,
        choices=["sim", "so101", "policy"],
        help="override the arm driver (default: 'sim' with --sim, else 'so101')",
    )
    p.add_argument(
        "--source",
        default=None,
        help="override camera source: 'synthetic', an RTSP URL, or a device index. "
        "Default: 'synthetic' with --sim, else the value from camera.yaml.",
    )
    p.add_argument(
        "--predict-mode",
        default="gravity",
        choices=["gravity", "measured", "constant_velocity"],
    )
    p.add_argument("--policy-path", default=None, help="checkpoint for --driver policy")
    p.add_argument("--duration", type=float, default=1.2, help="synthetic clip length (s)")
    p.add_argument("--no-throw", action="store_true", help="aim only, never throw")
    p.add_argument("--no-viz", action="store_true", help="disable on-screen rendering")
    p.add_argument("--max-steps", type=int, default=None)
    return p.parse_known_args(argv)


def _to_boomber_argv(args: argparse.Namespace) -> list[str]:
    """Translate demo flags into the argv that :func:`boomber.main.main` understands."""
    # Choose the demo defaults: --sim => fully synthetic + simulated turret.
    driver = args.driver or ("sim" if args.sim else "so101")

    if args.source is not None:
        source = args.source
    elif args.sim:
        source = "synthetic"
    else:
        source = None  # fall through to camera.yaml's configured source

    out: list[str] = ["--driver", driver, "--predict-mode", args.predict_mode]
    if args.config is not None:
        out += ["--config", args.config]
    if source is not None:
        out += ["--source", source]
    if args.policy_path is not None:
        out += ["--policy-path", args.policy_path]
    out += ["--duration", str(args.duration)]
    if args.no_throw:
        out.append("--no-throw")
    if args.no_viz:
        out.append("--no-viz")
    if args.max_steps is not None:
        out += ["--max-steps", str(args.max_steps)]
    return out


def main(argv: list[str] | None = None) -> int:
    args, extra = _parse_args(argv)
    if extra:
        print(f"[demo] ignoring unrecognized args: {extra}", file=sys.stderr)

    driver = args.driver or ("sim" if args.sim else "so101")
    mode = "SIM (synthetic + simulated turret)" if args.sim else f"LIVE (driver={driver})"
    print(f"[demo] starting Boomber — {mode}")
    if not args.sim and driver == "so101":
        print("[demo] expecting a connected SO-101 and a reachable camera source; "
              "use --sim for the hardware-free demo.")

    boomber_argv = _to_boomber_argv(args)
    print(f"[demo] boomber.main argv: {boomber_argv}")
    try:
        return boomber_main(boomber_argv)
    except KeyboardInterrupt:
        print("\n[demo] interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"[error] demo failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
