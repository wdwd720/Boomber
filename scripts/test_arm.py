#!/usr/bin/env python3
"""Bring-up test for the physical SO-101: confirm wiring, base direction, and zero.

Connects an :class:`~boomber.arm.so101_driver.SO101Driver` from the loaded config, homes it,
then sweeps the base bearing through a sequence (default ``[0, 30, -30, 60, 0]`` degrees)
with a pause between each step, printing :meth:`get_state` so you can verify the sign and
zero of ``pan_sign`` / ``pan_zero_offset_deg`` in ``arm.yaml``. Positive ``turn_to`` should
turn the base left (CCW seen from above); flip ``pan_sign`` if it goes the wrong way.

Pass ``--throw`` to also run one scripted throw (mind the swing — clear the workspace!).

LeRobot/torch are imported lazily by the driver, so a missing-hardware or missing-dep
failure is reported with a clear message instead of a traceback.

Examples
--------
    python scripts/test_arm.py
    python scripts/test_arm.py --angles 0 45 -45 0 --pause 1.5
    python scripts/test_arm.py --throw
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow running as `python scripts/test_arm.py` without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from boomber.config import load_config  # noqa: E402


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="test_arm",
        description="Home and sweep the SO-101 base to confirm wiring, direction, and zero.",
    )
    p.add_argument("--config", default=None, help="config dir (default: ./config)")
    p.add_argument(
        "--angles",
        type=float,
        nargs="+",
        default=[0.0, 30.0, -30.0, 60.0, 0.0],
        help="sequence of turn_to bearings (deg) to sweep through",
    )
    p.add_argument(
        "--pause",
        type=float,
        default=1.5,
        help="seconds to hold each bearing before printing state / moving on",
    )
    p.add_argument(
        "--throw",
        action="store_true",
        help="after the sweep, execute one scripted throw (clear the workspace!)",
    )
    return p.parse_args(argv)


def _print_state(driver, prefix: str) -> None:
    try:
        st = driver.get_state()
    except Exception as exc:  # hardware read can fail mid-session
        print(f"{prefix} get_state() failed: {exc}", file=sys.stderr)
        return
    print(
        f"{prefix} base_yaw={st.base_yaw_deg:+.1f} deg  is_aiming={st.is_aiming}  "
        f"last_throw={st.last_throw_time}"
    )
    if st.joints:
        joints = "  ".join(f"{k}={v:.1f}" for k, v in sorted(st.joints.items()))
        print(f"        joints: {joints}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = load_config(args.config)

    # Import the driver lazily so --help and missing-dep paths stay clean.
    from boomber.arm.so101_driver import SO101Driver

    driver = SO101Driver(cfg.arm)

    print(f"[arm] connecting SO-101 on port={cfg.arm.port!r} id={cfg.arm.id!r} ...")
    try:
        driver.connect()
    except Exception as exc:
        print(
            "[error] could not connect to the SO-101. Is the arm plugged in and powered?\n"
            "        Find the port with `lerobot-find-port` and set it in config/arm.yaml.\n"
            f"        Details: {exc}",
            file=sys.stderr,
        )
        return 1

    try:
        print("[arm] homing to the ready pose ...")
        driver.home()
        time.sleep(args.pause)
        _print_state(driver, "[home]")

        print(f"[arm] sweeping bearings: {args.angles}")
        for ang in args.angles:
            print(f"[arm] aim -> turn_to={ang:+.1f} deg "
                  f"(pan command={cfg.arm.pan_command(ang):+.1f} deg)")
            driver.aim(ang)
            time.sleep(args.pause)
            _print_state(driver, f"[aim {ang:+.1f}]")

        if args.throw:
            print("[arm] executing one scripted throw in 2s — CLEAR THE WORKSPACE ...")
            time.sleep(2.0)
            driver.throw()
            time.sleep(args.pause)
            _print_state(driver, "[throw]")

        print("[arm] done. Returning home.")
        driver.home()
        time.sleep(args.pause)
    except KeyboardInterrupt:
        print("\n[arm] interrupted; returning home.")
        try:
            driver.home()
        except Exception:
            pass
    except Exception as exc:
        print(f"[error] arm command failed mid-session: {exc}", file=sys.stderr)
        return 1
    finally:
        print("[arm] disconnecting.")
        driver.disconnect()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
