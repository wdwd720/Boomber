"""Phase-2 *advanced* extensions for Boomber — strictly additive over the core package.

Everything here builds on the stable core contracts in :mod:`boomber.types`,
:mod:`boomber.interfaces`, and :mod:`boomber.config` without modifying them. The advanced
modules add: multi-target tracking, stereo depth, latency compensation, smooth joint
trajectory generation, SO-101 forward/inverse kinematics, a 3D simulator + web dashboard,
scenario-based evaluation, session recording/replay, structured logging, KiteML/LeRobot
training wrappers, a safety decorator, robust gating/reacquisition, named config profiles,
and the integration glue (``app``/``cli``/``viz``).

Design rules every submodule MUST follow:

* **Import-safe.** Heavy/optional deps (matplotlib, open3d, fastapi, uvicorn, ultralytics,
  lerobot, torch) are imported *lazily* inside functions/methods — never at module top —
  so ``import boomber.advanced.<m>`` always succeeds in the minimal test env.
* **Contract-first.** Shared v2 dataclasses/enums/protocols live in
  :mod:`boomber.advanced.contracts` and are reused everywhere to prevent drift.
* **Reuse the core.** ``TrackState``, ``Observation3D``, ``Trajectory``,
  ``InterceptSolution``, ``ArmState`` etc. come straight from :mod:`boomber.types`.
"""

from __future__ import annotations

__all__ = ["contracts"]
