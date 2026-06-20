"""Named configuration profiles for the Boomber advanced pipeline.

A *profile* is a small bundle of (1) a tuned :class:`~boomber.config.AppConfig` and (2) the
*run options* that select how the advanced pipeline is wired for that deployment context —
which video source, which arm driver, which visualization backend, and the safety envelope
to enforce. Profiles let the CLI / :mod:`boomber.advanced.app` factory say "give me the
``sim`` setup" without restating a dozen knobs.

The four shipped profiles:

* ``sim``    — fully synthetic, hardware-free: synthetic source + synthetic detector +
  :class:`~boomber.arm.sim_driver.SimDriver`, throwing enabled, low assumed latency. The
  default for tests, demos, and the evaluation harness.
* ``bench``  — like ``sim`` but with a *tight* safety envelope (narrow pan range, slow pan
  rate, short watchdog): a conservative bench-test posture you can trust near people/desks.
* ``live``   — real hardware: the camera ``source`` comes from the YAML (device index/RTSP),
  the real :class:`~boomber.arm.lerobot_driver`-style driver, and a deliberately conservative
  arm reach. Safety on, throwing off by default (arm and aim first, throw only when ready).
* ``replay`` — feed a recorded session: source is a :class:`SessionReplayer` adapter, no
  hardware, no throwing (we are re-scoring a recording, not commanding an arm).

Everything here is pure stdlib (+ :mod:`boomber.config`); profiles only *describe* the wiring
as plain strings/dataclasses, so importing this module never pulls in hardware/heavy deps.
The actual source/driver objects are constructed by :func:`boomber.advanced.app.build_advanced`
from the strings recorded on the :class:`Profile`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from boomber.config import AppConfig, load_config

__all__ = [
    "RunOptions",
    "Profile",
    "PROFILES",
    "get_profile",
    "load_profile",
    "list_profiles",
]


# --------------------------------------------------------------------------------------
# Run options: how to wire the pipeline for a profile (the non-numeric knobs).
# --------------------------------------------------------------------------------------
@dataclass
class RunOptions:
    """Non-config wiring choices for a profile.

    These are intentionally plain strings/flags (not constructed objects) so this module
    stays import-safe; the app/CLI factory maps them to concrete classes.

    * ``source`` — frame source kind: ``"synthetic"`` | ``"camera"`` | ``"replay"``.
    * ``driver`` — arm driver kind: ``"sim"`` | ``"real"``.
    * ``viz``    — visualization backend hint (see :mod:`boomber.advanced.viz`):
      ``"none"`` | ``"matplotlib3d"`` | ``"dashboard"`` | ``"cv2"``.
    * ``throw_enabled`` — whether the pipeline is allowed to command a throw.
    * ``use_safety`` — wrap the driver in a :class:`~boomber.advanced.safety.SafetyLayer`.
    * ``latency_s`` — assumed pipeline latency for forward-prediction compensation (seconds).
    * ``safety`` — optional explicit safety envelope overrides (a plain dict of
      :class:`~boomber.advanced.safety.SafetyLimits` field names -> values); ``None`` means
      "derive from the arm config's pan limits".
    * ``predict_mode`` — trajectory model for prediction/intercept (``"gravity"`` | ``"linear"``).
    """

    source: str = "synthetic"
    driver: str = "sim"
    viz: str = "none"
    throw_enabled: bool = True
    use_safety: bool = True
    latency_s: float = 0.0
    safety: Optional[dict[str, float]] = None
    predict_mode: str = "gravity"


@dataclass
class Profile:
    """A named bundle of a tuned :class:`AppConfig` plus its :class:`RunOptions`."""

    name: str
    config: AppConfig
    options: RunOptions = field(default_factory=RunOptions)


# --------------------------------------------------------------------------------------
# Profile builders. Each takes a *fresh* base AppConfig (a deep copy of the loaded defaults)
# and returns a fully-built Profile. Mutating the passed-in copy in place is safe — every
# call to get_profile/load_profile loads + deep-copies a new base, so profiles never alias.
# --------------------------------------------------------------------------------------
def _sim(name: str, base: AppConfig) -> Profile:
    """Fully synthetic, hardware-free; the default development/test posture."""
    base.camera.source = "synthetic"
    return Profile(
        name=name,
        config=base,
        options=RunOptions(
            source="synthetic",
            driver="sim",
            viz="none",
            throw_enabled=True,
            use_safety=True,
            latency_s=0.0,          # synthetic clock has no real pipeline lag
            predict_mode="gravity",
        ),
    )


def _bench(name: str, base: AppConfig) -> Profile:
    """Synthetic source/driver but a tight safety envelope for cautious bench testing."""
    base.camera.source = "synthetic"
    # Conservative reach on the bench: don't reach as far as the optimistic sim default.
    base.intercept.arm_reach_m = min(base.intercept.arm_reach_m, 0.35)
    return Profile(
        name=name,
        config=base,
        options=RunOptions(
            source="synthetic",
            driver="sim",
            viz="none",
            throw_enabled=True,
            use_safety=True,
            latency_s=0.03,
            predict_mode="gravity",
            # Tight envelope: narrow pan, slow pan rate, short watchdog.
            safety={
                "pan_min_deg": -60.0,
                "pan_max_deg": 60.0,
                "max_pan_rate_dps": 120.0,
                "watchdog_s": 0.5,
            },
        ),
    )


def _live(name: str, base: AppConfig) -> Profile:
    """Real hardware: camera source from YAML, real driver, conservative reach, throw off."""
    # Honour the configured camera source from YAML; only fall back to a device index if the
    # YAML still carries the synthetic placeholder (live runs need a real camera).
    if base.camera.source == "synthetic":
        base.camera.source = "0"  # default OpenCV device index
    # Be conservative with reach on real hardware (the SO-101 is weak; don't over-commit).
    base.intercept.arm_reach_m = min(base.intercept.arm_reach_m, 0.35)
    return Profile(
        name=name,
        config=base,
        options=RunOptions(
            source="camera",
            driver="real",
            viz="cv2",
            throw_enabled=False,    # aim/track first; enable throwing explicitly when ready
            use_safety=True,
            latency_s=0.08,         # real capture+detect+command pipeline lag
            predict_mode="gravity",
            # Default to the arm config's own pan limits (safety=None derives them).
            safety=None,
        ),
    )


def _replay(name: str, base: AppConfig) -> Profile:
    """Replay a recorded session through the pipeline (no hardware, no throwing)."""
    base.camera.source = "synthetic"  # a recorded session carries no live frames
    return Profile(
        name=name,
        config=base,
        options=RunOptions(
            source="replay",
            driver="sim",
            viz="matplotlib3d",
            throw_enabled=False,    # re-scoring a recording, not commanding an arm
            use_safety=True,
            latency_s=0.0,
            predict_mode="gravity",
        ),
    )


#: Registry of profile name -> builder. Builders take ``(name, base_config)`` and return a
#: :class:`Profile`. The public ``PROFILES`` (below) wraps each so callers can also call a
#: zero-arg factory that loads the default config itself.
_BUILDERS: dict[str, Callable[[str, AppConfig], Profile]] = {
    "sim": _sim,
    "bench": _bench,
    "live": _live,
    "replay": _replay,
}


def _make_default_factory(name: str) -> Callable[[], AppConfig]:
    """Wrap a builder as a zero-arg ``() -> AppConfig`` using the loaded default config."""

    def factory() -> AppConfig:
        base = copy.deepcopy(load_config())
        return _BUILDERS[name](name, base).config

    factory.__name__ = f"profile_{name}"
    factory.__doc__ = f"Return the tuned AppConfig for the {name!r} profile."
    return factory


#: Public mapping from profile name to a zero-arg factory returning its tuned
#: :class:`AppConfig` (loads + deep-copies the default config each call). Matches the
#: architect spec ``PROFILES: dict[str, Callable[[], AppConfig]]``.
PROFILES: dict[str, Callable[[], AppConfig]] = {
    name: _make_default_factory(name) for name in _BUILDERS
}


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
def list_profiles() -> list[str]:
    """Return the available profile names (sorted, stable)."""
    return sorted(_BUILDERS)


def _resolve(name: str, config_dir: str | Path | None) -> Profile:
    """Load the base config, deep-copy it, and apply the named profile's overrides."""
    key = (name or "").strip().lower()
    if key not in _BUILDERS:
        raise ValueError(
            f"unknown profile {name!r}; available profiles: {list_profiles()}"
        )
    base = copy.deepcopy(load_config(config_dir))
    return _BUILDERS[key](key, base)


def load_profile(name: str, config_dir: str | Path | None = None) -> Profile:
    """Load the named profile as a full :class:`Profile` (tuned config + run options).

    Unknown ``name`` raises :class:`ValueError` listing the available profiles.
    """
    return _resolve(name, config_dir)


def get_profile(name: str, config_dir: str | Path | None = None) -> AppConfig:
    """Load the named profile and return just its tuned :class:`AppConfig`.

    Convenience wrapper over :func:`load_profile` for callers that only need the config
    (matches the architect spec signature). Use :func:`load_profile` for the run options.
    Unknown ``name`` raises :class:`ValueError` listing the available profiles.
    """
    return load_profile(name, config_dir).config
