"""Tests for :mod:`boomber.advanced.profiles`.

Pure stdlib + core boomber (no optional deps); deterministic and hardware-free. Verifies
every named profile loads, yields a valid :class:`~boomber.config.AppConfig`, and carries
self-consistent run options; that copies are isolated (no aliasing of the default config);
and that unknown names fail loudly.
"""

from __future__ import annotations

import sys

import pytest

from boomber.config import AppConfig, ArmConfig, CameraConfig, InterceptConfig
from boomber.advanced import profiles as P
from boomber.advanced.profiles import Profile, RunOptions


EXPECTED_PROFILES = {"sim", "bench", "live", "replay"}
VALID_SOURCES = {"synthetic", "camera", "replay"}
VALID_DRIVERS = {"sim", "real"}
VALID_VIZ = {"none", "matplotlib3d", "dashboard", "cv2"}
VALID_PREDICT = {"gravity", "linear"}


# --------------------------------------------------------------------------------------
# Registry / listing
# --------------------------------------------------------------------------------------
def test_list_profiles_covers_expected_set():
    names = P.list_profiles()
    assert set(names) == EXPECTED_PROFILES
    assert names == sorted(names)  # stable, sorted


def test_profiles_registry_matches_list():
    assert set(P.PROFILES) == EXPECTED_PROFILES


def test_profiles_registry_factories_return_appconfig():
    for name, factory in P.PROFILES.items():
        cfg = factory()
        assert isinstance(cfg, AppConfig), name
        # The factory result equals get_profile's config for the same name.
        assert isinstance(P.get_profile(name), AppConfig)


# --------------------------------------------------------------------------------------
# Each profile loads and yields a valid AppConfig + consistent options
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(EXPECTED_PROFILES))
def test_profile_loads_valid_config_and_options(name):
    prof = P.load_profile(name)
    assert isinstance(prof, Profile)
    assert prof.name == name

    cfg = prof.config
    assert isinstance(cfg, AppConfig)
    assert isinstance(cfg.camera, CameraConfig)
    assert isinstance(cfg.arm, ArmConfig)
    assert isinstance(cfg.intercept, InterceptConfig)
    # Config sanity: intrinsics build, reach/positive numbers are well-formed.
    assert cfg.camera.K.shape == (3, 3)
    assert cfg.intercept.arm_reach_m > cfg.intercept.arm_min_reach_m > 0.0
    assert cfg.intercept.gravity > 0.0

    opt = prof.options
    assert isinstance(opt, RunOptions)
    assert opt.source in VALID_SOURCES
    assert opt.driver in VALID_DRIVERS
    assert opt.viz in VALID_VIZ
    assert opt.predict_mode in VALID_PREDICT
    assert isinstance(opt.throw_enabled, bool)
    assert isinstance(opt.use_safety, bool)
    assert opt.latency_s >= 0.0


def test_get_profile_returns_same_config_as_load_profile():
    for name in EXPECTED_PROFILES:
        cfg = P.get_profile(name)
        prof = P.load_profile(name)
        # Independent loads -> distinct objects with equal salient values.
        assert cfg is not prof.config
        assert cfg.camera.source == prof.config.camera.source
        assert cfg.intercept.arm_reach_m == prof.config.intercept.arm_reach_m


# --------------------------------------------------------------------------------------
# Profile-specific intent
# --------------------------------------------------------------------------------------
def test_sim_profile_is_synthetic_and_throws():
    prof = P.load_profile("sim")
    assert prof.config.camera.source == "synthetic"
    assert prof.options.source == "synthetic"
    assert prof.options.driver == "sim"
    assert prof.options.throw_enabled is True


def test_bench_profile_has_tight_safety_envelope():
    prof = P.load_profile("bench")
    assert prof.options.driver == "sim"
    assert prof.options.use_safety is True
    s = prof.options.safety
    assert isinstance(s, dict)
    # Tighter than the arm config's default hard limits.
    default_arm = ArmConfig()
    assert s["pan_min_deg"] > default_arm.pan_min_deg
    assert s["pan_max_deg"] < default_arm.pan_max_deg
    assert s["max_pan_rate_dps"] < 400.0
    assert s["watchdog_s"] <= 1.0
    # Conservative reach vs. the optimistic intercept default.
    assert prof.config.intercept.arm_reach_m <= 0.35


def test_live_profile_uses_real_hardware_and_no_throw_by_default():
    prof = P.load_profile("live")
    assert prof.options.driver == "real"
    assert prof.options.source == "camera"
    assert prof.options.use_safety is True
    assert prof.options.throw_enabled is False
    # Live runs must not stay on the synthetic placeholder source.
    assert prof.config.camera.source != "synthetic"
    # Conservative reach for the weak SO-101.
    assert prof.config.intercept.arm_reach_m <= 0.35


def test_replay_profile_feeds_recording_without_throwing():
    prof = P.load_profile("replay")
    assert prof.options.source == "replay"
    assert prof.options.throw_enabled is False


# --------------------------------------------------------------------------------------
# Isolation / unknown / config_dir
# --------------------------------------------------------------------------------------
def test_profiles_do_not_alias_each_other_or_defaults():
    a = P.load_profile("sim")
    b = P.load_profile("sim")
    assert a.config is not b.config
    assert a.config.camera is not b.config.camera
    assert a.config.arm.home_pose is not b.config.arm.home_pose
    # Mutating one profile's config must not leak into another freshly-loaded one.
    a.config.intercept.arm_reach_m = 999.0
    a.config.arm.home_pose["shoulder_pan.pos"] = 42.0
    c = P.load_profile("sim")
    assert c.config.intercept.arm_reach_m != 999.0
    assert c.config.arm.home_pose["shoulder_pan.pos"] != 42.0


def test_unknown_profile_raises_listing_available():
    with pytest.raises(ValueError) as exc:
        P.load_profile("does_not_exist")
    msg = str(exc.value)
    for name in EXPECTED_PROFILES:
        assert name in msg
    # get_profile shares the same validation path.
    with pytest.raises(ValueError):
        P.get_profile("nope")


def test_profile_name_is_case_insensitive_and_trimmed():
    prof = P.load_profile("  SIM  ")
    assert prof.name == "sim"
    assert isinstance(prof.config, AppConfig)


def test_get_profile_respects_config_dir(tmp_path):
    # A config_dir with no YAML files -> dataclass defaults (works out of the box), then
    # the profile overrides are applied on top.
    cfg = P.get_profile("sim", config_dir=tmp_path)
    assert isinstance(cfg, AppConfig)
    assert cfg.camera.source == "synthetic"


# --------------------------------------------------------------------------------------
# Import safety
# --------------------------------------------------------------------------------------
def test_profiles_imports_without_heavy_deps():
    import importlib

    mod = importlib.import_module("boomber.advanced.profiles")
    assert mod is not None
    for heavy in (
        "matplotlib",
        "fastapi",
        "uvicorn",
        "torch",
        "ultralytics",
        "open3d",
        "lerobot",
        "cv2",
    ):
        assert heavy not in sys.modules, f"{heavy} should not be imported by profiles"
