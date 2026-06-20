"""Tests for boomber.advanced.multitrack.TrackManager.

Deterministic, hardware-free, seeded. Uses only installed deps (numpy + scipy via the
module under test). Verifies import safety, two-crossing-targets identity stability, and
the TENTATIVE -> CONFIRMED -> LOST lifecycle.
"""

from __future__ import annotations

import importlib

import numpy as np

from boomber.advanced.contracts import MultiTracker, Track, TrackStatus
from boomber.advanced.multitrack import TrackManager
from boomber.synthetic import SyntheticBallisticTarget
from boomber.types import Observation3D


def _obs(p, t: float, conf: float = 0.95) -> Observation3D:
    return Observation3D(position=np.asarray(p, float), timestamp=float(t), confidence=conf)


def test_import_is_side_effect_free() -> None:
    # Importing the module must not require any heavy/optional dep.
    importlib.import_module("boomber.advanced.multitrack")


def test_satisfies_multitracker_protocol() -> None:
    mgr = TrackManager()
    assert isinstance(mgr, MultiTracker)


def test_single_target_lifecycle_confirm() -> None:
    mgr = TrackManager(confirm_hits=3, max_misses=4)
    dt = 1.0 / 30.0
    p = np.array([0.3, 0.0, 0.5])
    v = np.array([0.0, 0.2, 0.0])

    # First hit -> a single TENTATIVE track.
    mgr.update([_obs(p, 0.0)], timestamp=0.0)
    assert len(mgr.tracks) == 1
    assert mgr.tracks[0].status is TrackStatus.TENTATIVE
    assert mgr.confirmed == []
    assert mgr.best() is None

    # Two more consecutive hits -> promotion to CONFIRMED at confirm_hits=3.
    for i in (1, 2):
        t = i * dt
        mgr.update([_obs(p + v * t, t)], timestamp=t)
    assert len(mgr.tracks) == 1
    track = mgr.tracks[0]
    assert track.status is TrackStatus.CONFIRMED
    assert track.hits == 3
    assert mgr.confirmed == [track]
    assert mgr.best() is track


def test_misses_mark_lost_and_prune() -> None:
    mgr = TrackManager(confirm_hits=2, max_misses=3)
    p = np.array([0.3, 0.0, 0.5])
    # Confirm a track.
    for i in range(2):
        mgr.update([_obs(p, i * 0.03)], timestamp=i * 0.03)
    tid = mgr.tracks[0].id
    assert mgr.tracks[0].status is TrackStatus.CONFIRMED

    # Feed empty observation lists: misses accrue, then LOST + pruned.
    for i in range(2):
        mgr.update([], timestamp=0.06 + i * 0.03)
    # 2 misses so far, still alive.
    assert any(t.id == tid for t in mgr.tracks)
    assert mgr.tracks[0].misses == 2

    # 3rd consecutive miss reaches max_misses -> LOST -> pruned at end of cycle.
    mgr.update([], timestamp=0.12)
    assert mgr.tracks == []


def test_two_crossing_targets_keep_distinct_ids() -> None:
    # Two ballistic targets that approach closely in the y-plane (a near-crossing) but stay
    # vertically separated (different z) so they never fully coincide. Each target's id must
    # persist through the close approach. Identity is verified by the unambiguous velocity
    # sign in y (A moves +y, B moves -y), which is robust even when positions are near.
    g = 9.81
    a = SyntheticBallisticTarget(
        p0=np.array([0.4, -0.30, 0.40]), v0=np.array([0.0, 0.60, 1.6]), g=g
    )
    b = SyntheticBallisticTarget(
        p0=np.array([0.4, 0.30, 0.55]), v0=np.array([0.0, -0.60, 1.6]), g=g
    )
    mgr = TrackManager(gate_m=0.35, confirm_hits=2, max_misses=5)

    fps = 60.0
    dt = 1.0 / fps
    n = 36
    rng = np.random.default_rng(7)

    id_a = id_b = None
    min_gap = np.inf
    for i in range(n):
        t = i * dt
        pa = a.position_at(t) + rng.normal(0, 0.004, 3)
        pb = b.position_at(t) + rng.normal(0, 0.004, 3)
        # Order is deliberately not aligned with track order to test association.
        obs = [_obs(pb, t), _obs(pa, t)]
        tracks = mgr.update(obs, timestamp=t)

        min_gap = min(min_gap, np.linalg.norm(a.position_at(t) - b.position_at(t)))

        confirmed = [tk for tk in tracks if tk.status is TrackStatus.CONFIRMED]
        # Once both filters have a smoothed velocity estimate, classify by y-velocity sign.
        movers = [tk for tk in confirmed if abs(tk.state.velocity[1]) > 0.2]
        if len(movers) == 2:
            ta = max(movers, key=lambda tk: tk.state.velocity[1])  # A drifts +y
            tb = min(movers, key=lambda tk: tk.state.velocity[1])  # B drifts -y
            assert ta.id != tb.id, f"ids collapsed at t={t:.3f}"
            if id_a is None:
                id_a, id_b = ta.id, tb.id
            else:
                # The id moving +y must stay the same id across the close approach.
                assert ta.id == id_a, f"A's id switched: {ta.id} != {id_a} at t={t:.3f}"
                assert tb.id == id_b, f"B's id switched: {tb.id} != {id_b} at t={t:.3f}"

    assert min_gap < 0.18, f"scenario should include a close approach (min_gap={min_gap:.3f})"
    assert id_a is not None and id_b is not None
    assert id_a != id_b
    # Exactly two distinct identities, and no extra tracks spawned during the approach.
    assert len(mgr.tracks) == 2


def test_far_observation_spawns_new_track_not_steal() -> None:
    # An observation outside the gate must not be associated to an existing track.
    mgr = TrackManager(gate_m=0.2, confirm_hits=1)
    mgr.update([_obs([0.3, 0.0, 0.5], 0.0)], timestamp=0.0)
    assert len(mgr.tracks) == 1
    first_id = mgr.tracks[0].id

    # Feed the same target plus a far-away one (> gate_m): a second track appears.
    mgr.update(
        [_obs([0.3, 0.0, 0.51], 0.03), _obs([0.3, 1.5, 0.5], 0.03)],
        timestamp=0.03,
    )
    ids = sorted(t.id for t in mgr.tracks)
    assert len(ids) == 2
    assert first_id in ids


def test_max_tracks_caps_spawning() -> None:
    mgr = TrackManager(gate_m=0.1, confirm_hits=1, max_tracks=3)
    # Five well-separated observations, only 3 tracks should be created.
    obs = [_obs([0.3, float(j), 0.5], 0.0) for j in range(5)]
    mgr.update(obs, timestamp=0.0)
    assert len(mgr.tracks) == 3


def test_reset_clears_everything() -> None:
    mgr = TrackManager(confirm_hits=1)
    mgr.update([_obs([0.3, 0.0, 0.5], 0.0)], timestamp=0.0)
    assert mgr.tracks
    mgr.reset()
    assert mgr.tracks == []
    assert mgr.confirmed == []
    assert mgr.best() is None
    # ids restart from 0 after reset.
    mgr.update([_obs([0.1, 0.0, 0.1], 0.0)], timestamp=0.0)
    assert mgr.tracks[0].id == 0


def test_update_returns_live_tracks_sorted_by_id() -> None:
    mgr = TrackManager(gate_m=0.1, confirm_hits=1, max_tracks=8)
    obs = [_obs([0.3, float(j) * 0.5, 0.5], 0.0) for j in range(3)]
    out = mgr.update(obs, timestamp=0.0)
    assert all(isinstance(t, Track) for t in out)
    ids = [t.id for t in out]
    assert ids == sorted(ids)


def test_timestamp_defaults_to_observation_max() -> None:
    # Without an explicit timestamp, last_update should track the observation time.
    mgr = TrackManager(confirm_hits=1)
    mgr.update([_obs([0.3, 0.0, 0.5], 0.25)])
    assert mgr.tracks[0].last_update == 0.25
