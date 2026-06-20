"""Global-nearest-neighbour multi-target tracker for the arm frame.

Maintains one :class:`~boomber.track.TargetTracker` (the core 9-state constant-acceleration
Kalman filter) per tracked target and runs a classic detect->associate->update->lifecycle
loop each cycle:

1. **Predict / associate** — each live track's *predicted* position is matched to the
   incoming :class:`~boomber.types.Observation3D` list via the Hungarian assignment
   (:func:`scipy.optimize.linear_sum_assignment`), gated so no association exceeds
   ``gate_m`` metres.
2. **Update** — matched tracks are KF-corrected with their observation (which also updates
   ``hits``); unmatched tracks accrue a ``miss``.
3. **Spawn** — leftover observations create new ``TENTATIVE`` tracks (subject to
   ``max_tracks``).
4. **Lifecycle** — a track is promoted ``TENTATIVE -> CONFIRMED`` once it reaches
   ``confirm_hits`` total hits, marked ``LOST`` after ``max_misses`` *consecutive* misses,
   and ``LOST`` tracks are pruned at the end of the cycle.

Satisfies the :class:`~boomber.advanced.contracts.MultiTracker` protocol. Pure
numpy + scipy (both installed); no heavy/optional deps.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from boomber.advanced.contracts import Track, TrackStatus
from boomber.track import TargetTracker
from boomber.types import Observation3D, now


class TrackManager:
    """Greedy/optimal-assignment multi-object tracker over :class:`Observation3D`.

    Each :class:`Track` owns a private :class:`~boomber.track.TargetTracker`; the manager
    only handles identity, association and lifecycle. The same KF is reused so smoothed
    velocity/acceleration are available per track for downstream prediction/intercept.
    """

    def __init__(
        self,
        gate_m: float = 0.35,
        confirm_hits: int = 3,
        max_misses: int = 5,
        max_tracks: int = 8,
        tracker_factory: Optional[Callable[[], TargetTracker]] = None,
    ) -> None:
        self.gate_m = float(gate_m)
        self.confirm_hits = int(confirm_hits)
        self.max_misses = int(max_misses)
        self.max_tracks = int(max_tracks)
        self._tracker_factory = tracker_factory or TargetTracker

        self._tracks: list[Track] = []
        # Parallel list of the KF backing each entry of ``self._tracks`` (same index).
        self._filters: list[TargetTracker] = []
        self._next_id = 0

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        """Drop all tracks and reset id allocation."""
        self._tracks = []
        self._filters = []
        self._next_id = 0

    # ------------------------------------------------------------------ accessors
    @property
    def tracks(self) -> list[Track]:
        """Live tracks (CONFIRMED + TENTATIVE), sorted by id."""
        return sorted(
            (t for t in self._tracks if t.is_alive),
            key=lambda t: t.id,
        )

    @property
    def confirmed(self) -> list[Track]:
        """Live CONFIRMED tracks, sorted by id."""
        return [t for t in self.tracks if t.status is TrackStatus.CONFIRMED]

    def best(self) -> Optional[Track]:
        """Highest-confidence CONFIRMED track, or ``None`` if none are confirmed.

        Confidence here is proxied by track maturity (most hits, then fewest misses,
        then lowest id for determinism) since a :class:`TrackState` carries no scalar
        confidence of its own.
        """
        confirmed = self.confirmed
        if not confirmed:
            return None
        return max(confirmed, key=lambda t: (t.hits, -t.misses, -t.id))

    # ------------------------------------------------------------------ core update
    def update(
        self,
        observations: list[Observation3D],
        timestamp: Optional[float] = None,
    ) -> list[Track]:
        """Run one association + lifecycle cycle and return the live tracks.

        ``timestamp`` defaults to the max observation timestamp (or :func:`now` if there
        are no observations). It is used only for ``last_update`` bookkeeping and for
        aging the cycle counter; the KF derives its own ``dt`` from each observation's
        timestamp, so irregular intervals are still handled by the core filter.
        """
        observations = list(observations)
        if timestamp is None:
            timestamp = (
                max(o.timestamp for o in observations) if observations else now()
            )

        matches, unmatched_tracks, unmatched_obs = self._associate(observations)

        # 1) Update matched tracks with their measurement.
        for ti, oi in matches:
            track = self._tracks[ti]
            obs = observations[oi]
            new_state = self._filters[ti].update(obs)
            track.state = new_state
            track.hits += 1
            track.misses = 0
            track.age += 1
            track.last_update = obs.timestamp
            if (
                track.status is TrackStatus.TENTATIVE
                and track.hits >= self.confirm_hits
            ):
                track.status = TrackStatus.CONFIRMED

        # 2) Age unmatched (coasting) tracks.
        for ti in unmatched_tracks:
            track = self._tracks[ti]
            track.misses += 1
            track.age += 1
            if track.misses >= self.max_misses:
                track.status = TrackStatus.LOST

        # 3) Spawn TENTATIVE tracks for leftover observations.
        for oi in unmatched_obs:
            if self._live_count() >= self.max_tracks:
                break
            self._spawn(observations[oi])

        # 4) Prune LOST tracks.
        self._prune_lost()

        return self.tracks

    # ------------------------------------------------------------------ internals
    def _associate(
        self, observations: list[Observation3D]
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Gated optimal assignment of tracks to observations.

        Returns ``(matches, unmatched_track_idx, unmatched_obs_idx)`` where ``matches`` is
        a list of ``(track_index, obs_index)`` pairs whose predicted-to-measured distance
        is within ``gate_m``. Indices refer to ``self._tracks`` / ``observations``.
        """
        n_tracks = len(self._tracks)
        n_obs = len(observations)
        if n_tracks == 0 or n_obs == 0:
            return [], list(range(n_tracks)), list(range(n_obs))

        # Build the cost matrix of predicted-track to observed-position distances.
        # We compare against each track's last *estimated* position (a 1-step proxy for
        # the prediction); the gate keeps spurious cross-assignments out.
        track_pos = np.array([t.state.position for t in self._tracks], float)  # (T,3)
        obs_pos = np.array([o.position for o in observations], float)          # (O,3)
        # Pairwise Euclidean distances, shape (T, O).
        cost = np.linalg.norm(track_pos[:, None, :] - obs_pos[None, :, :], axis=2)

        # Solve the assignment over the raw cost, then drop any pair beyond the gate.
        row_idx, col_idx = linear_sum_assignment(cost)

        matches: list[tuple[int, int]] = []
        matched_tracks: set[int] = set()
        matched_obs: set[int] = set()
        for ti, oi in zip(row_idx, col_idx):
            if cost[ti, oi] <= self.gate_m:
                matches.append((int(ti), int(oi)))
                matched_tracks.add(int(ti))
                matched_obs.add(int(oi))

        unmatched_tracks = [i for i in range(n_tracks) if i not in matched_tracks]
        unmatched_obs = [i for i in range(n_obs) if i not in matched_obs]
        return matches, unmatched_tracks, unmatched_obs

    def _spawn(self, obs: Observation3D) -> None:
        """Create a new TENTATIVE track initialised at ``obs``."""
        kf = self._tracker_factory()
        state = kf.update(obs)
        track = Track(
            id=self._next_id,
            state=state,
            status=TrackStatus.TENTATIVE,
            hits=1,
            misses=0,
            age=1,
            last_update=obs.timestamp,
        )
        # A single hit may already confirm if confirm_hits <= 1.
        if track.hits >= self.confirm_hits:
            track.status = TrackStatus.CONFIRMED
        self._next_id += 1
        self._tracks.append(track)
        self._filters.append(kf)

    def _prune_lost(self) -> None:
        """Remove LOST tracks (and their filters) in lock-step."""
        keep_tracks: list[Track] = []
        keep_filters: list[TargetTracker] = []
        for track, kf in zip(self._tracks, self._filters):
            if track.is_alive:
                keep_tracks.append(track)
                keep_filters.append(kf)
        self._tracks = keep_tracks
        self._filters = keep_filters

    def _live_count(self) -> int:
        return sum(1 for t in self._tracks if t.is_alive)
