# Boomber

**Vision-guided robotic targeting.** An iPhone "Detector" tracks a flying ball in 3D,
the "brain" computes an intercept solution, and an [SO-101](https://github.com/TheRobotStudio/SO-ARM100)
follower arm — the "Tank" — turns to the bearing and flicks a foam ball toward where the
target *will be*. The throw itself can be a scripted keyframe motion or a custom policy
trained on [KiteML](https://kiteml.com).

```
iPhone (Detector)            laptop (the "brain")                    SO-101 (the "Tank")
   ┌─────────┐     frames    ┌──────────────────────────────┐  aim  ┌──────────────────┐
   │ camera  │ ───RTSP/USB──▶│ detect → depth → track →     │──────▶│ shoulder_pan yaw │
   │         │               │ predict → intercept solution │ throw │ scripted / policy│
   └─────────┘               └──────────────────────────────┘──────▶│ flick + release  │
                                                                     └──────────────────┘
```

The whole perception+targeting pipeline runs **with no hardware** against a synthetic
ballistic target and an on-screen simulated turret, so you can develop and test the math
on a laptop and only plug in the iPhone and arm when you're ready.

---

## Tiered scope

The project is built in tiers so each layer is useful on its own and the lower tiers run
without any hardware.

| Tier  | Goal                          | Needs                              | Status |
|-------|-------------------------------|------------------------------------|--------|
| **T0** | Perception/targeting "brain": detect → depth → track → predict → intercept, fully simulated (synthetic ball + `SimDriver`). Runs hardware-free and is covered by `pytest`. | numpy/scipy/filterpy only | done |
| **T1** | **Aim**: live iPhone + YOLO detection drive the real SO-101 base yaw (`shoulder_pan`) to track the target bearing. No throw. | iPhone, SO-101, `ultralytics`, `lerobot` | wired |
| **T2** | **Throw**: scripted keyframe flick + timed gripper release once a feasible intercept is found. | T1 + throw calibration | wired |
| **T3** | **KiteML policy**: replace the scripted throw with a learned policy (ACT / SmolVLA) trained on a LeRobot dataset in the KiteML cloud IDE, deployed back to the SO-101. | T2 + a trained checkpoint | scaffolded |
| **T\*** | **Mid-air intercept**: actually hit a moving ball in flight with a led throw. The intercept solver already computes lead/throw-time; this tier is the stretch goal of landing it physically. | everything + a lot of tuning | aspirational |

---

## Honest realism caveats

Read these before you expect Boomber to swat a ball out of the air.

- **The SO-101 cannot throw hard.** It is a small, geared hobby-class arm. A vigorous flick
  of a light foam / ping-pong ball is optimistic at roughly **~4 m/s** (`InterceptConfig.launch_speed_mps`,
  a guess until you run `calib/calibrate_throw.py`). That bounds the reachable intercept
  envelope to slow, close, lobbed targets — the synthetic demo scene is tuned to *have* a
  feasible window, not to be representative of a fastball. T\* (real mid-air intercept) is a
  stretch goal, not a guarantee.
- **KiteML deploy docs are not public.** KiteML's training flow (upload a LeRobot dataset,
  train ACT/SmolVLA/pi0 on cloud GPUs) is straightforward, but the CLI/MCP/deploy
  documentation returns 404 at the time of writing. The policy driver therefore treats
  "load a policy" as "load a LeRobot checkpoint directory / HF repo id" and the exact
  redeploy path (most likely `lerobot-rollout` with an exported checkpoint) is **inferred**.
  Those spots are marked with `TODO` in `boomber/arm/policy_driver.py` and fail with a clear
  message if the real API differs.
- **Defaults are placeholders.** The camera intrinsics, extrinsics, pan sign/offset, and
  throw keyframes shipped in `config/` are rough guesses. You must run the calibration
  scripts (see "Going live") before any physical result is meaningful.

---

## Quickstart (hardware-free)

No iPhone, no arm, no YOLO, no GPU. Only the core math dependencies.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install the core dependencies (numpy / scipy / filterpy / pyyaml / pytest)
pip install -r requirements.txt

# 3. Run the hardware-free demo: synthetic ballistic target + simulated turret
python -m boomber.main --driver sim --source synthetic

# 4. Run the test suite (exercises the whole brain deterministically)
pytest
```

The demo prints a run summary like:

```
=== Boomber run summary ===
frames processed  : 36
detections        : 14
feasible solutions: 6
throws executed   : 1
last bearing turn_to = -14.7 deg (feasible=False, reason='no valid target prediction')
last target speed = 2.61 m/s
```

`--driver sim` renders an on-screen turret if matplotlib is available; add `--no-viz` for a
pure-headless run. `--no-throw` aims only, `--max-steps N` caps the loop, and
`--predict-mode {gravity,measured,constant_velocity}` selects the motion model.

You can also launch via the demo wrapper: `python scripts/demo.py --sim`.

---

## Architecture

The pipeline is one linear chain of small, independently testable stages. Every stage
communicates only through the dataclasses in `boomber/types.py`, so any source / detector /
arm driver can be swapped in without touching the rest.

```
 ┌────────────┐   (timestamp, frame)    ┌────────────┐   Detection (u,v,w,h)   ┌────────────┐
 │ FrameSource│ ───────────────────────▶│  Detector  │ ───────────────────────▶│   Depth    │
 │  capture / │                         │  YOLO /    │                         │ known-size │
 │  synthetic │                         │ synthetic  │                         │ pinhole    │
 └────────────┘                         └────────────┘                         └─────┬──────┘
                                                                       Observation3D │ (arm frame)
                                                                                     ▼
 ┌────────────┐  InterceptSolution  ┌────────────┐   Trajectory   ┌────────────┐  TrackState
 │ ArmDriver  │◀────────────────────│  intercept │◀───────────────│  predict   │◀────┤  (pos,vel,
 │ sim/so101/ │  aim(turn_to_deg)   │  lead +    │  future path   │  ballistic │     │  accel)
 │  policy    │  throw(solution)    │  ballistics│                │  rollout   │     │
 └────────────┘                     └────────────┘                └────────────┘  ┌──┴───────┐
                                                                                  │  track   │
                                                                                  │  Kalman  │
                                                                                  └──────────┘
```

Stage by stage (each is a module under `boomber/`):

1. **capture** (`FrameSource`) — grabs timestamped frames from the iPhone (RTSP / USB index)
   on a background thread that keeps only the latest frame, so detection never blocks.
   The synthetic source runs on a deterministic virtual clock and returns `None` frames.
2. **detect** (`Detector`) — Ultralytics YOLO (`model.track(..., persist=True)`), filtered
   to `target_classes` above `min_confidence`, emits at most one `Detection` (bbox center +
   size). The synthetic detector projects ground truth through the same camera model.
3. **depth** — turns a `Detection` into an arm-frame `Observation3D` using the known ball
   diameter and the pinhole/extrinsic math in `geometry.py`.
4. **track** — a constant-acceleration Kalman filter (filterpy) smooths observations into a
   `TrackState` with position, velocity, and acceleration.
5. **predict** — rolls the state forward (`gravity`, `measured`, or `constant_velocity`) into
   a sampled `Trajectory`.
6. **intercept** — searches the trajectory for a throw the arm can make: computes
   `turn_to_deg`, elevation, intercept point/time, throw time (with the arm's release
   latency), required launch speed, and feasibility.
7. **arm** (`ArmDriver`) — `aim(turn_to_deg)` every cycle (T1) and `throw(solution)` once a
   feasible intercept appears (T2/T3). One of `SimDriver`, `SO101Driver`, `PolicyDriver`.

`boomber/pipeline.py` wires these into `TargetingPipeline.step()` / `.run()` and emits one
`PipelineResult` per frame to an optional `on_update` hook (used by the visualizer).

### Coordinate frames

- **Image** — pixels, origin top-left, `u` right, `v` down.
- **Camera** — metres, optical convention: `x` right, `y` down, `z` forward.
- **Arm** — metres, origin at the SO-101 base axis: `x` forward, `y` left, `z` up.
  `turn_to_deg = degrees(atan2(y, x))`; `0` = facing forward, positive = turning left (CCW
  seen from above).

---

## Repo layout

```
boomber/                 the package (the "brain")
  types.py               shared dataclasses — the ONLY interface between stages
  interfaces.py          FrameSource / Detector protocols (no heavy deps)
  config.py              typed config + load_config() over config/*.yaml
  geometry.py            camera/arm transforms + pinhole projection
  capture.py             live iPhone FrameSource (cv2, lazy import)
  detect.py              YOLODetector (ultralytics, lazy import)
  depth.py               Detection -> arm-frame Observation3D (known-size)
  track.py               constant-acceleration Kalman tracker (filterpy)
  predict.py             trajectory rollout (gravity / measured / const-vel)
  intercept.py           lead + ballistics -> InterceptSolution
  pipeline.py            TargetingPipeline: the per-frame loop + PipelineResult
  synthetic.py           synthetic ballistic target + camera (hardware-free testing)
  visualize.py           optional on-screen overlay (matplotlib, lazy)
  main.py                CLI entrypoint: `python -m boomber.main ...`
  arm/
    driver.py            ArmDriver ABC (the targeting<->hardware seam)
    sim_driver.py        on-screen simulated turret (no hardware)
    so101_driver.py      real SO-101 via LeRobot (lazy import)
    policy_driver.py     LeRobot/KiteML-trained policy throw executor (lazy import)
config/                  camera.yaml / arm.yaml / intercept.yaml (calibrate these!)
calib/                   calibrate_camera.py / calibrate_extrinsics.py / calibrate_throw.py
scripts/                 demo.py, test_arm.py, test_capture.py (bring-up helpers)
tests/                   pytest suite (geometry, depth, track, intercept, pipeline)
policy/                  drop trained policy checkpoints here
requirements.txt         core deps; vision/robot deps are commented and optional
pyproject.toml           package metadata + extras: [vision], [robot], [dev]
```

**Import safety:** heavy/optional deps (`ultralytics`, `lerobot`, `torch`, and `cv2`) are
imported **lazily** inside the methods that need them, so `import boomber.<module>` always
succeeds — and the T0 demo / tests run — even when those packages aren't installed.

---

## Going live (T1 / T2 / T3)

The core install does **not** pull in OpenCV, YOLO, or LeRobot. Add them when you wire up
real hardware:

```bash
pip install ultralytics          # YOLO detection (+ opencv-python, torch)
pip install lerobot              # SO-101 control (large dependency tree)
# or, via extras:
pip install -e ".[vision,robot]"
```

**1. Calibrate the camera (intrinsics).** Print a chessboard and run:

```bash
python calib/calibrate_camera.py --source rtsp://192.168.1.50:554/live --rows 6 --cols 9 --square-size 0.025
```

This writes `fx, fy, cx, cy` into `config/camera.yaml`.

**2. Calibrate the extrinsics (camera pose in the arm frame).** Either solve PnP from known
arm-frame points, or tape-measure the camera position + look-at target:

```bash
python calib/calibrate_extrinsics.py --measure   # write cam_translation_m / cam_euler_deg
```

**3. Check arm wiring and base direction.** Find the port with `lerobot-find-port`, set it in
`config/arm.yaml`, then:

```bash
python scripts/test_arm.py            # homes, sweeps the base; flip pan_sign if it turns the wrong way
python scripts/test_capture.py --source rtsp://192.168.1.50:554/live   # confirm the iPhone feed
```

**4. Calibrate the throw (measure real launch speed).** The intercept solver trusts
`InterceptConfig.launch_speed_mps`; measure it instead of guessing:

```bash
python calib/calibrate_throw.py       # perturbs swing keyframes, watches the ball, fits launch speed
```

**5. Run live.** Aim + scripted throw against the real arm and iPhone:

```bash
python -m boomber.main --driver so101 --source "rtsp://192.168.1.50:554/live"
```

Use `--no-throw` for an aim-only safety run first, and **clear the workspace** before
enabling the throw.

### T3 — KiteML policy

KiteML is a web IDE that trains ACT / SmolVLA / pi0 on LeRobot datasets with cloud GPUs.
SmolVLA is the fastest to train.

1. Record demonstrations with `lerobot-record` against the SO-101.
2. Upload the dataset to KiteML and train (`lerobot-train --policy.type=smolvla ...` or the
   KiteML IDE). Hackathon offer: **1 free month of Pro, code `ANTLER-PHYSICAL-AI1`**
   (support 740-462-2212).
3. Export the trained checkpoint into `policy/` and run the learned throw:

```bash
python -m boomber.main --driver policy --policy-path policy/<checkpoint>
```

> **Caveat (repeated on purpose):** the exact KiteML redeploy path is not publicly
> documented and is treated as "load a LeRobot checkpoint dir / HF repo id" — most likely
> `lerobot-rollout` under the hood. See the `TODO`s in `boomber/arm/policy_driver.py`.

---

## CLI reference

```
python -m boomber.main [options]

  --config DIR              config directory (default: ./config)
  --driver {sim,so101,policy}   arm backend (default: sim)
  --source SRC              'synthetic', an RTSP URL, or a camera index; overrides camera.yaml
  --duration SECONDS        synthetic clip length (default: 1.2)
  --predict-mode {gravity,measured,constant_velocity}
  --policy-path PATH        checkpoint for --driver policy
  --no-throw                aim only, never throw
  --no-viz                  disable on-screen rendering
  --max-steps N             stop after N frames
```

---

## References

- **The plan / tier breakdown** is reflected throughout this README and the module
  docstrings; `config/*.yaml` carry the tunable knobs per stage.
- **KiteML hackathon:** 1 free month Pro, code `ANTLER-PHYSICAL-AI1`, support 740-462-2212.
- **LeRobot:** https://github.com/huggingface/lerobot — SO-101 follower, datasets, policies.
- **Ultralytics YOLO:** https://docs.ultralytics.com — detection + tracking.
