# Recording SO-101 Throw Demonstrations (LeRobot dataset for KiteML)

A runbook to teleoperate the SO-101 with a **leader** arm and record **follower** throw
demonstrations as a LeRobot dataset, then push it to the Hugging Face Hub so KiteML can train
an ACT / SmolVLA / pi0 policy on it. The trained checkpoint is deployed back onto the arm
(see `boomber/arm/policy_driver.py` and the `lerobot-rollout` reference below).

> Conventions used throughout: `PORT_FOLLOWER` / `PORT_LEADER` are the serial ports from
> `lerobot-find-port`; `HF_USER` is your Hugging Face username; `<arm-id>` matches the arm
> `id` in `config/arm.yaml` (default `boomber_arm`). Motors are `shoulder_pan`,
> `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper` (the follower's
> `<motor>.pos` actions/observations are what gets recorded).

---

## 0. Prerequisites

- LeRobot installed in this repo's venv: `pip install -e ".[feetech]"` (or `pip install lerobot`).
  These steps assume the `lerobot-*` CLIs are on your PATH; `torch` comes in as a dependency.
- Two SO-101 arms: one **leader** (you move it by hand) and one **follower** (it mirrors the
  leader and is the arm whose motion is recorded). Both powered and connected over USB.
- A camera for the dataset (the iPhone "Detector" or a USB/OpenCV cam). KiteML / VLA policies
  use the camera frames as observations, so record with the **same camera placement** you will
  use at deploy time.
- Logged in to the Hub for `push_to_hub`:
  ```bash
  huggingface-cli login        # paste a token with write access
  ```
- (KiteML) 1 free month Pro with code `ANTLER-PHYSICAL-AI1`; support 740-462-2212.

---

## 1. Find the serial ports

Run once per arm. Unplug the arm when prompted so the tool can identify which port disappears.

```bash
lerobot-find-port
```

Do it twice — once for the **follower**, once for the **leader** — and record both ports,
e.g. `/dev/tty.usbmodem58FA0830621` (follower) and `/dev/tty.usbmodem575E0031751` (leader).
On macOS they look like `/dev/tty.usbmodem*`; on Linux like `/dev/ttyACM*`.

Put the follower port into `config/arm.yaml` (`port:`) so the rest of Boomber
(`SO101Driver`, `PolicyDriver`) uses the same one.

```bash
export PORT_FOLLOWER=/dev/tty.usbmodemXXXX
export PORT_LEADER=/dev/tty.usbmodemYYYY
export HF_USER=$(huggingface-cli whoami | head -n1)
```

---

## 2. Calibrate both arms

Each physical arm needs a one-time calibration (homing + per-joint range capture). Give each a
distinct `id` so calibrations are cached separately and reused on later runs.

```bash
# Follower (the arm that throws and gets recorded)
lerobot-calibrate \
  --robot.type=so101_follower \
  --robot.port=$PORT_FOLLOWER \
  --robot.id=boomber_arm

# Leader (the arm you hold and move)
lerobot-calibrate \
  --teleop.type=so101_leader \
  --teleop.port=$PORT_LEADER \
  --teleop.id=boomber_leader
```

Follow the on-screen prompts: move to the home/middle pose, then sweep every joint through its
full range. Calibration is saved under the LeRobot cache and reloaded automatically afterward,
so you only do this when the cache is missing or the mechanics change.

> This mirrors how the code connects: `SO101Driver.connect()` / `PolicyDriver.connect()` call
> `robot.connect(calibrate=True)`, which triggers the same homing/range flow on first run.

---

## 3. Sanity-check teleoperation (no recording)

Confirm the follower tracks the leader before you start recording. Add `--display_data=true`
to open camera/teleop visualization.

```bash
lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port=$PORT_FOLLOWER \
  --robot.id=boomber_arm \
  --teleop.type=so101_leader \
  --teleop.port=$PORT_LEADER \
  --teleop.id=boomber_leader \
  --display_data=true
```

Move the leader; the follower should mirror it smoothly. Practice the **throw motion** a few
times (windup -> swing -> open gripper to release -> recover) so your demonstrations are
consistent. Note where the gripper naturally opens — that release timing is what the policy
learns. Stop with `Ctrl-C`.

---

## 4. Record the dataset

`lerobot-record` runs the same teleop loop but logs follower observations (joint `.pos` +
camera frames) and your leader-driven actions into a LeRobot dataset, episode by episode.

Add the camera under `--robot.cameras` so frames are captured. Use the OpenCV camera config
(set `index_or_path` to your device index, or the RTSP/Continuity-Camera source you use in
`config/camera.yaml`), matching the resolution/fps there (`1280x720 @ 30`).

```bash
lerobot-record \
  --robot.type=so101_follower \
  --robot.port=$PORT_FOLLOWER \
  --robot.id=boomber_arm \
  --robot.cameras='{ front: {type: opencv, index_or_path: 0, width: 1280, height: 720, fps: 30} }' \
  --teleop.type=so101_leader \
  --teleop.port=$PORT_LEADER \
  --teleop.id=boomber_leader \
  --dataset.repo_id=$HF_USER/boomber_throw \
  --dataset.single_task="Throw the ball at the target" \
  --dataset.num_episodes=50 \
  --dataset.fps=30 \
  --dataset.episode_time_s=10 \
  --dataset.reset_time_s=8 \
  --display_data=true
```

Key flags:

| Flag | Meaning |
| --- | --- |
| `--robot.type=so101_follower` | the recorded arm (joint `.pos` actions/obs, gripper 0..100) |
| `--robot.cameras='{ front: {...} }'` | camera(s) added to each observation; name (`front`) is your choice |
| `--teleop.type=so101_leader` | the hand-held arm that generates the action stream |
| `--dataset.repo_id=$HF_USER/boomber_throw` | dataset id on the Hub (and local cache path) |
| `--dataset.single_task="Throw the ball at the target"` | the natural-language task label every episode shares (used by SmolVLA/pi0) |
| `--dataset.num_episodes=50` | how many demonstrations to collect this run |
| `--dataset.fps=30` | dataset frame rate; keep equal to the camera fps |
| `--dataset.episode_time_s` / `--dataset.reset_time_s` | seconds to record per episode / to reset the scene between episodes |

> For two cameras (e.g. iPhone front + a wrist cam), extend the dict:
> `'{ front: {...}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30} }'`.
> Whatever cameras you record with, the deployed policy expects the **same camera names and
> shapes** at rollout time.

### Keyboard controls during recording

The record loop is keyboard-driven (the window must have focus; `--display_data=true` helps):

- **Right arrow (`→`)** — end the current episode early and start the next one (use when the
  throw is done / a good take is in the bag).
- **Left arrow (`←`)** — re-record: discard the current episode and redo it (use after a
  fumble, a drop, or a bad release).
- **Escape (`Esc`)** — stop recording entirely, finalize, and (if configured) encode + push.
- `Ctrl-C` — hard stop.

Between episodes, during the `reset_time_s` window, reset the scene: reload the ball into the
gripper, and **move the target to a new position**.

---

## 5. Recording tips for a good throw dataset

- **Volume:** collect **50+ episodes** (the command above does 50 in one run; rerun to append
  more to the same `repo_id` until you have ~50-100 solid takes). More, cleaner demos beats
  fewer messy ones.
- **Vary the target position:** move the target around the reachable arc every episode — left,
  center, right, near, far — so the policy learns to aim, not to replay one fixed throw. Span
  roughly the arm's pan range (`pan_min_deg..pan_max_deg`, default ±100°) and reach
  (`arm_min_reach_m..arm_reach_m`, ~0.10–0.45 m) from `config/`.
- **Consistent motion shape:** keep the windup -> swing -> release -> recover structure the
  same; only the aim/target changes. Consistency makes the release timing learnable.
- **Clean release:** open the gripper crisply at the same point in the swing each time; the
  gripper `.pos` trajectory teaches the launch.
- **Camera fixed:** do not move or re-aim the camera mid-dataset — its placement must match the
  deploy setup. Vary the *target* and *ball*, not the camera.
- **Re-record bad takes** with `←` instead of keeping them; drops, no-throws, and occlusions
  add noise.
- **Lighting/background:** keep them roughly like deploy conditions; vary them only mildly for
  robustness.
- **Label:** keep `--dataset.single_task` identical across runs that share a `repo_id` so the
  task instruction is consistent.

---

## 6. Push to the Hub

If you ran with the default behavior, the dataset is pushed on a clean finish. To push
explicitly (or to re-push after appending episodes), add `--dataset.push_to_hub=true`:

```bash
lerobot-record \
  ... (same flags as section 4) ... \
  --dataset.push_to_hub=true
```

You can also push a local dataset after the fact with the LeRobot Python API:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ds = LeRobotDataset(f"{HF_USER}/boomber_throw")   # loads the local cache
ds.push_to_hub()                                   # uploads to huggingface.co/datasets/<repo_id>
```

Verify it landed at `https://huggingface.co/datasets/$HF_USER/boomber_throw`. By default Hub
datasets are public; pass `--dataset.private=true` (or `push_to_hub(private=True)`) to keep it
private (then ensure KiteML has access).

---

## 7. Hand off to KiteML / train

Point KiteML (or `lerobot-train`) at the dataset `repo_id`. **SmolVLA is the fastest to train**
for a hackathon; ACT is a solid alternative.

```bash
# Local reference (KiteML runs the equivalent on cloud GPU):
lerobot-train \
  --policy.type=smolvla \
  --dataset.repo_id=$HF_USER/boomber_throw \
  --batch_size=64 \
  --steps=20000 \
  --output_dir=outputs/train/boomber_throw_smolvla
```

> TODO(kiteml): the KiteML web-IDE upload / training UI and its CLI/MCP are **not publicly
> documented** (docs 404). The inferred flow is: connect your Hub account in KiteML, select the
> `boomber_throw` dataset, pick SmolVLA (or ACT), train on cloud GPU, then export the resulting
> LeRobot checkpoint (a checkpoint dir or an HF repo id). Treat these UI steps as best-guess and
> verify in the KiteML IDE; support: 740-462-2212.

---

## 8. Deploy the trained policy back to the SO-101

The documented LeRobot deploy path (also referenced in `boomber/arm/policy_driver.py`):

```bash
lerobot-rollout \
  --policy.path=<checkpoint_dir_or_hf_repo_id> \
  --robot.type=so101_follower \
  --robot.port=$PORT_FOLLOWER \
  --robot.id=boomber_arm
```

To run it inside Boomber instead, hand the same checkpoint path to `PolicyDriver`
(`boomber/arm/policy_driver.py`) as `policy_path`; it loads the checkpoint and runs a short
closed-loop `observe -> select_action -> send_action` rollout as the throw.

> The exact KiteML-export + LeRobot policy-load Python API is not publicly documented, so treat
> the loading step as "load a LeRobot checkpoint dir / HF repo id" and confirm against your
> installed `lerobot` version. The loaded policy must expose
> `select_action(observation) -> {'<motor>.pos': deg}`.

---

## Quick checklist

- [ ] `lerobot-find-port` for follower **and** leader; follower port written to `config/arm.yaml`.
- [ ] `lerobot-calibrate` done for both (`so101_follower`/`so101_leader`) with distinct ids.
- [ ] Teleop sanity-checked; throw motion rehearsed and consistent.
- [ ] `lerobot-record` with the camera, `--dataset.single_task="Throw the ball at the target"`,
      `--dataset.num_episodes=50`.
- [ ] 50+ episodes recorded; target position varied each episode; bad takes re-recorded (`←`).
- [ ] Dataset pushed to `$HF_USER/boomber_throw` and visible on the Hub.
- [ ] Trained in KiteML (SmolVLA), checkpoint exported, deployed via `lerobot-rollout` /
      `PolicyDriver`.
