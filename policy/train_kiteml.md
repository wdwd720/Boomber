# Training the Boomber throw policy on KiteML

End-to-end runbook for training a LeRobot throw policy (SmolVLA, with an ACT baseline) on
[KiteML](https://kiteml.com) cloud GPUs and deploying it back to the SO-101. The trained
checkpoint is consumed by [`boomber/arm/policy_driver.py`](../boomber/arm/policy_driver.py)
(`PolicyDriver`), which runs it as the closed-loop throw controller.

> **Legend**
> - ✅ **Verified** — confirmed against the LeRobot CLI / SO-101 docs or the Boomber code.
> - ⚠️ **INFERRED** — KiteML's CLI / MCP / deploy docs are **not public** (`/docs/cli` and
>   `/docs/mcp` 404 as of this writing). Steps marked INFERRED are best-effort and may differ
>   in the live web IDE; treat the LeRobot **local fallback** (bottom) as the source of truth.
> - 📞 **Founder support:** **740-462-2212** — call/text when an INFERRED step doesn't match
>   the IDE, or to confirm the export/deploy flow.

---

## 0. What we are training

The perception "brain" (capture → detect → depth → track → predict → intercept) already runs
and decides **when** and **where** to throw, emitting an `InterceptSolution` and aiming the
base yaw (`shoulder_pan`). The **policy only owns the launch motion**: given the SO-101
observation it outputs target joint angles each control step. `PolicyDriver.throw()` runs a
short closed-loop rollout — `get_observation()` → `policy.select_action(obs)` →
`send_action(action)` — paced at `arm.throw_command_hz`, then returns home.

So the dataset we collect/train on is teleoperated **throw demonstrations**: the same
6 motors as the scripted throw (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`,
`wrist_roll`, `gripper`; action/observation keys are `<motor>.pos`, `gripper.pos` is 0..100),
optionally with a wrist/overhead camera stream.

---

## 1. Sign up + apply the hackathon code ✅/⚠️

1. Create a KiteML account at https://kiteml.com (sign in with the address you used for the
   hackathon, e.g. `nathanyan2008p@gmail.com`).
2. ⚠️ **INFERRED:** In **Billing / Plan** (or the upgrade prompt on first project), apply
   promo code **`ANTLER-PHYSICAL-AI1`** for **1 free month of Pro** (cloud GPU access).
3. Confirm Pro/GPU quota is active before training — SmolVLA/ACT need a GPU. If the code box
   isn't where expected, 📞 **740-462-2212**.

---

## 2. Create a project ⚠️ INFERRED

1. New Project → name it e.g. `boomber-throw`.
2. Pick the **robot type SO-101 / `so101_follower`** if the template asks (LeRobot's
   `so101_follower`). ✅ The robot identifier matches what we deploy with below.

---

## 3. Upload the SO-101 URDF ⚠️ INFERRED

KiteML uses the robot URDF for its simulator and visualization.

1. Get the SO-ARM100/101 description from **TheRobotStudio/SO-ARM100**:
   ```bash
   git clone https://github.com/TheRobotStudio/SO-ARM100.git
   # URDF + meshes live under the repo (e.g. so101 / SO101 description folder).
   ```
2. Upload the `.urdf` **plus its mesh files** (the `meshes/` referenced by the URDF) into the
   project's robot/asset upload. ⚠️ The exact upload widget is undocumented; if meshes don't
   resolve, zip the URDF + meshes together and upload the archive, or 📞 support.

---

## 4. Import the LeRobot dataset ✅ (format) / ⚠️ (upload UI)

Record throw demonstrations as a standard **LeRobot dataset** (the format KiteML/ACT/SmolVLA
train on). Record locally with the SO-101 + leader arm or keyboard teleop:

```bash
# ✅ Standard LeRobot recording CLI (run on the laptop wired to the SO-101).
lerobot-record \
  --robot.type=so101_follower \
  --robot.port=$SO101_PORT \
  --robot.id=boomber_arm \
  --dataset.repo_id=<hf-user>/boomber_throw \
  --dataset.num_episodes=50 \
  --dataset.single_task="throw the ball at the target"
# find the serial port with: lerobot-find-port
```

Tips for a good throw dataset:
- 30–50+ episodes; vary the ball start pose and the target bearing so the policy generalizes
  across the `shoulder_pan` aim that perception will set.
- Keep episodes short (windup → swing → gripper release → recover), mirroring the scripted
  `arm.throw_keyframes` so the learned motion lands in the same regime.

Then import into KiteML:
1. ⚠️ **INFERRED:** Import by **HF Hub `repo_id`** (`<hf-user>/boomber_throw`) if the IDE has a
   "Import from Hugging Face" field, **or** upload the local
   `~/.cache/huggingface/lerobot/<repo_id>` dataset folder.
2. Verify episode count and that the camera/state/action keys are detected.

---

## 5. Augment the dataset ⚠️ INFERRED

In the IDE's dataset/augmentation panel, enable **lighting** and **background** augmentation
(and mild color jitter) so the visuomotor policy is robust to the hackathon room's lighting
and clutter. Keep augmentation realistic — don't distort joint/state channels, only the
image observations. This matters most for SmolVLA (vision-language-action); a state-only ACT
run benefits less.

---

## 6. Train SmolVLA (fastest) — ACT as baseline ✅ (policy types) / ⚠️ (IDE buttons)

**SmolVLA is the fastest of the three to train** and is the recommended first run. Train an
**ACT** model as a baseline to compare.

⚠️ **INFERRED (IDE):** Select the dataset → **Train** → policy **SmolVLA** → pick the GPU →
Start. Defaults from the template are usually fine to start.

✅ **Equivalent LeRobot CLI** (what KiteML runs under the hood; also the local fallback):
```bash
# SmolVLA (recommended first)
lerobot-train \
  --policy.type=smolvla \
  --dataset.repo_id=<hf-user>/boomber_throw \
  --output_dir=outputs/train/boomber_smolvla \
  --job_name=boomber_smolvla \
  --policy.device=cuda \
  --wandb.enable=true

# ACT baseline (for comparison)
lerobot-train \
  --policy.type=act \
  --dataset.repo_id=<hf-user>/boomber_throw \
  --output_dir=outputs/train/boomber_act \
  --job_name=boomber_act \
  --policy.device=cuda
```

---

## 7. Watch the loss ✅/⚠️

- Watch the training **loss curve** in the IDE (⚠️ INFERRED panel) or in **Weights & Biases**
  (✅ `--wandb.enable=true`). It should descend smoothly and plateau.
- Red flags: loss not decreasing (LR/data issue), or train loss ≪ eval loss (overfitting —
  collect more / stronger augmentation).
- Save/note the **checkpoint** at the best step; you'll export it next.

---

## 8. Sim / fleet eval ⚠️ INFERRED

Before touching hardware, run KiteML's **simulation / fleet evaluation** on the uploaded
URDF: roll the policy out in sim and check that the launch motion looks like a throw and the
gripper releases. ⚠️ The eval entry point is undocumented in the IDE; the closest documented
LeRobot equivalent is a rollout (Step 9). If sim eval is unavailable, skip to a careful
hardware dry-run with the ball removed.

---

## 9. Deploy back to the SO-101 ⚠️ INFERRED (deploy path)

> **The KiteML deploy path is NOT publicly documented** (`/docs/cli`, `/docs/mcp` → 404).
> The steps below are the **most likely** path; confirm with 📞 **740-462-2212**.

**Most-likely path:** **export the trained checkpoint** from KiteML (download the checkpoint
directory, or push it to a Hugging Face repo id), then run it on the SO-101 with LeRobot:

```bash
# ✅ Documented LeRobot deploy/rollout form (this is the reference target).
lerobot-rollout \
  --policy.path=<ckpt-dir-or-hf-repo-id> \
  --robot.type=so101_follower \
  --robot.port=$SO101_PORT
```

**Then run it inside Boomber** — this is the whole point of the export. The exported
checkpoint path is what `PolicyDriver` loads:

```bash
# Live: perception decides when/where to throw; the policy executes the launch.
python -m boomber.main --driver policy --policy-path <ckpt-dir-or-hf-repo-id> \
  --source "rtsp://<iphone-ip>:554/live"

# Or the standalone arm test harness:
python scripts/demo.py --driver policy --policy-path <ckpt-dir-or-hf-repo-id>
```

How `PolicyDriver` consumes the checkpoint (see
[`boomber/arm/policy_driver.py`](../boomber/arm/policy_driver.py)):
- `connect()` opens the SO-101 (`SO101Follower(...).connect(calibrate=True)`) and calls
  `_load_policy(policy_path)`.
- ⚠️ `_load_policy` tries the LeRobot **`from_pretrained`** loaders in order —
  `SmolVLAPolicy`, then `ACTPolicy`, then `PI0Policy` — because the **exact KiteML export +
  LeRobot policy-load Python API is not publicly documented**. If your checkpoint's policy
  class/loader differs, the driver raises a clear `NotImplementedError` pointing back at the
  `lerobot-rollout` reference above; adjust `_load_policy` to match the available API.
- The loaded policy **must expose `select_action(observation) -> {'<motor>.pos': deg}`** —
  this is the contract `PolicyDriver.throw()` depends on. If KiteML exports a non-LeRobot
  artifact, wrap it in a thin object that satisfies this signature.

**`policy_path` accepts** a local checkpoint directory **or** a Hugging Face repo id (matching
`SmolVLAPolicy.from_pretrained` semantics).

> 🚦 **Hardware safety:** first deploy with **no ball loaded** and a clear arc; the throw is a
> fast flick. `PolicyDriver` caps each rollout by both a step budget and
> `max_throw_duration_s` (3.0 s) wall-clock, then returns home — but keep clear and keep the
> e-stop / power switch in reach.

---

## 10. Local fallback (no KiteML) ✅

If KiteML is down, the code box fails, or the deploy flow doesn't match, the whole loop runs
**purely on LeRobot**, no cloud:

```bash
# 1) record (Step 4)        lerobot-record  ... --dataset.repo_id=<hf-user>/boomber_throw
# 2) train locally on a GPU:
lerobot-train --policy.type=smolvla \
  --dataset.repo_id=<hf-user>/boomber_throw \
  --output_dir=outputs/train/boomber_smolvla --policy.device=cuda
# 3) deploy/run on the SO-101:
lerobot-rollout --policy.path=outputs/train/boomber_smolvla/checkpoints/last \
  --robot.type=so101_follower --robot.port=$SO101_PORT
# 4) run inside Boomber:
python -m boomber.main --driver policy \
  --policy-path outputs/train/boomber_smolvla/checkpoints/last --source synthetic
```

This fallback uses only the ✅ verified LeRobot CLI surface, so it works regardless of KiteML.

---

## Quick reference

| Thing | Value |
| --- | --- |
| Hackathon promo | `ANTLER-PHYSICAL-AI1` (1 month Pro) ⚠️ |
| Founder support | 📞 **740-462-2212** |
| URDF source | `github.com/TheRobotStudio/SO-ARM100` |
| Robot type (LeRobot) | `so101_follower` ✅ |
| Fastest policy | **SmolVLA** ✅ |
| Baseline policy | ACT ✅ |
| Deploy (documented) | `lerobot-rollout --policy.path=<ckpt> --robot.type=so101_follower` ✅ |
| Run in Boomber | `python -m boomber.main --driver policy --policy-path <ckpt>` ✅ |
| Consumer code | `boomber/arm/policy_driver.py` → `PolicyDriver._load_policy` ✅ |
| Action contract | `select_action(obs) -> {'<motor>.pos': deg}` ✅ |
| Undocumented (404) | KiteML `/docs/cli`, `/docs/mcp`, export/deploy ⚠️ |
