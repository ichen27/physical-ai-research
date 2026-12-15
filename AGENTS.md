# Understudy: instructions for agents

Repository: https://github.com/ichen27/physical-ai-research (public, MIT), named `understudy` on GitHub until 2026-11-27. Canonical checkout: Mac mini SSD, `code/understudy` (the local folder and the Python package keep the name).

## What this is

Sim-to-real reinforcement learning for the ROBOTIS OMX follower arm. Stage 1 is reaching a target point. Stage 2 is picking up a foam golf ball. The pickup holds the ball in both the training simulator and the MuJoCo cross-check. Nothing has run on the real arm.

## Architecture

- `understudy/` is pure Python with no third-party imports. It is the single source of truth for joint order, limits, servo assumptions, unit conversions and kinematics. Both the simulator task and the real-arm runner import it. Do not duplicate these values elsewhere.
- Only the manual wrist simulator and its draft editor use `OMX_F_RADIANS` for full nominal travel. Preserve the separate policy, lab and hardware limits. Do not pass multi-turn manual targets to a physical servo driver.
- `understudy_isaac/` holds everything that imports Isaac Lab. Its `__init__.py` must not import Isaac Lab, because task registration happens before the simulator starts.
- Task configuration files (`*_env_cfg.py`, `*_cfg.py`) are also loaded before the simulator starts. They may import Isaac Lab configuration classes but not modules that pull in the simulator, such as action or asset implementations. Name an implementation class by string in its configuration, as `servo_action_cfg.py` does. Getting this wrong crashes the simulator at startup with `free(): invalid pointer`.
- `assets/open_manipulator_description/` is vendored from ROBOTIS under Apache-2.0. Do not edit those files. Record the upstream commit in `THIRD_PARTY_NOTICES.md` when updating them.
- Collision shapes must have the real part's shape where it touches things. Physics engines collide with a mesh's convex hull; for the claw-shaped fingers that filled the hollow they grip with, and no amount of training fixed the resulting grip. `scripts/build_finger_collision.py` builds the fingers from convex pieces, used by both the Isaac Lab arm and the MuJoCo arm. Check any new gripper or object the same way before training on it.
- Observations the policy receives in simulation must be obtainable on the real arm. Do not add simulator-only state to the policy observation.
- The student (`understudy/student.py`) is never given the ball's position. It reaches `run_pickup` through `understudy.dagger.PictureDriver`, which stands in for both the ball source and the policy and reports the ball as zeros when no teacher is present. Keep it that way: `tests/test_student.py` checks it. What the student learns is the teacher's move *under the real arm's speed limits* (`SPEED_LIMIT_RAD_S`, `LEAD_LIMIT_RAD` in `understudy/student.py`); change those limits and the student must be retrained.
- Anything added to the simulated scene only to be looked at (`understudy/sim_look.py`) must stay close to the arm. MuJoCo will not draw what is nearer the camera than a fraction of the whole scene's size, and things parked metres away once made the desk vanish from the wrist camera whenever the gripper came down. A test holds that distance under 3 cm.

## Where things run

- Library and tests: anywhere with Python 3.11+.
- Training: a Linux NVIDIA GPU host with Isaac Lab. The author uses a rented Brev instance. It bills by the hour, so stop it when a session ends and say so in the handoff. Agree a time budget with the author before starting it.
- Copy checkpoints off the rented machine as training goes, not only at the end. On 2026-11-24 the account's credit ran out three minutes before a 100-minute run finished, the machine was stopped, and the final checkpoint was left on its disk.
- Before training a contact task, run its `scripts/check_*_scene.py` script. A scripted grasp that fails means the scene is wrong, and training would be wasted.
- After training a pickup policy, run it in MuJoCo with `scripts/mujoco_pickup.py` (no GPU). A result in the training simulator alone is not evidence that a policy will transfer; three separate problems were found only this way.
- `understudy/runtime.py` and `understudy/runner.py` are the single path from sensor readings to servo commands, used by the MuJoCo cross-check and the real arm alike. Change the policy's inputs or outputs there and in the Isaac Lab task together, re-record `tests/fixtures/pickup_rollout.json` with `scripts/record_rollout.py`, and keep `interface.json` beside every exported policy.
- Measure every trained policy with the `scripts/evaluate*.py` scripts, including the servo-stiffness stress tests, and record the numbers under `results/`. The training log's own success rate is more lenient and is not the reported figure.
- Training the picture-driven student (`scripts/train_student.py`) needs no rented GPU: it runs on the development Mac in about an hour. That machine has 16 GB shared with much else. Run one such job at a time, keep the worker count and batch shape as they are unless you have measured the memory, keep the gathered pictures on the external disk (`--data`, about 9 GB), and leave the script's own free-memory stop in place. `requirements-train.txt` holds what it needs beyond `requirements-dev.txt`.
- Real arm: the arm's USB controller is attached to the author's laptop, not the development machine.
- Wrist camera: pictures come only through `understudy/camera_feed.py`, which opens the arm's camera by name. Never add a fallback to another camera; a laptop has its own and may see a phone's. macOS refuses the camera to programs started over a remote login, so one-at-a-time pictures go through `scripts/camera_watch.sh`, which the author starts in Terminal.
- What happens after the pickup (`understudy/carry.py`: carry the ball to a bowl and drop it in) is a fixed move, not a learnt one, and is the same whoever picked the ball up. Its places are in the arm's own frame, never a turned one.
- Before putting anything else on the desk near the arm, measure what the pickup sweeps; do not reason from where the gripper comes down. Lifting, the trained policy swings the arm up to 42 degrees to the right of where it faces with the gripper still low. That was found only when a simulated bowl was stood there and struck. `understudy.carry.in_the_way` holds the measured figures and `scripts/mujoco_carry.py` re-measures them on every run; re-measure after training a new policy.
- `understudy/eye.py` and everything `scripts/real_arm.py` imports must load without PyTorch or MuJoCo: the laptop at the arm has neither. A trained eye reaches it as an ONNX file from `scripts/export_eye.py`, with its `.json` beside it. A picture must go through the same code on its way to a student in training and on the arm; the filter's one definition is `understudy.eye.FILTER`, and `tests/test_eye.py` checks that the two routes agree.
- A camera run turns "straight ahead" to face the ball by shifting the swivel's zero in the calibration (`understudy.runner.turned`). Everything computed from that calibration is then in the turned frame; do not mix it with positions from the unturned one.

## Hardware safety

Moving the arm is a physical action. Read servo state before commanding motion, keep moves slow and bounded, never send policy output without a calibration file and limit clamping, and end every session with torque off and verified.

While torque is on, the computer must speak to the servos at least every 500 ms, or their watchdog cuts power and a raised arm drops. This has happened once on the real arm and was caught once more before a run. Anything that takes longer than a few tens of milliseconds between reads (fitting, planning, waiting for a picture) must read the arm as it goes: see `understudy.camera_collect.Pulse`. A second thread does not do it; that was measured. `tests/sim_rig.py`'s `SimRobot` records the longest silence while powered, and tests of any powered command should assert on it.

## Validation

```sh
bash ci/run.sh
```

State plainly which of these a change was checked against: unit tests, a simulator run, the real arm. A change to `understudy_isaac/` is unverified until it has run in Isaac Lab.

## Documentation

- `README.md` is the write-up: it reads like a short research paper in the author's own plain first-person voice, and every number in it comes from a file under `results/`. When a result changes, change the results folder first, then the README's table and its chart.
- `docs/MANUAL.md` is the operational reference: setup, training, every `real_arm.py` command, safety, the file-by-file layout. Commands and procedures go there, not in the README.
- Charts are drawn by `docs/figures/make_figures.py` (light and dark versions; matplotlib). Do not edit the PNGs by hand. Animations in `docs/media/` are made from the videos under `results/` with ffmpeg; the README embeds GIFs because GitHub does not play a repository's mp4 files inline.
- Real-arm runs are recorded under `results/real-arm/`, one JSON per run plus `runs.json`. Pictures from the real camera are not committed without the author's say-so. He approved two for the README on 2026-11-27: `docs/media/real-look-and-filter.png` and `docs/media/real-student-view.gif`, drawn by `docs/media/make_real_media.py` from source pictures that stay out of the repository. Any other real picture needs asking again.

## Workflow

Feature branches and pull requests into `main`. No direct pushes of implementation to `main`. Merge only when the `test` check passes on the current revision. Commit as the repository owner only, with no tool or agent attribution anywhere.

## Shipping decisions (2026-11-24)

- Launcher (Limelight Labs OS): updated 2026-12-15. Deploy the simulation controls as Understudy. The hosted console is simulation only. For the operator’s desktop-agent test, expose only the wrist image and manual steps. Keep other cameras, scene telemetry, history and automatic policies out of the hosted server. The optional loopback setup port can render a third-person draft before handoff. Use separate simulation data for previews, never the running trial. The multi-camera lab is a separate local invocation. It must never offer a serial port, a physical camera or a switch to hardware. The operator runs their own desktop automation. The machine-specific launcher manifest stays in the ignored `launcher.local.json`.
- Repository visibility: public.
- Name: brand name, Understudy, for the project and the Python package. The GitHub repository was renamed `physical-ai-research` on 2026-11-27 (Ivan's choice), as a home for more robot work than this one arm project.
- License: MIT.
- Announcement: neither for now. Ask again when there is a working result.
