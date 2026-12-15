"""A stepped pickup experiment. Only the MuJoCo arm is constructed here."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from scripts.console.workspace import grasp, position_pose
from understudy import arm, eye, pickup, runner, runtime
from understudy.camera_model import WristCamera
from understudy.kinematics import Chain
from understudy.mujoco_arm import MujocoArm, build_model
from understudy.sim_urdf import FINGER_LINKS

RESULTS = Path(__file__).resolve().parents[2] / "results"
DRIVER = RESULTS / "student/2026-11-26-mask-alone/driver.onnx"
TEACHER = RESULTS / "pickup/2026-11-24-claw/policy.onnx"
# Identical starts for each controller. Positions are in metres, never included in the UI state.
CASES = ((0.20, 0.0), (0.18, 0.025), (0.22, -0.025), (0.19, -0.04), (0.21, 0.04), (0.23, 0.0))
MODES = ("manual", "trained", "assisted")
BUDGET = int(15 * arm.CONTROL_HZ)
MANUAL_BUDGET = int(120 * arm.CONTROL_HZ)
HOLD = int(0.5 * arm.CONTROL_HZ)
OVERHEAD = (0.26, 0.0, 0.62)
FOV = 28.0
ASPECT = 16 / 9


class Interrupted(Exception):
    """The operator stopped, the budget ran out, or the goal was reached."""


def above_desk(u: float, v: float) -> tuple[float, float]:
    """Ray from the fixed overhead camera through a normalized click, at ball-centre height."""
    if not all(type(a) in (float, int) and 0 <= a <= 1 for a in (u, v)):
        raise ValueError("Select a point in the overhead image.")
    scale = 2 * (OVERHEAD[2] - pickup.BALL_RADIUS_M) * math.tan(math.radians(FOV / 2))
    return OVERHEAD[0] + (u - 0.5) * scale * ASPECT, OVERHEAD[1] + (0.5 - v) * scale


def studio(spec, *, overhead=True):
    """A non-reflective work surface and a fixed camera, with +X right and +Y up."""
    import mujoco

    if not overhead:
        # The generic vendor XML permits a full revolution either way on every arm joint.
        # Override only the interactive wrist simulation, before actuator ranges are inherited.
        for name, limits in zip((*arm.ARM_JOINT_NAMES, arm.GRIPPER_JOINT_NAMES[0]), arm.OMX_F_RADIANS):
            spec.joint(name).range = limits
        spec.joint(arm.GRIPPER_JOINT_NAMES[1]).range = (-arm.OMX_F_RADIANS[-1][1], 0)
        spec.add_texture(name="studio_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                         builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, width=256, height=1536,
                         rgb1=[.52, .61, .71], rgb2=[.90, .92, .95])
    else:
        spec.worldbody.add_camera(name="overhead", pos=OVERHEAD, fovy=FOV)
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, width=128, height=128, rgb1=[.76, .79, .81])
    mat = spec.add_material(name="bench", texrepeat=[20, 20], texuniform=True, specular=0)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    spec.geom("desk").material = "bench"
    spec.geom("desk").rgba = [1, 1, 1, 1]
    spec.geom("ball").rgba = [1, .34, .035, 1]
    spec.visual.headlight.ambient = [.44, .44, .46]
    spec.visual.headlight.diffuse = [.36, .36, .36]
    spec.visual.quality.shadowsize = 2048
    spec.visual.map.znear = .002
    spec.visual.global_.fovy = 32
    spec.visual.map.shadowscale = 1.0
    light = spec.worldbody.lights[0]
    light.pos = [.58, -.36, 1.1]
    light.dir = [-.44, .35, -1]
    light.diffuse = [.43, .43, .43]
    light.specular = [.15, .15, .15]


class FollowerSim(MujocoArm):
    """Manual browser trials use nominal motion limits without changing the trained controller."""

    reset_limits = arm.OMX_F_RADIANS

    def manual_targets(self, angles, opening):
        # Direct radians retain multi-turn coordinates. There is no hardware driver on this path.
        bounded = [min(hi, max(lo, q)) for q, (lo, hi) in zip([*angles, opening], self.reset_limits)]
        self._queue_targets(bounded)


def make_sim(*, wrist_only=False) -> MujocoArm:
    import json

    camera = WristCamera(**json.loads(DRIVER.with_suffix(".json").read_text())["student_training"]["nominal_camera"])
    model = build_model(wrist_camera=camera.resized(640, 360), extras=lambda spec: studio(spec, overhead=not wrist_only))
    addr = model.tex_adr[model.texture("grid").id]
    grid = model.tex_data[addr:addr + 128*128*3].reshape(128, 128, 3)
    grid[::64, :] = grid[:, ::64] = [174, 183, 190]
    grid[0:2, :] = grid[:, 0:2] = [158, 169, 177]
    if wrist_only:
        # Ceiling tiles and two light panels give the upward wrist a visual reference.
        # Use the top (+Y) cube face so the room never changes physics or clip distances.
        addr = model.tex_adr[model.texture("studio_sky").id]
        ceiling = model.tex_data[addr:addr + 6*256*256*3].reshape(6, 256, 256, 3)[2]
        ceiling[::32, :] = ceiling[:, ::32] = [114, 134, 154]
        for x in (64, 160):
            ceiling[98:158, x+2:x+30] = [226, 236, 244]
            ceiling[100:156, x+4:x+28] = [249, 251, 252]
    for i, body in enumerate(model.geom_bodyid):
        name = model.body(body).name
        if model.geom_group[i] == 2 and name != arm.END_EFFECTOR_LINK:
            panel = name in ("link2", "link3")
            model.geom_rgba[i] = [.54, .60, .67, 1] if panel else [.21, .235, .27, 1]
    return FollowerSim(model) if wrist_only else MujocoArm(model)


def jog(chain, angles, offset, *, limits=MujocoArm.reset_limits, allow_tilt=False):
    """Move the centre between the claws. Prefer fixed pitch and roll for pickup."""
    q = np.array(angles, dtype=float)
    target = grasp(chain, q) + offset
    # Changes to the three parallel pitch joints sum to zero.
    basis = np.array([[1., 0, 0, 0, 0], [0, 1., 0, -1., 0], [0, 0, 1., -1., 0]])
    for _ in range(12):
        p = grasp(chain, q)
        if np.linalg.norm(target - p) < .00025 and all(lo <= a <= hi for a, (lo, hi) in zip(q, limits)):
            return q.tolist()
        jac = np.array([(grasp(chain, q + b * 1e-5) - p) / 1e-5 for b in basis]).T
        change = np.linalg.lstsq(jac, target - p, rcond=1e-4)[0]
        q += np.clip(change, -.12, .12) @ basis
    if allow_tilt:
        # Fully extended or at a wrist stop. Keep roll and choose a nearby bend.
        pose = position_pose(*(target * 1000), seed=angles)
        if np.linalg.norm(grasp(chain, pose) - target) < .00025:
            return list(pose)
    raise ValueError("Outside joint range. Try a smaller step or change the wrist angle.")


class Trial:
    def __init__(self, sim, frame=lambda: None, publish=lambda: None):
        self.sim, self.frame, self.publish = sim, frame, publish
        self.chain = Chain()
        self.full_range = isinstance(sim, FollowerSim)
        self.budget = MANUAL_BUDGET if self.full_range else BUDGET
        self.driver = self.teacher = None
        self.finger_bodies = {sim.model.body(link).id for link in FINGER_LINKS.values()}
        self.ball_geom = sim.model.geom("ball").id
        self.reset(0, "manual")

    def reset(self, case, mode, *, ball=None, pose=pickup.START_POSE, opening=pickup.GRIPPER_OPEN_RAD):
        if type(case) is not int or not 0 <= case < len(CASES) or mode not in MODES:
            raise ValueError("Unknown case or controller.")
        if self.full_range and mode != "manual":
            raise ValueError("The wrist-only simulation supports manual commands only.")
        self.case, self.mode = case, mode
        self.sim.reset(CASES[case] if ball is None else ball, pose=pose, opening=opening)
        self.targets = list(pose)
        self.opening = opening
        self.ticks = self.streak = 0
        self.status = "Ready"
        self.commands = []
        self.peak = pickup.BALL_RADIUS_M

    def touching(self):
        for contact in self.sim.data.contact:
            a, b = contact.geom
            if self.ball_geom in (a, b):
                other = a if b == self.ball_geom else b
                if self.sim.model.geom_bodyid[other] in self.finger_bodies and contact.dist <= 0:
                    return True
        return False

    def advance(self):
        self.sim.advance()
        self.ticks += 1
        height = float(self.sim.ball()[2])
        self.peak = max(self.peak, height)
        lifted = height > pickup.LIFTED_HEIGHT_M and self.touching()
        self.streak = self.streak + 1 if lifted else 0
        if self.streak >= HOLD or self.ticks >= self.budget:
            self.status = "Lifted" if self.streak >= HOLD else "Miss"
            raise Interrupted
        self.publish()

    def manual(self, action):
        goal = self.targets.copy()
        kind = action.get("op")
        if kind == "grip" and type(action.get("open")) is bool:
            maximum = arm.OMX_F_RADIANS[5][1] if self.full_range else pickup.GRIPPER_OPEN_RAD
            self.opening = maximum if action["open"] else 0.0
        elif kind in ("move", "joint"):
            i, n = action.get("axis"), action.get("step")
            choices = (2, 5, 10, 20) if kind == "move" else (1, 3, 5, 10)
            axes = 3 if kind == "move" else (6 if self.full_range else 5)
            if (type(i) is not int or not 0 <= i < axes
                    or type(n) is not int or abs(n) not in choices):
                raise ValueError("Invalid axis or step.")
            if kind == "move":
                goal = jog(self.chain, goal, np.eye(3)[i] * n / 1000,
                           limits=self.sim.reset_limits, allow_tilt=self.full_range)
            else:
                lo, hi = self.sim.reset_limits[i]
                current = self.opening if i == 5 else goal[i]
                target = max(lo, min(hi, current + math.radians(n)))
                if math.isclose(current, target, abs_tol=1e-10):
                    raise ValueError("Joint limit reached.")
                if i == 5:
                    self.opening = target
                else:
                    goal[i] = target
        else:
            raise ValueError("Select a movement or gripper command.")
        self.commands.append(action)
        self.status = "Running"
        # Keep the nominal target between clicks. Otherwise gravity-induced sag accumulates.
        start = self.targets.copy()
        steps = max(1, math.ceil(max(abs(a-b) for a, b in zip(goal, start)) * arm.CONTROL_HZ / eye.SPEED_LIMIT_RAD_S))
        settle = 18 if kind == "grip" or (kind == "joint" and action["axis"] == 5) else 5
        for k in range(1, steps + settle + 1):
            self.targets = [a + (b-a)*min(1, k/steps) for a, b in zip(start, goal)]
            angles = self.sim.joint_angles()[:5]
            limited = np.clip(self.targets, np.subtract(angles, eye.LEAD_LIMIT_RAD), np.add(angles, eye.LEAD_LIMIT_RAD))
            if self.full_range:
                self.sim.manual_targets(limited, self.opening)
            else:
                runner.check_safe(angles)
                cmd = runtime.Command(tuple(limited), self.opening > 0)
                self.sim.write_goals(runner.goals_from_command(cmd, self.sim.calibration))
            self.advance()
        self.status = "Waiting"

    def automatic(self, action):
        if self.mode == "trained" and set(action) != {"op"}:
            raise ValueError("The wrist model does not take a target.")
        if action.get("op") != "run":
            raise ValueError("Start a pickup or reset.")
        if self.mode == "assisted":
            point = above_desk(action.get("u"), action.get("v"))
            if not all(lo - .01 <= v <= hi + .01 for v, (lo, hi) in zip(point, pickup.BALL_SPAWN.values())):
                raise ValueError("Aim inside the trained area, near the ball's centre.")
            if self.teacher is None:
                self.teacher = runtime.OnnxPolicy(TEACHER)
            policy, source = self.teacher, runner.PlacedBall(*point)
        else:
            if self.driver is None:
                self.driver = eye.Driver(DRIVER)
            guess, confidence = self.driver.glance(self.frame(), pickup.START_POSE)
            if confidence < eye.SURE:
                self.commands.append(action)
                self.status = "No detection"
                return
            policy = source = eye.StreamDriver(self.driver, self.frame, guess, runtime.Interface.current())
        self.status = "Running"
        self.commands.append(action)
        runner.run_pickup(self.sim, policy, self.sim.calibration, source, eye.DEFAULT_HOLD_TARGET, BUDGET / arm.CONTROL_HZ,
                          self.advance, max_speed=eye.SPEED_LIMIT_RAD_S, max_lead=eye.LEAD_LIMIT_RAD)

    def execute(self, action):
        if self.status not in ("Ready", "Waiting"):
            raise ValueError("Reset to start a new trial.")
        try:
            if action.get("op") == "finish" and self.mode == "manual":
                self.commands.append(action)
                self.status = "Miss"
            elif self.mode == "manual":
                self.manual(action)
            else:
                self.automatic(action)
        except eye.NotSure:
            self.status = "Lost sight"
        except Interrupted:
            if self.status == "Running":
                self.status = "Stopped"

    def summary(self):
        return dict(case=self.case + 1, mode=self.mode, result=self.status, ticks=self.ticks,
                    peak_mm=round(self.peak * 1000, 1), commands=self.commands.copy())
