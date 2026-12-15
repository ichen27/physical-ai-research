"""A stepped pickup experiment. Only the MuJoCo arm is constructed here."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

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

    if overhead:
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


def make_sim(*, wrist_only=False) -> MujocoArm:
    import json

    camera = WristCamera(**json.loads(DRIVER.with_suffix(".json").read_text())["student_training"]["nominal_camera"])
    model = build_model(wrist_camera=camera.resized(640, 360), extras=lambda spec: studio(spec, overhead=not wrist_only))
    grid = model.tex_data.reshape(128, 128, 3)
    grid[::64, :] = grid[:, ::64] = [174, 183, 190]
    grid[0:2, :] = grid[:, 0:2] = [158, 169, 177]
    for i, body in enumerate(model.geom_bodyid):
        name = model.body(body).name
        if model.geom_group[i] == 2 and name != arm.END_EFFECTOR_LINK:
            panel = name in ("link2", "link3")
            model.geom_rgba[i] = [.54, .60, .67, 1] if panel else [.21, .235, .27, 1]
    return MujocoArm(model)


def grasp(chain, angles):
    return np.array(chain.point_in_tip_frame(angles, pickup.GRASP_POINT_FROM_TIP))


def jog(chain, angles, offset):
    """Move the centre between the claws. Keep pitch and roll, including near the desk."""
    q = np.array(angles, dtype=float)
    target = grasp(chain, q) + offset
    # Changes to the three parallel pitch joints sum to zero.
    basis = np.array([[1., 0, 0, 0, 0], [0, 1., 0, -1., 0], [0, 0, 1., -1., 0]])
    for _ in range(12):
        p = grasp(chain, q)
        if np.linalg.norm(target - p) < .00025 and np.allclose(arm.clamp_to_limits(q), q):
            return q.tolist()
        jac = np.array([(grasp(chain, q + b * 1e-5) - p) / 1e-5 for b in basis]).T
        change = np.linalg.lstsq(jac, target - p, rcond=1e-4)[0]
        q += np.clip(change, -.12, .12) @ basis
    raise ValueError("Outside joint range. Try a smaller step or change the wrist angle.")


class Trial:
    def __init__(self, sim, frame=lambda: None, publish=lambda: None):
        self.sim, self.frame, self.publish = sim, frame, publish
        self.chain = Chain()
        self.driver = self.teacher = None
        self.finger_bodies = {sim.model.body(link).id for link in FINGER_LINKS.values()}
        self.ball_geom = sim.model.geom("ball").id
        self.reset(0, "manual")

    def reset(self, case, mode, *, ball=None, pose=pickup.START_POSE):
        if type(case) is not int or not 0 <= case < len(CASES) or mode not in MODES:
            raise ValueError("Unknown case or controller.")
        self.case, self.mode = case, mode
        self.sim.reset(CASES[case] if ball is None else ball, pose=pose)
        self.targets = list(pose)
        self.open = True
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
        if self.streak >= HOLD or self.ticks >= BUDGET:
            self.status = "Lifted" if self.streak >= HOLD else "Miss"
            raise Interrupted
        self.publish()

    def manual(self, action):
        goal = self.targets.copy()
        kind = action.get("op")
        if kind == "grip" and type(action.get("open")) is bool:
            self.open = action["open"]
        elif kind in ("move", "joint"):
            i, n = action.get("axis"), action.get("step")
            choices = (2, 5, 10, 20) if kind == "move" else (1, 3, 5, 10)
            if (type(i) is not int or not 0 <= i < (3 if kind == "move" else 5)
                    or type(n) is not int or abs(n) not in choices):
                raise ValueError("Invalid axis or step.")
            if kind == "move":
                goal = jog(self.chain, goal, np.eye(3)[i] * n / 1000)
            else:
                goal[i] += math.radians(n)
                if goal != arm.clamp_to_limits(goal):
                    raise ValueError("Joint limit reached.")
        else:
            raise ValueError("Select a movement or gripper command.")
        self.commands.append(action)
        self.status = "Running"
        # Keep the nominal target between clicks. Otherwise gravity-induced sag accumulates.
        start = self.targets.copy()
        steps = max(1, math.ceil(max(abs(a-b) for a, b in zip(goal, start)) * arm.CONTROL_HZ / eye.SPEED_LIMIT_RAD_S))
        settle = 18 if kind == "grip" else 5
        for k in range(1, steps + settle + 1):
            self.targets = [a + (b-a)*min(1, k/steps) for a, b in zip(start, goal)]
            angles = self.sim.joint_angles()[:5]
            runner.check_safe(angles)
            limited = np.clip(self.targets, np.subtract(angles, eye.LEAD_LIMIT_RAD), np.add(angles, eye.LEAD_LIMIT_RAD))
            cmd = runtime.Command(tuple(limited), self.open)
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
