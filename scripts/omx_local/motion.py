"""Small movements from measured positions, limited by both the installation and the arm.

This module has no sockets, camera handling, UI calls, or permission prompts. The
caller owns a single bus loop and must shut it down on any exception.
"""

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.console.jog import grasp, jog
from understudy import arm, dynamixel as dx, runner
from understudy.kinematics import Chain

IDS = runner.SERVO_IDS
MODES = (4, 3, 3, 3, 3, 5)
HOMING = (20, 4)
MIN_POSITION = (52, 4)
MAX_POSITION = (48, 4)
EFFORT = (126, 2)  # XL430 inferred load (0.1%), XL330 measured current (mA)
LIMITS = (600, 600, 600, 400, 400, 300)
MAX_CHANGE = 60  # ticks per command on any one joint, about 5.3 degrees
PER_TICK = 3  # about 8 degrees/s at 30 Hz
FOLLOW = 35
BRIEF = 0.20
MAX_SESSION = 180
STALE_CAMERA = 0.75
STALE_PAGE = 1.5
NAMES = ("Base", "Shoulder", "Elbow", "Wrist bend", "Wrist roll", "Gripper")


class Refused(ValueError):
    """Rejected before sending any new goals."""


def signed(raw, bits):
    return raw - (1 << bits) if raw >= 1 << (bits - 1) else raw


@dataclass(frozen=True)
class Rig:
    calibration: arm.Calibration
    offsets: tuple
    bounds: tuple

    @classmethod
    def load(cls, profile, calibration):
        data = json.loads(Path(profile).read_text())
        digest = hashlib.sha256(Path(calibration).read_bytes()).hexdigest()
        if digest != data["calibration_sha256"]:
            raise Refused("Calibration changed. Check the fit and the installation profile.")
        rig = cls(arm.Calibration.load(calibration), tuple(data["homing"]), tuple(map(tuple, data["travel"])))
        if (
            len(rig.offsets) != 6
            or len(rig.bounds) != 6
            or any(type(x) is not int for x in rig.offsets)
            or any(type(a) is not int or type(b) is not int or not 0 <= a < b <= 4095 for a, b in rig.bounds)
        ):
            raise Refused("Invalid installation profile.")
        if rig.calibration.gripper_closed_tick is None or not all(
            math.isfinite(x) for x in (*rig.calibration.zero_ticks, rig.calibration.gripper_closed_tick)
        ):
            raise Refused("Invalid calibration.")
        return rig

    def angles(self, ticks):
        return self.calibration.to_rad(ticks[:5]) + [self.calibration.finger_to_rad(ticks[5])]

    def check(self, ticks, chain):
        if len(ticks) != len(IDS):
            raise Refused("Incomplete position readings.")
        for name, value, (lo, hi) in zip(NAMES, ticks, self.bounds):
            if not lo <= value <= hi:
                raise Refused(f"{name} outside local travel ({value} ticks, expected {lo}–{hi}).")
        q = self.angles(ticks)
        for name, angle, joint in zip(NAMES, q, arm.ARM_JOINTS):
            if not joint.lower <= angle <= joint.upper:
                raise Refused(f"{name} outside calibrated joint range.")
        lo, hi = arm.GRIPPER_LIMITS[arm.GRIPPER_JOINT_NAMES[0]]
        if not lo <= q[5] <= hi:
            raise Refused("Gripper outside calibrated range.")
        x, _, z = chain.tip_position(q[:5])
        if z < 0.006 or x < 0.045:
            raise Refused("Gripper too close to the desk or base in the calibrated model.")


def inspect(robot, rig, chain):
    """Read only. Reject an already powered arm without taking ownership of its torque."""
    rows = robot.status()
    if tuple(r.dxl_id for r in rows) != IDS:
        raise Refused("Expected all six OMX joints.")
    if any(r.torque_on for r in rows):
        raise Refused("Motors already enabled elsewhere. No settings changed.")
    problems = robot.check_ready()
    if problems:
        raise Refused(" ".join(problems))
    for row, mode, offset, (lo, hi) in zip(rows, MODES, rig.offsets, rig.bounds):
        motor = row.dxl_id
        if row.drive_mode != dx.TIME_BASED_PROFILE or row.operating_mode != mode:
            raise Refused(f"Unexpected mode on servo {motor}.")
        if signed(robot._read(motor, HOMING), 32) != offset:
            raise Refused(f"Calibration offset changed on servo {motor}.")
        if robot._read(motor, MIN_POSITION) > lo or robot._read(motor, MAX_POSITION) < hi:
            raise Refused(f"Servo {motor} limits conflict with local travel.")
        if robot._read(motor, dx.BUS_WATCHDOG) != 0:
            raise Refused(f"Unexpected watchdog setting on servo {motor}.")
    if signed(robot._read(arm.GRIPPER_DXL_ID, dx.GOAL_CURRENT), 16) <= 0:
        raise Refused("Check the gripper current setting.")
    reading = robot.read()
    rig.check(reading.positions, chain)
    if max(map(abs, reading.velocities)) > 2 or any(abs(r.position - p) > 4 for r, p in zip(rows, reading.positions)):
        raise Refused("Arm is moving. Support it at rest before checking again.")
    return tuple(reading.positions)


def plan(rig, chain, positions, kind, index, delta):
    """A browser can request a discrete jog, never a pose, duration or servo register."""
    if type(index) is not int or type(delta) is not int:
        raise Refused("Invalid movement.")
    goal = list(positions)
    if kind == "joint" and 0 <= index < 6 and abs(delta) in (1, 3, 5):
        sign = rig.calibration.gripper_sign if index == 5 else rig.calibration.signs[index]
        goal[index] += sign * round(math.radians(delta) / arm.RAD_PER_TICK)
        if index == 5:
            lo, hi = rig.bounds[5]
            goal[5] = min(hi, max(lo, goal[5]))
    elif kind == "move" and 0 <= index < 3 and abs(delta) in (2, 5, 10):
        try:
            angles = jog(chain, rig.angles(positions)[:5], np.eye(3)[index] * delta / 1000)
        except ValueError as exc:
            raise Refused(str(exc)) from exc
        goal[:5] = rig.calibration.to_ticks(angles)
    else:
        raise Refused("Unexpected command or step size.")
    distance = max(abs(a - b) for a, b in zip(goal, positions))
    if not 0 < distance <= MAX_CHANGE:
        raise Refused("Try a smaller move. This step needs too much joint travel.")
    n = math.ceil(distance / PER_TICK)
    path = [tuple(a + round((b - a) * k / n) for a, b in zip(positions, goal)) for k in range(1, n + 1)]
    for target in path:
        rig.check(target, chain)
    return path


class Motion:
    """Call only on the thread that owns the USB connection."""

    def __init__(self, robot, rig, chain, start):
        self.robot, self.rig, self.chain = robot, rig, chain
        self.target = self.actual = tuple(start)
        self.index = 0
        self.last = time.monotonic()
        self.path = []
        self.settle = 0

    def configure(self, guard):
        def before_enable(motor):
            i = IDS.index(motor)
            pose = self.robot._read(motor, dx.PRESENT_POSITION)
            goal = self.robot._read(motor, dx.GOAL_POSITION)
            if max(abs(pose - self.actual[i]), abs(goal - pose)) > 4:
                raise RuntimeError("Arm moved during setup.")
            if self.robot._read(motor, dx.BUS_WATCHDOG) != dx.WATCHDOG_500_MS:
                raise RuntimeError("Watchdog could not be verified.")
            if motor == arm.GRIPPER_DXL_ID and not 0 < self.robot._read(motor, dx.GOAL_CURRENT) <= 250:
                raise RuntimeError("Unable to verify grip current limit.")
            guard()

        guard()
        self.robot.configure(before_enable=before_enable, current_limit_ma=250)
        for i in IDS:
            if self.robot._read(i, dx.TORQUE_ENABLE) != 1 or self.robot._read(i, dx.BUS_WATCHDOG) != dx.WATCHDOG_500_MS:
                raise RuntimeError("Unable to verify torque and watchdog.")
        self.last = time.monotonic()
        self.settle = 8

    @property
    def moving(self):
        return bool(self.path or self.settle)

    def request(self, kind, index, delta):
        if self.moving:
            raise Refused("Wait for the current step.")
        # Always start a gripper jog at its actual opening, including after contact.
        source = (*self.target[:5], self.actual[5]) if kind == "joint" and index == 5 else self.target
        self.path = plan(self.rig, self.chain, source, kind, index, delta)
        self.settle = 8

    def tick(self, guard):
        guard()
        reading = self.robot.read()
        now = time.monotonic()
        if now - self.last > BRIEF:
            raise RuntimeError("Late motor feedback.")
        self.last = now
        self.actual = tuple(reading.positions)
        self.rig.check(self.actual, self.chain)
        if max(map(abs, reading.velocities)) * runner.VELOCITY_UNIT_RAD_S > 0.65:
            raise RuntimeError("Unexpected motor speed.")
        if max(abs(a - b) for a, b in zip(self.actual, self.target)) > FOLLOW:
            raise RuntimeError("Position tracking limit.")
        # Check one motor every tick, covering all six in 200 ms.
        i = self.index
        self.index = (self.index + 1) % len(IDS)
        motor = IDS[i]
        if (
            self.robot._read(motor, dx.HARDWARE_ERROR)
            or self.robot._read(motor, dx.TORQUE_ENABLE) != 1
            or self.robot._read(motor, dx.PRESENT_TEMPERATURE) >= dx.MAX_TEMPERATURE_C
            or abs(signed(self.robot._read(motor, EFFORT), 16)) > LIMITS[i]
        ):
            raise RuntimeError(f"Fault, torque, temperature or load limit on servo {motor}.")
        guard()
        sign = self.rig.calibration.gripper_sign
        if (
            self.path
            and sign * (self.path[-1][5] - self.target[5]) < 0
            and sign * (self.actual[5] - self.target[5]) > 15
        ):
            # Closing against an object. Keep the small existing lead rather than tightening.
            self.path.clear()
        if self.path:
            target = self.path.pop(0)
            if max(abs(a - b) for a, b in zip(self.actual, target)) > FOLLOW or time.monotonic() - now > BRIEF:
                raise RuntimeError("Goal too far ahead or feedback delayed.")
            self.robot.write_goals(target)
            self.target = target
        elif self.settle:
            self.settle -= 1
        self.robot.advance()

    def display(self):
        q = self.rig.angles(self.actual)
        return dict(deg=[round(math.degrees(a), 1) for a in q], xyz=[round(v * 1000) for v in grasp(self.chain, q[:5])])
