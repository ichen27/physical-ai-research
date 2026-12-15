"""Preview a draft on separate MuJoCo data. The active trial is never rendered here."""

from dataclasses import dataclass

import mujoco
import numpy as np

from scripts.console.trial import grasp, jog
from scripts.console.views import WristView, jpeg
from understudy import pickup
from understudy.kinematics import Chain
from understudy.mujoco_arm import MujocoArm

# Distances are millimetres in the fixed base frame. Orbit angles are in degrees.
LIMITS = {
    "reach": (150, 210), "side": (-40, 40), "height": (90, 195),
    "forward": (180, 240), "left": (-60, 60),
    "azimuth": (-180, 180), "elevation": (-85, -8),
}


@dataclass(frozen=True)
class Layout:
    pose: tuple[float, ...]
    ball: tuple[float, float]
    azimuth: int
    elevation: int

    @classmethod
    def from_request(cls, values):
        if type(values) is not dict or values.keys() != LIMITS.keys():
            raise ValueError("Missing or extra setup fields.")
        for key, (lo, hi) in LIMITS.items():
            if type(values[key]) is not int or not lo <= values[key] <= hi:
                raise ValueError("Setting outside the workspace.")
        chain = Chain()
        position = np.array([values[key] for key in ("reach", "side", "height")]) / 1000
        offset = position - grasp(chain, pickup.START_POSE)
        pose = jog(chain, pickup.START_POSE, offset)
        ball = (values["forward"] / 1000, values["left"] / 1000)
        return cls(tuple(pose), ball, values["azimuth"], values["elevation"])


class SetupView(WristView):
    def __init__(self, model):
        super().__init__(MujocoArm(model))
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = [.103, 0, .162]
        self.camera.distance = .82

    def preview(self, layout):
        self.sim.reset(layout.ball, pose=layout.pose)
        self.camera.azimuth = layout.azimuth
        self.camera.elevation = layout.elevation
        self.renderer.update_scene(self.sim.data, camera=self.camera, scene_option=self.style)
        overview = jpeg(self.renderer.render()[:, :, ::-1])
        return {"overview": overview, "wrist": jpeg(self.wrist())}
