"""Preview a draft on separate MuJoCo data. The active trial is never rendered here."""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from scripts.console.trial import FollowerSim
from scripts.console.views import WristView, jpeg
from scripts.console.workspace import CHAIN, MAX_HEIGHT_MM, PAST_VERTICAL, SHOULDER, SPAN, VERTICAL, grasp, position_pose
from understudy import arm, pickup

# Distances in millimetres, angles in degrees. The exact reachable volume is curved.
COMMON = {"forward": (180, 240), "left": (-60, 60), "azimuth": (-180, 180), "elevation": (-85, -8)}
POSITION = {"reach": (round((SHOULDER[0]-SPAN)*1000), round((SHOULDER[0]+SPAN)*1000)),
            "side": (-round(SPAN*1000), round(SPAN*1000)), "height": (1, MAX_HEIGHT_MM)}
JOINTS = dict(zip(("base", "shoulder", "elbow", "bend", "roll", "opening"), arm.OMX_F_DEGREES))
OPEN_DEG = math.degrees(pickup.GRIPPER_OPEN_RAD)
CONFIG = dict(position=POSITION, joints=JOINTS, vertical=(*VERTICAL, OPEN_DEG), past=(*PAST_VERTICAL, OPEN_DEG))


@dataclass(frozen=True)
class Layout:
    pose: tuple[float, ...]
    ball: tuple[float, float]
    azimuth: int
    elevation: int
    opening: float = pickup.GRIPPER_OPEN_RAD

    @classmethod
    def from_request(cls, values):
        if type(values) is not dict:
            raise ValueError("Expected a scene.")
        joint_mode = "base" in values
        limits = COMMON | (JOINTS if joint_mode else POSITION)
        if values.keys() != limits.keys():
            raise ValueError("Missing or extra setup fields.")
        for key, (lo, hi) in limits.items():
            numeric = (int, float) if key in JOINTS else (int,)
            if type(values[key]) not in numeric or not lo <= values[key] <= hi:
                raise ValueError("Setting outside the workspace.")
        if joint_mode:
            *angles, opening = (math.radians(values[key]) for key in JOINTS)
            pose = tuple(angles)
        else:
            pose = position_pose(values["reach"], values["side"], values["height"])
            opening = pickup.GRIPPER_OPEN_RAD
        ball = (values["forward"] / 1000, values["left"] / 1000)
        return cls(pose, ball, values["azimuth"], values["elevation"], opening)


class SetupView(WristView):
    def __init__(self, model):
        super().__init__(FollowerSim(model))
        self.camera = mujoco.MjvCamera()
        self.camera.distance = .82
        self.corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])

    def validate_start(self, layout):
        self.sim.reset(layout.ball, pose=layout.pose, opening=layout.opening)
        for contact in self.sim.data.contact:
            if contact.dist < -.0001:
                raise ValueError("The starting pose overlaps the desk, ball or arm. Adjust the joints.")

    def frame(self, layout):
        """Fit the visible arm and ball at any azimuth, including behind the swivel."""
        camera = self.camera
        camera.azimuth, camera.elevation = layout.azimuth, layout.elevation
        model, data = self.sim.model, self.sim.data
        keep = (model.geom_bodyid != 0) & (model.geom_group != 3) & (model.geom_rgba[:, 3] > 0)
        boxes = model.geom_aabb[keep]
        local = boxes[:, None, :3] + self.corners * boxes[:, None, 3:]
        rotation = data.geom_xmat[keep].reshape(-1, 3, 3)
        points = (local @ rotation.transpose(0, 2, 1) + data.geom_xpos[keep, None, :]).reshape(-1, 3)
        camera.lookat[:] = (points.max(axis=0) + points.min(axis=0)) / 2
        az, el = np.radians([camera.azimuth, camera.elevation])
        forward = np.array([np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), np.sin(el)])
        right = np.array([np.sin(az), -np.cos(az), 0])
        up = np.cross(right, forward)
        offsets = points - camera.lookat
        half = np.maximum(np.abs(offsets @ up), np.abs(offsets @ right)*9/16)
        tangent = math.tan(math.radians(model.vis.global_.fovy)/2)
        camera.distance = max(.66, float(np.max(1.13*half/tangent - offsets @ forward)))

    def preview(self, layout):
        warning = ""
        try:
            self.validate_start(layout)
        except ValueError as error:
            warning = str(error)
        self.frame(layout)
        self.renderer.update_scene(self.sim.data, camera=self.camera, scene_option=self.style)
        overview = jpeg(self.renderer.render()[:, :, ::-1])
        xyz = [round(v * 1000) for v in grasp(CHAIN, layout.pose)]
        wrist = self.wrist()
        blue, green, red = wrist.transpose(2, 0, 1)
        visible = np.count_nonzero((red > 100) & (red > 1.4*green) & (red > 1.4*blue)) > 40
        return dict(overview=overview, wrist=jpeg(wrist), warning=warning, away=not visible,
                    position=dict(zip(("reach", "side", "height"), xyz)),
                    degrees=dict(zip(JOINTS, map(math.degrees, (*layout.pose, layout.opening)))))
