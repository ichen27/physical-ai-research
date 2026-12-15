"""Synchronized views of one MuJoCo state. The policy only sees the wrist image."""

import base64

import cv2
import mujoco

from understudy.mujoco_arm import WRIST_CAMERA


def jpeg(frame):
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 91])
    if not ok:
        raise RuntimeError("Could not encode camera frame.")
    return base64.b64encode(data).decode("ascii")


class WristView:
    """Single camera fixed to the end effector. No free camera or view selector."""

    def __init__(self, sim):
        self.sim = sim
        self.renderer = mujoco.Renderer(sim.model, 540, 960)
        self.style = mujoco.MjvOption()
        self.style.geomgroup[3] = 0

    def close(self):
        self.renderer.close()

    def wrist(self):
        self.renderer.update_scene(self.sim.data, camera=WRIST_CAMERA, scene_option=self.style)
        return cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)


class Views:
    def __init__(self, sim):
        self.sim = sim
        self.main = mujoco.Renderer(sim.model, 540, 960)
        self.small = mujoco.Renderer(sim.model, 270, 480)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = [.114, 0, .14]
        self.camera.distance, self.camera.azimuth, self.camera.elevation = .70, 117, -23
        self.style = mujoco.MjvOption()
        self.style.geomgroup[3] = 0

    def close(self):
        self.small.close()
        self.main.close()

    def render(self, camera):
        view = self.main if camera is self.camera else self.small
        view.update_scene(self.sim.data, camera=camera, scene_option=self.style)
        return cv2.cvtColor(view.render(), cv2.COLOR_RGB2BGR)

    def wrist(self):
        return self.render(WRIST_CAMERA)

    def pictures(self):
        return dict(scene=jpeg(self.render(self.camera)), overhead=jpeg(self.render("overhead")), wrist=jpeg(self.wrist()))
