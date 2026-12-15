"""Synchronized views of one MuJoCo state. The policy only sees the wrist image."""

import base64

import cv2
import mujoco

from understudy.mujoco_arm import WRIST_CAMERA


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
        def jpg(camera):
            _, data = cv2.imencode(".jpg", self.render(camera), [cv2.IMWRITE_JPEG_QUALITY, 87])
            return base64.b64encode(data).decode("ascii")

        return dict(scene=jpg(self.camera), overhead=jpg("overhead"), wrist=jpg(WRIST_CAMERA))
