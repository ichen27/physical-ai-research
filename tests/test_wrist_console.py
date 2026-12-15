"""The desktop operator should have only the gripper camera during a pickup."""

import base64
import http.client
import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from unittest.mock import patch

import cv2
import numpy as np

from scripts.omx_console import Console, Handler, main, valid
from scripts.console.trial import make_sim
from understudy.mujoco_arm import WRIST_CAMERA


class Wrist:
    def wrist(self):
        return np.full((18, 32, 3), 90, dtype=np.uint8)


class WristTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = make_sim(wrist_only=True)

    def setUp(self):
        self.console = Console(self.sim, Wrist())

    def test_wrist_is_the_only_camera_and_tracks_the_arm(self):
        self.assertEqual(self.sim.model.ncam, 1)
        self.assertEqual(self.sim.model.camera(0).name, WRIST_CAMERA)
        self.assertNotEqual(self.sim.model.cam_bodyid[0], 0)
        before = self.sim.data.cam_xpos.copy()
        self.console.trial.publish = lambda: None
        self.console.trial.execute(dict(op="move", axis=1, step=10))
        self.assertGreater(np.linalg.norm(self.sim.data.cam_xpos - before), .001)

    def test_only_wrist_during_and_after_trial(self):
        c = self.console
        c.history = [{"case": 2, "peak_mm": 38}]
        for status in ("Ready", "Running", "Waiting", "Lifted", "Miss", "Stopped"):
            c.trial.status = status
            c.publish(done=status != "Running", error="sensitive trial detail")
            data = json.loads(c.snapshot)
            self.assertEqual(set(data), {"wrist", "busy", "result", "rev", "rejected"})
            self.assertIs(data["rejected"], True)
            self.assertEqual(data["result"], status if status in ("Lifted", "Miss", "Stopped") else None)
            raw = np.frombuffer(base64.b64decode(data["wrist"]), np.uint8)
            self.assertEqual(cv2.imdecode(raw, cv2.IMREAD_COLOR).shape, (18, 32, 3))

    def test_manual_only_and_hidden_starts(self):
        c = self.console
        start = c.start
        c.reset({"op": "reset"})
        self.assertEqual(c.start, start)
        self.assertEqual(c.trial.mode, "manual")
        c.trial.execute({"op": "finish"})
        self.assertEqual(c.trial.status, "Miss")
        with patch("scripts.omx_console.random.uniform", side_effect=[.188, .022]):
            c.reset({"op": "new"})
        self.assertEqual(c.start, (.188, .022))
        self.assertEqual(c.trial.status, "Ready")
        self.assertTrue(valid({"op": "reset"}))
        for command in [
            {"op": "run"}, {"op": "run", "u": .5, "v": .5}, {"op": "camera", "view": "scene"},
            {"op": "reset", "mode": "trained", "case": 1}, {"op": "new", "case": 2},
            {"op": "move", "axis": 2, "step": 5, "xyz": True}, {"op": "hardware"},
        ]:
            self.assertFalse(c.submit(c.revision, command))
        self.assertFalse(c.busy)
        self.assertTrue(c.submit(c.revision, dict(op="grip", open=False)))
        self.assertFalse(c.submit(c.revision, dict(op="grip", open=False)))

    def test_no_diagnostic_routes_or_override(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.console = self.console
            origin = "http://example.test"
            server.origins = {"example.test": origin}
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                for path, expected in [("/", 200), ("/wrist.js", 200), ("/console.js", 404), ("/index.html", 404),
                                       ("/lab", 404), ("/overhead", 404), ("/state?lab=1&view=scene", 200)]:
                    with self.subTest(path=path):
                        conn = http.client.HTTPConnection(*server.server_address, timeout=2)
                        conn.request("GET", path, headers={"Host": "example.test"})
                        response = conn.getresponse()
                        data = response.read()
                        conn.close()
                        self.assertEqual(response.status, expected)
                        if path.startswith("/state"):
                            self.assertEqual(set(json.loads(data)), {"wrist", "busy", "result", "rev", "rejected"})
                        elif expected == 200:
                            self.assertNotIn(b"overhead", data)
                            self.assertNotIn(b"trained", data)
                conn = http.client.HTTPConnection(*server.server_address, timeout=2)
                conn.request("POST", "/action", json.dumps({"rev": 1, "cmd": {"op": "run"}}),
                             {"Host": "example.test", "Origin": origin, "Content-Type": "application/json"})
                response = conn.getresponse()
                self.assertEqual(response.status, 400)
                response.read()
                conn.close()
            finally:
                server.shutdown()

    def test_lab_cannot_use_gateway(self):
        with patch.dict("os.environ", {"CONSOLE_HOST": "example.test"}), patch("sys.argv", ["console", "--lab"]), \
                patch("sys.stderr"), self.assertRaises(SystemExit) as stopped:
            main()
        self.assertEqual(stopped.exception.code, 2)
