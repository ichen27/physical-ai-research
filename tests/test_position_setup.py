"""Check that a draft can seed a new trial without reading the operator's scene."""

import http.client
import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from unittest.mock import Mock, patch

import numpy as np

from scripts.console.setup import JOINTS, Layout
from scripts.console.trial import grasp, make_sim
from scripts.omx_console import Console, Handler, SetupHandler, SetupRequest

DEFAULTS = dict(reach=190, side=0, height=185, forward=200, left=0, azimuth=117, elevation=-22)


class PositionSetupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = make_sim(wrist_only=True)

    def setUp(self):
        self.editor = Mock()
        camera = Mock()
        camera.wrist.return_value = np.zeros((24, 32, 3), dtype=np.uint8)
        self.console = Console(self.sim, camera, editor=self.editor)
        self.layout = Layout.from_request(DEFAULTS)

    def process(self, request):
        c = self.console
        self.assertTrue(c.request_setup(request))
        c.process_setup(c.pending.get_nowait())
        return request.result.result(timeout=1)

    def test_preview_does_not_change_the_live_state(self):
        c = self.console
        before, current = self.sim.data.qpos.copy(), c.snapshot
        self.editor.preview.return_value = {"overview": "draft", "wrist": "preview"}
        self.assertEqual(self.process(SetupRequest(self.layout, False))["overview"], "draft")
        self.editor.preview.assert_called_once_with(self.layout)
        np.testing.assert_array_equal(before, self.sim.data.qpos)
        self.assertEqual(c.snapshot, current)
        self.assertNotIn("overview", json.loads(c.snapshot))
        self.assertFalse(c.submit(c.revision, {"op": "start", **DEFAULTS}))

    def test_start_and_reset_match_the_preview(self):
        c = self.console
        prior_rev = c.revision
        layout = Layout.from_request(dict(DEFAULTS, side=14, left=-25, height=175))
        self.process(SetupRequest(layout, True))
        self.assertFalse(c.submit(prior_rev, {"op": "grip", "open": False}))
        first = self.sim.data.qpos.copy()
        np.testing.assert_allclose(grasp(c.trial.chain, self.sim.joint_angles()[:5]), [.19, .014, .175], atol=.00025)
        np.testing.assert_allclose(self.sim.ball()[:2], [.20, -.025])
        self.assertEqual(c.trial.targets, list(layout.pose))
        self.assertEqual(c.trial.ticks, 0)
        self.assertFalse(c.busy)
        c.trial.publish = lambda: None
        c.trial.execute(dict(op="move", axis=2, step=-10))
        self.assertFalse(np.array_equal(first, self.sim.data.qpos))
        c.reset({"op": "reset"})
        np.testing.assert_array_equal(first, self.sim.data.qpos)
        self.assertEqual(c.trial.targets, list(layout.pose))
        self.assertEqual(c.trial.commands, [])
        self.assertEqual(self.sim.model.ncam, 1)

    def test_handoff_preserves_multi_turn_angles_and_partial_opening(self):
        values = [355, -45, -70, 0, -265, 30]
        request = {k: v for k, v in DEFAULTS.items() if k not in ("reach", "height", "side")}
        layout = Layout.from_request(request | dict(zip(JOINTS, values)))
        self.process(SetupRequest(layout, True))
        self.editor.validate_start.assert_called_once_with(layout)
        self.console.trial.publish = lambda: None
        self.console.trial.execute(dict(op="joint", axis=5, step=5))
        np.testing.assert_allclose(np.degrees(self.sim.data.ctrl), [*values[:5], 35], atol=.01)
        self.console.reset({"op": "reset"})
        np.testing.assert_allclose(np.degrees(self.sim.joint_angles()), values)
        np.testing.assert_allclose(np.degrees(self.sim.data.ctrl), values)

    def test_rejected_handoff_leaves_wrist_trial_unchanged(self):
        before = self.sim.data.qpos.copy()
        self.editor.validate_start.side_effect = ValueError("overlap")
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.process(SetupRequest(self.layout, True))
        np.testing.assert_array_equal(self.sim.data.qpos, before)
        self.assertFalse(self.console.busy)

    def test_raised_start_allows_a_manual_pickup(self):
        for height, count in [(185, 8), (250, 11)]:
            with self.subTest(height=height):
                self.layout = Layout.from_request(dict(DEFAULTS, height=height))
                self.pickup(count)

    def pickup(self, count):
        self.process(SetupRequest(self.layout, True))
        t = self.console.trial
        t.publish = lambda: None
        for _ in range(count):
            t.execute(dict(op="move", axis=2, step=-20))
        t.execute(dict(op="grip", open=False))
        for _ in range(5):
            if t.status == "Waiting":
                t.execute(dict(op="move", axis=2, step=20))
        self.assertEqual(t.status, "Lifted")

    def test_bad_settings_and_races(self):
        for bad in [None, {}, dict(DEFAULTS, side=True), dict(DEFAULTS, left=61), dict(DEFAULTS, height=0),
                    dict(DEFAULTS, forward=230.5), dict(DEFAULTS, mode="lab"), dict(DEFAULTS, azimuth=181)]:
            with self.assertRaises(ValueError):
                Layout.from_request(bad)
        c = self.console
        self.assertTrue(c.request_setup(SetupRequest(self.layout, True)))
        self.assertFalse(c.request_setup(SetupRequest(self.layout, False)))
        self.assertFalse(c.submit(c.revision, {"op": "new"}))
        c.process_setup(c.pending.get_nowait())
        self.assertTrue(c.submit(c.revision, {"op": "reset"}))
        self.assertFalse(c.request_setup(SetupRequest(self.layout, True)))

    def test_expired_start_cannot_replace_trial(self):
        c = self.console
        before = c.snapshot
        for dispatch_first in (False, True):
            with self.subTest(dispatch_first=dispatch_first):
                job = SetupRequest(self.layout, True)
                self.assertTrue(c.request_setup(job))
                job.deadline = 0
                if not dispatch_first:
                    c.cancel_setup(job)
                c.process_setup(c.pending.get_nowait())
                self.assertTrue(job.result.cancelled())
                self.assertFalse(c.busy)
                self.assertEqual(c.snapshot, before)
        self.editor.validate_start.assert_not_called()
        self.process(SetupRequest(self.layout, True))

    def test_timed_out_start_reports_pending_only_when_claimed(self):
        c = self.console
        handler = SetupHandler.__new__(SetupHandler)
        handler.server = Mock(console=c, controls="http://localhost/")
        handler.allowed = Mock(return_value=True)
        handler.headers = Mock()
        handler.headers.get_content_type.return_value = "application/json"
        body = json.dumps(DEFAULTS).encode()
        handler.headers.get.return_value = str(len(body))
        handler.rfile = Mock()
        handler.rfile.read.return_value = body
        handler.send = Mock()
        handler.path = "/start"
        with patch("scripts.omx_console.wait"):
            handler.do_POST()
        handler.send.assert_called_once_with(408)
        c.process_setup(c.pending.get_nowait())
        self.assertFalse(c.busy)

        # Let the graphics thread claim the next Start before the HTTP wait expires.
        claimed, finish = threading.Event(), threading.Event()
        def validate(layout):
            claimed.set()
            self.assertTrue(finish.wait(3))
        self.editor.validate_start.side_effect = validate
        worker = threading.Thread(target=lambda: c.process_setup(c.pending.get(timeout=2)))
        worker.start()
        rev = c.revision
        try:
            with patch("scripts.omx_console.wait", side_effect=lambda *a, **kw: claimed.wait(2)):
                handler.do_POST()
            status, payload = handler.send.call_args.args
            self.assertEqual(status, 202)
            handler.path = json.loads(payload)["pending"]
            handler.do_GET()
            handler.send.assert_called_with(202, payload)
            self.assertFalse(c.request_setup(SetupRequest(self.layout, True)))
        finally:
            finish.set()
            worker.join(3)
        handler.do_GET()
        handler.send.assert_called_with(200, json.dumps({"controls": handler.server.controls}).encode())
        handler.do_GET()
        self.assertEqual(c.revision, rev + 1)
        self.editor.validate_start.assert_called_once()
        handler.path += "unknown"
        handler.do_GET()
        handler.send.assert_called_with(404)

    def test_routes_and_origins_are_separate(self):
        def check(handler, cases):
            with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
                server.console = self.console
                server.origins = {"local.test": "http://local.test"}
                threading.Thread(target=server.serve_forever, daemon=True).start()
                try:
                    for path, method, origin, status in cases:
                        with self.subTest(path=path, method=method, origin=origin):
                            conn = http.client.HTTPConnection(*server.server_address, timeout=2)
                            conn.request(method, path, "{}", {"Host": "local.test", "Origin": origin,
                                                              "Content-Type": "application/json"})
                            reply = conn.getresponse()
                            self.assertEqual(reply.status, status)
                            reply.read()
                            conn.close()
                finally:
                    server.shutdown()

        local = "http://local.test"
        check(Handler, [("/limits", "GET", local, 404), ("/setup", "GET", local, 404), ("/setup.js", "GET", local, 404),
                        ("/preview", "POST", local, 404), ("/start", "POST", local, 404)])
        check(SetupHandler, [("/limits", "GET", local, 200), ("/state", "GET", local, 404), ("/action", "POST", local, 404),
                             ("/start", "POST", "https://other.test", 403),
                             ("/preview", "POST", "https://other.test", 403),
                             ("/preview", "POST", local, 400), ("/", "GET", local, 200)])
