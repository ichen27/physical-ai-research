"""Offscreen console tests. Exercise the actual arm and contact dynamics without a display."""

import json
import unittest

from scripts.omx_console import Console, Handler, valid
from understudy import eye, pickup
from scripts.console.trial import HOLD, Interrupted, Trial, above_desk, make_sim


class ConsoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = make_sim()

    def setUp(self):
        self.trial = Trial(self.sim)

    def test_manual_lift_needs_contact_and_height(self):
        t = self.trial
        for axis, step in [(0, 20)] + [(2, -20)] * 5 + [(2, -10)]:
            t.execute(dict(op="move", axis=axis, step=step))
        t.execute(dict(op="grip", open=False))
        self.assertTrue(t.touching())
        self.assertEqual(t.streak, 0)
        for _ in range(4):
            if t.status == "Waiting":
                t.execute(dict(op="move", axis=2, step=20))
        self.assertEqual(t.status, "Lifted")
        self.assertEqual(t.streak, HOLD)
        self.assertGreater(t.sim.ball()[2], pickup.LIFTED_HEIGHT_M)
        with self.assertRaises(ValueError):
            t.execute(dict(op="grip", open=True))

    def test_joint_limit_and_reset(self):
        t = self.trial
        with self.assertRaises(ValueError):
            t.execute(dict(op="joint", axis=1, step=1000))
        t.execute(dict(op="joint", axis=4, step=3))
        self.assertGreater(t.sim.joint_angles()[4], 0)
        t.reset(1, "trained")
        self.assertEqual(t.ticks, 0)
        self.assertEqual(t.commands, [])
        with self.assertRaises(ValueError):
            t.execute(dict(op="grip", open=True))
        with self.assertRaises(ValueError):
            t.execute(dict(op="run", u=.4, v=.5))

    def test_assisted_uses_operator_point(self):
        t = self.trial
        t.reset(0, "assisted")
        for bad in [None, True, float("nan"), 5, "0"]:
            with self.assertRaises(ValueError):
                above_desk(bad, .5)
        with self.assertRaises(ValueError):
            t.execute(dict(op="run", u=.95, v=.05))
        self.assertEqual(t.status, "Ready")
        self.assertAlmostEqual(above_desk(.387, .5)[0], .2, places=3)
        t.execute(dict(op="run", u=.387, v=.5))
        self.assertEqual(t.status, "Lifted")
        t.reset(0, "assisted")
        t.execute(dict(op="run", u=.387, v=.32))
        self.assertEqual(t.status, "Miss")

    def test_trained_refuses_blank_picture(self):
        import numpy as np
        self.trial.reset(0, "trained")
        self.trial.frame = lambda: np.zeros((eye.PICTURE_HEIGHT, eye.PICTURE_WIDTH, 3), dtype=np.uint8)
        self.trial.execute(dict(op="run"))
        self.assertEqual(self.trial.status, "No detection")
        self.assertEqual(self.trial.ticks, 0)

    def test_stop_and_stale_requests(self):
        class NoGraphics:
            def pictures(self):
                return {}

            def wrist(self):
                raise AssertionError("Manual mode must not call the model")

        c = Console(self.sim, NoGraphics(), lab=True)
        rev = json.loads(c.snapshot)["rev"]
        cmd = dict(op="move", axis=0, step=5)
        self.assertFalse(c.submit(rev-1, cmd))
        self.assertTrue(c.submit(rev, cmd))
        self.assertFalse(c.submit(rev, cmd))
        self.assertTrue(c.submit(rev-1, dict(op="stop")))
        with self.assertRaises(Interrupted):
            c.tick()
        c.trial.execute(c.pending.get_nowait())
        self.assertEqual(c.trial.status, "Stopped")
        self.assertLessEqual(c.trial.ticks, 1)

    def test_action_schema_and_origin(self):
        self.assertTrue(valid(dict(op="grip", open=True)))
        for cmd in [[], {"op": []}, {"op": "hardware"}, {"op": "run", "port": 1}, {"op": "move"}]:
            self.assertFalse(valid(cmd))
        request = object.__new__(Handler)
        request.server = type("Server", (), {"origins": {"example.org": "https://example.org"}})
        request.headers = {"Host": "example.org", "Origin": "https://other.example.org"}
        self.assertFalse(request.allowed(write=True))
        request.headers["Origin"] = "https://example.org"
        self.assertTrue(request.allowed(write=True))
