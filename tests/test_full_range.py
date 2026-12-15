"""Published OMX-F travel in the manual simulator, including outside the pickup envelope."""

import math
import unittest

import numpy as np

from scripts.console.setup import COMMON, JOINTS, Layout, SetupView
from scripts.console.trial import Trial, make_sim
from scripts.console.workspace import CHAIN, PAST_VERTICAL, SHOULDER, VERTICAL, grasp, position_pose
from understudy import arm

# https://docs.robotis.com/docs/systems/omx/specifications/hardware/ (follower table)
PUBLISHED = [(-270, 360), (-120, 90), (-120, 90), (-100, 100), (-270, 270), (0, 100)]


class FullRangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = make_sim(wrist_only=True)

    def setUp(self):
        self.trial = Trial(self.sim)

    def test_joint_and_actuator_limits_match_the_follower(self):
        m = self.sim.model
        for name, limits in zip((*arm.ARM_JOINT_NAMES, *arm.GRIPPER_JOINT_NAMES), [*PUBLISHED, (-100, 0)]):
            self.assertTrue(m.joint(name).limited[0])
            np.testing.assert_allclose(np.degrees(m.joint(name).range), limits)
        self.assertTrue(m.actuator_ctrllimited.all())
        np.testing.assert_allclose(np.degrees(m.actuator_ctrlrange), PUBLISHED)
        self.assertEqual(list(JOINTS.values()), PUBLISHED)
        self.assertEqual(m.ncam, 1)

    def test_full_range_is_manual_only(self):
        with self.assertRaises(ValueError):
            self.trial.reset(0, "trained")
        lab = make_sim()
        pose = np.radians([350, 0, 0, 0, -260])
        with self.assertRaises(ValueError):
            lab.reset((.2, 0), pose=pose)
        self.assertEqual(lab.reset_limits[:5], tuple((j.lower, j.upper) for j in arm.ARM_JOINTS))

    def test_editor_rejects_out_of_bounds_joint_angles(self):
        settings = {k: lo for k, (lo, hi) in (COMMON | JOINTS).items()}
        Layout.from_request(settings)
        for key, (low, high) in JOINTS.items():
            with self.subTest(key=key):
                Layout.from_request(dict(settings, **{key: high}))
                for bad in [low - .01, high + .01, True, math.nan]:
                    with self.assertRaises(ValueError):
                        Layout.from_request(dict(settings, **{key: bad}))

    def test_step_to_both_stops_of_every_axis(self):
        for i, ends in enumerate(PUBLISHED):
            for end, sign in zip(ends, [-1, 1]):
                with self.subTest(axis=i, degrees=end):
                    start = [0, 0, 0, 0, 0, 57]
                    if i == 1 and sign > 0:
                        start[2] = -110  # keep the wrist above the table
                    if i == 2 and sign > 0:
                        start[1] = -75
                    start[i] = end - 4*sign
                    self.trial.reset(0, "manual", pose=np.radians(start[:5]), opening=math.radians(start[5]))
                    step = dict(op="joint", axis=i, step=10*sign)
                    self.trial.execute(step)
                    self.assertAlmostEqual(math.degrees(self.sim.data.ctrl[i]), end)
                    self.assertAlmostEqual(math.degrees(self.sim.joint_angles()[i]), end, delta=.3)
                    with self.assertRaises(ValueError):
                        self.trial.execute(step)

    def test_vertical_and_over_centre(self):
        up, past = np.radians(VERTICAL), np.radians(PAST_VERTICAL)
        self.assertAlmostEqual(sum(up[1:4]), math.radians(-90))
        self.assertAlmostEqual(sum(past[1:4]), math.radians(-115))
        self.assertAlmostEqual(grasp(CHAIN, up)[0], SHOULDER[0])
        self.assertLess(grasp(CHAIN, past)[0], SHOULDER[0] - .16)
        self.assertAlmostEqual(grasp(CHAIN, past)[2], .449, delta=.0005)
        for height in [185, 250, 320, 400, 450, 486]:
            point = grasp(CHAIN, position_pose(190, 0, height))
            self.assertAlmostEqual(point[2]*1000, height, delta=.5)
            if height <= 400:
                self.assertAlmostEqual(point[0], .19)

    def test_cartesian_steps_from_extended_poses(self):
        for pose, step in [(position_pose(190, 0, 250), 10), (np.radians(VERTICAL), -10),
                           (np.radians(PAST_VERTICAL), -10), (np.radians([350, *PAST_VERTICAL[1:4], -270]), -20)]:
            self.trial.reset(0, "manual", pose=pose)
            self.trial.execute(dict(op="move", axis=2, step=step))
            target = self.trial.targets
            delta = grasp(CHAIN, target) - grasp(CHAIN, pose)
            np.testing.assert_allclose(delta*1000, [0, 0, step], atol=.25)
            self.assertAlmostEqual(target[0], pose[0], places=4)
            self.assertAlmostEqual(target[4], pose[4])
        self.trial.reset(0, "manual", pose=np.radians(VERTICAL))
        with self.assertRaises(ValueError):
            self.trial.execute(dict(op="move", axis=2, step=2))
        self.assertEqual(self.trial.ticks, 0)

    def test_start_rejects_desk_intersection(self):
        editor = object.__new__(SetupView)  # No graphics context needed for contact tests.
        editor.sim = self.sim
        for pose in [VERTICAL, PAST_VERTICAL]:
            editor.validate_start(Layout(tuple(np.radians(pose)), (.2, 0), 90, -10))
        with self.assertRaisesRegex(ValueError, "overlaps"):
            editor.validate_start(Layout((0, math.pi/2, 0, 0, 0), (.2, 0), 90, -10))
