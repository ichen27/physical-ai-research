"""The USB control path runs here only with fake registers and MuJoCo."""

import http.client
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from unittest.mock import Mock, patch

from sim_rig import SimRobot
from test_dynamixel import healthy_arm, open_arm
from scripts import real_console as console
from scripts.omx_local import motion as m
from understudy import arm, dynamixel as dx, runner
from understudy.kinematics import Chain
from understudy.mujoco_arm import MujocoArm, build_model


def rig():
    return m.Rig(arm.Calibration.stock(), (0,) * 6, ((0, 4095),) * 5 + ((2048, 2750),))


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.chain = Chain()
        self.rig = rig()
        self.start = [2048, 1657, 2374, 2830, 2048, 2450]
        self.bus = healthy_arm()
        for i, pos, mode in zip(m.IDS, self.start, m.MODES):
            self.bus.set(i, dx.OPERATING_MODE, mode)
            self.bus.set(i, dx.PRESENT_POSITION, pos)
            self.bus.set(i, m.MAX_POSITION, 4095)
        self.bus.set(16, dx.GOAL_CURRENT, 600)
        self.robot = open_arm(self.bus)
        self.robot.read = lambda: runner.ArmReading(tuple(self.start), (0,) * 6)

    def test_preflight_never_writes(self):
        self.assertEqual(m.inspect(self.robot, self.rig, self.chain), tuple(self.start))
        for register, value in [
            (dx.TORQUE_ENABLE, 1),
            (m.HOMING, 1),
            (m.MIN_POSITION, 25),
            (dx.DRIVE_MODE, 12),
            (dx.OPERATING_MODE, 4),
            (dx.HARDWARE_ERROR, 1),
            (dx.PRESENT_TEMPERATURE, 60),
            (dx.BUS_WATCHDOG, 1),
            (dx.MODEL_NUMBER, 100),
        ]:
            previous = self.robot._read(12, register)
            self.bus.set(12, register, value)
            with self.assertRaises(m.Refused):
                m.inspect(self.robot, self.rig, self.chain)
            self.bus.set(12, register, previous)
        self.assertFalse(self.bus.writes)

    def test_steps_are_bounded(self):
        for cmd in [("move", 2, -5), ("joint", 0, 5), ("joint", 5, -5)]:
            path = m.plan(self.rig, self.chain, self.start, *cmd)
            self.assertTrue(path)
            for a, b in zip([self.start] + path, path):
                self.assertLessEqual(max(abs(x - y) for x, y in zip(a, b)), m.PER_TICK)
        for cmd in [
            ("move", 3, 5),
            ("joint", 0, 60),
            ("joint", 6, 1),
            ("joint", True, 3),
            ("joint", 2, 1.0),
            ("goal", 0, 1),
            ("move", 0, -100),
        ]:
            with self.assertRaises(m.Refused):
                m.plan(self.rig, self.chain, self.start, *cmd)
        with self.assertRaises(m.Refused):
            self.rig.check([*self.start[:5], 1920], self.chain)

    def test_live_guards_precede_write(self):
        for register, value in [
            (dx.HARDWARE_ERROR, 32),
            (dx.TORQUE_ENABLE, 0),
            (dx.PRESENT_TEMPERATURE, 55),
            (m.EFFORT, 650),
        ]:
            self.bus.set(11, dx.TORQUE_ENABLE, 1)
            old = self.robot._read(11, register)
            self.bus.set(11, register, value)
            motion = m.Motion(self.robot, self.rig, self.chain, self.start)
            motion.request("joint", 2, 1)
            self.robot.write_goals = Mock()
            with self.assertRaises(RuntimeError):
                motion.tick(lambda: None)
            self.robot.write_goals.assert_not_called()
            self.bus.set(11, register, old)
        for offset, speed in [(90, 0), (0, 55)]:
            self.robot.read = lambda: runner.ArmReading((2048 + offset, *self.start[1:]), (speed,) * 6)
            with self.assertRaises(RuntimeError):
                m.Motion(self.robot, self.rig, self.chain, self.start).tick(lambda: None)

    def test_driver_current_watchdog_and_cleanup(self):
        motion = m.Motion(self.robot, self.rig, self.chain, self.start)
        motion.configure(lambda: None)
        self.assertEqual(self.robot._read(16, dx.GOAL_CURRENT), 250)
        self.assertEqual(self.robot._read(11, dx.BUS_WATCHDOG), 25)
        self.assertEqual(self.robot.shutdown(), [])
        self.assertEqual(self.robot._read(16, dx.GOAL_CURRENT), 600)
        for i in m.IDS:
            self.assertEqual(self.robot._read(i, dx.TORQUE_ENABLE), 0)
            self.assertEqual(self.robot._read(i, dx.BUS_WATCHDOG), 0)

    def test_stop_during_startup_prevents_enable(self):
        motion = m.Motion(self.robot, self.rig, self.chain, self.start)
        guard = Mock(side_effect=[None, RuntimeError("Stopped")])
        with self.assertRaisesRegex(RuntimeError, "Stopped"):
            motion.configure(guard)
        self.assertFalse(any(addr == dx.TORQUE_ENABLE[0] and value for _, addr, value in self.bus.writes))
        self.assertEqual(self.robot.shutdown(), [])

    def test_failure_to_release_one_motor_keeps_watchdog_and_releases_others(self):
        motion = m.Motion(self.robot, self.rig, self.chain, self.start)
        motion.configure(lambda: None)
        write = self.robot._write

        def failed_write(motor, register, value):
            if motor == 12 and register == dx.TORQUE_ENABLE:
                raise OSError("lost servo")
            write(motor, register, value)

        self.robot._write = failed_write
        self.assertTrue(self.robot.shutdown())
        self.assertEqual(self.bus.registers[12, dx.BUS_WATCHDOG[0]], 25)
        for i in m.IDS:
            self.assertEqual(self.bus.registers[i, dx.TORQUE_ENABLE[0]], int(i == 12))

    def test_mujoco_jog_then_stop(self):
        sim = MujocoArm(build_model())
        sim.reset((0.20, 0))
        robot = SimRobot(sim)
        robot._read = self.robot._read
        robot._write = self.robot._write
        for i in m.IDS:
            self.bus.set(i, dx.TORQUE_ENABLE, 1)
            self.bus.set(i, dx.BUS_WATCHDOG, 25)
        motion = m.Motion(robot, self.rig, self.chain, sim.read().positions)
        robot.configure = Mock(side_effect=lambda **kwargs: SimRobot.configure(robot))
        motion.configure(lambda: None)

        def step():
            motion.tick(lambda: None)

        try:
            for _ in range(8):
                step()
            initial = motion.display()["xyz"][2]
            motion.request("move", 2, -5)
            with self.assertRaises(m.Refused):
                motion.request("move", 2, -5)
            while motion.moving:
                step()
            self.assertLess(motion.display()["xyz"][2], initial)
            self.assertLess(robot.longest_silence_s, 0.5)
        finally:
            robot.shutdown()
        self.assertFalse(robot.torque_on)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.desk = console.Desk(None)
        self.desk.port = "fake"
        self.desk.checked_pose = (2048,) * 6
        self.desk.rig = rig()
        self.desk.owner = "test"
        self.desk.camera = Mock()
        self.desk.camera.arrival.side_effect = lambda: (1, time.monotonic())
        self.desk.view("test", True, True)

    def test_only_owner_with_current_ticket_can_jog(self):
        d = self.desk
        for stage in ["Checked", "Moving", "Stopping", "Blocked", "Off", "Fault"]:
            d.update(stage, "")
            self.assertFalse(d.submit("test", dict(op="joint", axis=0, step=3, ticket=d.state["ticket"])))
        d.update("Enabled", "")
        cmd = dict(op="joint", axis=0, step=3, ticket=d.state["ticket"])
        self.assertFalse(d.submit("other", cmd))
        self.assertTrue(d.submit("test", cmd))
        self.assertFalse(d.submit("test", cmd))
        d.take()
        d.update("Enabled", "")
        self.assertFalse(d.submit("test", cmd))
        self.assertTrue(d.submit("other", dict(op="stop")))
        self.assertTrue(d.cancel.is_set())

    def test_denial_and_stale_signals_never_enable(self):
        d = self.desk
        with (
            patch.object(console, "DynamixelArm") as device,
            patch.object(console, "local_confirm", return_value=False),
        ):
            with self.assertRaises(m.Refused):
                d.enable()
            device.assert_not_called()
        d.expires = time.monotonic() + 10
        d.guard()
        for name in ("expires", "heartbeat", "video_ack"):
            prior = getattr(d, name)
            setattr(d, name, 0)
            with self.assertRaises(RuntimeError):
                d.guard()
            setattr(d, name, prior)
        d.camera.arrival.side_effect = lambda: (1, 0.0)
        with self.assertRaises(RuntimeError):
            d.guard()

    def test_arm_moved_while_waiting_for_consent(self):
        device = Mock()
        with (
            patch.object(console, "local_confirm", return_value=True),
            patch.object(console, "find_port", return_value="fake"),
            patch.object(console, "DynamixelArm", return_value=device),
            patch.object(console, "inspect", return_value=(2057,) * 6),
        ):
            with self.assertRaisesRegex(m.Refused, "changed position"):
                self.desk.enable()
        device.configure.assert_not_called()
        device.shutdown.assert_not_called()
        device._port.closePort.assert_called_once()

    def test_partial_configuration_shutdown_and_latched_fault(self):
        for problems in ([], ["failed"]):
            device = Mock()
            device.shutdown.return_value = problems
            device.configure.side_effect = RuntimeError("partial configuration")
            d = self.desk
            d.cancel.clear()
            with (
                patch.object(console, "local_confirm", return_value=True),
                patch.object(console, "find_port", return_value="fake"),
                patch.object(console, "DynamixelArm", return_value=device),
                patch.object(console, "inspect", return_value=(2048,) * 6),
            ):
                d.enable()
            device.shutdown.assert_called_once()
            self.assertEqual(d.state["stage"], "Fault" if problems else "Off")
            if problems:
                self.assertFalse(d.submit("test", dict(op="check", ticket=d.state["ticket"])))

    def test_http_boundary(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), console.Handler) as server:
            server.desk = self.desk
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                for host, origin, status in [
                    (console.HOST, "https://other.example", 403),
                    ("wrong.example", console.ORIGIN, 403),
                    (console.HOST, console.ORIGIN, 200),
                ]:
                    conn = http.client.HTTPConnection(*server.server_address, timeout=2)
                    conn.request(
                        "POST",
                        "/status",
                        "{}",
                        {"Content-Type": "application/json", "Origin": origin, "Host": host, "X-OMX-Tab": "a" * 36},
                    )
                    reply = conn.getresponse()
                    self.assertEqual(reply.status, status)
                    reply.read()
                    conn.close()
            finally:
                server.shutdown()
