"""Local-only, attended OMX controller for the Mac physically connected to the arm."""

import argparse
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from scripts.omx_local.motion import MAX_SESSION, STALE_CAMERA, STALE_PAGE, Motion, Refused, Rig, inspect
from understudy.camera_feed import CameraError, LiveCamera
from understudy.dynamixel import DynamixelArm
from understudy.kinematics import Chain

PORT = 18965
HOST = f"127.0.0.1:{PORT}"
ORIGIN = f"http://{HOST}"
STATIC = {
    "/": ("omx_local/index.html", "text/html"),
    "/local.js": ("omx_local/local.js", "text/javascript"),
    "/local.css": ("omx_local/local.css", "text/css"),
    "/style.css": ("console/style.css", "text/css"),
}
CONFIRM = ROOT / "omx_local/Confirm"


def find_port():
    from serial.tools import list_ports

    choices = [
        p.device
        for p in list_ports.comports()
        if p.device.startswith("/dev/cu.usbmodem") and "openrb" in (p.product or "").lower()
    ]
    if len(choices) != 1:
        raise Refused("Connect one OpenRB-150 and the wrist camera to this Mac, then check again.")
    return choices[0]


def local_confirm(cancel):
    with subprocess.Popen([str(CONFIRM)]) as prompt:
        end = time.monotonic() + 30
        while prompt.poll() is None:
            if cancel.is_set() or time.monotonic() > end:
                prompt.kill()
                return False
            time.sleep(0.05)
        return prompt.returncode == 0


class Desk:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.quit = threading.Event()
        self.camera = None
        self.pending = None
        self.owner = None
        self.heartbeat = self.expires = self.previewed = self.video_ack = 0
        self.chain = Chain()
        self.state = {}
        self.update("Offline", "Connect the controller and wrist camera, then check the arm.")

    def update(self, stage, message, **values):
        with self.lock:
            self.state = dict(stage=stage, message=message, ticket=secrets.token_urlsafe(20), **values)

    def view(self, tab, visible, decoded=False):
        with self.lock:
            now = time.monotonic()
            if tab == self.owner and visible:
                self.heartbeat = now
                if decoded:
                    self.video_ack = now
            camera = self.camera
            fresh = camera is not None and now - camera.arrival()[1] < STALE_CAMERA
            return dict(self.state, owner=tab == self.owner, camera=fresh, left=max(0, int(self.expires - now)))

    def submit(self, tab, data):
        """One outstanding operation. A ticket only works in the state that issued it."""
        if not isinstance(data, dict) or not isinstance(data.get("op"), str):
            return False
        op = data["op"]
        with self.lock:
            if op == "stop":
                self.cancel.set()
                return True
            stage = self.state["stage"]
            if self.pending or not self.state["ticket"] or self.state["ticket"] != data.get("ticket"):
                return False
            if op == "check" and stage in ("Offline", "Checked", "Off", "Blocked"):
                self.cancel.clear()
                self.owner = tab
                self.heartbeat = time.monotonic()
            elif op == "enable" and stage == "Checked" and self.owner == tab and not self.cancel.is_set():
                pass
            elif op in ("joint", "move") and stage == "Enabled" and self.owner == tab and not self.cancel.is_set():
                if type(data.get("axis")) is not int or type(data.get("step")) is not int:
                    return False
            else:
                return False
            self.pending = (op, data.get("axis"), data.get("step"), time.monotonic())
            self.state = dict(self.state, stage="Pending", ticket=None, message="Checking request…")
            return True

    def take(self):
        with self.lock:
            task, self.pending = self.pending, None
            return task

    def close_camera(self):
        camera, self.camera = self.camera, None
        if camera:
            camera.close()

    def check(self):
        self.close_camera()
        self.port = find_port()
        self.rig = Rig.load(self.args.profile, self.args.calibration)
        robot = DynamixelArm(self.port)
        try:
            start = inspect(robot, self.rig, self.chain)
            self.checked_pose = start
            display = Motion(robot, self.rig, self.chain, start).display()
        finally:
            robot._port.closePort()  # shutdown writes torque registers, even for a read-only check
        if self.cancel.is_set():
            raise Refused("Cancelled. No motor commands sent.")
        camera = LiveCamera(ffmpeg=self.args.ffmpeg)
        try:
            camera.wait_for_first()
        except Exception:
            camera.close()
            raise
        self.video_ack = 0
        self.camera = camera
        self.previewed = time.monotonic()
        self.update("Checked", "Six servos checked. Torque off. Confirm clearance before enabling.", **display)

    def guard(self):
        now = time.monotonic()
        if self.cancel.is_set() or self.quit.is_set():
            raise RuntimeError("Stopped.")
        if now - self.heartbeat > STALE_PAGE:
            raise RuntimeError("Control page disconnected.")
        if self.camera is None or now - self.camera.arrival()[1] > STALE_CAMERA or now - self.video_ack > STALE_PAGE:
            raise RuntimeError("Wrist video lost.")
        if now >= self.expires:
            raise RuntimeError("Session expired.")

    def control(self, motion):
        def show(stage, message):
            self.update(stage, message, **motion.display())

        show("Starting", "Enabling torque at the measured pose.")
        motion.configure(self.guard)
        notice = "Ready for one step."
        last_stage = ""
        while True:
            self.guard()
            task = self.take()
            if task:
                kind, index, delta, sent = task
                if time.monotonic() - sent > 0.25:
                    raise RuntimeError("Delayed movement discarded.")
                try:
                    motion.request(kind, index, delta)
                    notice = "Ready for one step."
                except Refused as error:
                    notice = str(error)
                last_stage = ""
            motion.tick(self.guard)
            stage = "Moving" if motion.moving else "Enabled"
            if stage != last_stage or motion.moving:
                show(stage, "Wait for this step." if motion.moving else notice)
                last_stage = stage
            elif motion.index == 0:
                with self.lock:
                    self.state.update(motion.display())

    def enable(self):
        self.update("Touch ID", "Approve on this Mac only if the workspace is clear.")
        if self.cancel.is_set() or self.quit.is_set() or not local_confirm(self.cancel):
            raise Refused("Touch ID not confirmed. No motor commands sent.")
        self.expires = time.monotonic() + MAX_SESSION
        self.guard()
        if self.port != find_port():
            raise Refused("Controller changed. Check again.")
        robot = DynamixelArm(self.port)
        owned = False
        try:
            start = inspect(robot, self.rig, self.chain)
            if max(abs(a - b) for a, b in zip(start, self.checked_pose)) > 4:
                raise Refused("The arm changed position since the check. Support it and check again.")
            self.guard()
            motion = Motion(robot, self.rig, self.chain, start)
            owned = True
            self.control(motion)
            reason = "Stopped."
        except Exception as error:
            reason = str(error)
        finally:
            self.expires = 0
            self.cancel.set()
            if owned:
                self.update("Stopping", "Checking torque on all six servos.")
                problems = []
                try:
                    problems = robot.shutdown()
                except Exception:
                    problems.append("Torque off could not be verified.")
            else:
                robot._port.closePort()
        if not owned:
            raise Refused(reason)
        self.take()  # Discard a step racing a stop, never carry it into a new session.
        if problems:
            self.update("Fault", "Shutdown not verified. Cut motor power and check the arm before restarting.")
            return
        self.update("Off", f"{reason} Torque off verified.")

    def run(self):
        while not self.quit.is_set():
            task = self.take()
            if task is None:
                if self.camera and (
                    self.cancel.is_set()
                    or time.monotonic() - self.heartbeat > 5
                    or time.monotonic() - self.previewed > 180
                ):
                    self.close_camera()
                    if self.state["stage"] == "Checked":
                        self.update("Offline", "Preview ended. Check again to reconnect.")
                time.sleep(0.03)
                continue
            try:
                if task[0] == "check":
                    self.check()
                elif task[0] == "enable":
                    try:
                        self.enable()
                    finally:
                        self.expires = 0
                        self.close_camera()
            except CameraError:
                self.update("Blocked", "No wrist image. Check the Innomaker cable and Terminal camera permission.")
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                self.update("Blocked", str(error))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(2)

    def send(self, status, body=b"", mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob:; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
        )
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if self.headers.get("Host") != HOST:
            return self.send(403)
        if self.path in STATIC:
            path, kind = STATIC[self.path]
            return self.send(200, (ROOT / path).read_bytes(), kind)
        return self.send(404)

    def do_POST(self):
        tab = self.headers.get("X-OMX-Tab", "")
        if (
            self.headers.get("Host") != HOST
            or self.headers.get("Origin") != ORIGIN
            or self.headers.get_content_type() != "application/json"
            or len(tab) != 36
        ):
            return self.send(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 512:
                return self.send(400)
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                return self.send(400)
        except (ValueError, RecursionError):
            return self.send(400)
        desk = self.server.desk
        if self.path == "/status":
            return self.send(
                200, json.dumps(desk.view(tab, data.get("visible") is True, data.get("decoded") is True)).encode()
            )
        if self.path == "/frame":
            import cv2

            camera = desk.camera
            if not camera or desk.owner != tab or time.monotonic() - camera.arrival()[1] > STALE_CAMERA:
                return self.send(204)
            ok, jpg = cv2.imencode(".jpg", camera.newest(), [cv2.IMWRITE_JPEG_QUALITY, 85])
            return self.send(200, jpg.tobytes(), "image/jpeg") if ok else self.send(503)
        if self.path == "/command":
            return self.send(202 if desk.submit(tab, data) else 409)
        return self.send(404)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--ffmpeg", required=True)
    args = parser.parse_args()
    if sys.platform != "darwin" or not os.access(CONFIRM, os.X_OK):
        raise SystemExit("Requires the Mac Touch ID helper. See docs/MANUAL.md.")
    desk = Desk(args)
    with ThreadingHTTPServer(("127.0.0.1", PORT), Handler) as server:
        server.desk = desk
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, lambda *_: desk.quit.set())
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print("Understudy • Real arm •", ORIGIN, flush=True)
        print("Keep this window open. Control-C exits and releases torque. A raised arm can drop.", flush=True)
        try:
            desk.run()
        finally:
            desk.close_camera()
            server.shutdown()


if __name__ == "__main__":
    main()
