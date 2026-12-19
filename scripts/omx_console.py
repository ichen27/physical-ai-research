"""Serve the private, single-operator OMX simulation on loopback. No hardware backend."""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import random
import secrets
import sys
import threading
import time
import traceback
from concurrent.futures import Future, wait
from contextlib import ExitStack
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from understudy import arm, pickup
from scripts.console.setup import CONFIG, Layout, SetupView
from scripts.console.trial import BUDGET, CASES, Interrupted, Trial, grasp, make_sim
from scripts.console.views import Views, WristView, jpeg

LAB_FILES = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
             "/console.js": ("console.js", "text/javascript")}
WRIST_FILES = {"/": ("wrist.html", "text/html"), "/style.css": ("style.css", "text/css"),
               "/wrist.js": ("wrist.js", "text/javascript"), "/wrist.css": ("wrist.css", "text/css")}
SCHEMA = {"reset": {"case", "mode"}, "move": {"axis", "step"}, "joint": {"axis", "step"},
          "grip": {"open"}, "stop": set(), "finish": set(), "run": set()}


WRIST_SCHEMA = {k: SCHEMA[k] for k in ("move", "joint", "grip", "stop", "finish")}
WRIST_SCHEMA.update(reset=set(), new=set())


def valid(cmd, *, lab=False):
    schema = SCHEMA if lab else WRIST_SCHEMA
    if type(cmd) is not dict or type(cmd.get("op")) is not str or cmd["op"] not in schema:
        return False
    fields = set(cmd) - {"op"}
    return fields == schema[cmd["op"]] or (lab and cmd["op"] == "run" and fields == {"u", "v"})


@dataclass
class SetupRequest:
    layout: Layout
    start: bool
    result: Future = field(default_factory=Future)
    deadline: float = field(init=False)
    ticket: str = field(default_factory=lambda: secrets.token_hex(12))


class Console:
    """Only the main thread touches MuJoCo or OpenGL. Readers share immutable snapshots."""

    def __init__(self, sim, views, *, lab=False, editor=None):
        self.editor = editor
        self.last_start = None
        self.lab = lab
        self.files = LAB_FILES if lab else WRIST_FILES
        self.views = views
        self.trial = Trial(sim, views.wrist, self.tick)
        self.changes = threading.Condition()
        self.stop = threading.Event()
        self.pending = queue.Queue(maxsize=1)
        self.revision = 0
        self.busy = False
        self.history = []
        if not lab:
            self.reset({"op": "new"})
        self.publish()

    def reset(self, cmd):
        if self.lab:
            self.trial.reset(cmd["case"], cmd["mode"])
        else:
            if cmd["op"] == "new":
                # Keep the whole ball in view at the start. Never publish the sampled position.
                self.start = (random.uniform(.18, .196), random.uniform(-.045, .045))
                self.pose, self.opening = pickup.START_POSE, pickup.GRIPPER_OPEN_RAD
            self.trial.reset(0, "manual", ball=self.start, pose=self.pose, opening=self.opening)

    def lab_frame(self, error):
        t = self.trial
        q = t.sim.joint_angles()
        return dict(mode=t.mode, case=t.case, total=len(CASES), pictures=self.views.pictures(),
                     xyz=[round(v*1000) for v in grasp(t.chain, q[:5])],
                     joints=[round(math.degrees(a), 1) for a in q],
                     seconds=round(t.ticks/arm.CONTROL_HZ, 2), limit=BUDGET/arm.CONTROL_HZ,
                     height=round(float(t.sim.ball()[2])*1000), contact=t.touching(),
                     history=self.history, status=t.status, error=error, actions=len(t.commands))

    def publish(self, done=True, error=""):
        if self.lab:
            frame = self.lab_frame(error)
        else:
            # Build from an allowlist. Future lab telemetry must never reach the operator.
            status = self.trial.status
            frame = dict(wrist=jpeg(self.views.wrist()), rejected=bool(error),
                         result=status if status in ("Lifted", "Miss", "Stopped") else None)
        with self.changes:
            self.busy = not done
            self.revision += 1
            self.snapshot = json.dumps(dict(frame, rev=self.revision, busy=self.busy), allow_nan=False).encode()
            self.changes.notify_all()

    def submit(self, rev, cmd):
        if not valid(cmd, lab=self.lab):
            return False
        with self.changes:
            if cmd["op"] == "stop":
                if self.busy:
                    self.stop.set()
                return True
            if self.busy or self.pending.full() or rev != self.revision:
                return False
            self.busy = True
            self.stop.clear()
            self.pending.put_nowait(cmd)
            return True

    def request_setup(self, request):
        # Only the loopback editor can place a typed job on the graphics thread.
        with self.changes:
            if self.editor is None or self.busy or self.pending.full():
                return False
            request.deadline = time.monotonic() + 8
            if request.start:
                self.last_start = request
                self.busy = True
            self.pending.put_nowait(request)
            return True

    def cancel_setup(self, request):
        # Release only the reservation for a job that has not reached the graphics thread.
        with self.changes:
            if not request.result.done() and request.result.cancel() and request.start:
                self.busy = False

    def process_setup(self, request):
        with self.changes:
            if time.monotonic() >= request.deadline:
                self.cancel_setup(request)
            if not request.result.set_running_or_notify_cancel():
                return
        try:
            if request.start:
                layout = request.layout
                self.editor.validate_start(layout)
                self.trial.reset(0, "manual", ball=layout.ball, pose=layout.pose, opening=layout.opening)
                self.start, self.pose, self.opening = layout.ball, layout.pose, layout.opening
                self.publish()
                result = {}
            else:
                result = self.editor.preview(request.layout)
        except Exception as error:
            if request.start:
                with self.changes:
                    self.busy = False
            request.result.set_exception(error)
        else:
            request.result.set_result(result)

    def tick(self):
        if self.stop.is_set():
            raise Interrupted
        now = time.monotonic()
        if now >= self.next_frame:
            self.next_frame = now + .09
            self.publish(done=False)
        self.deadline += 1 / arm.CONTROL_HZ
        if self.stop.wait(max(0, self.deadline - time.monotonic())):
            raise Interrupted

    def run(self):
        while True:
            cmd = self.pending.get()
            if isinstance(cmd, SetupRequest):
                self.process_setup(cmd)
                continue
            self.next_frame = self.deadline = time.monotonic()
            error = ""
            t = self.trial
            try:
                if cmd["op"] in ("reset", "new"):
                    self.reset(cmd)
                else:
                    t.execute(cmd)
                    if self.lab and t.status != "Waiting":
                        self.history = [t.summary(), *self.history[:29]]
            except ValueError as exc:
                error = str(exc)
                if t.status == "Running":
                    t.status = "Stopped"
            except Exception:
                traceback.print_exc()
                error = "Simulation interrupted. Reset to try again."
                t.status = "Stopped"
            self.publish(error=error)


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def log_message(self, *_):
        pass

    def send(self, status, body=b"", kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def allowed(self, write=False):
        host = self.headers.get("Host", "")
        origin = self.server.origins.get(host)
        return origin and (not write or self.headers.get("Origin") == origin)

    def do_GET(self):
        if not self.allowed():
            return self.send(403)
        url = urlsplit(self.path)
        if url.path == "/health":
            return self.send(200, b'{"ready":true}')
        files = self.server.console.files
        if url.path in files:
            name, kind = files[url.path]
            return self.send(200, (ROOT / "console" / name).read_bytes(), kind)
        if url.path == "/state":
            c = self.server.console
            with c.changes:
                fresh = c.changes.wait_for(lambda: url.query != f"after={c.revision}", timeout=12)
                snapshot = c.snapshot
            return self.send(200, snapshot) if fresh else self.send(204)
        self.send(404)

    def do_POST(self):
        if not self.allowed(write=True) or self.headers.get_content_type() != "application/json":
            return self.send(403)
        if self.path != "/action":
            return self.send(404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 512:
                return self.send(400)
            data = json.loads(self.rfile.read(length))
            if type(data) is not dict or type(data.get("rev")) is not int or not valid(
                    data.get("cmd"), lab=self.server.console.lab):
                return self.send(400)
        except (ValueError, RecursionError):
            return self.send(400)
        accepted = self.server.console.submit(data["rev"], data["cmd"])
        self.send(202 if accepted else 409)


class SetupHandler(Handler):
    """A separate loopback listener. No route for reading the running simulation."""

    files = {"/": ("setup.html", "text/html"), "/style.css": ("style.css", "text/css"),
             "/setup.css": ("setup.css", "text/css"), "/setup.js": ("setup.js", "text/javascript")}

    def do_GET(self):
        if not self.allowed():
            return self.send(403)
        if self.path == "/limits":
            return self.send(200, json.dumps(CONFIG).encode())
        if self.path.startswith("/start/"):
            with self.server.console.changes:
                job = self.server.console.last_start
            if job is None or self.path != "/start/" + job.ticket:
                return self.send(404)
            return self.reply_setup(job)
        if self.path not in self.files:
            return self.send(404)
        name, kind = self.files[self.path]
        self.send(200, (ROOT / "console" / name).read_bytes(), kind)

    def do_POST(self):
        if not self.allowed(write=True) or self.headers.get_content_type() != "application/json":
            return self.send(403)
        if self.path not in ("/preview", "/start"):
            return self.send(404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 512:
                return self.send(400)
            layout = Layout.from_request(json.loads(self.rfile.read(length)))
        except (ValueError, RecursionError):
            return self.send(400)
        job = SetupRequest(layout, self.path == "/start")
        if not self.server.console.request_setup(job):
            return self.send(409)
        wait([job.result], timeout=max(0, job.deadline - time.monotonic()))
        self.server.console.cancel_setup(job)
        self.reply_setup(job)

    def reply_setup(self, job):
        if job.result.cancelled():
            return self.send(408)
        if not job.result.done():
            # A claimed Start may already be changing the trial. Never tell the editor to retry it.
            if job.start:
                return self.send(202, json.dumps({"pending": "/start/" + job.ticket}).encode())
            return self.send(503)
        try:
            result = job.result.result()
        except ValueError:
            return self.send(400)
        except Exception:
            traceback.print_exc()
            return self.send(503)
        if job.start:
            result = {"controls": self.server.controls}
        self.send(200, json.dumps(result).encode())


def listen(stack, console, port, handler):
    server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", port), handler))
    server.console = console
    server.origins = {f"{h}:{port}": f"http://{h}:{port}" for h in ("127.0.0.1", "localhost")}
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", action="store_true", help="Local diagnostics with multiple cameras and policies")
    parser.add_argument("--setup-port", type=int, help="Separate local starting position editor")
    args = parser.parse_args()
    if args.setup_port is not None and (args.lab or not 1024 <= args.setup_port <= 65535):
        parser.error("Choose a separate unprivileged setup port for the wrist-only simulator.")
    public = os.getenv("CONSOLE_HOST")
    if public and args.lab:
        parser.error("The three-view lab cannot be served through CONSOLE_HOST.")
    host, port = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", 8963))
    if host != "127.0.0.1":
        raise SystemExit("The simulator only listens on IPv4 loopback.")
    if args.setup_port == port:
        parser.error("Setup and control ports must differ.")
    sim = make_sim(wrist_only=not args.lab)
    with ExitStack() as stack:
        views = Views(sim) if args.lab else WristView(sim)
        stack.callback(views.close)
        editor = None
        if args.setup_port:
            editor = SetupView(sim.model)
            stack.callback(editor.close)
        console = Console(sim, views, lab=args.lab, editor=editor)
        server = listen(stack, console, port, Handler)
        if public:
            server.origins[public] = "https://" + public
        servers = [server]
        if editor:
            setup = listen(stack, console, args.setup_port, SetupHandler)
            setup.controls = f"https://{public}/" if public else f"http://{host}:{port}/"
            servers.append(setup)
            print(f"Local setup at http://{host}:{args.setup_port}", flush=True)
        for listener in servers:
            threading.Thread(target=listener.serve_forever, daemon=True).start()
            stack.callback(listener.shutdown)
        print(f"OMX simulation ready at http://{host}:{port}", flush=True)
        try:
            console.run()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
