"""Serve the private, single-operator OMX simulation on loopback. No hardware backend."""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import random
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from understudy import arm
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


class Console:
    """Only the main thread touches MuJoCo or OpenGL. Readers share immutable snapshots."""

    def __init__(self, sim, views, *, lab=False):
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
            self.trial.reset(0, "manual", ball=self.start)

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
            if self.busy or rev != self.revision:
                return False
            self.busy = True
            self.stop.clear()
            self.pending.put_nowait(cmd)
            return True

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", action="store_true", help="Local diagnostics with multiple cameras and policies")
    args = parser.parse_args()
    public = os.getenv("CONSOLE_HOST")
    if public and args.lab:
        parser.error("The three-view lab cannot be served through CONSOLE_HOST.")
    host, port = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", 8963))
    if host != "127.0.0.1":
        raise SystemExit("The simulator only listens on IPv4 loopback.")
    sim = make_sim(wrist_only=not args.lab)
    views = Views(sim) if args.lab else WristView(sim)
    try:
        console = Console(sim, views, lab=args.lab)
        with ThreadingHTTPServer((host, port), Handler) as server:
            server.console = console
            server.origins = {f"{h}:{port}": f"http://{h}:{port}" for h in (host, "localhost")}
            if public:
                server.origins[public] = "https://" + public
            threading.Thread(target=server.serve_forever, daemon=True).start()
            print(f"OMX simulation ready at http://{host}:{port}", flush=True)
            try:
                console.run()
            except KeyboardInterrupt:
                pass
            finally:
                server.shutdown()
    finally:
        views.close()


if __name__ == "__main__":
    main()
