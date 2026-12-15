"use strict";
const $ = id => document.getElementById(id);
const moves = [["Reach", "Back", "Forward"], ["Side", "Right", "Left"], ["Height", "Down", "Up"]];
const joints = ["Base", "Shoulder", "Elbow", "Wrist bend", "Wrist roll", "Finger opening"];
const steps = {move: 10, joint: 3};
let mode = "move", state, pending, alertTimer;

function notify(message) {
  clearTimeout(alertTimer);
  $("alert").textContent = message;
  $("alert").hidden = !message;
  alertTimer = setTimeout(() => $("alert").hidden = true, 3500);
}

function button(parent, label, action) {
  const b = document.createElement("button");
  b.textContent = label;
  b.onclick = action;
  parent.append(b);
  return b;
}

function controls(next) {
  mode = next;
  const moving = mode === "move";
  for (const id of ["move", "joint"]) $(id).setAttribute("aria-pressed", id === mode);
  $("steps").replaceChildren();
  for (const n of moving ? [2, 5, 10, 20] : [1, 3, 5, 10]) {
    const b = button($("steps"), n + (moving ? " mm" : "°"), () => {
      steps[mode] = n;
      controls(mode);
    });
    b.setAttribute("aria-pressed", steps[mode] === n);
  }
  const axes = $("axes");
  axes.replaceChildren();
  axes.classList.toggle("joints", !moving);
  for (let i = 0; i < (moving ? moves.length : joints.length); i++) {
    const row = document.createElement("div");
    row.className = "axis";
    const label = document.createElement("span");
    label.textContent = moving ? moves[i][0] : joints[i];
    row.append(label);
    // At the start, positive X is forward, positive Y is left, positive Z is up.
    for (const sign of moving && i === 1 ? [1, -1] : [-1, 1]) {
      const title = moving ? moves[i][sign > 0 ? 2 : 1] : sign > 0 ? "+" : "−";
      const b = button(row, title, () => send({op: mode, axis: i, step: steps[mode] * sign}));
      b.dataset.control = "";
      if (!moving) b.setAttribute("aria-label", joints[i] + (sign > 0 ? " increase" : " decrease"));
    }
    axes.append(row);
  }
  refresh();
}

function refresh() {
  const busy = !state || !!pending || state.busy;
  for (const b of document.querySelectorAll("[data-idle]")) b.disabled = busy;
  for (const b of document.querySelectorAll("[data-control]")) b.disabled = busy || !!state.result;
  $("stop").disabled = !state?.busy;
  $("connection").textContent = state ? "Simulation only" : "Connecting";
  $("connection").classList.toggle("ok", !!state);
  $("status").textContent = state?.result || (!state ? "Connecting" : busy ? "Moving" : "Ready");
  $("status").dataset.state = state?.result === "Lifted" ? "success" : state?.result ? "end" : busy ? "busy" : "ok";
  $("hint").textContent = state?.result ? "Reset to retry this position or choose a new one."
    : "One click moves one step. Wait for the next image before moving again.";
}

async function send(cmd) {
  if (!state || (pending && cmd.op !== "stop")) return;
  const rev = state.rev;
  if (cmd.op !== "stop") pending = rev;
  notify("");
  refresh();
  try {
    const response = await fetch("/action", {method:"POST", headers:{"Content-Type":"application/json"},
      signal:AbortSignal.timeout(10000), body:JSON.stringify({rev, cmd})});
    if (!response.ok) throw Error();
  } catch {
    if (pending === rev) pending = undefined;
    notify("Command interrupted. Check the image before trying again.");
    refresh();
  }
}

async function listen() {
  for (;;) {
    try {
      const response = await fetch("/state?after=" + (state?.rev || 0), {signal:AbortSignal.timeout(20000)});
      if (response.status === 204) continue;
      if (!response.ok) throw Error();
      const next = await response.json();
      // Keep controls locked until the corresponding wrist frame has decoded.
      const frame = new Image();
      frame.src = "data:image/jpeg;base64," + next.wrist;
      await frame.decode();
      frame.id = "wrist";
      frame.alt = $("wrist").alt;
      $("wrist").replaceWith(frame);
      state = next;
      pending = undefined;
      if (state.rejected) notify("Step unavailable. Try a smaller step or another direction.");
    } catch {
      state = undefined;
      $("wrist").removeAttribute("src");
      refresh();
      await new Promise(resolve => setTimeout(resolve, 1200));
    }
    refresh();
  }
}
for (const op of ["new", "reset", "stop", "finish"]) $(op).onclick = () => send({op});
for (const id of ["move", "joint"]) $(id).onclick = () => controls(id);
for (const id of ["open", "close"]) $(id).onclick = () => send({op:"grip", open:id === "open"});
controls("move");
listen();
