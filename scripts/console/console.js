"use strict";
const $ = id => document.getElementById(id);
const all = selector => document.querySelectorAll(selector);
const pad = n => String(n).padStart(2, "0");
const joints = ["Base", "Shoulder", "Elbow", "Wrist bend", "Wrist roll", "Gripper"];
const directions = [["← Left", "Right →"], ["↓ Back", "Forward ↑"], ["− Down", "Up +"]];
const steps = {move: 10, joint: 3};
let state, point, messageTimer;
let tab = "move", sending = false, online = false, awaitingRev = 0;

function notify(text) {
  clearTimeout(messageTimer);
  $("alert").textContent = text;
  $("alert").hidden = !text;
  messageTimer = setTimeout(() => $("alert").hidden = true, 4000);
}

function button(label, fn, parent) {
  const b = document.createElement("button");
  b.textContent = label;
  b.onclick = fn;
  parent.append(b);
  return b;
}

function controls(next) {
  tab = next;
  const moving = tab === "move";
  for (const id of ["move", "joint"]) $(id).setAttribute("aria-pressed", id === tab);
  $("units").textContent = moving ? "Millimetres" : "Degrees";
  $("steps").replaceChildren();
  for (const step of moving ? [2, 5, 10, 20] : [1, 3, 5, 10]) {
    const b = button(step + (moving ? " mm" : "°"), () => {
      steps[tab] = step;
      controls(tab);
    }, $("steps"));
    b.setAttribute("aria-pressed", steps[tab] === step);
  }
  $("axes").classList.toggle("joints", !moving);
  $("axes").replaceChildren();
  for (let i = 0; i < (moving ? 3 : 5); i++) {
    const row = document.createElement("div");
    row.className = "axis";
    const label = document.createElement("span");
    if (moving) {
      const axis = document.createElement("b");
      axis.textContent = "XYZ"[i];
      label.append(axis);
    } else label.textContent = joints[i];
    label.append(document.createElement("output"));
    row.append(label);
    for (const sign of [-1, 1]) {
      const text = moving ? directions[i][sign === 1 ? 1 : 0] : sign === 1 ? "+" : "−";
      const b = button(text, () => send({op:tab, axis:i, step:steps[tab]*sign}), row);
      b.dataset.control = "";
      if (!moving) b.setAttribute("aria-label", joints[i] + (sign === 1 ? " increase" : " decrease"));
    }
    $("axes").append(row);
  }
  refresh();
}

function enlarge(view) {
  for (const f of all("figure")) {
    f.classList.toggle("primary", f.id === view);
    f.tabIndex = f.id === view ? -1 : 0;
  }
}

function aim(at) {
  point = at;
  const ctx = document.querySelector("canvas").getContext("2d");
  ctx.clearRect(0, 0, 960, 540);
  if (!at) return;
  ctx.beginPath();
  ctx.arc(at.u * 960, at.v * 540, 14, 0, Math.PI*2);
  for (const [width, color] of [[6,"#172232"], [3,"white"]]) {
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    ctx.stroke();
  }
}

for (const f of all("figure")) {
  f.onclick = event => {
    if (f.classList.contains("aim") && f.classList.contains("primary")) {
      const rect = f.getBoundingClientRect();
      aim({u:(event.clientX-rect.left)/rect.width, v:(event.clientY-rect.top)/rect.height});
      refresh();
    } else enlarge(f.id);
  };
  f.onkeydown = event => {
    if (event.key === "Enter") enlarge(f.id);
  };
}

function refresh() {
  const busy = sending || !!awaitingRev || !online || !state || state.busy;
  const active = state && ["Ready","Waiting","Running"].includes(state.status);
  for (const b of all("[data-idle]")) b.disabled = busy;
  for (const b of all("[data-control]")) b.disabled = busy || !active;
  $("stop").disabled = !online || !state?.busy;
  $("finish").disabled = busy || state?.status !== "Waiting";
  $("connection").textContent = online ? "Simulation only" : "Connecting";
  $("connection").classList.toggle("ok", online);
  if (!state) return;
  const s = state, manual = s.mode === "manual", assisted = s.mode === "assisted";
  $("case").textContent = pad(s.case+1) + " / " + pad(s.total);
  $("manual").hidden = !manual;
  $("feedback").hidden = !manual;
  $("height").textContent = s.height + " mm";
  $("contact").textContent = s.contact ? "Yes" : "No";
  $("count").textContent = s.actions;
  $("auto").hidden = manual;
  $("status").textContent = s.status;
  $("status").dataset.state = s.busy ? "busy" : active || s.status === "Lifted" ? "ok" : "end";
  for (const b of all("[data-mode]")) b.setAttribute("aria-pressed", s.mode === b.dataset.mode);
  $("overhead").classList.toggle("aim", assisted && active && !busy);
  $("run").disabled = busy || !active || (assisted && !point);
  $("run").textContent = assisted ? "Run assisted pickup" : "Run trained pickup";
  $("method").textContent = assisted ? "Aim from above" : "Wrist camera model";
  $("description").textContent = assisted
    ? "Click the centre of the orange ball in the overhead view. The trained controller will use that point to attempt a pickup."
    : "The trained model uses wrist images and joint readings to find, grasp and lift the ball.";
  $("time").textContent = s.seconds.toFixed(1) + " / " + s.limit + " s";
  $("progress").max = s.limit;
  $("progress").value = s.seconds;
  $("finger").textContent = s.joints[5] + "°";
  all("#axes output").forEach((el,i) => el.textContent = tab === "move" ? s.xyz[i] + " mm" : s.joints[i] + "°");
  all("#readings output").forEach((el,i) => el.textContent = s.joints[i] + "°");
  $("hint").textContent = !active ? (s.status === "Lifted" ? "Lift confirmed. " : s.status + ". ") + "Reset to retry or change scenes."
    : manual ? "Directions follow the overhead view. Select a camera to enlarge it." : "Select a camera to enlarge it.";
  $("finish").hidden = !manual || !active;
  $("reset-label").textContent = active ? "Reset" : "Retry";
}

async function send(cmd) {
  if (!state || (sending && cmd.op !== "stop")) return;
  sending = true;
  notify("");
  refresh();
  try {
    const rev = state.rev;
    const res = await fetch("/action", {method:"POST", headers:{"Content-Type":"application/json"},
      signal:AbortSignal.timeout(10000), body:JSON.stringify({rev, cmd})});
    if (!res.ok) throw Error(res.status === 409 ? "The arm is busy. Wait for the next frame." : "Command rejected. Refresh and try again.");
    if (cmd.op !== "stop" && state?.rev === rev) awaitingRev = rev;
  } catch (e) {
    notify(e.message);
  } finally {
    sending = false;
    refresh();
  }
}

async function listen() {
  for (;;) {
    try {
      const res = await fetch("/state?after=" + (state?.rev || 0), {signal:AbortSignal.timeout(20000)});
      if (res.status === 204) continue;
      if (!res.ok) throw Error();
      const s = await res.json();
      online = true;
      if (!state || s.mode !== state.mode || s.case !== state.case || (s.status === "Ready" && !s.error)) {
        aim(null);
        enlarge(s.mode === "assisted" ? "overhead" : "scene");
      }
      awaitingRev = 0;
      state = s;
      for (const [key, picture] of Object.entries(s.pictures)) {
        $(key).querySelector("img").src = "data:image/jpeg;base64," + picture;
      }
      if (s.error) notify(s.error);
      if ($("log").open) showLog();
      refresh();
    } catch {
      online = false;
      state = undefined;
      refresh();
      await new Promise(resolve => setTimeout(resolve, 1500));
    }
  }
}

function showLog() {
  const rows = document.querySelector("tbody");
  rows.replaceChildren();
  const history = state?.history || [];
  $("empty").hidden = history.length > 0;
  $("export").hidden = !history.length;
  for (const r of history) {
    const row = rows.insertRow();
    for (const text of [pad(r.case),r.mode,r.result,r.peak_mm+" mm",(r.ticks/30).toFixed(1)+" s"]) row.insertCell().textContent = text;
  }
}

for (const name of joints) {
  const row = document.createElement("div");
  row.className = "line";
  row.textContent = name;
  row.append(document.createElement("output"));
  $("readings").append(row);
}
const reset = (mode=state.mode, index=state.case) => send({op:"reset",mode,case:(index+state.total)%state.total});
$("prev").onclick = () => reset(state.mode,state.case-1);
$("next").onclick = () => reset(state.mode,state.case+1);
$("reset").onclick = () => reset();
for (const b of all("[data-mode]")) b.onclick = () => {if (b.dataset.mode !== state.mode) reset(b.dataset.mode)};
for (const id of ["move","joint"]) $(id).onclick = () => controls(id);
for (const id of ["open","close"]) $(id).onclick = () => send({op:"grip",open:id==="open"});
$("run").onclick = () => send({op:"run",...point});
$("stop").onclick = () => send({op:"stop"});
$("finish").onclick = () => send({op:"finish"});
$("history").onclick = () => {showLog(); $("log").showModal()};
$("dismiss").onclick = () => $("log").close();
$("export").onclick = () => {
  const a = document.createElement("a");
  a.download = "understudy-trials.json";
  a.href = URL.createObjectURL(new Blob([JSON.stringify(state.history,null,2)], {type:"application/json"}));
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
controls("move");
listen();
