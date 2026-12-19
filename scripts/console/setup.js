"use strict";
const $ = id => document.getElementById(id);
const angles = {perspective:[117,-22], sideView:[90,-10], top:[90,-85]};
const defaults = {reach:190, side:0, height:250, forward:200, left:0, azimuth:117, elevation:-22};
const settings = {...defaults};
const labels = {base:"Base", shoulder:"Shoulder", elbow:"Elbow", bend:"Wrist bend", roll:"Wrist roll",
  opening:"Opening", height:"Height", reach:"Reach", side:"Side", forward:"Distance", left:"Offset"};
let config, source = "position", preset = "high";
let rendering = false, starting = false, generation = 0, ready = 0, lastPose;

function message(text, error=false) {
  $("message").textContent = text;
  $("message").dataset.error = error;
}

function setting(group, key, [min,max]) {
  const label = document.createElement("label");
  const input = document.createElement("input");
  label.className = "setting";
  input.type = "range";
  input.id = key;
  input.min = min;
  input.max = max;
  if (group === "articulation") input.step = "0.1";
  input.setAttribute("aria-label", labels[key]);
  input.oninput = () => {
    if (group !== "ball") {
      source = group === "arm" ? "position" : "joints";
      preset = null;
    }
    settings[key] = Number(input.value);
    change();
  };
  label.append(labels[key],input,document.createElement("output"));
  $(group).append(label);
}

function show(group) {
  $("arm").hidden = group !== "position";
  $("articulation").hidden = group !== "joints";
  for(const id of ["position","joints"]) $(id).setAttribute("aria-pressed",id===group);
  describe();
}

function describe() {
  const note = $("note");
  note.dataset.warning = !!lastPose?.away;
  const pos = lastPose?.position;
  if (pos && !$("arm").hidden && (pos.reach !== settings.reach || pos.side !== settings.side)) {
    const side = pos.side ? ", " + Math.abs(pos.side) + " mm " + (pos.side > 0 ? "L" : "R") : "";
    note.textContent = "Actual reach " + pos.reach + " mm" + side + " at this height." +
      (lastPose.away ? " Ball outside wrist view." : "");
  } else if (lastPose?.away) note.textContent = "Ball outside wrist view. Adjust the arm to look back at the desk.";
  else if (!$("arm").hidden) note.textContent = "Height takes priority. Reach and tilt adjust near full extension.";
  else note.textContent = "OMX-F joint angles in degrees. Opening controls both fingers.";
}

function sync() {
  for (const input of document.querySelectorAll("input")) {
    const key = input.id, n = settings[key];
    if (n === undefined) continue;
    input.value = n;
    const side = key === "side" || key === "left";
    const unit = side && n ? n > 0 ? " L" : " R" : "";
    const text = key in config.joints ? Number(n.toFixed(1))+"°" : (side?Math.abs(n):n)+" mm"+unit;
    input.nextElementSibling.textContent = text;
    input.setAttribute("aria-valuetext", text);
  }
  for (const [id,[az,el]] of Object.entries(angles))
    $(id).setAttribute("aria-pressed", settings.azimuth === az && settings.elevation === el);
  for (const id of ["pickup","high","vertical","past"]) $(id).setAttribute("aria-pressed",id===preset);
}

function change() {
  if (starting || !config) return;
  sync();
  generation++;
  $("start").disabled = true;
  if (!rendering) preview();
}

function request() {
  const fields = [...Object.keys(config[source]), "forward","left","azimuth","elevation"];
  return Object.fromEntries(fields.map(key => [key,settings[key]]));
}

async function post(path, body) {
  let r = await fetch(path, {method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify(body),signal:AbortSignal.timeout(10000)});
  while (path === "/start" && r.status === 202) {
    const {pending} = await r.json();
    message("The trial is starting. Waiting for the wrist camera…");
    await new Promise(resolve => setTimeout(resolve, 500));
    r = await fetch(pending, {signal:AbortSignal.timeout(10000)});
  }
  if (r.status === 408) throw Error("The simulator did not start this request. Try again.");
  if (r.status === 409) throw Error("Wait for the arm to finish its step, then try again.");
  if (r.status === 400) throw Error("Position unreachable. Change reach or use Joints.");
  if (!r.ok) throw Error("Setup unavailable. Reload to reconnect.");
  return r.json();
}

async function preview() {
  rendering = true;
  const version = generation;
  try {
    const result = await post("/preview", request());
    const images = await Promise.all(["overview","wrist"].map(async id => {
      const image = new Image();
      image.src = "data:image/jpeg;base64," + result[id];
      image.id = id;
      image.alt = $(id).alt;
      image.draggable = false;
      await image.decode();
      return image;
    }));
    if (version !== generation) return;
    for (const image of images) $(image.id).replaceWith(image);
    $("heightReadout").textContent = "Grip height  " + result.position.height + " mm";
    lastPose = result;
    Object.assign(settings, source === "position" ? result.degrees : result.position);
    sync();
    describe();
    ready = version;
    $("start").disabled = !!result.warning;
    message(result.warning || "Start replaces the current trial and closes this view.", !!result.warning);
  } catch (error) {
    if (version !== generation) return;
    $("heightReadout").textContent = "Last valid pose";
    message(error.message,true);
  } finally {
    rendering = false;
    if (version !== generation) preview();
  }
}

function orbit(az, el) {
  settings.azimuth = ((Math.round(az) % 360 + 540) % 360) - 180;
  settings.elevation = Math.min(-8,Math.max(-85,Math.round(el)));
  change();
}

function selectPose(id) {
  preset = id;
  if (id === "vertical" || id === "past") {
    source = "joints";
    Object.keys(config.joints).forEach((key,i) => { settings[key] = config[id][i]; });
  } else {
    source = "position";
    Object.assign(settings, {height:id==="high"?250:185,reach:190,side:0});
  }
  show(source);
  change();
}

let drag;
$("orbit").onpointerdown = e => {
  if (starting || !e.isPrimary || e.button !== 0) return;
  $("orbit").setPointerCapture(e.pointerId);
  drag = {x:e.clientX,y:e.clientY,az:settings.azimuth,el:settings.elevation};
};
$("orbit").onpointermove = e => {
  if (!drag || !e.isPrimary || starting) return;
  orbit(drag.az + (e.clientX-drag.x)*.36, drag.el + (e.clientY-drag.y)*.24);
};
$("orbit").onlostpointercapture = () => {drag = null;};
for (const [id, values] of Object.entries(angles)) $(id).onclick = () => orbit(...values);
for (const id of ["pickup","high","vertical","past"]) $(id).onclick = () => selectPose(id);
for (const id of ["position","joints"]) $(id).onclick = () => show(id);
$("rotateLeft").onclick = () => orbit(settings.azimuth-15,settings.elevation);
$("rotateRight").onclick = () => orbit(settings.azimuth+15,settings.elevation);
$("reset").onclick = () => {Object.assign(settings,defaults); selectPose("high");};
$("random").onclick = () => {
  settings.forward = 180 + Math.round(Math.random()*30);
  settings.left = Math.round(Math.random()*80)-40;
  change();
};
$("start").onclick = async () => {
  if (starting || rendering || ready !== generation) return;
  starting = true;
  const inputs = document.querySelectorAll("input,button");
  for (const input of inputs) input.disabled = true;
  message("Opening the wrist camera…");
  try {
    const result = await post("/start", request());
    document.body.replaceChildren();
    location.replace(result.controls);
  } catch (error) {
    message(error.message,true);
    starting = false;
    for (const input of inputs) input.disabled = false;
  }
};

async function init() {
  const buttons = document.querySelectorAll("button:not(#start)");
  for (const button of buttons) button.disabled = true;
  try {
    config = await (await fetch("/limits")).json();
    for (const key of ["height","reach","side"]) setting("arm",key,config.position[key]);
    for (const [key, range] of Object.entries(config.joints)) setting("articulation",key,range);
    setting("ball","forward",[180,240]);
    setting("ball","left",[-60,60]);
    for (const button of buttons) button.disabled = false;
    change();
  } catch {message("Setup unavailable. Reload to reconnect.",true);}
}
init();
